"""Independent best-checkpoint training-set diagnostic (post-freeze only).

Formal diagnostic evaluates all 4655 unique train IDs once per frozen
instance; it never selects configs/epochs/seeds, never updates weights and
never replaces the stored train_loss.  The formal gate binds a verified full
training package to the real frozen selections and all 9 selected/seed runs
before any model forward.  Published records are re-validated from current
authoritative files on every reuse.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, tarfile, time
from pathlib import Path
import numpy as np
import torch
from . import config as cfg_mod
from . import paths
from . import reload_check
from . import select as select_mod
from . import verify_package as verify_pkg_mod
from .training import TRAIN_LOG_HEADER
from src.r2_baseline import data as data_mod

DIAG_SCHEMA = "r2-round6-train-diagnostic-v1"
RUN_SCHEMA = "r2-round6-train-diagnostic-run-v1"
ENTITY_NODES = 4770
ENTITY_BEAMS = 3477
SUM_DIMS = (("disp_abs_sum", 6), ("disp_sq_sum", 6),
            ("force_abs_sum", 12), ("force_sq_sum", 12))

def _state_checksum(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode()); h.update(str(p.dtype).encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, b in sorted(model.named_buffers()):
        h.update(b"BUF:" + name.encode()); h.update(str(b.dtype).encode()); h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def _finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))

def validate_train_ids(ids, expected_ids):
    ids = [str(x) for x in ids]
    exp = [str(x) for x in expected_ids]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate train sample IDs")
    if set(ids) != set(exp) or len(ids) != len(exp):
        missing = sorted(set(exp) - set(ids))[:5]
        extra = sorted(set(ids) - set(exp))[:5]
        raise ValueError(f"train ID set mismatch missing={missing} extra={extra}")
    if ids != exp:
        raise ValueError("train sample ID order mismatch")
    return True

def validate_diagnostic_roles(roles):
    if [str(r) for r in roles] != ["train"]:
        raise ValueError("diagnostic roles must be exactly ['train'] (single train overall mean)")
    return True

def validate_train_rows(rows, expected_ids):
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError("train evidence row count mismatch")
    ids = [str(r.get("sample_id")) for r in rows]
    if ids != [str(x) for x in expected_ids]:
        raise ValueError("train evidence IDs missing/reordered")
    for i, r in enumerate(rows):
        nn, nb = r.get("n_nodes"), r.get("n_beams")
        if isinstance(nn, bool) or isinstance(nb, bool) or \
                not isinstance(nn, (int, np.integer)) or not isinstance(nb, (int, np.integer)):
            raise ValueError(f"train evidence entity count type invalid row {i}")
        if int(nn) != ENTITY_NODES or int(nb) != ENTITY_BEAMS:
            raise ValueError(f"train evidence entity count mismatch row {i}: "
                             f"{nn}/{nb} != {ENTITY_NODES}/{ENTITY_BEAMS}")
        for key, dim in SUM_DIMS:
            a = np.asarray(r.get(key), dtype=np.float64)
            if a.shape != (dim,) or not bool(np.isfinite(a).all()) or bool((a < 0).any()):
                raise ValueError(f"train evidence {key} invalid row {i}")
    return True

def _expected_task_id(model, cid, seed):
    return (f"r6_search_{model}_{cid}_s20261117" if seed == 20261117
            else f"r6_seed_{model}_{cid}_s{seed}")

def _find_run(root, model, cid, seed, allow_fixture):
    expected_tid = _expected_task_id(model, cid, seed)
    matches = []
    for p in sorted(Path(root).rglob("run_manifest.json")):
        try: m = paths.read_json(p)
        except Exception: continue
        ident = m.get("identity", {})
        if ident.get("model") == model and ident.get("config_id") == cid and int(ident.get("seed", -1)) == int(seed):
            matches.append((p.parent, m))
    strict = [x for x in matches if x[1].get("identity", {}).get("task_id") == expected_tid]
    if len(strict) != 1:
        raise RuntimeError(f"expected one run {expected_tid}, got {len(strict)}")
    d, m = strict[0]
    run = {"path": d / "run_manifest.json", "manifest": m,
           "sha256": paths.sha256_file(d / "run_manifest.json")}
    expected = select_mod._expected_identity()
    v = select_mod._validate(cfg_mod.load_master(), model, cid, run, expected,
                             allow_fixture=allow_fixture)
    if not v["ok"]:
        raise RuntimeError(f"{expected_tid} failed validation: {v.get('reason')}")
    return d, m, v

def _checkpoint_binding(run_dir, m):
    best = Path(run_dir) / "checkpoints/best.pt"
    if not best.is_file():
        raise RuntimeError("best.pt missing")
    sha = paths.sha256_file(best)
    if sha != m.get("checkpoint_sha256", {}).get("best"):
        raise RuntimeError("best.pt SHA mismatch with manifest")
    ck = torch.load(best, map_location="cpu", weights_only=False)
    if ck.get("identity") != m.get("identity"):
        raise RuntimeError("best.pt identity mismatch")
    if int(ck.get("epoch", -999)) != int(m.get("best_epoch", -998)):
        raise RuntimeError("best.pt epoch mismatch")
    if not (math.isfinite(float(ck.get("best_val", float("nan")))) and
            math.isfinite(float(m.get("eval_selection", float("nan"))))):
        raise RuntimeError("non-finite checkpoint/manifest best_val")
    if not math.isclose(float(ck.get("best_val", float("nan"))),
                        float(m.get("eval_selection", float("nan"))),
                        rel_tol=1e-6, abs_tol=1e-9):
        raise RuntimeError("best.pt best_val mismatch")
    return sha, ck

def _row_hash(sample_id, n_nodes, n_beams, dabs, dsq, fabs, fsq):
    h = hashlib.sha256()
    h.update(str(sample_id).encode("utf-8")); h.update(b"\0")
    h.update(int(n_nodes).to_bytes(8, "little", signed=True))
    h.update(int(n_beams).to_bytes(8, "little", signed=True))
    for a in (dabs, dsq, fabs, fsq):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()

def _arrays_per_graph_hashes(arrays):
    ids = [str(x) for x in arrays["sample_ids"]]
    out = []
    for i, sid in enumerate(ids):
        out.append(_row_hash(sid, int(arrays["n_nodes"][i]), int(arrays["n_beams"][i]),
                             arrays["disp_abs_sum"][i], arrays["disp_sq_sum"][i],
                             arrays["force_abs_sum"][i], arrays["force_sq_sum"][i]))
    return out

def _read_archive_json(tf, name, max_bytes=64 * 1024 ** 2):
    try:
        m = tf.getmember(name)
    except KeyError as exc:
        raise RuntimeError(f"package missing member {name}") from exc
    if not m.isfile() or m.size > max_bytes:
        raise RuntimeError(f"package member invalid/too large: {name}")
    raw = tf.extractfile(m).read()
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"package JSON invalid {name}: {exc}") from exc

def _search_tasks():
    return [f"r6_search_{m}_{c}_s20261117"
            for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS]

def _validate_package_structure(train_package: Path, expected_fixture: bool):
    """Archive-only gate: verified full/fixture-bound package with 12+6 tasks."""
    train_package = Path(train_package)
    if not train_package.is_file():
        raise RuntimeError(f"train package missing: {train_package}")
    res = verify_pkg_mod.verify_tar(train_package, None)
    if res.get("status") != "PASS":
        raise RuntimeError(f"train package verification failed: {res.get('problems', [])[:3]}")
    with tarfile.open(train_package, "r:gz") as tf:
        man = _read_archive_json(tf, "PACKAGE_MANIFEST.json")
        if man.get("schema") != "r2-round6-package-v1" or man.get("complete") is not True:
            raise RuntimeError("package schema/complete invalid")
        if not isinstance(man.get("fixture"), bool):
            raise RuntimeError("package fixture flag missing/non-bool")
        if man["fixture"] is not expected_fixture:
            raise RuntimeError("package fixture flag mismatch with execution mode")
        if man.get("mode") != "full":
            raise RuntimeError("diagnostic requires a full training package (12 search + 6 seed)")
        if man.get("code_sha256") != paths.code_identity():
            raise RuntimeError("package code identity mismatch")
        files = {x.get("path"): x for x in man.get("files", [])}
        selections = {}
        for model in cfg_mod.MODELS:
            rel = f"selection/{model}.json"
            if rel not in files:
                raise RuntimeError(f"package missing selection {rel}")
            sel = _read_archive_json(tf, rel)
            if sel.get("status") != "FROZEN" or sel.get("model") != model:
                raise RuntimeError(f"package selection {model} not FROZEN/for model")
            if sel.get("fixture") is not expected_fixture:
                raise RuntimeError(f"package selection {model} fixture mismatch")
            if sel.get("code_sha256") != paths.code_identity():
                raise RuntimeError(f"package selection {model} code identity mismatch")
            for k in ("dataset_manifest_sha256", "t3_stats_sha256",
                      "data_spec_sha256", "loader_sha256"):
                if sel.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
                    raise RuntimeError(f"package selection {model} data identity mismatch {k}")
            cid = sel.get("selected_config_id")
            if cid not in cfg_mod.CONFIG_IDS:
                raise RuntimeError(f"package selection {model} winner invalid")
            if sel.get("selected_config_sha256") != cfg_mod.config_hash(
                    cfg_mod.resolve(cfg_mod.load_master(), model, cid)):
                raise RuntimeError(f"package selection {model} config hash mismatch")
            selections[model] = sel
        seed_tasks = []
        for model in cfg_mod.MODELS:
            cid = selections[model]["selected_config_id"]
            seed_tasks += [f"r6_seed_{model}_{cid}_s{s}" for s in paths.SEED_SEEDS]
        expected = set(_search_tasks() + seed_tasks)
        expected_tasks = man.get("expected_tasks", [])
        if len(expected_tasks) != 18 or len(set(expected_tasks)) != 18 or set(expected_tasks) != expected:
            raise RuntimeError("package expected_tasks is not exact 12 search + 6 seed set")
        runs = man.get("runs", [])
        run_ids = [r.get("task_id") for r in runs]
        if len(run_ids) != 18 or len(set(run_ids)) != 18 or set(run_ids) != expected:
            raise RuntimeError("package runs is not exact 12 search + 6 seed set")
        selected_manifests = {}
        for model in cfg_mod.MODELS:
            cid = selections[model]["selected_config_id"]
            tids = [f"r6_search_{model}_{cid}_s20261117"] + \
                   [f"r6_seed_{model}_{cid}_s{s}" for s in paths.SEED_SEEDS]
            for tid in tids:
                rel = f"{tid}/run_manifest.json"
                if rel not in files:
                    raise RuntimeError(f"package missing selected run manifest {rel}")
                selected_manifests[tid] = _read_archive_json(tf, rel)
    return {"sha256": paths.sha256_file(train_package), "manifest": man,
            "file_hashes": {k: v.get("sha256") for k, v in files.items()},
            "selections": selections, "selected_manifests": selected_manifests,
            "fixture": expected_fixture,
            "n_tasks": 18, "n_selected_runs": 9}

def _expected_identity_from_data(data):
    tr = data.train().dataset
    vals = data.val_slices()
    return {
        "train_hash": paths.sha256_ids(list(tr.sample_ids)),
        "train_count": len(tr.sample_ids),
        "val_hashes": {r: paths.sha256_ids(list(b.dataset.sample_ids))
                       for r, b in vals.items()},
        "val_counts": {r: len(b.dataset) for r, b in vals.items()},
        "val_ids": {r: list(b.dataset.sample_ids) for r, b in vals.items()},
    }

def _validate_external_alignment(master, pkg, selection_dir, runs_root,
                                 allow_fixture, data):
    """Align verified archive with real selections and all 9 selected runs."""
    sel_dir = Path(selection_dir); runs_root = Path(runs_root)
    if not sel_dir.is_dir():
        raise RuntimeError(f"selection dir missing: {sel_dir}")
    expected = _expected_identity_from_data(data)
    file_hashes = pkg["file_hashes"]
    selected_manifests = pkg["selected_manifests"]
    checked = []
    for model in cfg_mod.MODELS:
        sp = sel_dir / f"{model}.json"
        if not sp.is_file():
            raise RuntimeError(f"missing real selection {sp}")
        info = select_mod.validate_selection(sp, master, model, runs_root,
                                             allow_fixture=allow_fixture)
        sel_sha = paths.sha256_file(sp)
        rel_sel = f"selection/{model}.json"
        if file_hashes.get(rel_sel) != sel_sha:
            raise RuntimeError(f"archive selection {model} SHA != real selection file")
        if paths.read_json(sp) != pkg["selections"][model]:
            raise RuntimeError(f"archive selection {model} content != real selection file")
        cid = info["selected_config_id"]
        search_dir = Path(info["runs"][cid])
        if search_dir.name != f"r6_search_{model}_{cid}_s20261117":
            raise RuntimeError(f"selected search run path mismatch {model}")
        run_specs = [(f"r6_search_{model}_{cid}_s20261117", search_dir, paths.SEARCH_SEED)]
        for seed in paths.SEED_SEEDS:
            tid = f"r6_seed_{model}_{cid}_s{seed}"
            rd = runs_root / tid
            if not rd.is_dir():
                raise RuntimeError(f"missing real seed run dir {rd}")
            run_specs.append((tid, rd, seed))
        for tid, rd, seed in run_specs:
            mp = rd / "run_manifest.json"
            if not mp.is_file():
                raise RuntimeError(f"missing run manifest {mp}")
            ext_sha = paths.sha256_file(mp)
            if file_hashes.get(f"{tid}/run_manifest.json") != ext_sha:
                raise RuntimeError(f"archive run manifest hash mismatch {tid}")
            m = paths.read_json(mp)
            arch_m = selected_manifests.get(tid)
            if arch_m != m:
                raise RuntimeError(f"archive run manifest content mismatch {tid}")
            ident = m.get("identity", {})
            if ident.get("mode") != "formal" or m.get("status") != "COMPLETE":
                raise RuntimeError(f"{tid}: not formal COMPLETE")
            if bool(m.get("fixture") or ident.get("fixture")) != bool(allow_fixture):
                raise RuntimeError(f"{tid}: fixture mismatch")
            if ident.get("schema") != "r2-round6-run-identity-v1" or \
                    ident.get("code_sha256") != paths.code_identity():
                raise RuntimeError(f"{tid}: identity schema/code mismatch")
            if ident.get("model") != model or ident.get("config_id") != cid or \
                    int(ident.get("seed", -1)) != int(seed) or ident.get("task_id") != tid:
                raise RuntimeError(f"{tid}: archived identity model/config/seed/task mismatch")
            if not _finite_number(m.get("eval_selection")):
                raise RuntimeError(f"{tid}: non-finite eval_selection")
            best_epoch = m.get("best_epoch")
            if isinstance(best_epoch, bool) or not isinstance(best_epoch, int) or best_epoch < 0:
                raise RuntimeError(f"{tid}: best_epoch invalid")
            run = {"path": mp, "manifest": m, "sha256": ext_sha}
            v = select_mod._validate(master, model, cid, run, expected,
                                     allow_fixture=allow_fixture)
            if not v["ok"]:
                raise RuntimeError(f"{tid} failed validation: {v.get('reason')}")
            for rel in ("checkpoints/best.pt", "train_log.csv",
                        "val_metrics.json", "val_errors.npz"):
                p = rd / rel
                if not p.is_file():
                    raise RuntimeError(f"{tid}: missing real file {rel}")
                ext_h = paths.sha256_file(p)
                if file_hashes.get(f"{tid}/{rel}") != ext_h:
                    raise RuntimeError(f"{tid}: archive {rel} hash mismatch with real file")
            checked.append(tid)
    if len(checked) != 9 or len(set(checked)) != 9:
        raise RuntimeError(f"expected 9 selected run bindings, got {len(checked)}")
    return {"n_selected_runs": 9, "task_ids": sorted(checked),
            "selections": {m: paths.sha256_file(sel_dir / f"{m}.json")
                           for m in cfg_mod.MODELS}}

def _preserve_orphan(path: Path):
    """Preserve an orphaned file/dir under a non-colliding .orphan name."""
    path = Path(path)
    cand = path.with_name(path.name + ".orphan")
    i = 1
    while cand.exists():
        cand = path.with_name(f"{path.name}.orphan.{i}")
        i += 1
    os.replace(path, cand)
    return cand

def _validate_existing_record(old, master, model, cid, seed, d, m, data,
                              out_dir, sel_sha, package_sha, allow_fixture):
    """Full authoritative re-validation of an existing diagnostic record."""
    if not isinstance(old, dict):
        raise RuntimeError("existing diagnostic record invalid")
    if old.get("schema") != DIAG_SCHEMA or old.get("status") != "COMPLETE":
        raise RuntimeError("existing diagnostic schema/status invalid")
    if old.get("fixture") is not allow_fixture:
        raise RuntimeError("existing diagnostic fixture flag mismatch")
    if old.get("model") != model or old.get("config_id") != cid or \
            int(old.get("seed", -1)) != int(seed):
        raise RuntimeError("existing diagnostic model/config/seed mismatch")
    if old.get("task_id") != m["identity"]["task_id"]:
        raise RuntimeError("existing diagnostic task_id mismatch")
    if Path(str(old.get("run_dir", ""))).resolve() != Path(d).resolve():
        raise RuntimeError("existing diagnostic run_dir mismatch")
    if old.get("selection_sha256") != sel_sha:
        raise RuntimeError("existing diagnostic selection SHA mismatch")
    if old.get("train_package_sha256") != package_sha:
        raise RuntimeError("existing diagnostic train package SHA mismatch")
    best_sha, _ = _checkpoint_binding(d, m)
    if old.get("best_checkpoint_sha256") != best_sha:
        raise RuntimeError("existing diagnostic best checkpoint SHA mismatch")
    if old.get("run_manifest_sha256") != paths.sha256_file(Path(d) / "run_manifest.json"):
        raise RuntimeError("existing diagnostic run manifest SHA mismatch")
    val_metrics_path = Path(d) / "val_metrics.json"
    train_log_path = Path(d) / "train_log.csv"
    if old.get("val_metrics_sha256") != paths.sha256_file(val_metrics_path):
        raise RuntimeError("existing diagnostic val metrics SHA mismatch")
    if old.get("train_log_sha256") != paths.sha256_file(train_log_path):
        raise RuntimeError("existing diagnostic train log SHA mismatch")
    manifest_best = m.get("best_epoch")
    if isinstance(manifest_best, bool) or not isinstance(manifest_best, int) or manifest_best < 0:
        raise RuntimeError("run manifest best_epoch invalid")
    old_best = old.get("best_epoch")
    if isinstance(old_best, bool) or not isinstance(old_best, int) or old_best != manifest_best:
        raise RuntimeError("existing diagnostic best_epoch mismatch")
    validate_diagnostic_roles(old.get("roles", []))
    ev = old.get("evidence")
    if not isinstance(ev, dict):
        raise RuntimeError("existing diagnostic evidence metadata missing")
    validate_diagnostic_roles(ev.get("roles", []))
    stem = f"{model}_s{seed}"
    ev_path = Path(out_dir) / f"{stem}.train_errors.npz"
    try:
        stored_path = Path(str(ev.get("path", ""))).resolve()
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("existing diagnostic evidence path invalid") from exc
    if stored_path != ev_path.resolve():
        raise RuntimeError("existing diagnostic evidence path outside expected instance location")
    if not ev_path.is_file():
        raise RuntimeError("existing diagnostic evidence file missing")
    ev_sha = paths.sha256_file(ev_path)
    if ev.get("sha256") != ev_sha:
        raise RuntimeError("existing diagnostic evidence SHA mismatch")
    train_ds = data.train().dataset
    full_ids = [str(x) for x in train_ds.sample_ids]
    n_samples = old.get("n_samples")
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples <= 0:
        raise RuntimeError("existing diagnostic n_samples invalid")
    if allow_fixture:
        if n_samples > len(full_ids):
            raise RuntimeError("existing fixture diagnostic n_samples exceeds train set")
        expected_ids = full_ids[:n_samples]
    else:
        if n_samples != paths.TRAIN_COUNT or len(full_ids) != paths.TRAIN_COUNT:
            raise RuntimeError(f"formal train count {n_samples}/{len(full_ids)} != 4655")
        if paths.sha256_ids(full_ids) != paths.EXPECTED["train_sample_list_sha256"]:
            raise RuntimeError("formal train ID hash mismatch")
        expected_ids = full_ids
    validate_train_ids(old.get("sample_ids", []), expected_ids)
    if int(ev.get("n_samples", -1)) != n_samples:
        raise RuntimeError("existing diagnostic evidence n_samples mismatch")
    id_sha = paths.sha256_ids(expected_ids)
    if ev.get("sample_id_list_sha256") != id_sha:
        raise RuntimeError("existing diagnostic sample ID list SHA mismatch")
    with np.load(ev_path, allow_pickle=False) as z:
        required_keys = {"roles", "sample_ids", "n_nodes", "n_beams"} | {k for k, _ in SUM_DIMS}
        if not required_keys.issubset(set(z.files)):
            raise RuntimeError("existing diagnostic evidence arrays incomplete")
        if [str(x) for x in z["roles"]] != ["train"]:
            raise RuntimeError("existing diagnostic evidence role mismatch")
        zids = [str(x) for x in z["sample_ids"]]
        if zids != expected_ids or len(zids) != n_samples:
            raise RuntimeError("existing diagnostic evidence ID order/count mismatch")
        nn = np.asarray(z["n_nodes"]); nb = np.asarray(z["n_beams"])
        if nn.shape != (n_samples,) or nb.shape != (n_samples,):
            raise RuntimeError("existing diagnostic entity count array shape mismatch")
        if not (np.issubdtype(nn.dtype, np.integer) and np.issubdtype(nb.dtype, np.integer)):
            raise RuntimeError("existing diagnostic entity count dtype invalid")
        if not bool((nn == ENTITY_NODES).all() and (nb == ENTITY_BEAMS).all()):
            raise RuntimeError(f"existing diagnostic entity counts != {ENTITY_NODES}/{ENTITY_BEAMS}")
        arrays = {k: np.asarray(z[k]) for k in ("disp_abs_sum", "disp_sq_sum",
                                                "force_abs_sum", "force_sq_sum")}
        for key, dim in SUM_DIMS:
            a = arrays[key]
            if a.shape != (n_samples, dim) or not np.issubdtype(a.dtype, np.number):
                raise RuntimeError(f"existing diagnostic evidence {key} shape/dtype invalid")
            a = a.astype(np.float64)
            if not bool(np.isfinite(a).all()) or bool((a < 0).any()):
                raise RuntimeError(f"existing diagnostic evidence {key} non-finite/negative")
            arrays[key] = a
        per_graph_expected = _arrays_per_graph_hashes({
            "sample_ids": np.asarray(expected_ids),
            "n_nodes": nn, "n_beams": nb, **arrays})
        stored_pg = ev.get("per_graph_sha256")
        if not isinstance(stored_pg, list) or stored_pg != per_graph_expected:
            raise RuntimeError("existing diagnostic per-graph evidence hash mismatch")
    std = data.train_std()
    for arr in std.values():
        if not bool(np.isfinite(np.asarray(arr, dtype=np.float64)).all()):
            raise RuntimeError("train std non-finite")
    d_mse = arrays["disp_sq_sum"] / nn.astype(np.float64)[:, None]
    f_mse = arrays["force_sq_sum"] / nb.astype(np.float64)[:, None]
    rec2 = 0.5 * (float(np.mean(d_mse / (np.asarray(std["y_disp"], dtype=np.float64) ** 2))) +
                  float(np.mean(f_mse / (np.asarray(std["y_force"], dtype=np.float64) ** 2))))
    if not math.isfinite(rec2):
        raise RuntimeError("existing diagnostic recomputation non-finite")
    tr = old.get("train_overall")
    if not isinstance(tr, dict):
        raise RuntimeError("existing diagnostic train_overall missing")
    train_sel = tr.get("selection_metric")
    if not _finite_number(train_sel):
        raise RuntimeError("existing diagnostic selection_metric non-finite")
    train_sel = float(train_sel)
    rec_stored = tr.get("recomputed_selection")
    diff_stored = tr.get("recompute_abs_diff")
    if not _finite_number(rec_stored) or not _finite_number(diff_stored):
        raise RuntimeError("existing diagnostic recomputed values non-finite")
    if abs(rec2 - float(rec_stored)) > 1e-9:
        raise RuntimeError("existing diagnostic recomputed_selection mismatch")
    if abs(float(diff_stored) - abs(rec2 - train_sel)) > 1e-9:
        raise RuntimeError("existing diagnostic recompute_abs_diff mismatch")
    if not abs(rec2 - train_sel) < 1e-9:
        raise RuntimeError("existing diagnostic evidence recomputation mismatch/tampered")
    metrics = tr.get("metrics")
    if not isinstance(metrics, dict):
        raise RuntimeError("existing diagnostic metrics missing")
    for task in ("disp", "force"):
        tm = metrics.get(task, {})
        if int(tm.get("n_graphs", -1)) != n_samples:
            raise RuntimeError(f"existing diagnostic {task} graph count mismatch")
        if not _finite_number(tm.get("selection_component")):
            raise RuntimeError(f"existing diagnostic {task} selection non-finite")
    if not _finite_number(metrics.get("selection_metric")) or \
            abs(float(metrics["selection_metric"]) - train_sel) > 1e-9:
        raise RuntimeError("existing diagnostic metrics selection mismatch")
    vm = paths.read_json(val_metrics_path)
    val_sel = vm.get("slice_selection")
    if not isinstance(val_sel, dict) or set(val_sel) != set(paths.VAL_ROLES):
        raise RuntimeError("existing diagnostic validation slices invalid")
    for r in paths.VAL_ROLES:
        if not _finite_number(val_sel[r]):
            raise RuntimeError(f"existing diagnostic validation {r} non-finite")
    val_total = vm.get("selection_metric")
    if not _finite_number(val_total):
        raise RuntimeError("existing diagnostic validation total non-finite")
    old_v = old.get("validation")
    if not isinstance(old_v, dict):
        raise RuntimeError("existing diagnostic validation block missing")
    old_ss = old_v.get("slice_selection")
    if not isinstance(old_ss, dict) or set(old_ss) != set(paths.VAL_ROLES):
        raise RuntimeError("existing diagnostic validation block slices invalid")
    for r in paths.VAL_ROLES:
        if not _finite_number(old_ss[r]) or abs(float(old_ss[r]) - float(val_sel[r])) > 1e-9:
            raise RuntimeError(f"existing diagnostic validation block {r} mismatch")
    if not _finite_number(old_v.get("val_total")) or \
            abs(float(old_v["val_total"]) - float(val_total)) > 1e-9:
        raise RuntimeError("existing diagnostic validation total mismatch")
    if old_v.get("val_metrics_sha256") != paths.sha256_file(val_metrics_path):
        raise RuntimeError("existing diagnostic validation metrics SHA mismatch")
    diffs = {r: train_sel - float(val_sel[r]) for r in paths.VAL_ROLES}
    diffs["val_total"] = train_sel - float(val_total)
    if not all(math.isfinite(v) for v in diffs.values()):
        raise RuntimeError("existing diagnostic validation differences non-finite")
    old_diffs = old.get("differences_train_minus_val")
    if not isinstance(old_diffs, dict) or set(old_diffs) != set(diffs):
        raise RuntimeError("existing diagnostic validation differences keys invalid")
    for k, v in diffs.items():
        if not _finite_number(old_diffs[k]) or abs(float(old_diffs[k]) - v) > 1e-9:
            raise RuntimeError(f"existing diagnostic validation difference mismatch {k}")
    with train_log_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames
        log_rows = list(reader)
    if header != TRAIN_LOG_HEADER or not log_rows:
        raise RuntimeError("existing diagnostic train_log invalid/empty")
    if len(log_rows) != int(m.get("epochs_completed", -1)):
        raise RuntimeError("existing diagnostic train_log row count mismatch")
    vals = []
    for i, row in enumerate(log_rows):
        if int(row["epoch"]) != i:
            raise RuntimeError("existing diagnostic train_log epoch continuity mismatch")
        for k in TRAIN_LOG_HEADER[1:]:
            if not _finite_number(float(row[k])):
                raise RuntimeError(f"existing diagnostic train_log non-finite {k} row {i}")
        vals.append(float(row["val_selection"]))
    if manifest_best >= len(log_rows):
        raise RuntimeError("existing diagnostic best_epoch out of range")
    first_best = min(range(len(log_rows)), key=lambda i: (vals[i], i))
    if first_best != manifest_best or int(log_rows[manifest_best]["improved"]) != 1:
        raise RuntimeError("existing diagnostic earliest best_epoch invalid")
    eval_sel = float(m.get("eval_selection", float("nan")))
    if not math.isfinite(eval_sel) or abs(vals[manifest_best] - eval_sel) > 1e-9 and \
            not math.isclose(vals[manifest_best], eval_sel, rel_tol=1e-6, abs_tol=1e-9):
        raise RuntimeError("existing diagnostic best epoch score mismatch")
    curve = old.get("train_curve")
    if not isinstance(curve, dict):
        raise RuntimeError("existing diagnostic train_curve missing")
    resolved = cfg_mod.resolve(master, model, cid)
    expected_curve = {
        "n_epochs": len(log_rows), "best_epoch": manifest_best,
        "last_epoch": len(log_rows) - 1,
        "best_val_log": float(log_rows[-1]["best_val"]),
        "last_no_improve": int(log_rows[-1]["no_improve"]),
        "patience": int(resolved["training"]["patience"]),
        "first_lowest_epoch": first_best,
        "columns": list(header),
    }
    if not _finite_number(curve.get("best_val_log")) or \
            abs(float(curve["best_val_log"]) - expected_curve["best_val_log"]) > 1e-9:
        raise RuntimeError("existing diagnostic train_curve best_val_log mismatch")
    for k, v in expected_curve.items():
        if k == "best_val_log":
            continue
        if curve.get(k) != v:
            raise RuntimeError(f"existing diagnostic train_curve mismatch {k}")
    if old.get("state_unchanged") is not True or old.get("grad_disabled") is not True:
        raise RuntimeError("existing diagnostic state/eval flags invalid")
    before = old.get("state_checksum_before"); after = old.get("state_checksum_after")
    if not (isinstance(before, str) and isinstance(after, str) and len(before) == 64
            and len(after) == 64 and before == after):
        raise RuntimeError("existing diagnostic state checksum invalid/changed")
    try:
        int(before, 16)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("existing diagnostic state checksum not hex") from exc
    det = old.get("deterministic_eval")
    if not isinstance(det, dict) or det.get("deterministic_algorithms") is not True \
            or det.get("warn_only") is not False:
        raise RuntimeError("existing diagnostic deterministic eval flags invalid")
    return old

def evaluate_instance(master, data, model_name, cid, seed, run_dir, manifest,
                      device, out_dir, fixture=False, max_samples=None,
                      selection_sha=None, train_package_sha=None):
    run_dir = Path(run_dir); out_dir = Path(out_dir)
    if not fixture and max_samples is not None:
        raise RuntimeError("formal training diagnostic refuses max_samples")
    best_sha, ck = _checkpoint_binding(run_dir, manifest)
    resolved = cfg_mod.resolve(master, model_name, cid)
    train_ds = data.train().dataset
    expected_ids = list(train_ds.sample_ids)
    if not fixture:
        if len(expected_ids) != paths.TRAIN_COUNT:
            raise RuntimeError(f"formal train count {len(expected_ids)} != 4655")
        if paths.sha256_ids(expected_ids) != paths.EXPECTED["train_sample_list_sha256"]:
            raise RuntimeError("formal train ID hash mismatch")
    validate_train_ids(expected_ids, expected_ids)
    if max_samples is not None:
        if not fixture:
            raise RuntimeError("max_samples is fixture-only")
        cap = int(max_samples)
        if cap <= 0 or cap > len(expected_ids):
            raise RuntimeError("fixture max_samples out of range")
        expected_ids = expected_ids[:cap]
        validate_train_ids(expected_ids, expected_ids)
    stem = f"{model_name}_s{seed}"
    ev_path = out_dir / f"{stem}.train_errors.npz"
    out_json = out_dir / f"{stem}.json"
    if ev_path.exists() or out_json.exists():
        raise RuntimeError(f"diagnostic output already exists (refuse overwrite): {stem}")
    model = cfg_mod.build_model(model_name, resolved, init_seed=int(manifest["identity"].get("seed", 20261117)))
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device); model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    before = _state_checksum(model)
    with torch.no_grad():
        with reload_check.deterministic_eval_context(device) as det:
            res = data_mod.evaluate_slices(
                data, model, {"train": data_mod.RoleData("train", train_ds)},
                device, batch_size=8,
                max_samples=len(expected_ids) if max_samples is not None or fixture and max_samples else None,
                collect_rows=True)
    after = _state_checksum(model)
    if before != after:
        raise RuntimeError("model parameters/buffers changed during diagnostic evaluation")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("requires_grad unexpectedly true during diagnostic")
    train_out = res["train"]
    rows = train_out["sample_rows"]
    validate_diagnostic_roles(["train"])
    validate_train_rows(rows, expected_ids)
    if int(train_out["n_samples"]) != len(expected_ids):
        raise RuntimeError("diagnostic n_samples mismatch")
    if int(train_out["metrics"]["disp"]["n_graphs"]) != len(expected_ids) or \
            int(train_out["metrics"]["force"]["n_graphs"]) != len(expected_ids):
        raise RuntimeError("diagnostic graph count mismatch")
    train_sel = train_out.get("selection_metric")
    if not _finite_number(train_sel):
        raise RuntimeError("diagnostic selection metric non-finite")
    train_sel = float(train_sel)
    arrays = {"roles": np.asarray(["train"]),
              "sample_ids": np.asarray([str(r["sample_id"]) for r in rows]),
              "n_nodes": np.asarray([r["n_nodes"] for r in rows], dtype=np.int64),
              "n_beams": np.asarray([r["n_beams"] for r in rows], dtype=np.int64)}
    for key, _dim in SUM_DIMS:
        arrays[key] = np.asarray([r[key] for r in rows], dtype=np.float64)
        if not bool(np.isfinite(arrays[key]).all()) or bool((arrays[key] < 0).any()):
            raise RuntimeError(f"diagnostic evidence {key} non-finite/negative")
    for key, dim in SUM_DIMS:
        if arrays[key].shape != (len(expected_ids), dim):
            raise RuntimeError(f"diagnostic evidence {key} shape mismatch")
    if not bool((arrays["n_nodes"] == ENTITY_NODES).all() and
                (arrays["n_beams"] == ENTITY_BEAMS).all()):
        raise RuntimeError(f"diagnostic entity counts != {ENTITY_NODES}/{ENTITY_BEAMS}")
    per_graph_hashes = _arrays_per_graph_hashes(arrays)
    std = data.train_std()
    d_mse = arrays["disp_sq_sum"] / arrays["n_nodes"][:, None].astype(np.float64)
    f_mse = arrays["force_sq_sum"] / arrays["n_beams"][:, None].astype(np.float64)
    rec = 0.5 * (float(np.mean(d_mse / (np.asarray(std["y_disp"], dtype=np.float64) ** 2))) +
                 float(np.mean(f_mse / (np.asarray(std["y_force"], dtype=np.float64) ** 2))))
    if not math.isfinite(rec):
        raise RuntimeError("train evidence recomputation non-finite")
    if not abs(rec - train_sel) < 1e-9:
        raise RuntimeError("train evidence recomputation mismatch")
    vm = paths.read_json(run_dir / "val_metrics.json")
    val_sel = vm.get("slice_selection", {})
    if not isinstance(val_sel, dict) or set(val_sel) != set(paths.VAL_ROLES):
        raise RuntimeError("val_metrics slice_selection invalid")
    for r in paths.VAL_ROLES:
        if not _finite_number(val_sel[r]):
            raise RuntimeError(f"val_metrics {r} non-finite")
    val_total = vm.get("selection_metric")
    if not _finite_number(val_total):
        raise RuntimeError("val_metrics total non-finite")
    val_total = float(val_total)
    diffs = {r: train_sel - float(val_sel[r]) for r in paths.VAL_ROLES}
    diffs["val_total"] = train_sel - val_total
    if not all(math.isfinite(v) for v in diffs.values()):
        raise RuntimeError("validation differences non-finite")
    log_rows = list(csv.DictReader((run_dir / "train_log.csv").open(encoding="utf-8")))
    if not log_rows:
        raise RuntimeError("train_log empty")
    last_row = log_rows[-1]
    for k in TRAIN_LOG_HEADER[1:]:
        if not _finite_number(float(last_row[k])):
            raise RuntimeError(f"train_log last row non-finite {k}")
    best_epoch = int(manifest["best_epoch"])
    if best_epoch < 0 or best_epoch >= len(log_rows):
        raise RuntimeError("manifest best_epoch out of range")
    vals = [float(r["val_selection"]) for r in log_rows]
    if not all(math.isfinite(v) for v in vals):
        raise RuntimeError("train_log non-finite val_selection")
    first_lowest = min(range(len(log_rows)), key=lambda i: (vals[i], i))
    if first_lowest != best_epoch:
        raise RuntimeError("train_log earliest optimum mismatch")
    rec_doc = {
        "schema": DIAG_SCHEMA, "status": "COMPLETE",
        "fixture": bool(fixture), "model": model_name, "config_id": cid,
        "seed": int(seed), "task_id": manifest["identity"]["task_id"],
        "run_dir": str(run_dir), "run_manifest_sha256": paths.sha256_file(run_dir / "run_manifest.json"),
        "selection_sha256": selection_sha, "train_package_sha256": train_package_sha,
        "best_checkpoint_sha256": best_sha, "best_epoch": best_epoch,
        "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
        "train_log_sha256": paths.sha256_file(run_dir / "train_log.csv"),
        "evidence": {"path": str(ev_path), "n_samples": len(expected_ids),
                     "sample_id_list_sha256": paths.sha256_ids([str(x) for x in expected_ids]),
                     "per_graph_sha256": per_graph_hashes,
                     "roles": ["train"]},
        "n_samples": len(expected_ids), "sample_ids": [str(x) for x in expected_ids],
        "roles": ["train"],
        "train_overall": {"selection_metric": train_sel,
                          "metrics": train_out["metrics"],
                          "component_meta": data.component_meta(),
                          "recomputed_selection": rec,
                          "recompute_abs_diff": abs(rec - train_sel)},
        "validation": {"slice_selection": {r: float(val_sel[r]) for r in paths.VAL_ROLES},
                       "val_total": val_total,
                       "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json")},
        "differences_train_minus_val": diffs,
        "train_curve": {
            "n_epochs": len(log_rows), "best_epoch": best_epoch,
            "last_epoch": int(last_row["epoch"]),
            "best_val_log": float(last_row["best_val"]),
            "last_no_improve": int(last_row["no_improve"]),
            "patience": int(resolved["training"]["patience"]),
            "first_lowest_epoch": first_lowest,
            "columns": list(log_rows[0].keys()) if log_rows else [],
        },
        "state_checksum_before": before, "state_checksum_after": after,
        "state_unchanged": before == after, "grad_disabled": True,
        "deterministic_eval": det, "device": str(device),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    stage = out_dir / f".staging_{stem}_{time.time_ns()}_{os.getpid()}"
    stage.mkdir(parents=False, exist_ok=False)
    try:
        tmp_npz = stage / f"{stem}.train_errors.npz"
        np.savez_compressed(tmp_npz, **arrays)
        with np.load(tmp_npz, allow_pickle=False) as z:
            if [str(x) for x in z["sample_ids"]] != [str(x) for x in expected_ids]:
                raise RuntimeError("saved train evidence ID order mismatch")
        ev_sha = paths.sha256_file(tmp_npz)
        rec_doc["evidence"]["sha256"] = ev_sha
        tmp_json = stage / f"{stem}.json"
        tmp_json.write_bytes((json.dumps(rec_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        if ev_path.exists() or out_json.exists():
            raise RuntimeError(f"diagnostic output appeared during publish (refuse overwrite): {stem}")
        os.replace(tmp_npz, ev_path)
        os.replace(tmp_json, out_json)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return rec_doc

def run_diagnostic(master, selection_dir, runs_root, out_dir, device,
                   allow_fixture=False, resume=False, max_samples=None,
                   train_package=None):
    if not allow_fixture and max_samples is not None:
        raise RuntimeError("formal training diagnostic refuses max_samples at start")
    sel_dir = Path(selection_dir); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if not train_package:
        raise RuntimeError("diagnostic requires verified --train-package binding")
    pkg = _validate_package_structure(Path(train_package), bool(allow_fixture))
    package_sha = pkg["sha256"]
    data = data_mod.R2Data()
    alignment = _validate_external_alignment(master, pkg, sel_dir, Path(runs_root),
                                             allow_fixture, data)
    del alignment
    results = []
    for model in cfg_mod.MODELS:
        sp = sel_dir / f"{model}.json"
        if not sp.is_file():
            raise RuntimeError(f"missing selection {sp}")
        info = select_mod.validate_selection(sp, master, model, Path(runs_root),
                                             allow_fixture=allow_fixture)
        cid = info["selected_config_id"]
        sel_sha = paths.sha256_file(sp)
        for seed in paths.SEEDS:
            d, m, v = _find_run(Path(runs_root), model, cid, seed, allow_fixture=allow_fixture)
            stem = f"{model}_s{seed}"
            out_json = out_dir / f"{stem}.json"
            ev_path = out_dir / f"{stem}.train_errors.npz"
            if out_json.is_file():
                old = paths.read_json(out_json)
                # Full re-validation of current authoritative binding; never overwrite.
                old = _validate_existing_record(old, master, model, cid, seed, d, m,
                                                data, out_dir, sel_sha, package_sha,
                                                allow_fixture)
                results.append(old); continue
            if ev_path.exists():
                if not resume:
                    raise RuntimeError(f"orphan diagnostic evidence exists without JSON: {ev_path}")
                _preserve_orphan(ev_path)
            for stale in sorted(out_dir.glob(f".staging_{stem}_*")):
                if stale.exists():
                    _preserve_orphan(stale)
            rec = evaluate_instance(master, data, model, cid, seed, d, m, device,
                                    out_dir, fixture=allow_fixture,
                                    max_samples=max_samples, selection_sha=sel_sha,
                                    train_package_sha=package_sha)
            results.append(rec)
    return {"schema": RUN_SCHEMA,
            "result": "PASS", "fixture": bool(allow_fixture),
            "n_instances": len(results),
            "train_package_sha256": package_sha,
            "instances": results,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allow-fixture", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--train-package", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    res = run_diagnostic(master, args.selection_dir, args.runs_root, args.out_dir,
                         args.device, allow_fixture=args.allow_fixture,
                         resume=args.resume, max_samples=args.max_samples,
                         train_package=args.train_package)
    if args.json_out:
        paths.write_json_atomic(Path(args.json_out), res)
    print(json.dumps({"result": res["result"], "n_instances": res["n_instances"],
                      "fixture": res["fixture"]}, ensure_ascii=False))
    return 0
if __name__ == "__main__": raise SystemExit(main())
