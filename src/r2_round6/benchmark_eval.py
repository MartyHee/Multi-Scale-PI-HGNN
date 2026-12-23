"""Default-closed round-6 benchmark entry with shared val evidence path.

Evidence emitter starts from the complete frozen ID list, validates every
slice/row/entity count/finiteness/recomputation before publishing, and only
truncates in an explicit rehearsal mode.  The dataset root is frozen from the
verified R2Data instance and checked against every built dataset.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import paths
from . import reload_check
from . import select as select_mod
from src.r2_baseline import data as data_mod

if str(paths.PROCESSED) not in sys.path:
    sys.path.insert(0, str(paths.PROCESSED))
from v3_loader import V3Dataset  # noqa: E402

ENTITY_NODES = 4770
ENTITY_BEAMS = 3477
SUM_DIMS = (("disp_abs_sum", 6), ("disp_sq_sum", 6),
            ("force_abs_sum", 12), ("force_sq_sum", 12))


def _finite_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_benchmark_split_manifest(root) -> dict:
    """Validate the frozen benchmark split metadata without reading responses."""
    root = Path(root)
    mp = root / "T3/manifest.json"
    if not mp.is_file():
        raise RuntimeError(f"T3 topology manifest missing: {mp}")
    if paths.sha256_file(mp) != paths.EXPECTED["t3_manifest_sha256"]:
        raise RuntimeError("T3 topology manifest SHA mismatch")
    man = paths.read_json(mp)
    entries = {x.get("path"): x for x in man.get("files", [])}
    out = {}
    for role in paths.BENCHMARK_ROLES:
        rel = f"splits/{role}.jsonl"
        ent = entries.get(rel)
        if not isinstance(ent, dict):
            raise RuntimeError(f"benchmark split missing from T3 manifest: {rel}")
        p = root / "T3" / rel
        if not p.is_file():
            raise RuntimeError(f"benchmark split file missing: {p}")
        if p.stat().st_size != int(ent.get("bytes", -1)) or \
                paths.sha256_file(p) != ent.get("sha256"):
            raise RuntimeError(f"benchmark split bytes/hash mismatch: {rel}")
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        ids = [str(r["sample_id"]) for r in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"benchmark {role} has duplicate sample IDs")
        if len(ids) != paths.BENCHMARK_COUNTS[role]:
            raise RuntimeError(f"benchmark {role} count {len(ids)} != "
                               f"{paths.BENCHMARK_COUNTS[role]}")
        if any(str(r.get("experiment_role", role)) != role for r in rows):
            raise RuntimeError(f"benchmark {role} role field mismatch")
        ordered = sorted(ids)
        if ids != ordered:
            raise RuntimeError(f"benchmark {role} frozen order is not sorted/stable")
        if any(str(r.get("sample_id")) != f"{r.get('design_id')}|{r.get('field_id')}"
               for r in rows):
            raise RuntimeError(f"benchmark {role} sample_id/design/field mismatch")
        out[role] = {
            "n": len(ordered), "split_path": rel,
            "split_sha256": paths.sha256_file(p),
            "sample_list_sha256": paths.sha256_ids(ordered),
            "sample_ids": ordered,
        }
    return out


def _check_dataset_root(ds, root, role):
    expected = (Path(root) / "T3").resolve()
    if not hasattr(ds, "root"):
        raise RuntimeError(f"{role} dataset lacks root identity")
    actual = Path(ds.root).resolve()
    if actual != expected:
        raise RuntimeError(f"{role} dataset root {actual} != verified root {expected}")


def _validate_role_mapping(roles, val_rehearsal: bool, root=None, split_manifest=None):
    if not isinstance(roles, dict):
        raise RuntimeError("roles mapping invalid")
    if val_rehearsal:
        if list(roles) != list(paths.VAL_ROLES):
            raise RuntimeError(f"rehearsal roles must be {list(paths.VAL_ROLES)}, got {list(roles)}")
        counts = paths.VAL_COUNTS
    else:
        if list(roles) != list(paths.BENCHMARK_ROLES):
            raise RuntimeError(f"benchmark roles must be {list(paths.BENCHMARK_ROLES)}, got {list(roles)}")
        counts = paths.BENCHMARK_COUNTS
    for role, bundle in roles.items():
        ds = bundle.dataset
        ids = [str(x) for x in ds.sample_ids]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"{role} sample IDs duplicated")
        if len(ids) != counts[role]:
            raise RuntimeError(f"{role} count {len(ids)} != {counts[role]}")
        if ids != sorted(ids):
            raise RuntimeError(f"{role} sample ID order invalid")
        if root is not None:
            _check_dataset_root(ds, root, role)
        if not val_rehearsal:
            if split_manifest is None:
                raise RuntimeError("benchmark role validation requires split manifest")
            expected = split_manifest[role]["sample_ids"]
            if ids != expected:
                raise RuntimeError(f"{role} dataset IDs differ from frozen benchmark manifest")
    return True


def build_roles(data, val_rehearsal: bool, dataset_factory=None):
    root = Path(data.root)
    if not root.is_dir():
        raise RuntimeError(f"data root missing: {root}")
    if val_rehearsal:
        base = data.val_slices()
        roles = {r: data_mod.RoleData(r, base[r].dataset) for r in paths.VAL_ROLES}
        _validate_role_mapping(roles, True, root=root)
        return roles
    factory = dataset_factory or (lambda root_, topo, role: V3Dataset(
        root_, "T3", [role], allow_benchmark=True))
    roles = {}
    for role in paths.BENCHMARK_ROLES:
        ds = factory(root, "T3", role)
        _check_dataset_root(ds, root, role)
        if len(ds) != paths.BENCHMARK_COUNTS[role]:
            raise RuntimeError(f"benchmark {role} count {len(ds)} != {paths.BENCHMARK_COUNTS[role]}")
        roles[role] = data_mod.RoleData(role, ds)
    _validate_role_mapping(roles, False, root=root,
                           split_manifest=validate_benchmark_split_manifest(root))
    return roles


def _find_run(root: Path, model: str, cid: str, seed: int, allow_fixture=False):
    matches = []
    for p in sorted(Path(root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(p)
        except Exception:
            continue
        ident = m.get("identity", {})
        if (ident.get("model") == model and ident.get("config_id") == cid
                and int(ident.get("seed", -1)) == int(seed)):
            matches.append((p.parent, m))
    stage = "search" if seed == 20261117 else "seed"
    expected_tid = (f"r6_search_{model}_{cid}_s20261117" if stage == "search"
                    else f"r6_seed_{model}_{cid}_s{seed}")
    strict = [x for x in matches if x[1].get("identity", {}).get("task_id") == expected_tid]
    if len(strict) != 1:
        raise RuntimeError(f"expected one run {expected_tid}, got {len(strict)}")
    d, m = strict[0]
    if bool(m.get("fixture") or m.get("identity", {}).get("fixture")) != bool(allow_fixture):
        raise RuntimeError("run fixture flag mismatch")
    run = {"path": d / "run_manifest.json", "manifest": m,
           "sha256": paths.sha256_file(d / "run_manifest.json")}
    expected = select_mod._expected_identity()
    v = select_mod._validate(cfg_mod.load_master(), model, cid, run, expected,
                             allow_fixture=allow_fixture)
    if not v["ok"]:
        raise RuntimeError(f"{expected_tid} validation failed: {v.get('reason')}")
    return d, m, v


def validate_evidence_rows(rows, expected_ids):
    """Reject missing, reordered, non-finite or malformed per-sample evidence."""
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError(f"evidence rows count {len(rows) if isinstance(rows, list) else None} "
                         f"!= expected {len(expected_ids)}")
    ids = [str(r.get("sample_id")) for r in rows]
    if ids != [str(x) for x in expected_ids]:
        raise ValueError("evidence sample IDs missing/reordered")
    for i, r in enumerate(rows):
        for key, want in (("n_nodes", ENTITY_NODES), ("n_beams", ENTITY_BEAMS)):
            v = r.get(key)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"evidence {key} type invalid row {i}")
            if int(v) != want:
                raise ValueError(f"evidence {key}={v} != {want} row {i}")
        for key, dim in SUM_DIMS:
            a = np.asarray(r.get(key), dtype=np.float64)
            if a.shape != (dim,):
                raise ValueError(f"evidence {key} shape invalid row {i}")
            if not bool(np.isfinite(a).all()) or bool((a < 0).any()):
                raise ValueError(f"evidence {key} non-finite/negative row {i}")
    return True


def _expected_ids_by_role(roles, max_samples, rehearsal):
    if max_samples is not None:
        if not rehearsal:
            raise ValueError("max_samples is rehearsal-only")
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
            raise ValueError("max_samples invalid")
    keys = list(roles)
    if keys == list(paths.BENCHMARK_ROLES):
        counts = paths.BENCHMARK_COUNTS
    elif keys == list(paths.VAL_ROLES):
        counts = paths.VAL_COUNTS
    else:
        raise ValueError(f"unexpected role mapping/order: {keys}")
    out = {}
    for role in keys:
        bundle = roles[role]
        ds = bundle.dataset
        full = [str(x) for x in ds.sample_ids]
        if len(full) != len(set(full)):
            raise ValueError(f"{role} duplicate sample IDs")
        if len(full) != counts[role]:
            raise ValueError(f"{role} dataset length {len(full)} != {counts[role]}")
        if full != sorted(full):
            raise ValueError(f"{role} sample ID order invalid")
        if max_samples is not None:
            if int(max_samples) > len(full):
                raise ValueError(f"max_samples {max_samples} > dataset length {len(full)}")
            expected = full[:int(max_samples)]
        else:
            expected = full
        if len(expected) != len(set(expected)):
            raise ValueError(f"{role} expected IDs duplicated")
        out[role] = expected
    return out


def eval_instance(data, roles, model_name, run_dir, manifest, master, cid, seed,
                  device, max_samples, evidence_dir, out_stem, fixture=False,
                  rehearsal=False):
    resolved = cfg_mod.resolve(master, model_name, cid)
    evidence_dir = Path(evidence_dir)
    ev_paths = {role: evidence_dir / f"{out_stem}.{role}.seed{seed}.npz"
                for role in roles}
    for role, p in ev_paths.items():
        if p.exists():
            raise FileExistsError(f"refusing to overwrite existing evidence: {p}")
    expected_by_role = _expected_ids_by_role(roles, max_samples, rehearsal)
    model = cfg_mod.build_model(model_name, resolved, init_seed=int(manifest["identity"].get("seed", 20261117)))
    ck = torch.load(Path(run_dir) / "checkpoints/best.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    per_slice = {}
    det_settings = None
    cap = int(max_samples) if (rehearsal and max_samples is not None) else None
    with torch.no_grad():
        with reload_check.deterministic_eval_context(device) as det:
            det_settings = dict(det)
            for role, bundle in roles.items():
                res = data_mod.evaluate_slices(
                    data, model, {role: bundle}, device, batch_size=8,
                    max_samples=cap, collect_rows=True)
                per_slice[role] = res[role]
    std = data.train_std()
    for k, arr in std.items():
        if not bool(np.isfinite(np.asarray(arr, dtype=np.float64)).all()):
            raise ValueError(f"train std non-finite: {k}")
    prepared = {}
    slice_selection = {}
    for role in roles:
        res = per_slice[role]
        expected_ids = expected_by_role[role]
        rows = res.get("sample_rows")
        validate_evidence_rows(rows, expected_ids)
        if int(res.get("n_samples", -1)) != len(expected_ids):
            raise ValueError(f"{role} n_samples {res.get('n_samples')} != {len(expected_ids)}")
        metrics = res.get("metrics")
        if not isinstance(metrics, dict):
            raise ValueError(f"{role} metrics missing")
        for task in ("disp", "force"):
            tm = metrics.get(task, {})
            if int(tm.get("n_graphs", -1)) != len(expected_ids):
                raise ValueError(f"{role}/{task} graph count {tm.get('n_graphs')} "
                                 f"!= {len(expected_ids)}")
            if not _finite_number(tm.get("selection_component")):
                raise ValueError(f"{role}/{task} selection component non-finite")
        sel = res.get("selection_metric")
        if not _finite_number(sel):
            raise ValueError(f"{role} selection_metric non-finite")
        sel = float(sel)
        arrays = {"sample_ids": np.asarray([str(r["sample_id"]) for r in rows])}
        for key in ("n_nodes", "n_beams"):
            arrays[key] = np.asarray([r[key] for r in rows], dtype=np.int64)
            if arrays[key].shape != (len(expected_ids),):
                raise ValueError(f"{role} {key} shape invalid")
        if not bool((arrays["n_nodes"] == ENTITY_NODES).all() and
                    (arrays["n_beams"] == ENTITY_BEAMS).all()):
            raise ValueError(f"{role} entity counts != {ENTITY_NODES}/{ENTITY_BEAMS}")
        for key, dim in SUM_DIMS:
            arrays[key] = np.asarray([r[key] for r in rows], dtype=np.float64)
            if arrays[key].shape != (len(expected_ids), dim):
                raise ValueError(f"{role} {key} shape invalid")
            if not bool(np.isfinite(arrays[key]).all()) or bool((arrays[key] < 0).any()):
                raise ValueError(f"{role} {key} non-finite/negative")
        d_std = np.asarray(std["y_disp"], dtype=np.float64)
        f_std = np.asarray(std["y_force"], dtype=np.float64)
        d_mse = arrays["disp_sq_sum"] / arrays["n_nodes"][:, None].astype(np.float64)
        f_mse = arrays["force_sq_sum"] / arrays["n_beams"][:, None].astype(np.float64)
        disp_comp = float(np.mean(d_mse / (d_std ** 2)))
        force_comp = float(np.mean(f_mse / (f_std ** 2)))
        rec = 0.5 * (disp_comp + force_comp)
        if not (math.isfinite(disp_comp) and math.isfinite(force_comp) and math.isfinite(rec)):
            raise ValueError(f"{role} evidence recomputation non-finite")
        if abs(disp_comp - float(metrics["disp"]["selection_component"])) > 1e-9 or \
                abs(force_comp - float(metrics["force"]["selection_component"])) > 1e-9:
            raise ValueError(f"{role} per-task evidence recomputation mismatch")
        if not abs(rec - sel) < 1e-9:
            raise ValueError(f"{role} evidence recomputation mismatch")
        slice_selection[role] = sel
        prepared[role] = {"rows": len(rows), "arrays": arrays,
                          "rec": rec, "metrics": metrics}
    total = float(np.mean([slice_selection[r] for r in roles]))
    if not math.isfinite(total):
        raise ValueError("slice total non-finite")
    # All roles/metrics validated in memory; only now publish evidence files.
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for role in roles:
        if ev_paths[role].exists():
            raise FileExistsError(f"refusing to overwrite existing evidence: {ev_paths[role]}")
    tmp_files = {}
    try:
        for role in roles:
            ev_path = ev_paths[role]
            tmp = ev_path.with_name(ev_path.stem + f".tmp{os.getpid()}.npz")
            np.savez_compressed(tmp, **prepared[role]["arrays"])
            with np.load(tmp, allow_pickle=False) as z:
                if [str(x) for x in z["sample_ids"]] != expected_by_role[role]:
                    raise RuntimeError("saved evidence ID order mismatch")
            tmp_files[role] = tmp
        for role in roles:
            if ev_paths[role].exists():
                raise FileExistsError(f"refusing to overwrite existing evidence: {ev_paths[role]}")
        for role in roles:
            os.replace(tmp_files[role], ev_paths[role])
            tmp_files[role] = None
    finally:
        for tmp in tmp_files.values():
            if tmp is not None:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    evidence = {}
    for role in roles:
        ev_path = ev_paths[role]
        evidence[role] = {
            "path": str(ev_path), "sha256": paths.sha256_file(ev_path),
            "n_samples": prepared[role]["rows"],
            "n_graphs_disp": per_slice[role]["metrics"]["disp"]["n_graphs"],
            "n_graphs_force": per_slice[role]["metrics"]["force"]["n_graphs"],
            "recomputed_selection": prepared[role]["rec"]}
    return {
        "seed": int(seed), "task_id": manifest["identity"]["task_id"],
        "run_manifest_sha256": paths.sha256_file(Path(run_dir) / "run_manifest.json"),
        "config_sha256": manifest["identity"]["config_sha256"],
        "fixture": bool(fixture),
        "deterministic_eval": det_settings,
        "device_actual": str(device),
        "per_slice_selection": {r: slice_selection[r] for r in roles},
        "per_slice_metrics": {r: per_slice[r]["metrics"] for r in roles},
        "slice_total": total, "evidence": evidence}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", required=True, choices=cfg_mod.MODELS)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--execute-benchmark", action="store_true")
    ap.add_argument("--ack-no-selection", action="store_true")
    ap.add_argument("--val-rehearsal", action="store_true")
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    if args.execute_benchmark and args.val_rehearsal:
        raise SystemExit("benchmark and val-rehearsal are mutually exclusive")
    if not args.execute_benchmark and not args.val_rehearsal:
        raise SystemExit("benchmark entry closed; use --val-rehearsal or --execute-benchmark --ack-no-selection")
    if args.execute_benchmark and not args.ack_no_selection:
        raise SystemExit("formal benchmark requires --ack-no-selection")
    if args.execute_benchmark and args.max_samples is not None:
        raise SystemExit("formal benchmark refuses --max-samples")
    if args.max_samples is not None and not args.val_rehearsal:
        raise SystemExit("max_samples is rehearsal-only")
    if args.max_samples is not None and int(args.max_samples) <= 0:
        raise SystemExit("max_samples must be positive")
    if args.execute_benchmark and args.allow_fixture:
        raise SystemExit("formal benchmark refuses fixture identity")
    if args.allow_fixture and not args.val_rehearsal:
        raise SystemExit("fixture only allowed for val-rehearsal")
    if Path(args.out).exists():
        raise SystemExit(f"refusing to overwrite: {args.out}")
    master = cfg_mod.load_master(args.config)
    sel_path = Path(args.selection)
    sinfo = select_mod.validate_selection(
        sel_path, master, args.model, Path(args.runs_root),
        allow_fixture=args.allow_fixture)
    sel = sinfo["selection"]
    cid = sinfo["selected_config_id"]
    resolved = sinfo["selected_config"]
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    if data.root.resolve() != Path(args.processed_root).resolve():
        raise SystemExit("R2Data root differs from requested processed root")
    data.verify_stats_against_splits()
    seeds = (20261117, 20261118, 20261119)
    runs = {}
    for seed in seeds:
        runs[seed] = _find_run(Path(args.runs_root), args.model, cid, seed,
                               allow_fixture=args.allow_fixture)
    src_dir, src_man, _ = runs[20261117]
    if paths.sha256_file(src_dir / "run_manifest.json") != sel.get("selected_run_manifest_sha256"):
        raise SystemExit("selection source manifest mismatch")
    if paths.sha256_file(src_dir / "checkpoints/best.pt") != sel.get("selected_checkpoint_sha256"):
        raise SystemExit("selection source checkpoint mismatch")
    # Freeze and validate the data root + frozen roles before reading any responses.
    split_manifest = None if args.val_rehearsal else validate_benchmark_split_manifest(data.root)
    roles = build_roles(data, args.val_rehearsal)
    _validate_role_mapping(roles, args.val_rehearsal, root=data.root,
                           split_manifest=split_manifest)
    out = Path(args.out)
    evidence_dir = out.parent / (out.stem + "_evidence")
    instances = []
    device = torch.device(args.device)
    for seed in seeds:
        d, man, _ = runs[seed]
        if man["identity"].get("config_sha256") != cfg_mod.config_hash(resolved):
            raise SystemExit("run config hash mismatch")
        instances.append(eval_instance(
            data, roles, args.model, d, man, master, cid, seed, device,
            args.max_samples, evidence_dir, out.stem,
            fixture=args.allow_fixture, rehearsal=args.val_rehearsal))
    totals = [x["slice_total"] for x in instances]
    if not all(_finite_number(v) for v in totals):
        raise SystemExit("non-finite instance total")
    role_keys = list(instances[0]["per_slice_selection"].keys())
    for x in instances:
        if list(x["per_slice_selection"].keys()) != role_keys:
            raise SystemExit("role order mismatch across instances")
        if not all(_finite_number(v) for v in x["per_slice_selection"].values()):
            raise SystemExit("non-finite slice selection")
    model_mean = float(np.mean(totals))
    if not math.isfinite(model_mean):
        raise SystemExit("model mean non-finite")
    model_sd = float(np.std(totals, ddof=1)) if len(totals) > 1 else None
    if model_sd is not None and not math.isfinite(model_sd):
        raise SystemExit("model sd non-finite")
    per_slice_mean = {r: float(np.mean([x["per_slice_selection"][r] for x in instances]))
                      for r in role_keys}
    per_slice_sd = {r: (float(np.std([x["per_slice_selection"][r] for x in instances], ddof=1))
                        if len(instances) > 1 else None) for r in role_keys}
    if not all(math.isfinite(v) for v in per_slice_mean.values()) or \
            any(v is not None and not math.isfinite(v) for v in per_slice_sd.values()):
        raise SystemExit("per-slice summary non-finite")
    rec = {
        "schema": "r2-round6-benchmark-eval-v1",
        "mode": "val_rehearsal_fixture" if args.allow_fixture else
                ("val_rehearsal" if args.val_rehearsal else "benchmark"),
        "fixture": bool(args.allow_fixture),
        "model": args.model, "selected_config_id": cid,
        "selection_sha256": paths.sha256_file(sel_path),
        "device_requested": str(device), "device_actual": str(device),
        "roles": list(roles), "counts": {r: len(b.dataset) for r, b in roles.items()},
        "instances": instances,
        "model_mean_three_slice": model_mean,
        "model_sd_three_slice": model_sd,
        "per_slice_mean": per_slice_mean,
        "per_slice_sd": per_slice_sd,
        "no_selection_on_test": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(out, rec)
    print(json.dumps({"mode": rec["mode"], "model": args.model,
                      "roles": list(roles), "instances": len(instances),
                      "mean": rec["model_mean_three_slice"], "out": str(out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
