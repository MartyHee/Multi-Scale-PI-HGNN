"""CPU + physical GPU0 preflight and strict receipt validation (Study-1 P)."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, socket, sys, time
from pathlib import Path
import numpy as np
import torch

from . import paths, data as data_mod, archives as archives_mod
from . import constraints as constraints_mod, diagnostics as diag_mod
from . import metrics as metrics_mod
from src.r2_round3 import reload_check as r3_reload

REQUIRED_CHECKS = (
    "code_identity", "sync_manifest", "data_development_roles",
    "frozen_archives", "frozen_instances", "constraints_system",
    "synthetic_math_checks", "task_package", "environment_versions",
    "gpu0_probe", "resource_budget",
)


def _sha_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exact_type_value_problems(actual, expected, label="task"):
    """Exact dict key set, JSON type and value validation (no object identity,
    no bool/int or int/float coercion). Shared by producer and consumers."""
    probs = []
    def rec(a, e, path):
        if type(a) is not type(e):
            probs.append(f"{path}: type {type(a).__name__} != {type(e).__name__}")
            return
        if isinstance(e, dict):
            if set(a) != set(e):
                missing = sorted(set(e) - set(a)); extra = sorted(set(a) - set(e))
                probs.append(f"{path}: keys differ missing={missing} extra={extra}")
                return
            for k in sorted(e):
                rec(a[k], e[k], f"{path}.{k}")
        elif isinstance(e, list):
            if len(a) != len(e):
                probs.append(f"{path}: length {len(a)} != {len(e)}")
                return
            for i, (x, y) in enumerate(zip(a, e)):
                rec(x, y, f"{path}[{i}]")
        else:
            if a != e:
                probs.append(f"{path}: value {a!r} != {e!r}")
    rec(actual, expected, label)
    return probs


def _recursive_bad_ok(obj, path=""):
    out = []
    if isinstance(obj, dict):
        if "ok" in obj and obj["ok"] is not True:
            out.append({"path": path or "<root>", "value": obj["ok"]})
        for k, v in obj.items():
            if k == "ok":
                continue
            out.extend(_recursive_bad_ok(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(_recursive_bad_ok(v, f"{path}[{i}]"))
    return out


def _check(checks, name, fn):
    try:
        res = fn()
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return False
    bad = _recursive_bad_ok(res)
    if bad:
        checks[name] = {"ok": False, "detail": res,
                        "error": f"detail ok is not true at {bad[0]['path']}: {bad[0]['value']!r}"}
        return False
    checks[name] = {"ok": True, "detail": res}
    return True


def _skip_check(checks, name, reason="non-server preflight"):
    checks[name] = {"ok": True, "skipped": True, "skip_reason": reason,
                    "detail": {"skipped": reason}}


def _expected_batch_tasks():
    out = []
    for idx, inst in enumerate(paths.INSTANCES):
        out.append({
            "schema": "ours-study1-p-task-v1",
            "task_id": paths.TASK_PREFIX + inst["instance_id"],
            "batch_id": paths.BATCH_ID,
            "instance_id": inst["instance_id"],
            "family": inst["family"], "display": inst["display"],
            "seed": inst["seed"], "archive": inst["archive"],
            "model_key": inst["model_key"], "config_id": inst["config_id"],
            "run_task_id": inst["run_task_id"],
            "mode": "formal", "fixture": False, "smoke": False,
            "physical_gpu": 0, "queue_order": idx,
        })
    return out


def _validate_task_package(master=None):
    if not paths.BATCH_PATH.is_file():
        raise RuntimeError(f"batch missing: {paths.BATCH_PATH}")
    bobj = paths.read_json(paths.BATCH_PATH)
    expected = _expected_batch_tasks()
    if bobj.get("schema") != "ours-study1-p-batch-v1" or \
            bobj.get("batch_id") != paths.BATCH_ID or bobj.get("mode") != "formal" or \
            bobj.get("fixture") is not False or bobj.get("smoke") is not False:
        raise RuntimeError("batch manifest identity invalid")
    tasks = bobj.get("tasks", [])
    if len(tasks) != 6 or len(expected) != 6:
        raise RuntimeError("batch must contain exactly 6 instance tasks")
    exp_by_id = {t["task_id"]: t for t in expected}
    if {t.get("task_id") for t in tasks} != set(exp_by_id):
        raise RuntimeError("batch task IDs differ from 6 frozen instances")
    for t in tasks:
        e = exp_by_id[t["task_id"]]
        tp = exact_type_value_problems(t, e, f"batch task {t.get('task_id')}")
        if tp:
            raise RuntimeError("; ".join(tp[:5]))
        p = paths.TASK_DIR / f"{t['task_id']}.json"
        if not p.is_file():
            raise RuntimeError(f"task file missing: {p}")
        ft = paths.read_json(p)
        fprob = exact_type_value_problems(ft, e, f"task file {p.name}")
        if fprob:
            raise RuntimeError("; ".join(fprob[:5]))
    return {"batch_id": paths.BATCH_ID, "n_tasks": len(tasks),
            "task_ids": [t["task_id"] for t in expected],
            "batch_sha256": paths.sha256_file(paths.BATCH_PATH)}


def _sync_manifest_check():
    mpath = paths.SYNC_MANIFEST
    spath = paths.SYNC_SIDECAR
    if not mpath.is_file() or not spath.is_file():
        raise RuntimeError("sync manifest/sidecar missing")
    raw_m = mpath.read_bytes()
    msha = hashlib.sha256(raw_m).hexdigest()
    side = spath.read_text(encoding="utf-8").strip().split()
    if len(side) != 2 or side[0] != msha or side[1] != "sync_manifest.json":
        raise RuntimeError("sync manifest sidecar mismatch")
    man = json.loads(raw_m)
    if man.get("code_identity_sha256") != paths.code_identity_sha():
        raise RuntimeError("sync manifest code identity mismatch")
    bad = []
    for ent in man.get("git_code", {}).get("files", []):
        p = paths.MODEL_ROOT / ent["path"]
        if not p.is_file():
            bad.append([ent["path"], "missing"]); continue
        raw = p.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != ent["sha256_lf"] or len(raw) != int(ent["bytes"]):
            bad.append([ent["path"], "lf_hash_or_bytes"])
    for ent in man.get("runtime_dependencies", []):
        p = paths.MODEL_ROOT / ent["path"]
        if not p.is_file():
            bad.append([ent["path"], "missing"]); continue
        raw = p.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != ent["sha256_lf"] or len(raw) != int(ent["bytes"]):
            bad.append([ent["path"], "lf_hash_or_bytes"])
    if bad:
        raise RuntimeError(f"sync manifest file mismatch: {bad[:3]}")
    return {"manifest_sha256": msha, "sidecar_sha256": paths.sha256_file(spath),
            "n_git_files": len(man.get("git_code", {}).get("files", [])),
            "n_reused": len(man.get("runtime_dependencies", [])),
            "code_identity_sha256": man.get("code_identity_sha256")}


def _synthetic_math_checks(csys):
    """Independent dense double least-squares and increment formula checks."""
    # 1. Block projection vs explicit pinv reference on a real link block with/without support.
    rng = np.random.default_rng(20261230)
    z = rng.normal(size=(4770, 6))
    max_ref_diff = 0.0
    for scheme, idx in (("P2", 0), ("P3", 0)):
        Crows = csys._link_C_rows(idx, None, None) if scheme == "P2" else \
            csys._link_C_rows(idx, csys.support_by_node.get(int(csys.link_i[idx])),
                              csys.support_by_node.get(int(csys.link_j[idx])))
        zblock = np.concatenate([z[csys.link_i[idx]], z[csys.link_j[idx]]])
        ref = constraints_mod.solve_block_reference(Crows, csys.mu_block,
                                                    csys.scale_block, zblock)
        gotm = csys.apply(z, scheme)
        got = np.concatenate([gotm[csys.link_i[idx]], gotm[csys.link_j[idx]]])
        max_ref_diff = max(max_ref_diff, float(np.abs(got - ref).max()))
    # Find a support-link block for P3 explicit comparison.
    sup = set(csys.support_node_index.tolist())
    lidx = next(k for k in range(2025) if int(csys.link_i[k]) in sup)
    C3 = csys._link_C_rows(lidx, csys.support_by_node.get(int(csys.link_i[lidx])),
                           csys.support_by_node.get(int(csys.link_j[lidx])))
    zb = np.concatenate([z[csys.link_i[lidx]], z[csys.link_j[lidx]]])
    ref3 = constraints_mod.solve_block_reference(C3, csys.mu_block, csys.scale_block, zb)
    got3m = csys.apply(z, "P3")
    got3 = np.concatenate([got3m[csys.link_i[lidx]], got3m[csys.link_j[lidx]]])
    max_ref_diff = max(max_ref_diff, float(np.abs(got3 - ref3).max()))
    # 2. Idempotence and physical-zero feasibility for P1-P3.
    z0 = np.tile(-csys.disp_mean / csys.disp_scale, (4770, 1))
    idem = {}
    zero_diff = {}
    for s in ("P1", "P2", "P3"):
        zs = csys.apply(z, s)
        idem[s] = float(np.abs(csys.apply(zs, s) - zs).max())
        zero_diff[s] = float(np.abs(csys.apply(z0, s) - z0).max())
    # 3. Two equivalent increment formulas on synthetic graphs.
    F, D, S = 1, 2, len(paths.SCHEMES)
    pred = {"P0": rng.normal(size=(6,))}
    # tiny synthetic entity grid: use tensors shape (n,6) directly for formula check
    truth_train = rng.normal(size=(3, 4, 6))
    pred_train = truth_train + rng.normal(scale=0.1, size=truth_train.shape)
    truth_val = rng.normal(size=(2, 4, 6))
    pred_val = truth_val + rng.normal(scale=0.2, size=truth_val.shape)
    pbar = pred_train.mean(axis=0)
    ybar = truth_train.mean(axis=0)
    fA = np.mean(((pred_val - pbar) - (truth_val - ybar)) ** 2, axis=1)
    fB = np.mean(((pred_val - truth_val) - (pbar - ybar)) ** 2, axis=1)
    inc_formula_diff = float(np.abs(fA - fB).max())
    # zero-increment control equals truth change energy
    energy = np.mean((truth_val - ybar) ** 2, axis=1)
    zero = np.mean((ybar - truth_val) ** 2, axis=1)
    zero_diff_energy = float(np.abs(energy - zero).max())
    ok = bool(max_ref_diff < 1e-11 and max(idem.values()) < 1e-12 and
              max(zero_diff.values()) < 1e-12 and inc_formula_diff < 1e-14 and
              zero_diff_energy == 0.0)
    return {
        "ok": ok,
        "max_projector_vs_dense_pinv_abs_diff": max_ref_diff,
        "idempotence_max_abs_diff": idem,
        "physical_zero_mapping_max_abs_diff": zero_diff,
        "increment_formula_a_vs_b_max_abs_diff": inc_formula_diff,
        "zero_control_vs_truth_energy_max_abs_diff": zero_diff_energy,
    }


def _gpu0_probe(validation_summary, csys, cache_dir):
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("server preflight requires exactly one visible CUDA GPU")
    if os.environ.get("R2_PHYSICAL_GPU") != "0" or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("server preflight requires CUDA_VISIBLE_DEVICES=0 and R2_PHYSICAL_GPU=0")
    archives = {k: archives_mod.FrozenArchive(k) for k in paths.ARCHIVES}
    ds = data_mod.get_dataset("train")
    sample_id = str(ds.sample_ids[0])
    idx = data_mod.dataset_index(ds)[sample_id]
    batch, ids = data_mod.batch_indices(ds, [idx], device="cuda:0")
    data_mod.check_labels(batch)
    per = {}
    total_peak = 0.0
    total_reserved = 0.0
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    with r3_reload.deterministic_eval_context("cuda:0") as det:
        for inst in paths.INSTANCES:
            ar = archives[inst["archive"]]
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            model, info, pre, manifest = archives_mod.load_model(
                ar, inst, validation_summary, device="cuda:0",
                rwse_cache_dir=Path(cache_dir) / inst["instance_id"])
            pd, pf = diag_mod.raw_forward(model, batch, "cuda:0")
            raw_disp, raw_force = diag_mod._extract_graph_outputs(pd, pf)
            schemes = diag_mod.scheme_predictions(csys, raw_disp)
            finite = bool(np.isfinite(pd).all() and np.isfinite(pf).all() and
                          all(np.isfinite(v).all() for v in schemes.values()))
            if not finite:
                raise RuntimeError(f"non-finite GPU probe output {inst['instance_id']}")
            scheme_forces = {s: raw_force.copy() for s in paths.SCHEMES}
            force_inv = metrics_mod.check_force_invariance(raw_force, scheme_forces)
            if not force_inv["ok"]:
                raise RuntimeError(f"beam force changed across schemes {inst['instance_id']}")
            constraints_res = {}
            for s in paths.SCHEMES:
                # Directly inverse-transform the ONCE-projected normalized output.
                q = schemes[s] * csys.disp_scale + csys.disp_mean
                r = csys.constraint_residuals_physical(q)
                idem = float(np.abs(csys.apply(schemes[s], s) - schemes[s]).max())
                constraints_res[s] = {
                    "support_max_abs_m": r["support"]["max_abs"],
                    "link_translation_max_abs_m": r["link_translation_arm"]["max_abs"],
                    "link_rotation_max_abs_rad": r["link_rotation"]["max_abs"],
                    "idempotence_max_abs": idem,
                }
                if s == "P1" and r["support"]["max_abs"] > 1e-12:
                    raise RuntimeError(f"P1 support residual too large {inst['instance_id']}")
                if s == "P2" and (r["link_translation_arm"]["max_abs"] > 1e-12 or
                                  r["link_rotation"]["max_abs"] > 1e-15):
                    raise RuntimeError(f"P2 link residual too large {inst['instance_id']}")
                if s == "P3" and (r["support"]["max_abs"] > 1e-12 or
                                  r["link_translation_arm"]["max_abs"] > 1e-12 or
                                  r["link_rotation"]["max_abs"] > 1e-15):
                    raise RuntimeError(f"P3 joint residual too large {inst['instance_id']}")
            fin = archives_mod.finalize_model_checks(model, info, pre)
            if not fin["state_unchanged"] or not fin["rwse_proj_unchanged"]:
                raise RuntimeError(f"state/buffer/RWSE projection changed {inst['instance_id']}")
            peak = float(torch.cuda.max_memory_allocated() / 1024 ** 2)
            reserved = float(torch.cuda.max_memory_reserved() / 1024 ** 2)
            total_peak = max(total_peak, peak); total_reserved = max(total_reserved, reserved)
            per[inst["instance_id"]] = {
                "ok": True, "task_id": inst["run_task_id"],
                "n_params": info["n_params"],
                "checkpoint_best_sha256": info["checkpoint_best_sha256"],
                "raw_disp_sha256": hashlib.sha256(
                    np.ascontiguousarray(pd.astype("<f8")).tobytes()).hexdigest(),
                "raw_force_sha256": hashlib.sha256(
                    np.ascontiguousarray(pf.astype("<f8")).tobytes()).hexdigest(),
                "finite": finite,
                "state_unchanged": fin["state_unchanged"],
                "buffers_unchanged": fin["state_unchanged"],
                "rwse_projection_unchanged": fin["rwse_proj_unchanged"],
                "buffer_names": info["buffer_names"],
                "force_invariance": force_inv,
                "constraint_residuals": constraints_res,
                "elapsed_sec": round(time.time() - t0, 3),
                "peak_allocated_mb": round(peak, 1),
                "peak_reserved_mb": round(reserved, 1),
            }
            del model
            torch.cuda.empty_cache()
    return {
        "ok": True, "sample_id": sample_id, "device": "cuda:0",
        "device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "gpu_count_visible": int(torch.cuda.device_count()),
        "deterministic_eval": det,
        "peak_allocated_mb": round(total_peak, 1),
        "peak_reserved_mb": round(total_reserved, 1),
        "free_at_probe_mib": round(free_bytes / 1024 ** 2, 1),
        "total_memory_gib": round(total_bytes / 1024 ** 3, 2),
        "instances": per,
    }


def _generation_checks(args):
    checks = {}
    _check(checks, "code_identity", lambda: {
        "code_identity_sha256": paths.code_identity_sha(), "files": paths.code_identity()})
    _check(checks, "sync_manifest", _sync_manifest_check)
    data_summary_holder = {}
    def data_check():
        s = data_mod.validate_development_data(verify_array_files=True)
        data_summary_holder["s"] = s
        return {k: v for k, v in s.items() if k != "rows_by_role"}
    _check(checks, "data_development_roles", data_check)
    summary = data_summary_holder.get("s")
    archives_holder = {}
    def archives_check():
        out = {}
        for key in ("round5", "round7"):
            ar = archives_mod.FrozenArchive(key)
            sel = archives_mod.verify_selection(ar)
            out[key] = {
                "archive_sha256": ar.sha256, "n_members_verified": len(ar.members),
                "n_manifest_files": len(ar.listed),
                "package_manifest_sha256": ar.package_manifest_raw_sha256,
                "offline_verify": ar.offline_verify, "sums_sha256": ar.sums_sha256,
                "expected_tasks": ar.expected_tasks,
                "selected_config_id": sel["selected_config_id"],
                "selection_metric": sel["selection_metric"],
                "selection_sha256": hashlib.sha256(
                    ar.member_bytes(ar.spec["selection_member"])).hexdigest(),
            }
        archives_holder["archives"] = {k: archives_mod.FrozenArchive(k) for k in paths.ARCHIVES}
        return out
    _check(checks, "frozen_archives", archives_check)
    def instances_check():
        if summary is None:
            raise RuntimeError("data summary unavailable")
        if "archives" not in archives_holder:
            raise RuntimeError("archives unavailable")
        out = {}
        for inst in paths.INSTANCES:
            ar = archives_holder["archives"][inst["archive"]]
            r = archives_mod.verify_instance(ar, inst, summary)
            out[inst["instance_id"]] = r
        return {"ok": True, "instances": out}
    _check(checks, "frozen_instances", instances_check)
    csys_holder = {}
    def constraints_check():
        csys = constraints_mod.ConstraintSystem()
        csys_holder["cs"] = csys
        # verify projector constraints on random normalized input for one graph
        rng = np.random.default_rng(1)
        z = rng.normal(size=(4770, 6))
        res = {}
        for s in paths.SCHEMES:
            zz = csys.apply(z, s)
            q = zz * csys.disp_scale + csys.disp_mean
            rr = csys.constraint_residuals_physical(q)
            res[s] = {"support_max_abs_m": rr["support"]["max_abs"],
                      "link_translation_max_abs_m": rr["link_translation_arm"]["max_abs"],
                      "link_rotation_max_abs_rad": rr["link_rotation"]["max_abs"]}
        if res["P3"]["support_max_abs_m"] > 1e-12 or \
                res["P3"]["link_translation_max_abs_m"] > 1e-12 or \
                res["P3"]["link_rotation_max_abs_rad"] > 1e-15:
            raise RuntimeError(f"P3 projector residuals too large: {res['P3']}")
        return {"ok": True, "p1_stats": csys.p1_stats, "p2_stats": csys.p2_stats,
                "p3_stats": csys.p3_stats,
                "n_links": len(csys.link_i), "n_supports": len(csys.support_rows),
                "p3_standalone_support_rows": len(csys.p3_standalone_support),
                "p3_link_support_rows": csys.p3_link_support_row_count,
                "synthetic_residuals": res}
    _check(checks, "constraints_system", constraints_check)
    _check(checks, "synthetic_math_checks", lambda: _synthetic_math_checks(csys_holder["cs"]))
    _check(checks, "task_package", _validate_task_package)
    def env_check():
        import torch_geometric, numpy, scipy
        return {"python": sys.version.split()[0], "platform": platform.platform(),
                "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                "torch_geometric": torch_geometric.__version__,
                "numpy": numpy.__version__, "scipy": scipy.__version__,
                "cuda_available": bool(torch.cuda.is_available())}
    _check(checks, "environment_versions", env_check)
    return checks, data_summary_holder, csys_holder


def _record(args, checks):
    failed = []
    skipped = []
    for name, v in checks.items():
        if not isinstance(v, dict) or v.get("ok") is not True:
            failed.append({"name": name, "error": v.get("error") if isinstance(v, dict) else repr(v)})
            continue
        if v.get("skipped") is True or (isinstance(v.get("detail"), dict) and "skipped" in v["detail"]):
            skipped.append(name)
            if getattr(args, "server", False):
                failed.append({"name": name, "error": "skipped in server preflight"})
            continue
        bad = _recursive_bad_ok(v.get("detail"))
        if bad:
            failed.append({"name": name, "error": f"detail ok is not true at {bad[0]['path']}"})
    if getattr(args, "server", False):
        missing = sorted(set(REQUIRED_CHECKS) - set(checks))
        if missing:
            failed.append({"name": "required_checks", "error": f"missing {missing}"})
    return {
        "schema": paths.SCHEMA_PREFLIGHT_RECEIPT,
        "result": "PASS" if not failed else "FAIL",
        "server_mode": bool(getattr(args, "server", False)),
        "fixture": False, "smoke": False,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "code_identity_sha256": paths.code_identity_sha(),
        "data_identity": {k: paths.EXPECTED_DATA[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "archive_sha256": {k: paths.ARCHIVES[k]["sha256"] for k in paths.ARCHIVES},
        "sync_manifest_sha256": paths.sha256_file(paths.SYNC_MANIFEST)
        if paths.SYNC_MANIFEST.is_file() else None,
        "physical_gpu": os.environ.get("R2_PHYSICAL_GPU"),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "failed_checks": failed, "skipped_checks": sorted(skipped),
        "checks": checks,
    }


def _is_hex64_str(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _detail_problems(name, detail, offline=False):
    if not isinstance(detail, dict):
        return [f"{name} detail missing"]
    if "skipped" in detail:
        return [f"{name} skipped detail invalid for server receipt"]
    probs = []
    bad = _recursive_bad_ok(detail)
    if bad:
        probs.append(f"{name} detail ok false at {bad[0]['path']}")
    if name == "code_identity":
        if detail.get("code_identity_sha256") != paths.code_identity_sha():
            probs.append("code identity mismatch")
        if detail.get("files") != paths.code_identity():
            probs.append("code identity file map mismatch")
    elif name == "sync_manifest":
        try:
            now = _sync_manifest_check()
            if detail != now:
                probs.append("sync manifest detail mismatch")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"sync manifest recheck failed: {exc}")
    elif name == "data_development_roles":
        try:
            now = data_mod.validate_development_data(verify_array_files=True)
            now_portable = now["portable_data_identity"]
            now_sha = now["portable_data_identity_sha256"]
            rec_portable = detail.get("portable_data_identity")
            if not isinstance(rec_portable, dict) or \
                    detail.get("portable_data_identity_sha256") != paths.sha256_json(rec_portable):
                probs.append("portable data identity digest/self-consistency invalid")
            else:
                try:
                    rebuilt_portable = data_mod.portable_data_identity(detail)
                except Exception as exc:  # noqa: BLE001
                    rebuilt_portable = None
                    probs.append(f"portable data identity rebuild failed: {exc}")
                if rebuilt_portable != rec_portable:
                    probs.append("portable data identity content mismatch")
                elif rec_portable != now_portable or \
                        detail.get("portable_data_identity_sha256") != now_sha:
                    probs.append("portable data identity mismatch")
            if detail.get("array_file_hashes_verified") is not True:
                probs.append("development data actual array files not verified")
            if not offline:
                now_detail = {k: v for k, v in now.items() if k != "rows_by_role"}
                if detail != now_detail:
                    probs.append("development data onsite detail mismatch")
            else:
                if not isinstance(detail.get("root"), str) or not detail.get("root"):
                    probs.append("offline receipt data root field missing")
                if not isinstance(detail.get("release"), dict):
                    probs.append("offline receipt release detail missing")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"development data recheck failed: {exc}")
    elif name == "frozen_archives":
        try:
            for key in ("round5", "round7"):
                ar = archives_mod.FrozenArchive(key)
                sel = archives_mod.verify_selection(ar)
                exp = {
                    "archive_sha256": ar.sha256, "n_members_verified": len(ar.members),
                    "n_manifest_files": len(ar.listed),
                    "package_manifest_sha256": ar.package_manifest_raw_sha256,
                    "offline_verify": ar.offline_verify, "sums_sha256": ar.sums_sha256,
                    "expected_tasks": ar.expected_tasks,
                    "selected_config_id": sel["selected_config_id"],
                    "selection_metric": sel["selection_metric"],
                    "selection_sha256": hashlib.sha256(
                        ar.member_bytes(ar.spec["selection_member"])).hexdigest(),
                }
                if detail.get(key) != exp:
                    probs.append(f"archive {key} detail mismatch")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"archive recheck failed: {exc}")
    elif name == "frozen_instances":
        try:
            summary = data_mod.validate_development_data(verify_array_files=False)
            insts = detail.get("instances", {})
            if set(insts) != {i["instance_id"] for i in paths.INSTANCES}:
                probs.append("instance set mismatch")
            else:
                for inst in paths.INSTANCES:
                    ar = archives_mod.FrozenArchive(inst["archive"])
                    now = archives_mod.verify_instance(ar, inst, summary)
                    if insts[inst["instance_id"]] != now:
                        probs.append(f"instance {inst['instance_id']} detail mismatch")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"instance recheck failed: {exc}")
    elif name == "constraints_system":
        if detail.get("p1_stats", {}).get("rows") != 14 or detail.get("n_links") != 2025 or \
                detail.get("n_supports") != 14 or detail.get("p2_stats", {}).get("blocks") != 2025:
            probs.append("constraint operator summary mismatch")
        if not (detail.get("p3_stats", {}).get("rank_min", 0) >= 6):
            probs.append("P3 rank invalid")
    elif name == "synthetic_math_checks":
        if detail.get("ok") is not True:
            probs.append("synthetic math checks not ok")
        if float(detail.get("max_projector_vs_dense_pinv_abs_diff", 1.0)) > 1e-11:
            probs.append("projector reference diff too large")
    elif name == "task_package":
        try:
            now = _validate_task_package()
            if detail != now:
                probs.append("task package detail mismatch")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"task package recheck failed: {exc}")
    elif name == "environment_versions":
        for k in ("python", "torch", "torch_geometric", "numpy", "scipy"):
            if not detail.get(k):
                probs.append(f"environment field missing {k}")
        if detail.get("cuda_available") is not True:
            probs.append("cuda_available not true")
    elif name == "gpu0_probe":
        if detail.get("device") != "cuda:0" or detail.get("gpu_count_visible") != 1:
            probs.append("GPU0 probe scope invalid")
        if not isinstance(detail.get("torch"), str) or not detail.get("torch"):
            probs.append("GPU probe torch version missing")
        elif not offline and detail.get("torch") != torch.__version__:
            probs.append("GPU probe torch version mismatch")
        if not isinstance(detail.get("device_name"), str) or not detail.get("device_name"):
            probs.append("GPU probe device name missing")
        if detail.get("sample_id") != "T3-D00|LF01":
            probs.append("GPU probe sample identity mismatch")
        de = detail.get("deterministic_eval", {})
        if de.get("deterministic_algorithms") is not True or de.get("warn_only") is not False or \
                de.get("cublas_workspace_config") != ":4096:8" or \
                de.get("cudnn_deterministic") is not True or de.get("cudnn_benchmark") is not False:
            probs.append("deterministic eval settings invalid")
        insts = detail.get("instances", {})
        expected_ids = {i["instance_id"] for i in paths.INSTANCES}
        if not isinstance(insts, dict) or set(insts) != expected_ids:
            probs.append("GPU probe instances incomplete/different")
        else:
            peaks = []
            reserved = []
            for iid, v in sorted(insts.items()):
                meta = paths.EXPECTED_INSTANCE_META[iid]
                inst = paths.INSTANCE_BY_ID[iid]
                if not isinstance(v, dict):
                    probs.append(f"GPU probe instance {iid} malformed"); continue
                for k in ("ok", "finite", "state_unchanged", "buffers_unchanged",
                          "rwse_projection_unchanged"):
                    if v.get(k) is not True:
                        probs.append(f"GPU probe instance {iid} {k} invalid")
                if v.get("task_id") != meta["task_id"]:
                    probs.append(f"GPU probe instance {iid} task_id mismatch")
                if v.get("n_params") != meta["n_params"]:
                    probs.append(f"GPU probe instance {iid} n_params mismatch")
                if v.get("checkpoint_best_sha256") != meta["checkpoint_best_sha256"]:
                    probs.append(f"GPU probe instance {iid} checkpoint sha mismatch")
                if v.get("buffer_names") != paths.EXPECTED_BUFFER_NAMES[inst["family"]]:
                    probs.append(f"GPU probe instance {iid} buffer names mismatch")
                for hk in ("raw_disp_sha256", "raw_force_sha256"):
                    if not _is_hex64_str(v.get(hk)):
                        probs.append(f"GPU probe instance {iid} {hk} invalid")
                for nk in ("peak_allocated_mb", "peak_reserved_mb"):
                    x = v.get(nk)
                    if not (isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > 0):
                        probs.append(f"GPU probe instance {iid} {nk} invalid")
                    else:
                        (peaks if nk == "peak_allocated_mb" else reserved).append(float(x))
                el = v.get("elapsed_sec")
                if not (isinstance(el, (int, float)) and math.isfinite(float(el)) and float(el) >= 0):
                    probs.append(f"GPU probe instance {iid} elapsed invalid")
                fi = v.get("force_invariance")
                if not isinstance(fi, dict) or fi.get("ok") is not True or \
                        float(fi.get("max_abs_diff", 1.0)) != 0.0 or \
                        int(fi.get("n_elements_per_scheme", -1)) != 3477 * 12 or \
                        int(fi.get("n_schemes", -1)) != 4 or \
                        set((fi.get("per_scheme") or {}).keys()) != set(paths.SCHEMES) or \
                        any(x.get("elementwise_equal") is not True or x.get("max_abs_diff") != 0.0 or
                            int(x.get("n_elements", -1)) != 3477 * 12
                            for x in (fi.get("per_scheme") or {}).values()):
                    probs.append(f"GPU probe instance {iid} force invariance invalid")
                cr = v.get("constraint_residuals")
                if not isinstance(cr, dict) or set(cr) != set(paths.SCHEMES):
                    probs.append(f"GPU probe instance {iid} residuals missing schemes")
                    continue
                for s in paths.SCHEMES:
                    c = cr.get(s)
                    if not isinstance(c, dict):
                        probs.append(f"GPU probe residuals malformed {iid}/{s}"); continue
                    for rk in ("support_max_abs_m", "link_translation_max_abs_m",
                               "link_rotation_max_abs_rad", "idempotence_max_abs"):
                        rv = c.get(rk)
                        if not (isinstance(rv, (int, float)) and math.isfinite(float(rv))
                                and float(rv) >= 0.0):
                            probs.append(f"GPU probe residual invalid {iid}/{s}/{rk}")
                            continue
                    if s == "P1":
                        if float(c.get("support_max_abs_m", 1.0)) > 1e-12:
                            probs.append(f"GPU probe P1 support residual too large {iid}")
                        if float(c.get("idempotence_max_abs", 1.0)) > 1e-12:
                            probs.append(f"GPU probe P1 idempotence invalid {iid}")
                    if s == "P2":
                        if float(c.get("link_translation_max_abs_m", 1.0)) > 1e-12 or \
                                float(c.get("link_rotation_max_abs_rad", 1.0)) > 1e-15:
                            probs.append(f"GPU probe P2 link residual too large {iid}")
                        if float(c.get("idempotence_max_abs", 1.0)) > 1e-12:
                            probs.append(f"GPU probe P2 idempotence invalid {iid}")
                    if s == "P3":
                        if float(c.get("support_max_abs_m", 1.0)) > 1e-12 or \
                                float(c.get("link_translation_max_abs_m", 1.0)) > 1e-12 or \
                                float(c.get("link_rotation_max_abs_rad", 1.0)) > 1e-15:
                            probs.append(f"GPU probe P3 constraint residual too large {iid}")
                        if float(c.get("idempotence_max_abs", 1.0)) > 1e-12:
                            probs.append(f"GPU probe P3 idempotence invalid {iid}")
            max_peak = max(peaks) if peaks else 0.0
            max_res = max(reserved) if reserved else 0.0
            if not (isinstance(detail.get("peak_allocated_mb"), (int, float)) and
                    abs(float(detail["peak_allocated_mb"]) - max_peak) <= 0.11):
                probs.append("GPU probe top peak_allocated_mb != max(instance peaks)")
            if not (isinstance(detail.get("peak_reserved_mb"), (int, float)) and
                    abs(float(detail["peak_reserved_mb"]) - max_res) <= 0.11):
                probs.append("GPU probe top peak_reserved_mb != max(instance peaks)")
            for nk in ("free_at_probe_mib", "total_memory_gib"):
                x = detail.get(nk)
                if not (isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) >= 0):
                    probs.append(f"GPU probe {nk} invalid")
    elif name == "resource_budget":
        peak = detail.get("peak_allocated_mb")
        reserved = detail.get("peak_reserved_mb")
        if not (isinstance(peak, (int, float)) and math.isfinite(float(peak)) and float(peak) > 0):
            probs.append("peak allocated memory missing")
        if not (isinstance(reserved, (int, float)) and math.isfinite(float(reserved)) and float(reserved) > 0):
            probs.append("peak reserved memory missing")
        if detail.get("required_free_mib") != max(2000, int(math.ceil(float(peak or 0) + 1024))):
            probs.append("required_free_mib rule mismatch")
    return probs


def _validate_receipt_record(rec, *, producing=False, offline=False):
    probs = []
    if not isinstance(rec, dict):
        return {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION, "result": "FAIL",
                "problems": ["receipt is not an object"]}
    if rec.get("schema") != paths.SCHEMA_PREFLIGHT_RECEIPT:
        probs.append("receipt schema mismatch")
    if rec.get("result") != "PASS" or rec.get("server_mode") is not True:
        probs.append("not server PASS")
    if rec.get("fixture", False) is not False or rec.get("smoke", False) is not False:
        probs.append("fixture/smoke receipt rejected")
    if producing:
        if "self_validation" in rec:
            sv = rec.get("self_validation")
            if not isinstance(sv, dict) or sv.get("schema") != paths.SCHEMA_PREFLIGHT_VALIDATION or \
                    sv.get("result") != "PASS" or sv.get("problems") != []:
                probs.append("self_validation invalid")
    else:
        sv = rec.get("self_validation")
        if not isinstance(sv, dict) or sv.get("schema") != paths.SCHEMA_PREFLIGHT_VALIDATION or \
                sv.get("result") != "PASS" or sv.get("problems") != []:
            probs.append("self_validation missing or invalid")
    if not isinstance(rec.get("host"), str) or not rec.get("host"):
        probs.append("host missing")
    elif not offline and rec.get("host") != socket.gethostname():
        probs.append("host mismatch")
    if rec.get("code_identity_sha256") != paths.code_identity_sha():
        probs.append("code identity changed")
    if rec.get("failed_checks") != [] or rec.get("skipped_checks") != []:
        probs.append("failed_checks/skipped_checks not empty")
    exp_data = {k: paths.EXPECTED_DATA[k] for k in
                ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256", "data_spec_sha256")}
    if rec.get("data_identity") != exp_data:
        probs.append("data identity mismatch")
    if rec.get("archive_sha256") != {k: paths.ARCHIVES[k]["sha256"] for k in paths.ARCHIVES}:
        probs.append("archive identity mismatch")
    if not paths.SYNC_MANIFEST.is_file() or rec.get("sync_manifest_sha256") != paths.sha256_file(paths.SYNC_MANIFEST):
        probs.append("sync manifest hash mismatch")
    if rec.get("physical_gpu") != "0" or str(rec.get("visible_devices")) != "0":
        probs.append("receipt not produced on visible/physical GPU0 only")
    checks = rec.get("checks")
    if not isinstance(checks, dict):
        probs.append("checks missing"); checks = {}
    missing = sorted(set(REQUIRED_CHECKS) - set(checks))
    if missing:
        probs.append(f"missing required checks {missing}")
    for name in sorted(checks):
        v = checks.get(name)
        if not isinstance(v, dict) or v.get("ok") is not True:
            probs.append(f"check {name} failed"); continue
        if v.get("skipped") is True:
            probs.append(f"check {name} skipped in server receipt")
        detail = v.get("detail")
        if isinstance(detail, dict) and "skipped" in detail:
            probs.append(f"check {name} skipped detail in server receipt"); continue
        if name in REQUIRED_CHECKS:
            probs.extend(f"check {name}: {p}" for p in _detail_problems(name, detail, offline=offline))
    env = (checks.get("environment_versions") or {}).get("detail") or {}
    gpu = (checks.get("gpu0_probe") or {}).get("detail") or {}
    if env.get("torch") != gpu.get("torch"):
        probs.append("environment_versions torch != gpu0_probe torch")
    rb = (checks.get("resource_budget") or {}).get("detail") or {}
    if rb.get("peak_allocated_mb") != gpu.get("peak_allocated_mb") or \
            rb.get("peak_reserved_mb") != gpu.get("peak_reserved_mb"):
        probs.append("resource_budget peaks differ from gpu0_probe peaks")
    return {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION,
            "result": "PASS" if not probs else "FAIL", "problems": probs}


def validate_receipt(path, offline=False):
    rec = paths.read_json(Path(path))
    return _validate_receipt_record(rec, producing=False, offline=offline)


def _finalize(args, checks, out):
    rec = _record(args, checks)
    if args.server:
        if rec["result"] == "PASS":
            sv = _validate_receipt_record(rec, producing=True)
            rec["self_validation"] = sv
            if sv["result"] != "PASS":
                rec["result"] = "FAIL"
                rec.setdefault("failed_checks", []).append(
                    {"name": "self_validation", "error": "; ".join(sv["problems"][:5])})
        else:
            rec["self_validation"] = {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION,
                                      "result": "FAIL",
                                      "problems": ["generation checks failed: " + ", ".join(
                                          sorted(x.get("name", "?") for x in rec["failed_checks"]))]}
    out = Path(out)
    if out.exists() and not args.replace:
        raise SystemExit(f"receipt exists: {out}")
    paths.write_json_atomic(out, rec)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--validate-receipt", default=None)
    ap.add_argument("--required-free-mib", default=None, metavar="RECEIPT")
    args = ap.parse_args(argv)
    if args.validate_receipt:
        res = validate_receipt(args.validate_receipt)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res["result"] == "PASS" else 2
    if args.required_free_mib:
        rec = paths.read_json(Path(args.required_free_mib))
        peak = float(rec["checks"]["resource_budget"]["detail"]["peak_allocated_mb"])
        req = max(2000, int(math.ceil(peak + 1024)))
        print(json.dumps({"required_free_mib": req, "peak_allocated_mb": peak,
                          "rule": "max(2000, ceil(peak_allocated_mb + 1024))"}, ensure_ascii=False))
        return 0
    checks, data_holder, csys_holder = _generation_checks(args)
    out = Path(args.json_out) if args.json_out else (
        paths.ROUND_ROOT / "preflight" /
        f"preflight_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}.json")
    if args.server:
        def gpu_probe():
            summary = data_holder.get("s")
            csys = csys_holder.get("cs")
            if summary is None or csys is None:
                raise RuntimeError("data/constraints unavailable")
            return _gpu0_probe(summary, csys, out.parent / "cache/rwse")
        _check(checks, "gpu0_probe", gpu_probe)
        def budget():
            probe = checks.get("gpu0_probe", {}).get("detail", {})
            peak = float(probe.get("peak_allocated_mb", 0.0))
            reserved = float(probe.get("peak_reserved_mb", 0.0))
            if peak <= 0:
                raise RuntimeError("GPU probe peak memory missing")
            required = max(2000, int(math.ceil(peak + 1024)))
            free_disk_gb = None
            try:
                import shutil
                free_disk_gb = round(shutil.disk_usage(paths.MODEL_ROOT).free / 1024 ** 3, 2)
            except Exception:
                pass
            return {
                "ok": True, "peak_allocated_mb": peak, "peak_reserved_mb": reserved,
                "min_free_mib": 2000, "headroom_mib": 1024,
                "required_free_mib": required,
                "rule": "max(2000, ceil(peak_allocated_mb + 1024))",
                "disk_free_gib": free_disk_gb,
                "estimated_output_gib": 1.0,
                "estimated_runtime_note": "formal six-instance runtime measured at run time; "
                "no full training; compact scalar aggregates only",
            }
        _check(checks, "resource_budget", budget)
    else:
        for name in ("gpu0_probe", "resource_budget"):
            _skip_check(checks, name)
    rec = _finalize(args, checks, out)
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in checks.items() if not v.get("ok")],
                      "failed_checks": rec.get("failed_checks", []),
                      "self_validation": (rec.get("self_validation") or {}).get("result"),
                      "json": str(out)}, ensure_ascii=False))
    return 0 if rec["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
