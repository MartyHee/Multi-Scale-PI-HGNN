"""Read-only verification of frozen R5 GraphGPS C4 run and P package P0 records."""
from __future__ import annotations
import hashlib, json, tarfile, math, csv, io
from pathlib import Path
import numpy as np

from . import paths, config, data as gdata, metrics as gmetrics
from src.r2_round5 import config as r5cfg
from src.r2_round5 import paths as r5paths
from src.r2_baseline import data as r2data


def canonical_arrays_digest(arrays):
    """Deterministic canonical digest of the 95x5x18 G0 P0 arrays (no paths/host)."""
    keys = ("fields", "train_designs", "val_designs", "components", "units",
            "train_counts", "val_counts", "inc_mse", "truth_change_energy",
            "pred_change_energy", "zero_control", "inc_formula_a", "inc_formula_b")
    obj = {k: (arrays[k].tolist() if hasattr(arrays[k], "tolist") else arrays[k]) for k in keys}
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _tar_member(tf, name):
    m = tf.getmember(name)
    if not m.isfile():
        raise RuntimeError(f"archive member not regular file: {name}")
    if m.name.startswith("/") or ".." in Path(m.name).parts:
        raise RuntimeError(f"unsafe archive path: {name}")
    return tf.extractfile(m).read()


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def verify_r5_reference():
    if not paths.ROUND5_ARCHIVE.is_file():
        raise FileNotFoundError(paths.ROUND5_ARCHIVE)
    if paths.sha256_file(paths.ROUND5_ARCHIVE) != paths.ROUND5_ARCHIVE_SHA256:
        raise RuntimeError("R5 archive SHA256 mismatch")
    base = paths.G0_TASK_ID
    with tarfile.open(paths.ROUND5_ARCHIVE, "r:gz") as tf:
        names = set(tf.getnames())
        need = [f"{base}/run_manifest.json", f"{base}/val_metrics.json",
                f"{base}/val_errors.npz", f"{base}/train_log.csv",
                f"{base}/checkpoints/best.pt", f"{base}/checkpoints/last.pt"]
        for n in need:
            if n not in names:
                raise RuntimeError(f"R5 archive missing {n}")
        man = json.loads(_tar_member(tf, need[0]))
        vm = json.loads(_tar_member(tf, need[1]))
        ev_b = _tar_member(tf, need[2])
        log_b = _tar_member(tf, need[3])
        best_b = _tar_member(tf, need[4])
        last_b = _tar_member(tf, need[5])
    if paths.sha256_file(paths.ROUND5_ARCHIVE) != paths.ROUND5_ARCHIVE_SHA256:
        raise RuntimeError("R5 archive changed during read")
    if man.get("schema") != "r2-round5-run-manifest-v1" or man.get("status") != "COMPLETE":
        raise RuntimeError("R5 manifest schema/status mismatch")
    ident = man.get("identity", {})
    if ident.get("task_id") != paths.G0_TASK_ID or int(ident.get("seed", -1)) != paths.INITIAL_SEED or \
            ident.get("model") != "graphgps" or ident.get("config_id") != "C4" or \
            ident.get("config_sha256") != paths.G0_CONFIG_SHA256:
        raise RuntimeError("R5 manifest identity mismatch")
    if man.get("fixture") or ident.get("fixture") or ident.get("mode") != "formal":
        raise RuntimeError("R5 reference must be formal non-fixture")
    if r5cfg.config_hash(man.get("resolved_config")) != paths.G0_CONFIG_SHA256:
        raise RuntimeError("R5 resolved_config hash mismatch")
    # Recompute R5 config from frozen yaml must equal reference hash.
    master = r5cfg.load_master(paths.ROUND5_CONFIG)
    if r5cfg.config_hash(r5cfg.resolve(master, "graphgps", "C4")) != paths.G0_CONFIG_SHA256:
        raise RuntimeError("current R5 C4 config drift")
    if int(man.get("best_epoch", -1)) != paths.G0_BEST_EPOCH or \
            abs(float(man.get("eval_selection", "nan")) - paths.G0_EVAL_SELECTION) > 1e-15:
        raise RuntimeError("R5 best epoch/selection mismatch")
    if int(man.get("n_params", -1)) != paths.G0_N_PARAMS:
        raise RuntimeError("R5 n_params mismatch")
    if _sha_bytes(best_b) != paths.G0_BEST_SHA256:
        raise RuntimeError("R5 best.pt SHA256 mismatch")
    ck = man.get("checkpoint_sha256", {})
    if ck.get("best") != _sha_bytes(best_b) or ck.get("last") != _sha_bytes(last_b):
        raise RuntimeError("R5 checkpoint binding mismatch")
    if _sha_bytes(log_b) != man.get("train_log_sha256"):
        raise RuntimeError("R5 train_log SHA mismatch")
    if _sha_bytes(ev_b) != man.get("val_evidence_sha256"):
        raise RuntimeError("R5 val_errors SHA mismatch")
    if vm.get("schema") != "r2-round5-val-metrics-v1" or vm.get("selection_metric") != paths.G0_EVAL_SELECTION:
        raise RuntimeError("R5 val_metrics selection mismatch")
    for r, exp in paths.G0_SLICE_SELECTION.items():
        if abs(float(vm["slice_selection"][r]) - exp) > 1e-15:
            raise RuntimeError(f"R5 slice selection mismatch {r}")
    if not vm.get("reload_ok") or not (vm.get("reload_details") or {}).get("overall_passed"):
        raise RuntimeError("R5 reload evidence not passed")
    # Recompute selection from archived per-sample sums.
    tmp = Path(paths.G_OUT / "cache" / "_g0_val_errors.npz")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(ev_b)
    try:
        rec = r2data.recompute_selection_from_evidence(tmp, r2data.R2Data().train_std())
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass
    if abs(float(rec["selection"]) - float(vm["selection_metric"])) > 1e-9:
        raise RuntimeError("R5 evidence recomputation mismatch")
    # Train log earliest-optimum binding
    rows = list(csv.DictReader(io.StringIO(log_b.decode("utf-8"))))
    vals = [float(x["val_selection"]) for x in rows]
    first_best = min(range(len(vals)), key=lambda i: (vals[i], i))
    if first_best != paths.G0_BEST_EPOCH:
        raise RuntimeError("R5 train_log earliest best epoch mismatch")
    if abs(float(rows[paths.G0_BEST_EPOCH]["val_selection"]) - paths.G0_EVAL_SELECTION) > 1e-12:
        raise RuntimeError("R5 train_log best value mismatch")
    training_elapsed = float(sum(float(r["epoch_sec"]) for r in rows))
    return {
        "archive": str(paths.ROUND5_ARCHIVE), "archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
        "task_id": paths.G0_TASK_ID, "config_sha256": paths.G0_CONFIG_SHA256,
        "best_sha256": paths.G0_BEST_SHA256, "best_epoch": paths.G0_BEST_EPOCH,
        "eval_selection": paths.G0_EVAL_SELECTION,
        "slice_selection": paths.G0_SLICE_SELECTION,
        "n_params": paths.G0_N_PARAMS,
        "val_metrics_schema": vm.get("schema"),
        "val_errors_recompute": rec,
        "train_log_rows": len(rows),
        "training_elapsed_sec": round(training_elapsed, 4),
        "training_elapsed_source": "R5 train_log.csv epoch_sec sum (all epochs)",
        "verified": True,
    }


def verify_p_package():
    if not paths.P_ARCHIVE.is_file():
        raise FileNotFoundError(paths.P_ARCHIVE)
    if paths.sha256_file(paths.P_ARCHIVE) != paths.P_ARCHIVE_SHA256:
        raise RuntimeError("P archive SHA256 mismatch")
    with tarfile.open(paths.P_ARCHIVE, "r:gz") as tf:
        names = set(tf.getnames())
        pm = json.loads(_tar_member(tf, "PACKAGE_MANIFEST.json"))
        if pm.get("mode") != "full" or pm.get("fixture") is not False or pm.get("smoke") is not False or \
                not pm.get("complete"):
            raise RuntimeError("P package manifest not formal complete full")
        files = {e["path"]: e for e in pm.get("files", [])}
        need = [f"{paths.P_RUN_ID}/{n}" for n in (
            "TASK_COMPLETE.json", "artifacts.json", "run_report.json",
            "increment_summary.json", "increment_graph_metrics.npz",
            "physical_metrics.csv", "design_increment_components.csv",
            "preflight_receipt.json", "task.json")]
        for n in need:
            if n not in names or n not in files:
                raise RuntimeError(f"P archive missing member {n}")
            raw = _tar_member(tf, n)
            if _sha_bytes(raw) != files[n]["sha256"] or len(raw) != int(files[n]["bytes"]):
                raise RuntimeError(f"P member hash/size mismatch {n}")
        task = json.loads(_tar_member(tf, f"{paths.P_RUN_ID}/task.json"))
        report = json.loads(_tar_member(tf, f"{paths.P_RUN_ID}/run_report.json"))
        summary = json.loads(_tar_member(tf, f"{paths.P_RUN_ID}/increment_summary.json"))
        npz_b = _tar_member(tf, f"{paths.P_RUN_ID}/increment_graph_metrics.npz")
        tc = json.loads(_tar_member(tf, f"{paths.P_RUN_ID}/TASK_COMPLETE.json"))
    tmp = Path(paths.G_OUT / "cache" / "_g0_p_arrays.npz")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(npz_b)
    try:
        z = dict(np.load(tmp, allow_pickle=False))
    finally:
        try:
            tmp.unlink()
        except Exception:
            pass
    if task.get("task_id") != paths.P_RUN_ID or task.get("seed") != paths.INITIAL_SEED or \
            task.get("family") != "graphgps" or task.get("model_key") != "graphgps" or \
            task.get("config_id") != "C4" or task.get("run_task_id") != paths.P_RUN_TASK_ID or \
            task.get("mode") != "formal" or task.get("fixture") is not False or task.get("smoke") is not False:
        raise RuntimeError("P task identity mismatch")
    if report.get("mode") != "formal" or report.get("smoke") is not False or report.get("fixture") is not False:
        raise RuntimeError("P report mode mismatch")
    if int(report.get("n_graphs_processed", -1)) != paths.N_GRAPHS_PER_INSTANCE:
        raise RuntimeError("P report graph count mismatch")
    if tc.get("status") != "COMPLETE" or tc.get("fixture") is not False:
        raise RuntimeError("P TASK_COMPLETE not formal complete")
    # P0 raw role scores from report roles (P arithmetic)
    roles_p0 = {}
    for role in paths.ALL_ROLES:
        blk = report.get("roles", {}).get(role, {}).get("schemes", {}).get("P0")
        if not blk:
            raise RuntimeError(f"P report missing P0 role {role}")
        roles_p0[role] = float(blk["selection_metric"])
    for role, key in (("train", "train"), ("val_design", "val_design"),
                      ("val_load", "val_load"), ("val_joint", "val_joint")):
        if abs(roles_p0[role] - paths.G0_P0_RECORD[key]) > 1e-12:
            raise RuntimeError(f"P P0 role {role} mismatch G0 reference")
    # Extract P0 scheme (index 0) arrays into unified G array keys
    F, D = z["disp_inc_mse"].shape[0], z["disp_inc_mse"].shape[1]
    inc = np.concatenate([z["disp_inc_mse"][:, :, 0, :], z["force_inc_mse"][:, :, 0, :]], axis=2)
    truth = np.concatenate([z["disp_truth_energy"], z["force_truth_energy"]], axis=2)
    pred = np.concatenate([z["disp_pred_change_energy"][:, :, 0, :],
                           z["force_pred_change_energy"][:, :, 0, :]], axis=2)
    zero = np.concatenate([z["disp_zero_control"], z["force_zero_control"]], axis=2)
    fa = z["inc_formula_a"][:, :, 0, :]
    fb = z["inc_formula_b"][:, :, 0, :]
    # Recompute summary from arrays and cross-check frozen P values.
    arrays = {
        "fields": z["fields"].astype(str),
        "train_designs": z["train_designs"].astype(str),
        "val_designs": z["val_designs"].astype(str),
        "components": np.asarray(paths.COMPONENTS18),
        "units": np.asarray(paths.UNITS18),
        "train_counts": np.asarray(z["train_counts"], dtype=np.int64),
        "val_counts": np.asarray(z["val_counts"], dtype=np.int64),
        "inc_mse": inc, "truth_change_energy": truth,
        "pred_change_energy": pred, "zero_control": zero,
        "inc_formula_a": fa, "inc_formula_b": fb,
        "disp_inc_mse": inc[:, :, :6], "force_inc_mse": inc[:, :, 6:],
        "disp_truth_energy": truth[:, :, :6], "force_truth_energy": truth[:, :, 6:],
        "disp_pred_change_energy": pred[:, :, :6], "force_pred_change_energy": pred[:, :, 6:],
        "disp_zero_control": zero[:, :, :6], "force_zero_control": zero[:, :, 6:],
    }
    probs = gmetrics.validate_arrays(arrays)
    if probs:
        raise RuntimeError(f"P NPZ unified validation failed: {probs[:5]}")
    if not np.allclose(inc, fa, atol=1e-12, rtol=0) or not np.allclose(fa, fb, atol=1e-12, rtol=0):
        raise RuntimeError("P P0 formula/increment mismatch")
    canon = canonical_arrays_digest(arrays)
    if canon != paths.G0_ARRAYS_SHA256:
        raise RuntimeError(f"P G0 canonical arrays digest mismatch: {canon} != {paths.G0_ARRAYS_SHA256}")
    overall = summary.get("overall", {}).get("P0")
    if not overall:
        raise RuntimeError("P summary missing overall P0")
    check = {
        "inc_disp": float(np.mean(inc[:, :, :6])),
        "inc_force": float(np.mean(inc[:, :, 6:])),
        "inc_equal": 0.5 * (float(np.mean(inc[:, :, :6])) + float(np.mean(inc[:, :, 6:]))),
    }
    for k in ("inc_disp", "inc_force", "inc_equal"):
        if abs(check[k] - paths.G0_P0_RECORD[k]) > 1e-12:
            raise RuntimeError(f"P P0 {k} mismatch G0 reference: {check[k]} != {paths.G0_P0_RECORD[k]}")
    if abs(overall["disp"]["mean_inc_norm_mse"] - paths.G0_P0_RECORD["inc_disp"]) > 1e-12 or \
            abs(overall["force"]["mean_inc_norm_mse"] - paths.G0_P0_RECORD["inc_force"]) > 1e-12 or \
            abs(overall["selection_metric_inc_norm_mse"] - paths.G0_P0_RECORD["inc_equal"]) > 1e-12:
        raise RuntimeError("P summary P0 values mismatch G0 reference")
    return {
        "archive": str(paths.P_ARCHIVE), "archive_sha256": paths.P_ARCHIVE_SHA256,
        "member": paths.P_RUN_ID, "task_id": paths.P_RUN_ID,
        "arrays": arrays, "roles_p0": roles_p0,
        "p_summary_p0": {k: check[k] for k in check},
        "p_overall_p0_selection": float(overall["selection_metric_inc_norm_mse"]),
        "package_code_identity": pm.get("code_identity_sha256"),
        "canonical_arrays_sha256": canon,
        "diagnostic_elapsed_sec": (float(report["elapsed_sec"])
                                   if isinstance(report.get("elapsed_sec"), (int, float)) and
                                   math.isfinite(float(report["elapsed_sec"])) else None),
        "diagnostic_elapsed_source": "P run_report.elapsed_sec" if report.get("elapsed_sec") is not None else "missing",
        "diagnostic_peak_allocated_mb": report.get("peak_gpu_allocated_mb"),
        "diagnostic_peak_reserved_mb": report.get("peak_gpu_reserved_mb"),
        "verified": True,
    }


def unified_g0_record(summary=None):
    summary = summary or gdata.validate_data()
    r5 = verify_r5_reference()
    p = verify_p_package()
    # G summary recomputed from P P0 arrays with G's scoped logic; verify overall matches P.
    gsum = gmetrics.build_summary(p["arrays"], summary["field_meta"],
                                  gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json")),
                                  mode="formal")
    if abs(gsum["overall"]["selection_metric_inc_norm_mse"] - paths.G0_P0_RECORD["inc_equal"]) > 1e-12:
        raise RuntimeError("G recomputed G0 summary mismatch reference")
    # Raw validation scores from frozen R5 val_metrics (original arithmetic)
    with tarfile.open(paths.ROUND5_ARCHIVE, "r:gz") as tf:
        vm = json.loads(_tar_member(tf, f"{paths.G0_TASK_ID}/val_metrics.json"))
    raw_val = {
        "selection_metric": float(vm["selection_metric"]),
        "slices": {r: float(vm["slice_selection"][r]) for r in paths.VAL_ROLES},
        "comprehensive": float(vm["selection_metric"]),
        "best_epoch": int(vm["best_epoch"]), "n_params": int(vm["n_params"]),
        "source": "R5 val_metrics.json",
    }
    timing = {
        "training_elapsed_sec": r5.get("training_elapsed_sec"),
        "training_elapsed_source": r5.get("training_elapsed_source"),
        "diagnostic_elapsed_sec": p.get("diagnostic_elapsed_sec"),
        "diagnostic_elapsed_source": p.get("diagnostic_elapsed_source"),
        "training_peak_allocated_mb": None,
        "training_peak_reserved_mb": None,
        "diagnostic_peak_allocated_mb": p.get("diagnostic_peak_allocated_mb"),
        "diagnostic_peak_reserved_mb": p.get("diagnostic_peak_reserved_mb"),
    }
    timing["missing_fields"] = [k for k, v in timing.items() if v is None and k != "missing_fields"]
    return {
        "variant_id": "G0", "seed": paths.INITIAL_SEED,
        "mode": "formal", "fixture": False, "test_fixture": False,
        "source": {"R5_archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
                   "P_archive_sha256": paths.P_ARCHIVE_SHA256,
                   "R5_member": paths.G0_TASK_ID, "P_member": paths.P_RUN_ID},
        "raw_validation": raw_val,
        "roles_p0": p["roles_p0"],
        "arrays": p["arrays"], "summary": gsum,
        "canonical_arrays_sha256": p["canonical_arrays_sha256"],
        "timing": timing,
        "g0_reference_check": {
            "R5": r5, "P": {k: v for k, v in p.items() if k != "arrays"},
            "run5_p0_reference": paths.G0_P0_RECORD,
        },
        "verified": True,
    }
