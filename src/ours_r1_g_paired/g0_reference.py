"""Per-seed frozen R5/P G0 reference verification and unified records for paired follow-up."""
from __future__ import annotations
import csv, hashlib, io, json, math, os, tarfile, tempfile
from pathlib import Path
import numpy as np

from . import paths, config, timing as gtiming
from . import data as gdata, metrics as gmetrics
from src.r2_round5 import config as r5cfg
from src.r2_baseline import data as r2data


def canonical_arrays_digest(arrays):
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


def _ref(seed):
    if int(seed) not in paths.G0_SEED_REFERENCE:
        raise ValueError(f"unsupported G0 seed {seed}")
    return paths.G0_SEED_REFERENCE[int(seed)]


def verify_r5_reference(seed):
    seed = int(seed)
    ref = _ref(seed)
    if not paths.ROUND5_ARCHIVE.is_file():
        raise FileNotFoundError(paths.ROUND5_ARCHIVE)
    if paths.sha256_file(paths.ROUND5_ARCHIVE) != paths.ROUND5_ARCHIVE_SHA256:
        raise RuntimeError("R5 archive SHA256 mismatch")
    base = ref["r5_task_id"]
    with tarfile.open(paths.ROUND5_ARCHIVE, "r:gz") as tf:
        need = [f"{base}/{n}" for n in ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                                        "train_log.csv", "checkpoints/best.pt", "checkpoints/last.pt")]
        names = set(tf.getnames())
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
    if ident.get("task_id") != base or int(ident.get("seed", -1)) != seed or \
            ident.get("model") != "graphgps" or ident.get("config_id") != "C4" or \
            ident.get("config_sha256") != paths.G0_CONFIG_SHA256:
        raise RuntimeError("R5 manifest identity mismatch")
    if man.get("fixture") or ident.get("fixture") or ident.get("mode") != "formal":
        raise RuntimeError("R5 reference must be formal non-fixture")
    if r5cfg.config_hash(man.get("resolved_config")) != paths.G0_CONFIG_SHA256:
        raise RuntimeError("R5 resolved_config hash mismatch")
    master = r5cfg.load_master(paths.ROUND5_CONFIG)
    if r5cfg.config_hash(r5cfg.resolve(master, "graphgps", "C4")) != paths.G0_CONFIG_SHA256:
        raise RuntimeError("current R5 C4 config drift")
    if int(man.get("best_epoch", -1)) != ref["best_epoch"] or \
            abs(float(man.get("eval_selection", "nan")) - ref["selection"]) > 1e-15:
        raise RuntimeError("R5 best epoch/selection mismatch")
    if int(man.get("n_params", -1)) != paths.G0_N_PARAMS:
        raise RuntimeError("R5 n_params mismatch")
    if _sha_bytes(best_b) != ref["best_sha256"]:
        raise RuntimeError("R5 best.pt SHA256 mismatch")
    ck = man.get("checkpoint_sha256", {})
    if ck.get("best") != _sha_bytes(best_b) or ck.get("last") != _sha_bytes(last_b):
        raise RuntimeError("R5 checkpoint binding mismatch")
    if _sha_bytes(log_b) != man.get("train_log_sha256"):
        raise RuntimeError("R5 train_log SHA mismatch")
    if _sha_bytes(ev_b) != man.get("val_evidence_sha256"):
        raise RuntimeError("R5 val_errors SHA mismatch")
    if vm.get("schema") != "r2-round5-val-metrics-v1" or \
            abs(float(vm.get("selection_metric", "nan")) - ref["selection"]) > 1e-15:
        raise RuntimeError("R5 val_metrics selection mismatch")
    if vm.get("slice_selection") != ref["slice_selection"]:
        raise RuntimeError("R5 slice selection mismatch")
    if int(vm.get("best_epoch", -1)) != ref["best_epoch"] or int(vm.get("n_params", -1)) != paths.G0_N_PARAMS:
        raise RuntimeError("R5 val_metrics best/n_params mismatch")
    if not vm.get("reload_ok") or not (vm.get("reload_details") or {}).get("overall_passed"):
        raise RuntimeError("R5 reload evidence not passed")
    with tempfile.TemporaryDirectory(prefix="g0_r5_") as td:
        tmp = Path(td) / "val_errors.npz"
        tmp.write_bytes(ev_b)
        rec = r2data.recompute_selection_from_evidence(tmp, r2data.R2Data().train_std())
    if abs(float(rec["selection"]) - ref["selection"]) > 1e-9:
        raise RuntimeError("R5 evidence recomputation mismatch")
    rows = list(csv.DictReader(io.StringIO(log_b.decode("utf-8"))))
    vals = [float(x["val_selection"]) for x in rows]
    first_best = min(range(len(vals)), key=lambda i: (vals[i], i))
    if first_best != ref["best_epoch"]:
        raise RuntimeError("R5 train_log earliest best epoch mismatch")
    if abs(float(rows[ref["best_epoch"]]["val_selection"]) - ref["selection"]) > 1e-12:
        raise RuntimeError("R5 train_log best value mismatch")
    training_elapsed = float(sum(float(r["epoch_sec"]) for r in rows))
    return {
        "seed": seed,
        "archive": str(paths.ROUND5_ARCHIVE), "archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
        "task_id": base, "config_sha256": paths.G0_CONFIG_SHA256,
        "best_sha256": ref["best_sha256"], "best_epoch": ref["best_epoch"],
        "eval_selection": ref["selection"], "slice_selection": ref["slice_selection"],
        "n_params": paths.G0_N_PARAMS, "val_metrics_schema": vm.get("schema"),
        "val_metrics_obj": vm,
        "val_errors_recompute": rec, "train_log_rows": len(rows),
        "training_elapsed_sec": round(training_elapsed, 4),
        "training_elapsed_source": gtiming.R5_TRAINING_SOURCE,
        "verified": True,
    }


def _expected_validation_items(vm):
    out = {"total": float(vm["selection_metric"])}
    for role in paths.VAL_ROLES:
        out[role] = float(vm["slice_selection"][role])
        sl = vm["slices"][role]["metrics"]
        out[f"{role}_disp"] = float(sl["disp"]["selection_component"])
        out[f"{role}_force"] = float(sl["force"]["selection_component"])
    return out


def _report_orig_items(report):
    out = {}
    for role in paths.VAL_ROLES:
        om = report["roles"][role].get("original_validation_metric")
        if not isinstance(om, dict):
            raise RuntimeError(f"P report missing original_validation_metric {role}")
        out[role] = float(om["selection_metric"])
        out[f"{role}_disp"] = float(om["disp_selection_component"])
        out[f"{role}_force"] = float(om["force_selection_component"])
    # P report top-level total original validation equal slice equal-weight? use P report fresh compare total.
    details = report.get("original_validation_fresh_comparison", {}).get("details", {})
    if "total" not in details:
        raise RuntimeError("P report fresh comparison missing total")
    out["total"] = float(details["total"]["fresh"])
    return out


def _verify_p_original_comparison(report, r5_vm):
    probs = []
    cmp_obj = report.get("original_validation_fresh_comparison")
    if not isinstance(cmp_obj, dict):
        return ["P original validation comparison missing"]
    if cmp_obj.get("ok") is not True or cmp_obj.get("rtol") != 1e-6 or cmp_obj.get("atol") != 1e-9:
        probs.append("P original validation comparison settings/ok invalid")
    details = cmp_obj.get("details")
    keys = {"total"} | set(paths.VAL_ROLES) | {f"{r}_{t}" for r in paths.VAL_ROLES for t in ("disp", "force")}
    if not isinstance(details, dict) or set(details) != keys:
        return probs + ["P original validation comparison must have exactly ten items"]
    archived = _expected_validation_items(r5_vm)
    fresh = _report_orig_items(report)
    max_abs = 0.0
    for k in sorted(keys):
        d = details[k]
        if not isinstance(d, dict) or d.get("ok") is not True:
            probs.append(f"P comparison item {k} not ok")
            continue
        a, f = float(d.get("archived", "nan")), float(d.get("fresh", "nan"))
        if abs(a - archived[k]) > 1e-12:
            probs.append(f"P comparison {k} archived != R5 val_metrics")
        if abs(f - fresh[k]) > 1e-12:
            probs.append(f"P comparison {k} fresh != P report original metric")
        if abs(float(d.get("abs_diff", "nan")) - abs(f - a)) > 1e-12:
            probs.append(f"P comparison {k} abs_diff mismatch")
        tol = 1e-9 + 1e-6 * abs(a)
        if abs(float(d.get("tolerance", "nan")) - tol) > 1e-12 or abs(f - a) > tol:
            probs.append(f"P comparison {k} tolerance/value mismatch")
        max_abs = max(max_abs, abs(f - a))
    if not math.isfinite(float(cmp_obj.get("max_abs_diff", "nan"))) or \
            abs(float(cmp_obj["max_abs_diff"]) - max_abs) > 1e-12:
        probs.append("P comparison max_abs_diff mismatch")
    return probs


def verify_p_package(seed, r5_vm=None):
    seed = int(seed)
    ref = _ref(seed)
    if not paths.P_ARCHIVE.is_file():
        raise FileNotFoundError(paths.P_ARCHIVE)
    if paths.sha256_file(paths.P_ARCHIVE) != paths.P_ARCHIVE_SHA256:
        raise RuntimeError("P archive SHA256 mismatch")
    member = ref["p_task_id"]
    with tarfile.open(paths.P_ARCHIVE, "r:gz") as tf:
        names = set(tf.getnames())
        pm = json.loads(_tar_member(tf, "PACKAGE_MANIFEST.json"))
        if pm.get("mode") != "full" or pm.get("fixture") is not False or pm.get("smoke") is not False or \
                not pm.get("complete"):
            raise RuntimeError("P package manifest not formal complete full")
        files = {e["path"]: e for e in pm.get("files", [])}
        need = [f"{member}/{n}" for n in (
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
        task = json.loads(_tar_member(tf, f"{member}/task.json"))
        report_b = _tar_member(tf, f"{member}/run_report.json")
        report = json.loads(report_b)
        summary = json.loads(_tar_member(tf, f"{member}/increment_summary.json"))
        npz_b = _tar_member(tf, f"{member}/increment_graph_metrics.npz")
        tc = json.loads(_tar_member(tf, f"{member}/TASK_COMPLETE.json"))
    if _sha_bytes(report_b) != ref["p_report_sha256"]:
        raise RuntimeError("P run_report SHA256 mismatch frozen table")
    if tc.get("artifacts", {}).get("run_report.json", {}).get("sha256") != ref["p_report_sha256"]:
        raise RuntimeError("P TASK_COMPLETE run_report hash mismatch")
    with np.load(io.BytesIO(npz_b), allow_pickle=False) as _z:
        z = {k: _z[k] for k in _z.files}
    if task.get("task_id") != member or int(task.get("seed", -1)) != seed or \
            task.get("family") != "graphgps" or task.get("model_key") != "graphgps" or \
            task.get("config_id") != "C4" or task.get("run_task_id") != ref["r5_task_id"] or \
            task.get("mode") != "formal" or task.get("fixture") is not False or task.get("smoke") is not False:
        raise RuntimeError("P task identity mismatch")
    inst = report.get("instance", {})
    if inst.get("instance_id") != f"graphgps_s{seed}" or int(inst.get("seed", -1)) != seed or \
            inst.get("run_task_id") != ref["r5_task_id"] or inst.get("config_id") != "C4" or \
            inst.get("model_key") != "graphgps":
        raise RuntimeError("P report instance identity mismatch")
    if report.get("mode") != "formal" or report.get("smoke") is not False or report.get("fixture") is not False:
        raise RuntimeError("P report mode mismatch")
    if int(report.get("n_graphs_processed", -1)) != paths.N_GRAPHS_PER_INSTANCE:
        raise RuntimeError("P report graph count mismatch")
    mi = report.get("model_identity", {})
    if mi.get("ok") is not True or mi.get("task_id") != ref["r5_task_id"] or int(mi.get("seed", -1)) != seed or \
            mi.get("config_sha256") != paths.G0_CONFIG_SHA256 or \
            mi.get("checkpoint_best_sha256") != ref["best_sha256"] or \
            int(mi.get("n_params", -1)) != paths.G0_N_PARAMS or mi.get("state_unchanged") is not True or \
            mi.get("rwse_proj_unchanged") is not True:
        raise RuntimeError("P report model identity mismatch")
    if tc.get("status") != "COMPLETE" or tc.get("fixture") is not False or \
            tc.get("task_id") != member or int(tc.get("seed", -1)) != seed:
        raise RuntimeError("P TASK_COMPLETE not formal complete")
    roles_p0 = {}
    for role in paths.ALL_ROLES:
        blk = report.get("roles", {}).get(role, {}).get("schemes", {}).get("P0")
        if not blk:
            raise RuntimeError(f"P report missing P0 role {role}")
        roles_p0[role] = float(blk["selection_metric"])
    if roles_p0 != ref["roles_p0"]:
        raise RuntimeError(f"P P0 role values mismatch frozen table seed {seed}")
    F, D = z["disp_inc_mse"].shape[0], z["disp_inc_mse"].shape[1]
    inc = np.concatenate([z["disp_inc_mse"][:, :, 0, :], z["force_inc_mse"][:, :, 0, :]], axis=2)
    truth = np.concatenate([z["disp_truth_energy"], z["force_truth_energy"]], axis=2)
    pred = np.concatenate([z["disp_pred_change_energy"][:, :, 0, :],
                           z["force_pred_change_energy"][:, :, 0, :]], axis=2)
    zero = np.concatenate([z["disp_zero_control"], z["force_zero_control"]], axis=2)
    fa = z["inc_formula_a"][:, :, 0, :]; fb = z["inc_formula_b"][:, :, 0, :]
    arrays = {
        "fields": z["fields"].astype(str), "train_designs": z["train_designs"].astype(str),
        "val_designs": z["val_designs"].astype(str),
        "components": np.asarray(paths.COMPONENTS18), "units": np.asarray(paths.UNITS18),
        "train_counts": np.asarray(z["train_counts"], dtype=np.int64),
        "val_counts": np.asarray(z["val_counts"], dtype=np.int64),
        "inc_mse": inc, "truth_change_energy": truth, "pred_change_energy": pred,
        "zero_control": zero, "inc_formula_a": fa, "inc_formula_b": fb,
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
    if canon != ref["canonical_arrays_sha256"]:
        raise RuntimeError(f"P G0 canonical arrays digest mismatch seed {seed}: {canon}")
    check = {
        "inc_disp": float(np.mean(inc[:, :, :6])),
        "inc_force": float(np.mean(inc[:, :, 6:])),
        "inc_equal": 0.5 * (float(np.mean(inc[:, :, :6])) + float(np.mean(inc[:, :, 6:]))),
    }
    for k in ("inc_disp", "inc_force", "inc_equal"):
        if abs(check[k] - ref["p0"][k]) > 1e-12:
            raise RuntimeError(f"P P0 {k} mismatch frozen table seed {seed}")
    overall = summary.get("overall", {}).get("P0")
    if not overall:
        raise RuntimeError("P summary missing overall P0")
    if abs(overall["disp"]["mean_inc_norm_mse"] - ref["p0"]["inc_disp"]) > 1e-12 or \
            abs(overall["force"]["mean_inc_norm_mse"] - ref["p0"]["inc_force"]) > 1e-12 or \
            abs(overall["selection_metric_inc_norm_mse"] - ref["p0"]["inc_equal"]) > 1e-12:
        raise RuntimeError("P summary P0 values mismatch frozen table")
    cmp_probs = []
    if r5_vm is not None:
        cmp_probs = _verify_p_original_comparison(report, r5_vm)
        if cmp_probs:
            raise RuntimeError("P original validation ten-item mismatch: " + "; ".join(cmp_probs[:4]))
    diag_elapsed = report.get("elapsed_sec")
    peak_a = report.get("peak_gpu_allocated_mb")
    peak_r = report.get("peak_gpu_reserved_mb")
    for label, val in (("diagnostic_elapsed_sec", diag_elapsed),
                       ("diagnostic_peak_allocated_mb", peak_a),
                       ("diagnostic_peak_reserved_mb", peak_r)):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0:
            raise RuntimeError(f"P report {label} invalid")
    return {
        "seed": seed,
        "archive": str(paths.P_ARCHIVE), "archive_sha256": paths.P_ARCHIVE_SHA256,
        "member": member, "task_id": member,
        "arrays": arrays, "roles_p0": roles_p0,
        "p_summary_p0": check, "p_overall_p0_selection": float(overall["selection_metric_inc_norm_mse"]),
        "package_code_identity": pm.get("code_identity_sha256"),
        "canonical_arrays_sha256": canon,
        "report_sha256": ref["p_report_sha256"],
        "diagnostic_elapsed_sec": float(diag_elapsed),
        "diagnostic_elapsed_source": gtiming.P_DIAGNOSTIC_SOURCE,
        "diagnostic_peak_allocated_mb": float(peak_a),
        "diagnostic_peak_reserved_mb": float(peak_r),
        "original_validation_comparison_problems": cmp_probs,
        "verified": True,
    }


def unified_g0_record(seed, summary=None):
    seed = int(seed); ref = _ref(seed)
    summary = summary or gdata.validate_data()
    r5 = verify_r5_reference(seed)
    p = verify_p_package(seed, r5_vm=r5["val_metrics_obj"])
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    gsum = gmetrics.build_summary(p["arrays"], summary["field_meta"], moments, mode="formal")
    if abs(gsum["overall"]["selection_metric_inc_norm_mse"] - ref["p0"]["inc_equal"]) > 1e-12 or \
            abs(gsum["overall"]["disp"]["mean_inc_norm_mse"] - ref["p0"]["inc_disp"]) > 1e-12 or \
            abs(gsum["overall"]["force"]["mean_inc_norm_mse"] - ref["p0"]["inc_force"]) > 1e-12:
        raise RuntimeError(f"G recomputed G0 summary mismatch reference seed {seed}")
    vm = r5["val_metrics_obj"]
    raw_val = {
        "selection_metric": float(vm["selection_metric"]),
        "slices": {r: float(vm["slice_selection"][r]) for r in paths.VAL_ROLES},
        "comprehensive": float(vm["selection_metric"]),
        "best_epoch": int(vm["best_epoch"]), "n_params": int(vm["n_params"]),
        "source": "R5 val_metrics.json",
    }
    timing = gtiming.serialize_g0_timing(
        r5["training_elapsed_sec"], p["diagnostic_elapsed_sec"],
        p["diagnostic_peak_allocated_mb"], p["diagnostic_peak_reserved_mb"])
    timing_probs = gtiming.validate_g0_timing(
        timing, expected={"training_elapsed_sec": r5["training_elapsed_sec"],
                          "diagnostic_elapsed_sec": p["diagnostic_elapsed_sec"],
                          "diagnostic_peak_allocated_mb": p["diagnostic_peak_allocated_mb"],
                          "diagnostic_peak_reserved_mb": p["diagnostic_peak_reserved_mb"]})
    if timing_probs:
        raise RuntimeError("G0 timing serializer/readback mismatch: " + "; ".join(timing_probs))
    return {
        "variant_id": "G0", "seed": seed,
        "mode": "formal", "fixture": False, "test_fixture": False,
        "source": {"R5_archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
                   "P_archive_sha256": paths.P_ARCHIVE_SHA256,
                   "R5_member": ref["r5_task_id"], "P_member": ref["p_task_id"]},
        "raw_validation": raw_val,
        "roles_p0": p["roles_p0"],
        "arrays": p["arrays"], "summary": gsum,
        "canonical_arrays_sha256": p["canonical_arrays_sha256"],
        "timing": timing,
        "g0_reference_check": {
            "R5": {k: v for k, v in r5.items() if k != "val_metrics_obj"},
            "P": {k: v for k, v in p.items() if k != "arrays"},
            "frozen_seed_reference": ref,
        },
        "verified": True,
    }


def all_g0_records(summary=None):
    return {s: unified_g0_record(s, summary) for s in paths.ALL_SEEDS}
