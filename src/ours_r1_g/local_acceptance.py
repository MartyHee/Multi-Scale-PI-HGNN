"""Local G acceptance: small-sample training/resume, mechanisms, synthetic fixtures, scheduler, preflight."""
from __future__ import annotations
import argparse, contextlib, copy, csv, hashlib, importlib.util, io, json, math, os, shutil, subprocess, sys, tempfile, time, types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

# Local acceptance drives deterministic CUDA eval in-process as well as in
# subprocesses; cuBLAS reads this before CUDA initialization in this process.
# Production entrypoints (run_task/diagnostics/server scripts) still enforce
# that it was exported before process start.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from . import paths, config, data as gdata, mechanisms, models as gmodels, metrics as gmetrics
from . import integrity, g0_reference, diagnostics, preflight as gpf, package_results, verify_package
from . import make_tasks, reload_check, training
from src.r2_baseline import data as data_mod
from src.r2_round5 import paths as r5paths

ROOT = paths.MODEL_ROOT
SMOKE = paths.G_OUT / "smoke"
FIXTURE = paths.G_OUT / "fixture"
ACCEPT = paths.G_OUT / "acceptance"


def _sha(p):
    return paths.sha256_file(Path(p))


def _env(device="cpu", extra=None):
    e = dict(os.environ)
    e.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
              "NUMEXPR_NUM_THREADS": "1", "KMP_DUPLICATE_LIB_OK": "TRUE"})
    if str(device).startswith("cuda"):
        e.update({"CUDA_VISIBLE_DEVICES": "0", "OURS_G_PHYSICAL_GPU": "0",
                  "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    else:
        e["CUDA_VISIBLE_DEVICES"] = ""
    if extra:
        e.update(extra)
    return e


def _run(cmd, env=None, timeout=1800):
    p = subprocess.run([sys.executable, "-m", *cmd], cwd=str(ROOT), env=env or _env(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def _check(checks, name, fn):
    try:
        res = fn()
        ok = bool(res.get("ok", True)) if isinstance(res, dict) else bool(res)
        checks[name] = {"ok": ok, **(res if isinstance(res, dict) else {"detail": res})}
    except BaseException as exc:
        import traceback
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1500:]}
    return checks[name]["ok"]


def _expect_reject(fn, must_contain=None):
    try:
        r = fn()
    except BaseException as exc:
        msg = f"{type(exc).__name__}: {exc}"
        ok = True if not must_contain else must_contain.lower() in msg.lower()
        return {"ok": ok, "rejected": True, "reason": msg,
                "expected": must_contain if not ok else None}
    return {"ok": False, "rejected": False, "result": r if isinstance(r, (str, int, float, bool)) else type(r).__name__}


def _snapshot_old():
    files = [paths.ROUND5_ARCHIVE, paths.P_ARCHIVE, paths.T3 / "fields/T3.csv",
             paths.PROCESSED / "data_spec.md", paths.T3 / "stats/train_stats.json"]
    old_roots = [
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix3",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_results_20261231",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix2",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix2_audit",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix1",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix1_audit",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_audit",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_review",
        ROOT.parent / "docs/research_reset_20261209/ours_study1",
    ]
    sums = {}
    for d in old_roots:
        p = d / "SHA256SUMS.txt" if (d / "SHA256SUMS.txt").is_file() else d / "SHA256SUMS"
        if p.is_file():
            sums[str(p)] = _sha(p)
    return {"frozen_files": {str(p): _sha(p) for p in files}, "old_sums": sums}


def _release_equiv_test(device="cpu"):
    """Raw and LF data_spec equivalence using temporary metadata-only copies."""
    tmp = Path(tempfile.mkdtemp(prefix="g_rel_"))
    try:
        raw_src = paths.PROCESSED / "data_spec.md"
        raw_bytes = raw_src.read_bytes()
        lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
        out = {}
        for mode, payload in (("raw", raw_bytes), ("lf", lf_bytes)):
            root = tmp / mode; root.mkdir()
            for name, src in (("dataset_manifest.json", paths.PROCESSED / "dataset_manifest.json"),
                              ("processed_receipt.json", paths.PROCESSED / "processed_receipt.json"),
                              ("v3_loader.py", paths.PROCESSED / "v3_loader.py")):
                shutil.copyfile(src, root / name)
            (root / "T3/stats").mkdir(parents=True)
            shutil.copyfile(paths.T3 / "stats/train_stats.json", root / "T3/stats/train_stats.json")
            shutil.copyfile(paths.T3 / "manifest.json", root / "T3/manifest.json")
            (root / "data_spec.md").write_bytes(payload)
            from src.r2_baseline import paths as r1p
            rel = r1p.check_release_identity(root)
            proof = gdata.validate_release_proof(rel)
            out[mode] = {"mode": rel["data_spec_sha256"]["mode"], "ok": bool(rel["data_spec_sha256"]["ok"]),
                         "proof": proof}
        return {"ok": out["raw"]["mode"] == "raw" and out["lf"]["mode"] == "lf_equivalent_with_frozen_raw"
                     and out["raw"]["ok"] and out["lf"]["ok"], **out}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _synthetic_roles(variant, vm, moments):
    roles = {}
    for role, n in paths.ROLE_COUNTS.items():
        target = float(vm["selection_metric"]) if role == "train" else float(vm["slice_selection"][role])
        def comps(taskn, names, units, scale, nent):
            out = []
            for i, (c, u) in enumerate(zip(names, units)):
                s = float(scale[i])
                g = target
                out.append({
                    "component": c, "unit": u,
                    "graph_equal_norm_mse": g,
                    "graph_equal_phys_rmse": math.sqrt(g) * s,
                    "entity_weighted_norm_mse": g,
                    "entity_weighted_phys_mse": g * s * s,
                    "entity_weighted_phys_mae": 0.5 * math.sqrt(g) * s,
                    "entity_weighted_phys_rmse": math.sqrt(g) * s,
                    "n_entities": int(nent * n), "n_graphs": n,
                })
            return out
        disp_comps = comps("disp", paths.DISP_COMPONENTS, paths.DISP_UNITS,
                           moments["disp_scale"], paths.N_MESH)
        force_comps = comps("force", paths.FORCE_COMPONENTS, paths.FORCE_UNITS,
                            moments["force_scale"], paths.N_BEAM)
        roles[role] = {
            "n_graphs": n, "scheme": "P0",
            "disp": {"components": disp_comps, "selection_component": target,
                     "n_entities": paths.N_MESH * n, "n_graphs": n},
            "force": {"components": force_comps, "selection_component": target,
                      "n_entities": paths.N_BEAM * n, "n_graphs": n},
            "selection_metric": target,
            "original_validation_metric": {
                "disp_selection_component": target,
                "force_selection_component": target,
                "selection_metric": target, "n_graphs": n},
            "units": {"disp": list(paths.DISP_UNITS), "force": list(paths.FORCE_UNITS)},
            "component_meta": {"disp": list(paths.DISP_COMPONENTS), "force": list(paths.FORCE_COMPONENTS)},
        }
    return roles

def _build_synthetic_arrays(base_arrays, variant, truth, factor):
    """Deterministic synthetic P0 increment arrays with valid formula/cosine identity."""
    fields = base_arrays["fields"].astype(str)
    train_designs = base_arrays["train_designs"].astype(str)
    val_designs = base_arrays["val_designs"].astype(str)
    F, D = len(fields), len(val_designs)
    inc = factor * truth
    pred = truth.copy()
    arrs = {
        "fields": fields, "train_designs": train_designs, "val_designs": val_designs,
        "components": np.asarray(paths.COMPONENTS18), "units": np.asarray(paths.UNITS18),
        "train_counts": np.full(F, len(train_designs), dtype=np.int64),
        "val_counts": np.ones((F, D), dtype=np.int64),
        "inc_mse": inc, "truth_change_energy": truth, "pred_change_energy": pred,
        "zero_control": truth.copy(), "inc_formula_a": inc.copy(), "inc_formula_b": inc.copy(),
        "disp_inc_mse": inc[:, :, :6], "force_inc_mse": inc[:, :, 6:],
        "disp_truth_energy": truth[:, :, :6], "force_truth_energy": truth[:, :, 6:],
        "disp_pred_change_energy": pred[:, :, :6], "force_pred_change_energy": pred[:, :, 6:],
        "disp_zero_control": truth[:, :, :6], "force_zero_control": truth[:, :, 6:],
    }
    probs = gmetrics.validate_arrays(arrs, fields=fields, train_designs=train_designs,
                                     val_designs=val_designs)
    if probs:
        raise RuntimeError(f"synthetic arrays invalid: {probs}")
    return arrs


def _synthetic_timing():
    return {
        "elapsed_wall_sec_total": 0.02, "elapsed_wall_sec_this_run": 0.02,
        "elapsed_wall_sec_before_resume": 0.0, "elapsed_wall_sec_after_resume": 0.02,
        "elapsed_sec_epochs_total": 0.01, "elapsed_sec_epochs_before_resume": 0.0,
        "elapsed_sec_epochs_after_resume": 0.01,
        "peak_allocated_mb": None, "peak_reserved_mb": None,
        "peak_allocated_mb_this_run": None, "peak_reserved_mb_this_run": None,
        "measurement_device": "cpu", "measurement_kind": "cpu_no_gpu_peak",
    }


def _write_synthetic_training_run(out_root, task, summary, receipt_bytes, target_by_slice, variant):
    rd = out_root / "runs" / task["task_id"]
    (rd / "checkpoints").mkdir(parents=True, exist_ok=True)
    tid = task["task_id"]; variant = task["variant_id"]; seed = task["seed"]
    resolved = config.resolved_for(variant); c_hash = config.config_hash(variant)
    torch.manual_seed(paths.INITIAL_SEED)
    model = gmodels.build_g_model(variant, resolved)
    rep = gmodels.parameter_report(model)
    val = data_mod.R2Data().val_slices()
    timing = _synthetic_timing()
    identity = {
        "schema": "ours-study1-g-run-identity-v1", "mode": "test_fixture",
        "task_id": tid, "stage": task["stage"], "variant_id": variant,
        "variant_name": paths.VARIANT_META[variant]["variant"], "model": "graphgps",
        "config_id": "C4", "config_sha256": c_hash,
        "base_config_sha256": paths.G0_CONFIG_SHA256, "seed": seed,
        "run_dir": rd.resolve().as_posix(),
        "dataset_manifest_sha256": paths.EXPECTED_DATA["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED_DATA["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED_DATA["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED_DATA["loader_sha256"],
        "train_sample_list_sha256": paths.ROLE_SAMPLE_LIST_SHA256["train"],
        "train_sample_count": 4655,
        "val_sample_list_sha256": {r: paths.ROLE_SAMPLE_LIST_SHA256[r] for r in paths.VAL_ROLES},
        "val_sample_counts": paths.VAL_COUNTS,
        "caps": {"max_train_samples": None, "max_val_samples": None, "max_train_batches": None},
        "code_sha256": paths.code_identity(), "fixture": True,
        "physical_gpu_visible": "0", "physical_gpu_declared": "0",
    }
    selection = float(np.mean([target_by_slice[r] for r in paths.VAL_ROLES]))
    best_path = rd / "checkpoints/best.pt"; last_path = rd / "checkpoints/last.pt"
    torch.save({"model_state": model.state_dict(), "identity": identity, "epoch": 0,
                "best_val": selection, "slice_selection": target_by_slice}, best_path)
    torch.save({"model_state": model.state_dict(), "optimizer_state": {},
                "identity": identity, "epoch": 0, "next_epoch": 1, "best_val": selection,
                "best_epoch": 0, "no_improve": 0, "rng": {}}, last_path)
    std = data_mod.R2Data().train_std()
    arrays = {"roles": np.asarray(paths.VAL_ROLES)}
    slices = {}
    for role in paths.VAL_ROLES:
        ds = val[role].dataset; n = len(ds)
        ids = list(ds.sample_ids)
        target = float(target_by_slice[role])
        arrays[f"{role}_sample_ids"] = np.asarray(ids)
        arrays[f"{role}_n_nodes"] = np.full(n, ds.n_nodes, dtype=np.int64)
        arrays[f"{role}_n_beams"] = np.full(n, ds.n_beams, dtype=np.int64)
        arrays[f"{role}_disp_abs_sum"] = np.zeros((n, 6))
        arrays[f"{role}_force_abs_sum"] = np.zeros((n, 12))
        arrays[f"{role}_disp_sq_sum"] = np.tile(target * ds.n_nodes * std["y_disp"] ** 2, (n, 1))
        arrays[f"{role}_force_sq_sum"] = np.tile(target * ds.n_beams * std["y_force"] ** 2, (n, 1))
        slices[role] = {"n_samples": n,
                        "metrics": {"disp": {"selection_component": target, "n_graphs": n},
                                    "force": {"selection_component": target, "n_graphs": n}}}
    ev_path = rd / "val_errors.npz"; np.savez_compressed(ev_path, **arrays)
    rec = data_mod.recompute_selection_from_evidence(ev_path, std)
    log_rows = [[0, 0.1, target_by_slice["val_design"], target_by_slice["val_load"],
                 target_by_slice["val_joint"], selection, selection, 1, 0, 0.1, 0.01]]
    with (rd / "train_log.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(training.TRAIN_LOG_HEADER); w.writerows(log_rows)
    reload_details = {"schema": "ours-study1-g-reload-check-v1", "variant_id": variant,
                      "sample_ids": [], "n_graphs": 0, "rtol": 1e-4, "atol": 1e-5,
                      "rounds": 2, "devices": {"cpu": {"passed": True}}, "overall_passed": True}
    vm = {
        "schema": paths.SCHEMA_VAL_METRICS, "variant_id": variant,
        "variant": paths.VARIANT_META[variant]["variant"], "model": "graphgps",
        "config_id": "C4", "seed": seed, "config_sha256": c_hash,
        "selection_metric": selection, "slice_selection": {r: float(target_by_slice[r]) for r in paths.VAL_ROLES},
        "slices": slices, "recomputed_from_sums": rec, "recompute_abs_diff": 0.0,
        "component_meta": data_mod.R2Data().component_meta(),
        "reload_ok": True, "reload_details": reload_details, "reload_error": None,
        "best_epoch": 0, "n_params": rep["registered_parameter_elements"], "param_report": rep,
        "frozen_params_unchanged": True, "device": "cpu",
        "deterministic_eval": {"device": "cpu", "deterministic_algorithms": True, "warn_only": False},
        **timing,
    }
    paths.write_json_atomic(rd / "val_metrics.json", vm)
    man = {
        "schema": paths.SCHEMA_TRAIN_RUN, "status": "COMPLETE", "identity": identity,
        "variant_id": variant, "mode": "test_fixture", "fixture": True,
        "resolved_config": resolved, "base_config_sha256": paths.G0_CONFIG_SHA256,
        "n_params": rep["registered_parameter_elements"], "param_report": rep,
        "device_info": {"device": "cpu", "torch": torch.__version__, "cuda_available": False},
        "started_utc": "2026-12-31T00:00:00Z", "finished_utc": "2026-12-31T00:00:01Z",
        "best_epoch": 0, "eval_selection": selection,
        "slice_selection": vm["slice_selection"], "epochs_completed": 1, "resumed": None,
        "recompute_abs_diff": 0.0, "reload_ok": True, "reload_details": reload_details,
        "reload_error": None, "frozen_params_unchanged": True,
        "checkpoint_sha256": {"best": _sha(best_path), "last": _sha(last_path)},
        "train_log_sha256": _sha(rd / "train_log.csv"),
        "val_metrics_sha256": _sha(rd / "val_metrics.json"),
        "val_evidence_sha256": _sha(ev_path),
        **timing,
    }
    paths.write_json_atomic(rd / "run_manifest.json", man)
    (rd / "task.json").write_bytes((paths.TASK_DIR / f"{tid}.json").read_bytes())
    (rd / "preflight_receipt.json").write_bytes(receipt_bytes)
    paths.write_json_atomic(rd / paths.TEST_FIXTURE_MARKER, {
        "schema": "ours-study1-g-test-fixture-v1", "fixture": True, "synthetic": True,
        "smoke": False, "task_id": tid,
        "note": "Explicit synthetic G training fixture; not model inference or formal results."})
    arts = {fn: {"sha256": _sha(rd / fn), "bytes": (rd / fn).stat().st_size}
            for fn in integrity.TRAIN_ARTIFACTS}
    paths.write_json_atomic(rd / "artifacts.json", {
        "schema": "ours-study1-g-artifacts-v1", "task_id": tid, "variant_id": variant,
        "mode": "test_fixture", "fixture": True, "test_fixture": True,
        "code_identity_sha256": paths.code_identity_sha(), "artifacts": arts})
    tc = {
        "schema": "ours-study1-g-task-complete-v1", "status": "COMPLETE",
        "task_id": tid, "variant_id": variant, "seed": seed, "mode": "test_fixture",
        "fixture": True, "test_fixture": True, "config_sha256": c_hash, "best_epoch": 0,
        "selection_metric": selection, "n_params": rep["registered_parameter_elements"],
        "checkpoint_best_sha256": _sha(best_path), "checkpoint_last_sha256": _sha(last_path),
        "run_manifest_sha256": _sha(rd / "run_manifest.json"),
        "val_metrics_sha256": _sha(rd / "val_metrics.json"),
        "val_evidence_sha256": _sha(ev_path), "train_log_sha256": _sha(rd / "train_log.csv"),
        "task_file_sha256": _sha(rd / "task.json"),
        "preflight_receipt_sha256": _sha(rd / "preflight_receipt.json"),
        "code_identity_sha256": paths.code_identity_sha(),
        "artifacts": {**arts, "artifacts.json": {"sha256": _sha(rd / "artifacts.json"),
                                                 "bytes": (rd / "artifacts.json").stat().st_size}},
        "finished_utc": "2026-12-31T00:00:01Z",
    }
    paths.write_json_atomic(rd / "TASK_COMPLETE.json", tc)
    return rd, vm


def _write_synthetic_diagnostic(out_root, task, tr_dir, vm, arrays, summary, receipt_bytes, summary_data):
    tid = task["task_id"]; variant = task["variant_id"]; seed = task["seed"]
    di = out_root / "diagnostics" / tid; di.mkdir(parents=True, exist_ok=True)
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    paths.write_json_atomic(di / "increment_summary.json", summary)
    np.savez_compressed(di / "increment_graph_metrics.npz", **arrays)
    raw_target = float(vm["selection_metric"])
    roles = _synthetic_roles(variant, vm, moments)
    lines = ["role,scheme,task,component,unit,graph_equal_norm_mse,"
             "entity_weighted_phys_mae,entity_weighted_phys_rmse,n_entities,n_graphs"]
    for role in paths.ALL_ROLES:
        for taskn in ("disp", "force"):
            for c in roles[role][taskn]["components"]:
                lines.append(f"{role},P0,{taskn},{c['component']},{c['unit']},"
                             f"{c['graph_equal_norm_mse']:.17g},"
                             f"{c['entity_weighted_phys_mae']:.17g},"
                             f"{c['entity_weighted_phys_rmse']:.17g},"
                             f"{c['n_entities']},{c['n_graphs']}")
    (di / "physical_metrics.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows = gmetrics.flatten_summary_rows(summary, variant, seed)
    with (di / "design_increment_components.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    plan = gdata.formal_plan(summary_data)
    sample_order = {}
    for role in paths.ALL_ROLES:
        if role == "train":
            entries = gdata.build_role_plan("train", plan["fields"], plan["train_designs"])
        elif role == "val_design":
            entries = gdata.build_role_plan("val_design", plan["fields"], plan["val_design_designs"])
        elif role == "val_load":
            entries = gdata.build_role_plan("val_load", plan["val_load_fields"], plan["val_load_designs"])
        else:
            entries = gdata.build_role_plan("val_joint", plan["val_joint_fields"], plan["val_joint_designs"])
        ids = [str(e["sample_id"]) for e in entries]
        sample_order[role] = {"n": len(ids), "unique": True,
                              "sample_ids_sha256": hashlib.sha256(
                                  json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()}
    cmp_probs, cmp_info = integrity.validate_original_validation_comparison(roles, vm)
    if cmp_probs:
        raise RuntimeError(f"synthetic diagnostic original comparison invalid: {cmp_probs[:3]}")
    rep = {
        "schema": paths.SCHEMA_DIAGNOSTIC, "ok": True, "variant_id": variant,
        "variant": paths.VARIANT_META[variant]["variant"], "seed": seed, "task_id": tid,
        "mode": "test_fixture", "smoke": False, "fixture": True, "test_fixture": True,
        "code_identity_sha256": paths.code_identity_sha(),
        "config_sha256": config.config_hash(variant), "base_config_sha256": paths.G0_CONFIG_SHA256,
        "training_run_manifest_sha256": _sha(tr_dir / "run_manifest.json"),
        "training_val_metrics_sha256": _sha(tr_dir / "val_metrics.json"),
        "checkpoint_best_sha256": _sha(tr_dir / "checkpoints/best.pt"),
        "training_best_epoch": int(vm["best_epoch"]),
        "training_selection_metric": float(vm["selection_metric"]),
        "plan": plan,
        "dataset_info": {r: {"n_selected": n, "dataset_n": n} for r, n in paths.ROLE_COUNTS.items()},
        "sample_order": sample_order, "n_graphs_processed": 5832,
        "elapsed_sec": 0.01, "elapsed_sec_evaluation": 0.01, "elapsed_sec_total": 0.02,
        "peak_allocated_mb": None, "peak_reserved_mb": None,
        "measurement_device": "cpu", "measurement_kind": "cpu_no_gpu_peak", "device": "cpu",
        "deterministic_eval": {"device": "cpu", "deterministic_algorithms": True, "warn_only": False},
        "roles": roles, "original_validation_comparison": cmp_info,
        "increment": summary,
        "increment_summary_sha256": _sha(di / "increment_summary.json"),
        "increment_npz_sha256": _sha(di / "increment_graph_metrics.npz"),
        "physical_metrics_sha256": _sha(di / "physical_metrics.csv"),
        "design_components_sha256": _sha(di / "design_increment_components.csv"),
        "design_components_rows": len(rows),
        "units": {"disp": list(paths.DISP_UNITS), "force": list(paths.FORCE_UNITS),
                  "components18": list(paths.COMPONENTS18), "units18": list(paths.UNITS18)},
        "memory_note": "synthetic test fixture; no inference", "torch": torch.__version__,
    }
    paths.write_json_atomic(di / "diagnostic_report.json", rep)
    (di / "task.json").write_bytes((paths.TASK_DIR / f"{tid}.json").read_bytes())
    (di / "preflight_receipt.json").write_bytes(receipt_bytes)
    paths.write_json_atomic(di / paths.TEST_FIXTURE_MARKER, {
        "schema": "ours-study1-g-test-fixture-v1", "fixture": True, "synthetic": True,
        "smoke": False, "task_id": tid,
        "note": "Explicit synthetic G diagnostic fixture; not model inference or formal results."})
    arts = {fn: {"sha256": _sha(di / fn), "bytes": (di / fn).stat().st_size}
            for fn in integrity.DIAG_ARTIFACTS}
    paths.write_json_atomic(di / "artifacts.json", {
        "schema": "ours-study1-g-artifacts-v1", "task_id": tid, "variant_id": variant,
        "mode": "test_fixture", "fixture": True, "test_fixture": True,
        "code_identity_sha256": paths.code_identity_sha(), "artifacts": arts})
    dc = {
        "schema": "ours-study1-g-diagnostic-complete-v1", "status": "COMPLETE",
        "task_id": tid, "variant_id": variant, "seed": seed, "mode": "test_fixture",
        "fixture": True, "test_fixture": True, "config_sha256": config.config_hash(variant),
        "training_run_manifest_sha256": _sha(tr_dir / "run_manifest.json"),
        "training_val_metrics_sha256": _sha(tr_dir / "val_metrics.json"),
        "checkpoint_best_sha256": _sha(tr_dir / "checkpoints/best.pt"),
        "task_file_sha256": _sha(di / "task.json"),
        "preflight_receipt_sha256": _sha(di / "preflight_receipt.json"),
        "code_identity_sha256": paths.code_identity_sha(),
        "artifacts": {**arts, "artifacts.json": {"sha256": _sha(di / "artifacts.json"),
                                                 "bytes": (di / "artifacts.json").stat().st_size}},
        "finished_utc": "2026-12-31T00:00:01Z",
    }
    paths.write_json_atomic(di / integrity.DIAG_COMPLETE, dc)
    return di

def core_checks():
    checks = {}
    state = {}
    def env_info():
        import torch_geometric, scipy
        return {"ok": True, "python": sys.version.split()[0], "torch": torch.__version__,
                "torch_cuda": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
                "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "torch_geometric": torch_geometric.__version__, "numpy": np.__version__,
                "scipy": scipy.__version__, "platform": sys.platform}
    _check(checks, "actual_environment", env_info)
    def data_check():
        s = gdata.validate_data(); state["summary"] = s
        return {"ok": bool(s["g_subset_124"]["ok"] and s["g_subset_124"]["n_total_files"] == 124 and
                           s["g_subset_124"]["t3_csv_raw_bytes_preserved"]),
                "subset": s["g_subset_124"], "data_spec_mode": s["g_data_spec_release"]["mode"],
                "portable_sha256": s["portable_data_identity_sha256"],
                "g_data_identity_sha256": s["g_data_identity_sha256"],
                "roles": {r: s["roles"][r]["n"] for r in s["roles"]}}
    _check(checks, "data_124_and_release_identity", data_check)
    _check(checks, "release_raw_lf_equivalence_temp", lambda: _release_equiv_test())
    def ref_check():
        r5 = g0_reference.verify_r5_reference()
        p = g0_reference.verify_p_package()
        state["g0_arrays"] = p["arrays"]
        summary = state.get("summary") or gdata.validate_data()
        unified = g0_reference.unified_g0_record(summary)
        gsum = unified["summary"]
        ok = bool(abs(gsum["overall"]["selection_metric_inc_norm_mse"] - paths.G0_P0_RECORD["inc_equal"]) <= 1e-12 and
                  unified.get("verified") is True)
        return {"ok": ok, "r5": {k: v for k, v in r5.items() if k != "val_errors_recompute"},
                "p": {k: v for k, v in p.items() if k != "arrays"},
                "g0_reference": paths.G0_P0_RECORD,
                "unified_summary_overall": {"inc_disp": gsum["overall"]["disp"]["mean_inc_norm_mse"],
                                            "inc_force": gsum["overall"]["force"]["mean_inc_norm_mse"],
                                            "inc_equal": gsum["overall"]["selection_metric_inc_norm_mse"]}}
    _check(checks, "g0_frozen_archives_reference_values", ref_check)
    def config_task_check():
        cfg = {v: config.config_hash(v) for v in paths.ALL_VARIANTS}
        batch = paths.read_json(paths.BATCH_PATH)
        exp = make_tasks.initial_batch()
        files = sorted(p.name for p in paths.TASK_DIR.glob("*.json"))
        exp_files = sorted(f"{t['task_id']}.json" for t in exp["tasks"])
        reserved = [f for f in files if any(f"_{s}" in f for s in paths.RESERVED_SEEDS)]
        ok = (batch == exp and files == exp_files and not reserved and
              all(config.validate_formal_config(v)["config_hash"] == cfg[v] for v in paths.TRAIN_VARIANTS) and
              cfg["G0"] == paths.G0_CONFIG_SHA256)
        return {"ok": bool(ok), "config_hashes": cfg, "task_ids": [t["task_id"] for t in exp["tasks"]],
                "task_files": files, "reserved_seed_tasks_generated": bool(reserved),
                "allowed_physical_gpus": exp["allowed_physical_gpus"]}
    _check(checks, "config_and_task_matrix_initial_queue", config_task_check)
    def mech():
        r = mechanisms.mechanism_checks(device="cpu")
        state["mechanism"] = r
        return r
    _check(checks, "initialization_and_mechanism_positives_negatives", mech)
    def param_table():
        out = {}
        import torch as _t
        for v in paths.ALL_VARIANTS:
            with _t.no_grad():
                _t.manual_seed(paths.INITIAL_SEED)
                m = gmodels.build_g_model(v, config.resolved_for(v))
                rep = gmodels.parameter_report(m)
            out[v] = rep
        ok = (out["G0"]["registered_parameter_elements"] == paths.G0_N_PARAMS and
              out["G1"]["registered_parameter_elements"] == paths.G0_N_PARAMS and
              out["G1"]["frozen_parameter_elements"] == 1152 and
              out["G2"]["registered_parameter_elements"] == paths.G0_N_PARAMS and
              out["G3"]["registered_parameter_elements"] < paths.G0_N_PARAMS and not out["G3"]["buffer_names"])
        return {"ok": bool(ok), "variants": out}
    _check(checks, "parameter_counts_and_frozen_branch_inventory", param_table)
    def scripts_syntax():
        scripts = sorted((ROOT / "server_ops/ours_r1_g").glob("*.sh"))
        if len(scripts) < 8:
            raise RuntimeError("missing server_ops/ours_r1_g shell scripts")
        out = {}
        bash_bin = shutil.which("bash") or "bash"
        for p in scripts:
            r = subprocess.run([bash_bin, "-n", str(p)], capture_output=True)
            err = (r.stderr or b"").decode("utf-8", errors="replace")[-200:]
            out[p.name] = {"rc": r.returncode, "stderr": err}
        return {"ok": all(v["rc"] == 0 for v in out.values()), "scripts": out}
    _check(checks, "server_scripts_bash_syntax", scripts_syntax)
    return checks, state


def cost_checks(device="cpu"):
    checks = {}
    def cost():
        torch.manual_seed(paths.INITIAL_SEED)
        ds = data_mod.R2Data().train().dataset
        idx = list(range(8))
        trainable_stats = {}
        for v in paths.ALL_VARIANTS:
            resolved = config.resolved_for(v)
            torch.manual_seed(paths.INITIAL_SEED)
            model = gmodels.build_g_model(v, resolved).to(device)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.Adam(trainable, lr=float(resolved["lr"]), weight_decay=1e-5)
            model.train(); opt.zero_grad(set_to_none=True)
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            subchunks = [idx[i:i + 2] for i in range(0, len(idx), 2)]
            loss_val = 0.0
            for sub in subchunks:
                batch = data_mod.R2Data.batch(ds, sub, device=device)[0]
                pd, pf = model(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                (loss * (len(sub) / len(idx))).backward()
                loss_val += float(loss.detach()) * (len(sub) / len(idx))
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 5.0))
            opt.step()
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
                peak_alloc = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                peak_res = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
            else:
                peak_alloc = peak_res = None
            dt = time.time() - t0
            rep = gmodels.parameter_report(model)
            trainable_stats[v] = {
                "variant_id": v, "device": str(device), "n_graphs": 8,
                "effective_batch_size": 8, "micro_batch_size": 2, "micro_steps": 4,
                "step_sec_including_batching": round(dt, 4),
                "peak_allocated_mb": peak_alloc, "peak_reserved_mb": peak_res,
                "loss": float(loss_val), "grad_norm": gnorm,
                "registered_parameter_elements": rep["registered_parameter_elements"],
                "trainable_parameter_elements": rep["trainable_parameter_elements"],
                "frozen_parameter_elements": rep["frozen_parameter_elements"],
            }
            del model, opt, pd, pf, batch
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        ok = all(math.isfinite(v["loss"]) and math.isfinite(v["grad_norm"]) and v["step_sec_including_batching"] > 0
                 for v in trainable_stats.values())
        return {"ok": bool(ok), "note": "single effective-batch (8 graphs) local probe on actual local device; NOT server 4090 measurement",
                "variants": trainable_stats}
    _check(checks, "parameter_memory_time_effective_batch_probe", cost)
    def invariants():
        ds = data_mod.R2Data().train().dataset
        out = {}
        def md(a, b):
            return float((a - b).abs().max()) if a.numel() else 0.0
        for v in paths.ALL_VARIANTS:
            resolved = config.resolved_for(v)
            torch.manual_seed(paths.INITIAL_SEED)
            model = gmodels.build_g_model(v, resolved).to(device)
            model.eval()
            before = mechanisms.state_checksum(model)
            with torch.no_grad():
                b0 = data_mod.R2Data.batch(ds, [0], device=device)[0]
                b1 = data_mod.R2Data.batch(ds, [1], device=device)[0]
                b01 = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
                b10 = data_mod.R2Data.batch(ds, [1, 0], device=device)[0]
                d0, f0 = model(b0)
                d1, f1 = model(b1)
                d01, f01 = model(b01)
                dr, fr = model(b10)
                d01b, f01b = model(b01)
                gm = b01["mesh_node"].batch; ge = b01["beam_element"].batch
                rm = b10["mesh_node"].batch; re_ = b10["beam_element"].batch
                iso = max(md(d01[gm == 0], d0), md(f01[ge == 0], f0),
                          md(d01[gm == 1], d1), md(f01[ge == 1], f1))
                swp = max(md(dr[rm == 0], d1), md(fr[re_ == 0], f1),
                          md(dr[rm == 1], d0), md(fr[re_ == 1], f0))
                rep = max(md(d01b, d01), md(f01b, f01))
                tail = max(md(d1, d01[gm == 1]), md(f1, f01[ge == 1]))
            after = mechanisms.state_checksum(model)
            finite = bool(torch.isfinite(d01).all() and torch.isfinite(f01).all())
            ok_v = (iso < 1e-5 and swp < 1e-5 and rep < 1e-5 and tail < 1e-5 and
                    before == after and finite)
            out[v] = {"ok": bool(ok_v), "isolation_max_abs_diff": iso,
                      "order_swap_max_abs_diff": swp, "repeat_determinism_max_abs_diff": rep,
                      "tail_single_vs_batch_max_abs_diff": tail,
                      "state_params_buffers_unchanged": before == after,
                      "single_disp_shape": list(d0.shape), "single_force_shape": list(f0.shape),
                      "batch_disp_shape": list(d01.shape), "batch_force_shape": list(f01.shape),
                      "state_checksum_before": before, "state_checksum_after": after}
            del model, b0, b1, b01, b10, d0, f0, d1, f1, d01, f01, dr, fr, d01b, f01b
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
        return {"ok": all(r["ok"] for r in out.values()),
                "note": "validation-mode graph isolation, order swap, tail batch, repeat determinism, params/buffers unchanged",
                "device": str(device), "variants": out}
    _check(checks, "validation_mode_graph_isolation_order_tail_determinism_state_buffers", invariants)
    return checks


def train_smoke_checks(device="cpu", state=None):
    checks = {}
    state = state if state is not None else {}
    out_root = SMOKE / "training"
    def smoke():
        if out_root.exists():
            shutil.rmtree(out_root)
        env = _env(device)
        res = {}
        ok = True
        ds = data_mod.R2Data().val_slices()
        std = data_mod.R2Data().train_std()
        for v in paths.TRAIN_VARIANTS:
            cmd = ["src.ours_r1_g.train_model", "--smoke", "--variant", v, "--seed", "20261117",
                   "--epochs", "1", "--max-train-samples", "4", "--max-val-samples", "1",
                   "--max-train-batches", "1", "--device", device, "--out-root", str(out_root)]
            rc, out, err = _run(cmd, env=env, timeout=900)
            rd = out_root / "smoke" / f"{v}_s20261117"
            man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
            vm = paths.read_json(rd / "val_metrics.json") if (rd / "val_metrics.json").is_file() else {}
            rows = list(csv.DictReader((rd / "train_log.csv").open(encoding="utf-8"))) if (rd / "train_log.csv").is_file() else []
            ck = torch.load(rd / "checkpoints/best.pt", map_location="cpu", weights_only=False) if (rd / "checkpoints/best.pt").is_file() else {}
            rec = None; rec_diff = None
            if (rd / "val_errors.npz").is_file():
                rec = data_mod.recompute_selection_from_evidence(rd / "val_errors.npz", std)
                rec_diff = abs(float(rec["selection"]) - float(vm.get("selection_metric", float("nan"))))
            rep = vm.get("param_report", {})
            state_keys = list(ck.get("model_state", {}).keys())
            good = (rc == 0 and man.get("status") == "COMPLETE" and man.get("identity", {}).get("variant_id") == v and
                    man.get("identity", {}).get("mode") == "smoke" and vm.get("reload_ok") is True and
                    math.isfinite(float(vm.get("selection_metric", float("nan")))) and rec_diff is not None and
                    rec_diff < 1e-9 and len(rows) == 1 and man.get("frozen_params_unchanged") is True and
                    rep.get("variant") == v)
            if v == "G1":
                good = good and "rwse_proj.weight" in rep.get("frozen_parameter_names", [])
            if v == "G3":
                good = good and not any(".attn." in k or ".norm2." in k for k in state_keys)
            res[v] = {"ok": bool(good), "rc": rc, "status": man.get("status"),
                      "selection": vm.get("selection_metric"), "best_epoch": man.get("best_epoch"),
                      "recompute_abs_diff": rec_diff, "reload_ok": vm.get("reload_ok"),
                      "reload_devices": {k: v2.get("passed") for k, v2 in (vm.get("reload_details") or {}).get("devices", {}).items()},
                      "frozen_params_unchanged": man.get("frozen_params_unchanged"),
                      "param_report": rep, "stderr": err[-300:]}
            ok = ok and good
            if v == "G1": state["g1_smoke_run"] = str(rd)
        return {"ok": bool(ok), "note": "tiny smoke runs only (4 train graphs, 1 batch, 1 epoch); not formal training",
                "variants": res}
    _check(checks, "real_training_smoke_three_variants", smoke)
    return checks


def resume_checks(device="cpu"):
    checks = {}
    def resume():
        out_root = SMOKE / "resume"
        if out_root.exists():
            shutil.rmtree(out_root)
        env = _env(device)
        run_dir = out_root / "smoke" / "G1_s20261117"
        base = ["src.ours_r1_g.train_model", "--smoke", "--variant", "G1", "--seed", "20261117",
                "--epochs", "20", "--max-train-samples", "8", "--max-val-samples", "1",
                "--max-train-batches", "1", "--device", device, "--out-root", str(out_root)]
        proc = subprocess.Popen([sys.executable, "-m", *base], cwd=str(ROOT), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        mp = run_dir / "run_manifest.json"; killed = None; t0 = time.time()
        while time.time() - t0 < 600:
            if mp.is_file():
                try:
                    mm = paths.read_json(mp); rec = mm.get("recovery") or {}
                    if mm.get("status") == "RUNNING" and int(rec.get("epoch", -1)) >= 0:
                        killed = rec.get("epoch"); proc.kill(); break
                except Exception:
                    pass
            if proc.poll() is not None:
                break
            time.sleep(0.005)
        if proc.poll() is None:
            proc.kill()
        try:
            proc.communicate(timeout=30)
        except Exception:
            pass
        after_kill = paths.read_json(mp) if mp.is_file() else {}
        rc, out, err = _run(base + ["--resume", str(run_dir / "checkpoints/last.pt")], env=env)
        man = paths.read_json(mp) if mp.is_file() else {}
        rows = list(csv.DictReader((run_dir / "train_log.csv").open(encoding="utf-8"))) if (run_dir / "train_log.csv").is_file() else []
        epochs = [int(r["epoch"]) for r in rows]
        recdirs = sorted(p.name for p in (run_dir / "recovery").glob("epoch_*")) if (run_dir / "recovery").is_dir() else []
        ck = torch.load(run_dir / "checkpoints/last.pt", map_location="cpu", weights_only=False) if (run_dir / "checkpoints/last.pt").is_file() else {}
        vals = [float(r["val_selection"]) for r in rows]
        first_best = min(range(len(vals)), key=lambda i: (vals[i], i)) if vals else -1
        early_ok = (len(epochs) == 20) or (len(epochs) < 20 and rows and int(rows[-1]["no_improve"]) >= 15)
        ok = (rc == 0 and man.get("status") == "COMPLETE" and epochs == list(range(len(epochs))) and
              1 <= len(epochs) <= 20 and early_ok and bool(vals) and man.get("best_epoch") == first_best and
              int(man.get("epochs_completed", -1)) == len(epochs) and after_kill.get("status") != "COMPLETE" and
              len(recdirs) <= 2 and isinstance(ck.get("optimizer_state"), dict) and "rng" in ck and
              man.get("frozen_params_unchanged") is True)
        outd = {"ok": bool(ok), "killed_at": killed, "after_kill_status": after_kill.get("status"),
                "rc": rc, "status": man.get("status"), "epochs": epochs,
                "best_epoch": man.get("best_epoch"), "first_lowest_epoch": first_best,
                "last_no_improve": int(rows[-1]["no_improve"]) if rows else None,
                "early_stop_or_20_ok": bool(early_ok),
                "continuous_log_ok": epochs == list(range(len(epochs))),
                "optimizer_state_present": isinstance(ck.get("optimizer_state"), dict),
                "rng_present": "rng" in ck, "recovery_remaining": recdirs,
                "resumed": man.get("resumed"), "stderr": err[-300:]}
        # wrong identity resume rejected and files unchanged
        tmp = SMOKE / "resume_wrong"
        if tmp.exists():
            shutil.rmtree(tmp)
        cd = tmp / "run"; shutil.copytree(run_dir, cd)
        m = paths.read_json(cd / "run_manifest.json"); m["identity"]["seed"] = 20261118
        paths.write_json_atomic(cd / "run_manifest.json", m)
        files = [cd / "run_manifest.json", cd / "train_log.csv", cd / "checkpoints/best.pt", cd / "checkpoints/last.pt"]
        before = {str(p): _sha(p) for p in files}
        rc_w, _, _ = _run(base + ["--resume", str(cd / "checkpoints/last.pt")], env=env)
        wrong_ok = rc_w != 0 and before == {str(p): _sha(p) for p in files}
        # completed run resume rejected
        tmp2 = SMOKE / "resume_completed"
        if tmp2.exists():
            shutil.rmtree(tmp2)
        cd2 = tmp2 / "run"; shutil.copytree(run_dir, cd2)
        rc_c, _, _ = _run(base + ["--resume", str(cd2 / "checkpoints/last.pt")], env=env)
        # train_model formal without run_task rejected
        rc_f, _, err_f = _run(["src.ours_r1_g.train_model", "--variant", "G1", "--seed", "20261117",
                               "--device", "cpu", "--out-root", str(SMOKE / "should_not_formal")], env=env)
        outd["wrong_resume_identity_rejected_files_unchanged"] = bool(wrong_ok)
        outd["completed_resume_rejected"] = bool(rc_c != 0)
        outd["formal_train_model_without_run_task_rejected"] = bool(rc_f != 0 and "run_task" in err_f)
        outd["ok"] = bool(outd["ok"] and wrong_ok and rc_c != 0 and rc_f != 0 and "run_task" in err_f)
        return outd
    _check(checks, "real_process_kill_resume_20_epochs_and_guards", resume)
    return checks


def diagnostic_smoke_check(device="cpu", state=None):
    checks = {}
    state = state if state is not None else {}
    def diag():
        tr = state.get("g1_smoke_run") or (SMOKE / "training/smoke/G1_s20261117")
        if not Path(tr).is_dir():
            return {"ok": False, "error": "missing G1 smoke run from train_smoke section"}
        summary = state.get("summary") or gdata.validate_data()
        outd = SMOKE / "diag_smoke" / "G1"
        if outd.exists():
            shutil.rmtree(outd)
        rep = diagnostics.run_diagnostic("G1", tr, outd, device, summary, smoke=True)
        z = dict(np.load(outd / "increment_graph_metrics.npz", allow_pickle=False))
        probs = gmetrics.validate_arrays(z, fields=rep["plan"]["fields"],
                                         train_designs=rep["plan"]["train_designs"],
                                         val_designs=rep["plan"]["val_design_designs"])
        rows = list(csv.DictReader((outd / "physical_metrics.csv").open(encoding="utf-8")))
        drows = list(csv.DictReader((outd / "design_increment_components.csv").open(encoding="utf-8")))
        scopes = 1 + len(rep["increment"]["by_design"]) + len(rep["increment"]["by_load_group"]) + len(rep["increment"]["by_load_family"])
        ok = (not probs and rep["mode"] == "smoke" and rep["n_graphs_processed"] == 15 and
              set(rep["roles"]) == set(paths.ALL_ROLES) and len(rows) == 72 and
              len(drows) == scopes * 18 and rep["original_validation_comparison"].get("skipped"))
        return {"ok": bool(ok), "mode": rep["mode"], "n_graphs": rep["n_graphs_processed"],
                "roles_n": {r: rep["roles"][r]["n_graphs"] for r in paths.ALL_ROLES},
                "arrays_problems": probs[:5], "physical_rows": len(rows),
                "design_rows": len(drows), "expected_design_rows": scopes * 18,
                "increment_overall": rep["increment"]["overall"]["selection_metric_inc_norm_mse"],
                "note": "tiny smoke diagnostic on 15 graphs, not formal full diagnostic"}
    _check(checks, "smoke_diagnostic_pipeline_small_plan", diag)
    return checks


def formal_entry_checks(state, device="cpu"):
    checks = {}
    def entry():
        from . import run_task as rt
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "missing fresh preflight receipt"}
        recp = Path(recp)
        base = FIXTURE / "entry_probe"
        if base.exists():
            shutil.rmtree(base)
        base.mkdir(parents=True)
        res = {}
        # fixture task flag rejected
        t = make_tasks.initial_tasks()[0]
        bad = copy.deepcopy(t); bad["fixture"] = True
        bp = base / "fixture_task.json"; paths.write_json_atomic(bp, bad)
        res["fixture_task_rejected"] = _expect_reject(
            lambda: rt.main(["--task-file", str(bp), "--out-root", str(base / "out_fix"),
                             "--device", "cuda:0", "--preflight-receipt", str(recp)]),
            "formal entry rejects fixture/smoke")
        # missing receipt rejected
        tp = base / "G1_task.json"; paths.write_json_atomic(tp, t)
        res["missing_receipt_rejected"] = _expect_reject(
            lambda: rt.main(["--task-file", str(tp), "--out-root", str(base / "out_missing"),
                             "--device", "cuda:0"]), "missing preflight receipt")
        # wrong task mapping: G2 task id with G1 content rejected
        wrong = copy.deepcopy(t); wrong["task_id"] = paths.TASK_IDS["G2"]
        wp = base / "wrong_task.json"; paths.write_json_atomic(wp, wrong)
        res["wrong_task_mapping_rejected"] = _expect_reject(
            lambda: rt.main(["--task-file", str(wp), "--out-root", str(base / "out_wrong"),
                             "--device", "cuda:0", "--preflight-receipt", str(recp)]),
            "task validation failed")
        # corrupted/self-check-failed receipt copy rejected
        rec = paths.read_json(recp); rec2 = copy.deepcopy(rec); rec2["self_validation"]["result"] = "FAIL"
        badrec = base / "bad_receipt.json"; paths.write_json_atomic(badrec, rec2)
        res["bad_receipt_rejected"] = _expect_reject(
            lambda: rt.main(["--task-file", str(tp), "--out-root", str(base / "out_badrec"),
                             "--device", "cuda:0", "--preflight-receipt", str(badrec)]),
            "preflight receipt rejected")
        # unauthorized physical GPU (visible 8 > allowed 0-7) rejected before training
        def bad_gpu_call():
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "8", "OURS_G_PHYSICAL_GPU": "8",
                                         "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, clear=False):
                return rt.main(["--task-file", str(tp), "--out-root", str(base / "out_gpu"),
                                "--device", "cuda:0", "--preflight-receipt", str(recp)])
        res["unauthorized_gpu_rejected"] = _expect_reject(bad_gpu_call, "physical GPU outside allowed 0-7")
        # no formal dirs created by rejected entry attempts
        no_dirs = not any((base / n).exists() for n in ("out_fix", "out_missing", "out_wrong", "out_badrec", "out_gpu"))
        ok = bool(all(v.get("ok") for v in res.values()) and no_dirs)
        return {"ok": ok, "cases": res, "no_formal_dirs_created": no_dirs}
    _check(checks, "formal_entry_rejects_fixture_missing_wrong_receipt_gpu", entry)
    return checks


def scheduler_checks(state):
    checks = {}
    def sched():
        spec = importlib.util.spec_from_file_location(
            "g_launcher", str(ROOT / "server_ops/ours_r1_g/launch_tasks.py"))
        lmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(lmod)
        out = {}
        class FakeHandle:
            def __init__(self, tid, gpu, log=None):
                self.tid = tid; self.gpu = gpu; self.log_file = log; self.pid = 1
                self.rc = None
            def poll(self):
                return self.rc
        # 1. three tasks launched simultaneously on three eligible cards (incl GPU7 later)
        tasks = make_tasks.initial_tasks()
        spawned = []
        handles = {}
        def spawn1(t, gpu, resume):
            h = FakeHandle(t["task_id"], gpu)
            spawned.append((t["task_id"], gpu)); handles[t["task_id"]] = h
            return h
        sched1 = lmod.ParallelScheduler([7, 2, 5], spawn1, free_mem_fn=lambda: {7: 12000, 2: 12000, 5: 12000}, poll_sleep=0.0, poll_fn=lambda s: None)
        # use a custom short run: spawn all then complete handles in poll_fn
        steps = {"n": 0}
        def poll1(s):
            steps["n"] += 1
            if steps["n"] == 1:
                assert len(spawned) == 3, "all 3 tasks must launch concurrently before completion"
                for tid in list(handles): handles[tid].rc = 0
        sched1.sleep = poll1
        r1 = sched1.run(tasks)
        out["three_tasks_parallel_distinct_gpus"] = {
            "ok": bool(r1["status"] == "ALL_DONE" and len(spawned) == 3 and
                       len({g for _, g in spawned}) == 3 and
                       {g for _, g in spawned} <= {7, 2, 5} and 7 in {g for _, g in spawned}),
            "spawned": spawned, "status": r1["status"]}
        # 2. GPU7 visible only allowed
        parsed7 = lmod.parse_visible_devices("7")
        out["gpu7_supported"] = {"ok": parsed7 == [7], "parsed": parsed7,
                                 "invalid_8_rejected": _expect_reject(lambda: lmod.parse_visible_devices("8"),
                                                                      "outside allowed")}
        # external visible subset respected; unset defaults 0-7; explicit empty rejected
        parsed = lmod.parse_visible_devices("2,7")
        out["external_visible_subset_respected"] = {"ok": parsed == [2, 7], "parsed": parsed}
        out["visible_unset_defaults_0_7"] = {"ok": lmod.parse_visible_devices(None) == list(range(8))}
        empty_rej = _expect_reject(lambda: lmod.parse_visible_devices(""), "empty")
        out["visible_empty_rejected_not_widened"] = {"ok": bool(empty_rej["ok"]), **empty_rej}
        # memory query failure / partial readings never dispatch unknown cards
        mem_cases = {}
        for name, val, exp in (
            ("query_unavailable", None, []),
            ("partial_missing_second", {2: 100}, []),
            ("partial_second_known_enough", {2: 3000, 7: 1800}, [2]),
            ("all_enough", {2: 3000, 7: 2500}, [2, 7]),
            ("invalid_reading", {2: float("nan"), 7: 3000}, [7]),
        ):
            sc = lmod.ParallelScheduler([2, 7], None, free_mem_fn=(lambda v=val: v))
            mem_cases[name] = {"eligible": sc._eligible(), "ok": sc._eligible() == exp}
        out["memory_query_failure_partial_never_widens"] = {
            "ok": all(v["ok"] for v in mem_cases.values()), "cases": mem_cases}
        # 3. synthetic >8 tasks dynamic refill (synthetic scheduler tasks only; formal matrix remains 3)
        synth = [{"task_id": f"synth_gpu_task_{i}", "variant_id": "G1", "seed": paths.INITIAL_SEED}
                 for i in range(10)]
        spawned2 = []; hs2 = {}; max_run = {"n": 0}; completed_order = []
        def spawn2(t, gpu, resume):
            h = FakeHandle(t["task_id"], gpu)
            spawned2.append((t["task_id"], gpu)); hs2[t["task_id"]] = h
            max_run["n"] = max(max_run["n"], sum(1 for x in hs2.values() if x.rc is None))
            return h
        sched2 = lmod.ParallelScheduler(list(range(8)), spawn2, free_mem_fn=lambda: {g: 12000 for g in range(8)}, poll_sleep=0.0, poll_fn=lambda s: None)
        steps2 = {"n": 0}
        def poll2(s):
            steps2["n"] += 1
            # complete one running task per poll step to trigger refill
            for tid, h in hs2.items():
                if h.rc is None:
                    h.rc = 0; completed_order.append((tid, h.gpu)); break
        sched2.sleep = poll2
        r2 = sched2.run(synth)
        out["over_eight_dynamic_refill"] = {
            "ok": bool(r2["status"] == "ALL_DONE" and len(r2["completed"]) == 10 and
                       max_run["n"] == 8 and len(spawned2) == 10 and
                       len({g for _, g in spawned2}) == 8),
            "n_tasks": 10, "max_concurrent": max_run["n"],
            "assignments": spawned2, "status": r2["status"],
            "note": "synthetic scheduler tasks only; production task matrix stays 3"}
        # 4. memory gating: task waits until one eligible card has enough free memory
        spawned3 = []; hs3 = {}
        def spawn3(t, gpu, resume):
            h = FakeHandle(t["task_id"], gpu); spawned3.append(gpu); hs3[t["task_id"]] = h; return h
        mem = {"phase": 0}
        def free_fn():
            if mem["phase"] == 0:
                return {0: 100, 1: 100}  # below threshold
            return {0: 3000, 1: 100}
        sched3 = lmod.ParallelScheduler([0, 1], spawn3, free_mem_fn=free_fn, min_free_mib=2000,
                                         poll_sleep=0.0, poll_fn=lambda s: None)
        steps3 = {"n": 0}
        def poll3(s):
            steps3["n"] += 1
            if steps3["n"] == 2:
                assert len(spawned3) == 0, "must wait while all cards below memory threshold"
                mem["phase"] = 1
            elif steps3["n"] == 3:
                assert len(spawned3) == 1 and spawned3[0] == 0
                for h in hs3.values():
                    h.rc = 0
        sched3.sleep = poll3
        r3 = sched3.run([{"task_id": "mem_wait_task"}])
        out["free_memory_gating"] = {"ok": bool(r3["status"] == "ALL_DONE" and spawned3 == [0] and
                                                r3["waiting_for_memory_observed"]),
                                     "spawned_gpus": spawned3, "status": r3["status"]}
        # 5. skip completed and block existing non-complete via skip_fn
        spawned4 = []
        def spawn4(t, gpu, resume):
            h = FakeHandle(t["task_id"], gpu); spawned4.append(t["task_id"]); h.rc = 0; return h
        sched4 = lmod.ParallelScheduler([0], spawn4, free_mem_fn=lambda: {0: 12000}, poll_sleep=0.0, poll_fn=lambda s: None)
        r4 = sched4.run([{"task_id": "done"}, {"task_id": "blocked"}, {"task_id": "new"}],
                        skip_fn=lambda t: ({"valid": True, "reason": "validated"} if t["task_id"] == "done" else
                                           ({"block": True, "error": "existing dir failed validation"} if t["task_id"] == "blocked" else None)))
        out["skip_and_block_existing"] = {
            "ok": bool(len(r4["skipped"]) == 1 and r4["skipped"][0]["task_id"] == "done" and
                       any(f.get("task_id") == "blocked" for f in r4["failures"]) and
                       spawned4 == ["new"] and r4["status"] == "FAILED"),
            "skipped": r4["skipped"], "failures": r4["failures"], "spawned": spawned4}
        # 6. launcher dry-run with real receipt, external visible 2,7, no dirs created
        recp = state.get("receipt_path") or (ACCEPT / "preflight_local.json")
        if recp and Path(recp).is_file():
            dry_root = FIXTURE / "launcher_dry_run"
            if dry_root.exists():
                shutil.rmtree(dry_root)
            env = _env("cpu", {"CUDA_VISIBLE_DEVICES": "2,7", "OURS_G_PREFLIGHT_JSON": str(recp)})
            p = subprocess.run([sys.executable, "-B", str(ROOT / "server_ops/ours_r1_g/launch_tasks.py"),
                                "--dry-run", "--runs-root", str(dry_root),
                                "--preflight-receipt", str(recp)],
                               cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
            obj = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
            out["launcher_dry_run_cli"] = {
                "ok": bool(p.returncode == 0 and obj.get("status") == "DRY_RUN_ONLY" and
                           obj.get("formal_launched") is False and obj.get("visible_physical_gpus") == [2, 7] and
                           obj.get("n_tasks") == 3 and not dry_root.exists()),
                "rc": p.returncode, "last": obj, "stderr": p.stderr[-200:]}
            env_inh = dict(env); env_inh["OURS_G_PHYSICAL_GPU"] = "7"
            p2 = subprocess.run([sys.executable, "-B", str(ROOT / "server_ops/ours_r1_g/launch_tasks.py"),
                                 "--dry-run", "--runs-root", str(dry_root),
                                 "--preflight-receipt", str(recp)],
                                cwd=str(ROOT), env=env_inh, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
            out["launcher_conflicting_env_rejected"] = {"ok": p2.returncode != 0,
                                                        "rc": p2.returncode, "stderr": p2.stderr[-200:]}
        else:
            out["launcher_dry_run_cli"] = {"ok": False, "error": "missing receipt"}
        ok = all(v.get("ok") for v in out.values())
        return {"ok": bool(ok), **out}
    _check(checks, "parallel_scheduler_gpu7_over8_refill_visibility_memory_skip", sched)
    return checks


def preflight_checks(device="cpu"):
    checks = {}
    state = {}
    def gen():
        out = ACCEPT / "preflight_local.json"
        if out.exists():
            out.unlink()
        env_patch = ({"CUDA_VISIBLE_DEVICES": "0", "OURS_G_PHYSICAL_GPU": "0",
                      "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if str(device).startswith("cuda") else {})
        with patch.dict(os.environ, env_patch, clear=False):
            rec, p = gpf.generate_receipt(device=device, out_path=out, server=True)
        state["receipt_path"] = str(p)
        val = gpf.validate_receipt(p)
        ev = {k: v.get("ok") for k, v in rec.get("checks", {}).items()}
        ok = (rec.get("result") == "PASS" and val.get("result") == "PASS" and
              rec.get("self_validation", {}).get("result") == "PASS" and not rec.get("failed_checks") and
              all(ev.get(k) for k in gpf.REQUIRED_CHECKS) and
              rec.get("allowed_physical_gpus") == list(range(8)))
        return {"ok": bool(ok), "receipt": str(p), "receipt_sha256": _sha(p),
                "result": rec.get("result"), "self_validation": rec.get("self_validation"),
                "checks_ok": ev, "controller_gpu_tested": rec.get("controller_gpu_tested"),
                "controller_environment": rec.get("controller_environment"),
                "allowed_physical_gpus": rec.get("allowed_physical_gpus")}
    _check(checks, "local_cpu_or_gpu_preflight_receipt", gen)
    def negatives():
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "receipt missing"}
        rec = paths.read_json(recp)
        cases = {}
        def val(obj):
            return gpf.validate_receipt_obj(obj, producing=False, offline=False)
        cases["control"] = {"ok": val(copy.deepcopy(rec))["result"] == "PASS"}
        def mut(name, fn):
            o = copy.deepcopy(rec); fn(o); r = val(o)
            cases[name] = {"ok": r["result"] == "FAIL", "result": r["result"], "problems": r["problems"][:2]}
        mut("missing_required_check", lambda o: o["checks"].pop("mechanism_checks"))
        mut("check_ok_false", lambda o: o["checks"]["mechanism_checks"].__setitem__("ok", False))
        mut("check_skipped", lambda o: o["checks"]["disk"].__setitem__("skipped", True))
        mut("code_identity", lambda o: o.__setitem__("code_identity_sha256", "0" * 64))
        mut("fixture_true", lambda o: o.__setitem__("fixture", True))
        mut("smoke_true", lambda o: o.__setitem__("smoke", True))
        mut("allowed_gpus_restricted", lambda o: o.__setitem__("allowed_physical_gpus", [0]))
        mut("task_hash_changed", lambda o: o["checks"]["config_and_tasks"]["tasks"]["task_sha256"].__setitem__(
            paths.TASK_IDS["G1"], "0" * 64))
        mut("config_hash_changed", lambda o: o["checks"]["config_and_tasks"]["config_hashes"].__setitem__(
            "G1", "0" * 64))
        mut("self_validation_failed", lambda o: o["self_validation"].__setitem__("result", "FAIL"))
        mut("data_124_count", lambda o: o["checks"]["release_and_data_124"].__setitem__("n_124_files", 123))
        mut("mechanism_G2_false", lambda o: o["checks"]["mechanism_checks"]["G2"].__setitem__("ok", False))
        mut("g_data_identity_changed", lambda o: (
            o["checks"]["release_and_data_124"].__setitem__("g_data_identity_sha256", "0" * 64)))
        # offline permits different host but still requires content/code identity
        off_host = copy.deepcopy(rec); off_host["host"] = "simulated-linux-server"
        cases["offline_host_change_allowed"] = {"ok": gpf.validate_receipt_obj(off_host, offline=True)["result"] == "PASS"}
        off_bad = copy.deepcopy(off_host); off_bad["checks"]["mechanism_checks"]["G1"]["ok"] = False
        cases["offline_content_change_rejected"] = {"ok": gpf.validate_receipt_obj(off_bad, offline=True)["result"] == "FAIL"}
        ok = all(v["ok"] for v in cases.values())
        return {"ok": bool(ok), "cases": cases, "n_negatives": len(cases) - 2}
    _check(checks, "preflight_receipt_strict_negatives_and_offline_host", negatives)
    return checks, state


def fixture_checks(state):
    checks = {}
    def fixture_all():
        summary = state.get("summary") or gdata.validate_data()
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "fresh preflight receipt missing"}
        receipt_bytes = Path(recp).read_bytes()
        if "g0_arrays" in state:
            g0_arrays = copy.deepcopy(state["g0_arrays"])
        else:
            g0_arrays = g0_reference.verify_p_package()["arrays"]
        moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
        field_meta = summary["field_meta"]
        out_root = FIXTURE / "out"; base = FIXTURE / "pkg"
        if FIXTURE.exists():
            shutil.rmtree(FIXTURE)
        (out_root / "diagnostics").mkdir(parents=True, exist_ok=True)
        base.mkdir(parents=True, exist_ok=True)
        tasks = {t["variant_id"]: t for t in make_tasks.initial_tasks()}
        truth = np.asarray(g0_arrays["truth_change_energy"], dtype=np.float64).copy()
        train_diag = {}
        raw_factor = {"G1": 1.10, "G2": 0.95, "G3": 1.05}
        inc_factor = {"G1": 0.50, "G2": 0.25, "G3": 0.75}
        for v in paths.TRAIN_VARIANTS:
            t = tasks[v]; tid = t["task_id"]
            raw = paths.G0_EVAL_SELECTION * raw_factor[v]
            targets = {"val_design": raw * 1.02, "val_load": raw * 0.99, "val_joint": raw * 1.01}
            targets = {r: round(x, 12) for r, x in targets.items()}
            rd, vm = _write_synthetic_training_run(out_root, t, summary, receipt_bytes, targets, v)
            probs, tinfo = integrity.validate_training_run(
                rd, t, canonical_summary=summary, allow_test_fixture=True,
                require_completion=True, check_receipt=True)
            if probs:
                raise RuntimeError(f"fixture training invalid {v}: {probs[:5]}")
            formal_probs, _ = integrity.validate_training_run(
                rd, t, canonical_summary=summary, allow_test_fixture=False,
                require_completion=True, check_receipt=True)
            arrs = _build_synthetic_arrays(g0_arrays, v, truth, inc_factor[v])
            gsum = gmetrics.build_summary(arrs, field_meta, moments, mode="test_fixture",
                                          fixture=True, test_fixture=True)
            di = _write_synthetic_diagnostic(out_root, t, rd, vm, arrs, gsum, receipt_bytes, summary)
            dprobs, dinfo = integrity.validate_diagnostic_dir(
                di, t, rd, canonical_summary=summary, allow_test_fixture=True)
            if dprobs:
                raise RuntimeError(f"fixture diagnostic invalid {v}: {dprobs[:5]}")
            dprod_probs, _ = integrity.validate_diagnostic_dir(
                di, t, rd, canonical_summary=summary, allow_test_fixture=False)
            if not dprod_probs:
                raise RuntimeError(f"production diagnostic validation accepted fixture {v}")
            if not formal_probs:
                raise RuntimeError(f"production training validation accepted fixture {v}")
            train_diag[v] = {"training_ok": True, "diagnostic_ok": True,
                             "production_training_rejected": bool(formal_probs),
                             "production_diagnostic_rejected": bool(dprod_probs),
                             "targets": targets, "inc_factor": inc_factor[v]}
        # synthetic G0 record (explicit test fixture identity)
        g0_summary = gmetrics.build_summary(g0_arrays, field_meta, moments, mode="test_fixture",
                                            fixture=True, test_fixture=True)
        g0_rec = {
            "variant_id": "G0", "seed": paths.INITIAL_SEED, "mode": "test_fixture",
            "fixture": True, "test_fixture": True,
            "source": {"synthetic_test_fixture": True,
                       "note": "synthetic fixture aggregate test; real P G0 arrays referenced separately"},
            "raw_validation": {"selection_metric": paths.G0_EVAL_SELECTION,
                               "slices": dict(paths.G0_SLICE_SELECTION),
                               "comprehensive": paths.G0_EVAL_SELECTION,
                               "best_epoch": paths.G0_BEST_EPOCH,
                               "n_params": paths.G0_N_PARAMS, "source": "test fixture G0 reference values"},
            "roles_p0": {r: paths.G0_P0_RECORD[k] for r, k in
                         (("train", "train"), ("val_design", "val_design"),
                          ("val_load", "val_load"), ("val_joint", "val_joint"))},
            "arrays": g0_arrays, "summary": g0_summary, "verified": True,
            "canonical_arrays_sha256": g0_reference.canonical_arrays_digest(g0_arrays),
            "timing": {
                "training_elapsed_sec": 0.02,
                "training_elapsed_source": "synthetic test fixture timing",
                "diagnostic_elapsed_sec": 0.02,
                "diagnostic_elapsed_source": "synthetic test fixture timing",
                "training_peak_allocated_mb": None, "training_peak_reserved_mb": None,
                "diagnostic_peak_allocated_mb": None, "diagnostic_peak_reserved_mb": None,
                "timing_sources": {"training": "synthetic fixture", "diagnostic": "synthetic fixture"},
                "timing_missing_fields": ["training_peak_allocated_mb", "training_peak_reserved_mb",
                                          "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb"],
            },
            "g0_reference_check": {"test_fixture_synthetic_g0": True},
        }
        # negative array cases
        inv = {}
        arrs = _build_synthetic_arrays(g0_arrays, "G1", truth, 0.5)
        expected_fields = [str(x) for x in arrs["fields"]]
        expected_train = [str(x) for x in arrs["train_designs"]]
        expected_val = [str(x) for x in arrs["val_designs"]]
        def mut_arr(name, fn):
            a = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrs.items()}
            fn(a); inv[name] = gmetrics.validate_arrays(a, fields=expected_fields,
                                                        train_designs=expected_train,
                                                        val_designs=expected_val)
        mut_arr("pair_order_swapped", lambda a: a.__setitem__("val_designs", a["val_designs"][::-1]))
        mut_arr("missing_graph_count", lambda a: a["val_counts"].__setitem__((0, 0), 0))
        mut_arr("non_finite", lambda a: a["inc_mse"].__setitem__((0, 0, 0), float("nan")))
        mut_arr("formula_mismatch", lambda a: a["inc_formula_b"].__setitem__((0, 0, 0), a["inc_formula_b"][0, 0, 0] + 1.0))
        mut_arr("zero_control_mismatch", lambda a: a["zero_control"].__setitem__((0, 0, 0), a["zero_control"][0, 0, 0] + 1.0))
        mut_arr("val_counts_scalar_broadcast", lambda a: a.__setitem__("val_counts", np.array(1)))
        mut_arr("split_disp_forged", lambda a: a["disp_inc_mse"].__setitem__((0, 0, 0), 999.0))
        mut_arr("train_counts_wrong", lambda a: a["train_counts"].__setitem__(0, 48))
        # truth no change case: zero truth energy, nonzero pred change -> ratio null but physical delta nonzero
        zero_arr = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrs.items()}
        zero_arr["truth_change_energy"] = np.zeros_like(zero_arr["truth_change_energy"])
        zero_arr["zero_control"] = np.zeros_like(zero_arr["zero_control"])
        zero_arr["pred_change_energy"] = np.ones_like(zero_arr["pred_change_energy"])
        zero_arr["inc_mse"] = np.ones_like(zero_arr["inc_mse"])
        zero_arr["inc_formula_a"] = np.ones_like(zero_arr["inc_formula_a"])
        zero_arr["inc_formula_b"] = np.ones_like(zero_arr["inc_formula_b"])
        for sk in ("disp_inc_mse", "force_inc_mse", "disp_pred_change_energy",
                   "force_pred_change_energy"):
            zero_arr[sk] = np.ones_like(zero_arr[sk])
        for sk in ("disp_truth_energy", "force_truth_energy",
                   "disp_zero_control", "force_zero_control"):
            zero_arr[sk] = np.zeros_like(zero_arr[sk])
        zprobs = gmetrics.validate_arrays(zero_arr, fields=expected_fields,
                                          train_designs=expected_train, val_designs=expected_val)
        zsum = gmetrics.build_summary(zero_arr, field_meta, moments, mode="formal") if not zprobs else None
        zc = zsum["overall"]["disp"]["components"][0] if zsum else {}
        zrows = gmetrics.flatten_summary_rows(zsum, "G1", paths.INITIAL_SEED) if zsum else []
        inv_ok = all(bool(v) for v in inv.values()) and not zprobs and zc.get("ratio_inc_over_truth_energy") is None and \
            float(zc.get("pred_change_norm_mse", 0)) == 1.0 and zrows and zrows[0]["ratio_inc_over_truth_energy"] == ""
        # aggregate test fixture
        agg_dir = out_root / "aggregate"
        agg_rep = __import__("src.ours_r1_g.aggregate", fromlist=["aggregate"]).aggregate(
            out_root, agg_dir, summary, allow_test_fixture=True, g0_record=g0_rec)
        ry_rows = list(csv.DictReader((agg_dir / "ry_analysis.csv").open(encoding="utf-8")))
        comp_rows = list(csv.DictReader((agg_dir / "increment_components.csv").open(encoding="utf-8")))
        scope_rows = list(csv.DictReader((agg_dir / "increment_scopes.csv").open(encoding="utf-8")))
        overall_rows = list(csv.DictReader((agg_dir / "variant_task_overall.csv").open(encoding="utf-8")))
        agg_ok = (agg_rep["rows"] == {"variant_task_overall": 4, "increment_scopes": 320,
                                      "increment_components": 5760, "ry_analysis": 28} and
                  len(overall_rows) == 4 and len(scope_rows) == 320 and len(comp_rows) == 5760 and
                  len(ry_rows) == 28 and {r["design_group"] for r in ry_rows} ==
                  {"T3-R3-C04", "T3-R3-C12", "T3-X05", "T3-X11", "T3-X14", "other_three", "all"} and
                  all((r["ry_delta_vs_G0"] == "0.0" or r["ry_delta_vs_G0"] == "") for r in ry_rows if r["variant_id"] == "G0") and
                  all(r["rz_inc_over_zero_control"] != "" for r in ry_rows if r["variant_id"] == "G1") and
                  (agg_dir / paths.TEST_FIXTURE_MARKER).is_file())
        vrows = {r["variant_id"]: r for r in overall_rows}
        timing_cols = ("training_elapsed_sec_epochs", "training_elapsed_wall_sec_total",
                       "training_peak_allocated_mb", "training_peak_reserved_mb",
                       "diagnostic_elapsed_sec", "diagnostic_elapsed_wall_sec_total",
                       "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb",
                       "timing_missing_fields")
        timing_ok = (all(all(c in r for c in timing_cols) for r in overall_rows) and
                     vrows["G0"]["training_elapsed_sec_epochs"] not in ("", None) and
                     vrows["G0"]["diagnostic_elapsed_sec"] not in ("", None) and
                     all(vrows[v][c] not in ("", None) for v in ("G1", "G2", "G3")
                         for c in ("training_elapsed_sec_epochs", "training_elapsed_wall_sec_total",
                                   "diagnostic_elapsed_sec", "diagnostic_elapsed_wall_sec_total")))
        agg_ok = agg_ok and timing_ok
        # package test fixture + verify + tamper + formal reject
        pkg = base / "test_fixture_results_full.tar.gz"
        pres = package_results.package_results(out_root, pkg, mode="test_fixture",
                                                summary=summary, g0_record=g0_rec)
        psha = _sha(pkg)
        vfix = verify_package.verify_package(pkg, psha, mode="test_fixture", summary=summary)
        vfull = verify_package.verify_package(pkg, psha, mode="full", summary=summary)
        cli = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_g.verify_package",
                              "--package", str(pkg), "--expected-sha256", psha],
                             cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        full_reject_clean = _expect_reject(lambda: package_results.package_results(
            out_root, base / "should_not_full.tar.gz", mode="full", summary=summary), "")
        full_left = (base / "should_not_full.tar.gz").exists()
        # tamper one member in copied tar
        badpkg = base / "tampered.tar.gz"
        with __import__("tarfile").open(pkg, "r:gz") as src, __import__("tarfile").open(badpkg, "w:gz") as dst:
            for m in src.getmembers():
                raw = src.extractfile(m).read()
                if m.name == "aggregate/ry_analysis.csv":
                    raw = raw + b"tamper\n"
                ti = __import__("tarfile").TarInfo(m.name); ti.size = len(raw); ti.mode = 0o644; ti.mtime = 0
                dst.addfile(ti, io.BytesIO(raw))
        vtamper = verify_package.verify_package(badpkg, check_adjacent=False, mode="test_fixture", summary=summary)
        pkg_ok = (pres["n_files"] > 60 and vfix["result"] == "PASS" and vfull["result"] == "FAIL" and
                  cli.returncode != 0 and full_reject_clean["ok"] and not full_left and
                  vtamper["result"] == "FAIL")
        # missing task / wrong identity / corrupted content in diagnostic copy
        g1_t = tasks["G1"]; g1_di = out_root / "diagnostics" / g1_t["task_id"]
        bad_diag = []
        for name, mutfn in (
            ("missing_task", lambda d: (d / "task.json").unlink()),
            ("wrong_variant", lambda d: paths.write_json_atomic(
                d / "diagnostic_report.json", {**paths.read_json(d / "diagnostic_report.json"), "variant_id": "G2"})),
            ("missing_preflight_receipt", lambda d: (d / "preflight_receipt.json").unlink()),
        ):
            cp = base / f"bad_diag_{name}"; shutil.copytree(g1_di, cp)
            mutfn(cp)
            probs, _ = integrity.validate_diagnostic_dir(cp, g1_t, out_root / "runs" / g1_t["task_id"],
                                                         canonical_summary=summary, allow_test_fixture=True)
            bad_diag.append({"case": name, "rejected": bool(probs), "problems": probs[:2]})
        diag_neg_ok = all(x["rejected"] for x in bad_diag)
        ok = (all(v["training_ok"] and v["diagnostic_ok"] and v["production_training_rejected"] and
                  v["production_diagnostic_rejected"] for v in train_diag.values()) and
              inv_ok and agg_ok and pkg_ok and diag_neg_ok)
        return {"ok": bool(ok), "scope": "explicit synthetic test fixtures; no model inference; not formal results",
                "variants": train_diag, "invalid_array_cases": {k: {"rejected": bool(v), "problems": v[:3]} for k, v in inv.items()},
                "truth_no_change_ratio_null": {"ok": bool(not zprobs and zc.get("ratio_inc_over_truth_energy") is None),
                                               "component": zc, "csv_ratio_empty": zrows[0]["ratio_inc_over_truth_energy"] == "" if zrows else False},
                "aggregate": {"ok": bool(agg_ok), "timing_columns_ok": bool(timing_ok),
                              "rows": agg_rep["rows"],
                              "scope_counts": agg_rep["scope_counts"],
                              "ry_groups": sorted({r["design_group"] for r in ry_rows}),
                              "g0_row_delta_zero": True},
                "package": {"ok": bool(pkg_ok), "n_files": pres["n_files"], "sha256": psha,
                            "verify_test_fixture": vfix, "verify_full": vfull["result"],
                            "cli_default_full_rc": cli.returncode,
                            "formal_full_rejected": bool(full_reject_clean["ok"] and not full_left),
                            "tamper_rejected": vtamper["result"] == "FAIL"},
                "negative_diagnostic_copies": bad_diag}
    _check(checks, "synthetic_full_fixture_diagnostics_aggregate_package", fixture_all)
    return checks



def _copy_diag_with_refresh(src, dst, mutate_fn, summary):
    """Copy diagnostic dir, apply internal file mutation, refresh outer report/artifact hashes like audit."""
    shutil.copytree(src, dst)
    mutate_fn(dst)
    rep = paths.read_json(dst / "diagnostic_report.json")
    if (dst / "physical_metrics.csv").is_file():
        rep["physical_metrics_sha256"] = _sha(dst / "physical_metrics.csv")
    if (dst / "design_increment_components.csv").is_file():
        rep["design_components_sha256"] = _sha(dst / "design_increment_components.csv")
    if (dst / "increment_graph_metrics.npz").is_file():
        rep["increment_npz_sha256"] = _sha(dst / "increment_graph_metrics.npz")
        try:
            z = np.load(dst / "increment_graph_metrics.npz", allow_pickle=False)
            if "fields" in z.files:
                rep["increment_summary_sha256"] = _sha(dst / "increment_summary.json")
        except Exception:
            pass
    paths.write_json_atomic(dst / "diagnostic_report.json", rep)
    arts = {fn: {"sha256": _sha(dst / fn), "bytes": (dst / fn).stat().st_size}
            for fn in integrity.DIAG_ARTIFACTS}
    paths.write_json_atomic(dst / "artifacts.json", {
        "schema": "ours-study1-g-artifacts-v1", "task_id": rep["task_id"],
        "variant_id": rep["variant_id"], "mode": rep["mode"], "fixture": rep["fixture"],
        "test_fixture": rep["test_fixture"], "code_identity_sha256": paths.code_identity_sha(),
        "artifacts": arts})
    dc = paths.read_json(dst / integrity.DIAG_COMPLETE)
    dc["artifacts"] = {**arts, "artifacts.json": {
        "sha256": _sha(dst / "artifacts.json"), "bytes": (dst / "artifacts.json").stat().st_size}}
    paths.write_json_atomic(dst / integrity.DIAG_COMPLETE, dc)


def fix1_audit_checks(state, device="cpu"):
    checks = {}
    summary = state.get("summary") or gdata.validate_data()
    recp = state.get("receipt_path") or (ACCEPT / "preflight_local.json")

    def sample_and_formal_prep():
        val_ds = data_mod.R2Data()
        role_results = {}
        ok_pos = True
        for role, bundle in [("train", val_ds.train())] + list(val_ds.val_slices().items()):
            ids = [str(x) for x in bundle.dataset.sample_ids]
            try:
                r = gdata.validate_role_sample_ids(role, ids)
                ok_pos = ok_pos and r["n"] == paths.ROLE_COUNTS[role]
                role_results[role] = r
            except Exception as exc:
                ok_pos = False; role_results[role] = {"error": str(exc)}
        train_ids = [str(x) for x in val_ds.train().dataset.sample_ids]
        negs = {}
        for name, ids, role in (
            ("missing", train_ids[:-1], "train"),
            ("duplicate", [train_ids[0]] + train_ids[:-1], "train"),
            ("reordered", list(reversed(train_ids)), "train"),
            ("wrong_role_ids", [str(x) for x in val_ds.val_slices()["val_design"].dataset.sample_ids], "train"),
        ):
            try:
                gdata.validate_role_sample_ids(role, ids); negs[name] = False
            except Exception:
                negs[name] = True
        prep = {}
        prep_ok = True
        base = Path(tempfile.mkdtemp(prefix="g_formal_prep_"))
        try:
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "OURS_G_PHYSICAL_GPU": "0",
                                         "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, clear=False):
                for t in make_tasks.initial_tasks():
                    tid = t["task_id"]; tf = paths.TASK_DIR / f"{tid}.json"
                    out_root = base / tid
                    sentinel = RuntimeError("TEST_STOP_BEFORE_TRAIN_BATCH")
                    def stop_batch(*a, **k):
                        raise sentinel
                    step_called = {"n": 0}
                    orig_step = torch.optim.Adam.step
                    def guard_step(self, *a, **k):
                        step_called["n"] += 1
                        raise AssertionError("optimizer.step must not run before test boundary")
                    rc = None
                    with patch.object(training.data_mod.R2Data, "batch", side_effect=stop_batch), \
                         patch.object(torch.optim.Adam, "step", guard_step):
                        try:
                            rc = __import__("src.ours_r1_g.run_task", fromlist=["main"]).main([
                                "--task-file", str(tf), "--out-root", str(out_root),
                                "--device", "cuda:0", "--preflight-receipt", str(recp)])
                        except BaseException as exc:
                            rc = f"EXC:{type(exc).__name__}:{exc}"
                    # main catches exception and returns 2; manifest must record sentinel, no checkpoints
                    rd = out_root / "runs" / tid
                    man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
                    err = str(man.get("error", ""))
                    item_ok = bool(rc == 2 and man.get("status") == "FAILED" and
                                   "TEST_STOP_BEFORE_TRAIN_BATCH" in err and step_called["n"] == 0 and
                                   not (rd / "checkpoints/best.pt").exists() and
                                   not (rd / "checkpoints/last.pt").exists() and
                                   not (rd / "TASK_COMPLETE.json").exists())
                    prep[tid] = {"ok": item_ok, "rc": rc, "status": man.get("status"),
                                 "error": err[:200], "optimizer_step_calls": step_called["n"],
                                 "manifest_created": bool(man), "checkpoint_written": (rd / "checkpoints/best.pt").exists()}
                    prep_ok = prep_ok and item_ok
        finally:
            shutil.rmtree(base, ignore_errors=True)
        ok = bool(ok_pos and all(negs.values()) and prep_ok)
        return {"ok": ok, "role_positive_manifests": role_results, "role_negatives_rejected": negs,
                "formal_prep_to_loop_boundary": prep,
                "scope": "real role IDs and real task/receipt/formal preparation; interrupted at first train batch before any optimizer step"}

    _check(checks, "audit_training_entry_sample_gate_and_formal_prep", sample_and_formal_prep)

    def diagnostics_cli_and_comparison():
        out = {}
        tr_smoke = SMOKE / "training/smoke/G1_s20261117"
        smoke_main = base_smoke = Path(tempfile.mkdtemp(prefix="g_diag_main_smoke_"))
        # remove to let main create output
        shutil.rmtree(base_smoke); base_smoke.mkdir()
        out_dir = base_smoke / "diag_main"
        env_patch = {"CUDA_VISIBLE_DEVICES": "0", "OURS_G_PHYSICAL_GPU": "0",
                     "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        rc = None; err = ""
        try:
            with patch.dict(os.environ, env_patch, clear=False):
                rc = diagnostics.main(["--variant", "G1", "--training-run", str(tr_smoke),
                                       "--out-dir", str(out_dir), "--device", "cuda:0", "--smoke"])
            rep = paths.read_json(out_dir / "diagnostic_report.json") if (out_dir / "diagnostic_report.json").is_file() else {}
            smoke_ok = bool(rc == 0 and rep.get("mode") == "smoke" and
                            rep.get("n_graphs_processed") == 15 and
                            (out_dir / "increment_graph_metrics.npz").is_file())
            out["main_smoke_real_compute"] = {"ok": smoke_ok, "rc": rc,
                                              "mode": rep.get("mode"),
                                              "n_graphs": rep.get("n_graphs_processed"),
                                              "diagnostic_report": str(out_dir / "diagnostic_report.json")}
        finally:
            shutil.rmtree(base_smoke, ignore_errors=True)
        # path resolution explicit vs fallback
        class A:
            training_run = "rel/train"; out_dir = "rel/out"; preflight_receipt = None
        trp, outp, rp = diagnostics.resolve_cli_paths(A())
        A.preflight_receipt = "explicit/receipt.json"
        trp2, outp2, rp2 = diagnostics.resolve_cli_paths(A())
        out["cli_path_resolution"] = {
            "ok": bool(isinstance(trp, Path) and isinstance(outp, Path) and isinstance(rp, Path) and
                       trp == Path("rel/train").resolve() and outp == Path("rel/out").resolve() and
                       rp == (Path("rel/train") / "preflight_receipt.json").resolve() and
                       isinstance(rp2, Path) and rp2 == Path("explicit/receipt.json").resolve()),
            "fallback_receipt": str(rp), "explicit_receipt": str(rp2)}
        # formal main missing/wrong identity rejects before run_diagnostic inference
        base = Path(tempfile.mkdtemp(prefix="g_diag_reject_"))
        try:
            calls = {"n": 0}
            def forbidden_diag(*a, **k):
                calls["n"] += 1
                raise AssertionError("run_diagnostic must not be called")
            tmp_missing = base / "missing_task"; tmp_missing.mkdir()
            (tmp_missing / "preflight_receipt.json").write_bytes(Path(recp).read_bytes())
            tmp_wrong = base / "wrong_task"; tmp_wrong.mkdir()
            (tmp_wrong / "preflight_receipt.json").write_bytes(Path(recp).read_bytes())
            g2_task = paths.read_json(paths.TASK_DIR / f"{paths.TASK_IDS['G2']}.json")
            paths.write_json_atomic(tmp_wrong / "task.json", g2_task)
            cases = {}
            with patch.object(diagnostics, "run_diagnostic", side_effect=forbidden_diag), \
                    patch.dict(os.environ, env_patch, clear=False):
                for name, args in (
                    ("missing_receipt", ["--variant", "G1", "--training-run", str(base / "no_such"),
                                         "--out-dir", str(base / "o1"), "--device", "cuda:0"]),
                    ("missing_task_fallback", ["--variant", "G1", "--training-run", str(tmp_missing),
                                               "--out-dir", str(base / "o2"), "--device", "cuda:0"]),
                    ("wrong_variant_task_explicit", ["--variant", "G1", "--training-run", str(tmp_wrong),
                                                     "--out-dir", str(base / "o3"), "--device", "cuda:0",
                                                     "--preflight-receipt", str(recp)]),
                ):
                    try:
                        diagnostics.main(args); cases[name] = {"rejected": False}
                    except SystemExit as exc:
                        cases[name] = {"rejected": True, "reason": str(exc)}
            out["formal_main_preinference_rejections"] = {
                "ok": bool(all(v["rejected"] for v in cases.values()) and calls["n"] == 0),
                "cases": cases, "evaluation_calls": calls["n"]}
        finally:
            shutil.rmtree(base, ignore_errors=True)
        # comparison writer/reader shared object + negatives
        fx_tr = FIXTURE / "out/runs" / paths.TASK_IDS["G1"]
        fx_vm = paths.read_json(fx_tr / "val_metrics.json") if (fx_tr / "val_metrics.json").is_file() else None
        cmp_res = {}
        if fx_vm is not None:
            moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
            roles = _synthetic_roles("G1", fx_vm, moments)
            probs, info = integrity.validate_original_validation_comparison(roles, fx_vm)
            tmpj = Path(tempfile.mkdtemp(prefix="g_cmp_json_"))
            try:
                paths.write_json_atomic(tmpj / "c.json", info)
                back = paths.read_json(tmpj / "c.json")
                roundtrip_ok = bool(back == info and back.get("problems") == [] and
                                    back.get("n_items") == 10 and back.get("ok") is True and not probs)
            finally:
                shutil.rmtree(tmpj, ignore_errors=True)
            negs = {}
            def cmp_neg(name, fn):
                r = copy.deepcopy(roles)
                fn(r)
                p2, _ = integrity.validate_original_validation_comparison(r, fx_vm)
                negs[name] = bool(p2)
            def over_tol(r):
                om = r["val_design"]["original_validation_metric"]
                om["disp_selection_component"] += 1e-3; om["force_selection_component"] += 1e-3
                om["selection_metric"] += 1e-3
            def missing_item(r):
                r["val_design"].pop("original_validation_metric")
            def changed_component_keep_mean(r):
                om = r["val_design"]["original_validation_metric"]
                om["disp_selection_component"] += 1e-4; om["force_selection_component"] -= 1e-4
            def nonfinite(r):
                r["val_design"]["original_validation_metric"]["disp_selection_component"] = float("nan")
            cmp_neg("over_tolerance", over_tol)
            cmp_neg("missing_item", missing_item)
            cmp_neg("component_changed_mean_kept", changed_component_keep_mean)
            cmp_neg("nonfinite", nonfinite)
            # forged ok: mutate report comparison while refreshing only outer hashes -> reader rejects
            di_src = FIXTURE / "out/diagnostics" / paths.TASK_IDS["G1"]
            forged_dir = Path(tempfile.mkdtemp(prefix="g_cmp_forge_"))
            try:
                cp = forged_dir / "diag"; shutil.copytree(di_src, cp)
                rep = paths.read_json(cp / "diagnostic_report.json")
                rep["original_validation_comparison"]["problems"] = ["forged"]
                rep["original_validation_comparison"]["ok"] = True
                paths.write_json_atomic(cp / "diagnostic_report.json", rep)
                art = paths.read_json(cp / "artifacts.json")
                for fn in art["artifacts"]:
                    art["artifacts"][fn] = {"sha256": _sha(cp / fn), "bytes": (cp / fn).stat().st_size}
                paths.write_json_atomic(cp / "artifacts.json", art)
                dc = paths.read_json(cp / integrity.DIAG_COMPLETE)
                dc["artifacts"] = {**art["artifacts"],
                                   "artifacts.json": {"sha256": _sha(cp / "artifacts.json"),
                                                      "bytes": (cp / "artifacts.json").stat().st_size}}
                paths.write_json_atomic(cp / integrity.DIAG_COMPLETE, dc)
                fp, _ = integrity.validate_diagnostic_dir(cp, make_tasks.initial_tasks()[0], fx_tr,
                                                         canonical_summary=summary, allow_test_fixture=True)
                negs["forged_comparison_rejected"] = bool(fp)
            finally:
                shutil.rmtree(forged_dir, ignore_errors=True)
            cmp_res = {"roundtrip_shared_object_ok": roundtrip_ok, "negatives": negs,
                       "n_items": info.get("n_items"), "problems": info.get("problems")}
        out["comparison_writer_reader"] = {"ok": bool(cmp_res and cmp_res["roundtrip_shared_object_ok"] and
                                                       all(cmp_res["negatives"].values())),
                                           **cmp_res}
        ok = all(v.get("ok") for v in out.values())
        return {"ok": bool(ok), **out}

    _check(checks, "audit_diagnostics_cli_unified_comparison", diagnostics_cli_and_comparison)

    def g0_and_modes():
        out = {}
        g0 = g0_reference.unified_g0_record(summary)
        moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
        g0_probs = __import__("src.ours_r1_g.aggregate", fromlist=["_validate_g0_record_for_aggregate"])._validate_g0_record_for_aggregate(
            g0, False, moments, summary["field_meta"])
        negs = {}
        for name, fn in (
            ("source_sha", lambda r: r["source"].__setitem__("R5_archive_sha256", "0" * 64)),
            ("raw_selection", lambda r: r["raw_validation"].__setitem__("selection_metric", 0.5)),
            ("slice", lambda r: r["raw_validation"]["slices"].__setitem__("val_design", 0.5)),
            ("roles_p0", lambda r: r["roles_p0"].__setitem__("train", 0.5)),
            ("canonical_digest", lambda r: r.__setitem__("canonical_arrays_sha256", "0" * 64)),
            ("array_forge", lambda r: r["arrays"].__setitem__(
                "inc_mse", r["arrays"]["inc_mse"] + 0.1)),
        ):
            rr = copy.deepcopy(g0)
            # avoid deepcopying huge summary? okay
            fn(rr)
            p = __import__("src.ours_r1_g.aggregate", fromlist=["_validate_g0_record_for_aggregate"])._validate_g0_record_for_aggregate(
                rr, False, moments, summary["field_meta"])
            negs[name] = bool(p)
        out["g0_record_validation"] = {"ok": bool(not g0_probs and all(negs.values())),
                                       "control_problems": g0_probs[:3],
                                       "negatives": negs,
                                       "canonical_arrays_sha256": g0.get("canonical_arrays_sha256"),
                                       "frozen_canonical_sha256": paths.G0_ARRAYS_SHA256}
        # mode mapping explicit both directions + invalid rejected
        agg_mod = __import__("src.ours_r1_g.aggregate", fromlist=["internal_mode_for_package"])
        mm = {"full_to_formal": agg_mod.internal_mode_for_package("full") == "formal",
              "test_fixture_to_test_fixture": agg_mod.internal_mode_for_package("test_fixture") == "test_fixture",
              "formal_to_full": agg_mod.package_mode_for_internal("formal") == "full",
              "test_fixture_to_test_fixture_internal": agg_mod.package_mode_for_internal("test_fixture") == "test_fixture"}
        bad = _expect_reject(lambda: agg_mod.internal_mode_for_package("instances"), "")
        out["explicit_mode_mapping"] = {"ok": bool(all(mm.values()) and bad["ok"]), **mm, "invalid_rejected": bad}
        # public formal aggregate refuses external G0 override
        tmp = Path(tempfile.mkdtemp(prefix="g_agg_override_"))
        try:
            rej = _expect_reject(lambda: agg_mod.aggregate(FIXTURE / "out", tmp / "agg", summary,
                                                           allow_test_fixture=False, g0_record=g0),
                                 "explicit G0 record override only allowed in test fixture mode")
            out["public_formal_rejects_g0_override"] = {"ok": bool(rej["ok"]), **rej}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        # pure aggregate core formal-mode unit positive with real frozen G0 arrays duplicated algebraically
        tmp2 = Path(tempfile.mkdtemp(prefix="g_agg_core_formal_"))
        try:
            recs = {"G0": g0}
            for v, factor in (("G1", 0.5), ("G2", 0.25), ("G3", 0.75)):
                arrs = _build_synthetic_arrays(g0["arrays"], v, g0["arrays"]["truth_change_energy"], factor)
                sumv = gmetrics.build_summary(arrs, summary["field_meta"], moments,
                                              mode="formal")
                recs[v] = {
                    "variant_id": v, "seed": paths.INITIAL_SEED, "mode": "formal",
                    "fixture": False, "test_fixture": False,
                    "source": {"unit_positive_real_G0_arrays_duplicated_for_variant": v},
                    "raw_validation": copy.deepcopy(g0["raw_validation"]),
                    "roles_p0": copy.deepcopy(g0["roles_p0"]),
                    "arrays": arrs, "summary": sumv,
                    "timing": {"training_elapsed_sec_epochs": 0.01,
                               "training_elapsed_wall_sec_total": 0.02,
                               "training_peak_allocated_mb": None,
                               "training_peak_reserved_mb": None,
                               "diagnostic_elapsed_sec": 0.01,
                               "diagnostic_elapsed_wall_sec_total": 0.02,
                               "diagnostic_peak_allocated_mb": None,
                               "diagnostic_peak_reserved_mb": None,
                               "timing_missing_fields": ["training_peak_allocated_mb", "training_peak_reserved_mb",
                                                         "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb"]},
                }
            core_rep = agg_mod._aggregate_core(tmp2 / "root", tmp2 / "agg_formal", summary, recs,
                                               allow_test_fixture=False, mode="formal")
            core_val = paths.read_json(tmp2 / "agg_formal/validation.json")
            core_ok = bool(core_rep["mode"] == "formal" and core_rep["package_mode"] == "full" and
                           core_rep["fixture"] is False and core_rep["test_fixture"] is False and
                           core_rep["rows"] == {"variant_task_overall": 4, "increment_scopes": 320,
                                                "increment_components": 5760, "ry_analysis": 28} and
                           core_val["mode"] == "formal" and core_val["package_mode"] == "full" and
                           core_val["ok"] is True)
            out["formal_pure_aggregate_core_unit"] = {
                "ok": core_ok, "mode": core_rep["mode"], "package_mode": core_rep["package_mode"],
                "rows": core_rep["rows"],
                "note": "unit arithmetic only: real frozen G0 arrays duplicated algebraically as variant inputs; not saved as formal results"}
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)
        ok = all(v.get("ok") for v in out.values())
        return {"ok": bool(ok), **out}

    _check(checks, "audit_g0_formal_aggregate_mode_contract", g0_and_modes)

    def receipt_audit():
        rec = paths.read_json(recp)
        out = {}
        keys = ["control", "variant_training_probes", "sync_manifest", "frozen_references", "disk",
                "G1_freeze", "G3_lost", "device8", "controller_cpu", "nan_loss", "mechanism_G2",
                "wrong_sync_sha", "no_self_validation"]
        probes = {}
        for key in keys:
            obj = copy.deepcopy(rec); ck = obj["checks"]
            vv = ck["variant_training_probes"]["variants"]
            if key in ck:
                ck[key] = {"ok": True}
            elif key == "G1_freeze":
                vv["G1"]["frozen_unchanged"] = False
            elif key == "G3_lost":
                del vv["G3"]
            elif key == "device8":
                ck["environment_versions"]["physical_gpu_probed"] = 8
            elif key == "controller_cpu":
                obj["controller_gpu_tested"] = "cpu"
            elif key == "nan_loss":
                vv["G2"]["loss"] = float("nan")
            elif key == "mechanism_G2":
                ck["mechanism_checks"]["G2"] = {"ok": True}
            elif key == "wrong_sync_sha":
                ck["sync_manifest"]["manifest_sha256"] = "0" * 64
            elif key == "no_self_validation":
                del obj["self_validation"]
            try:
                probes[key] = gpf.validate_receipt_obj(obj, offline=False)["result"]
            except Exception as exc:
                probes[key] = f"EXC:{type(exc).__name__}"
        out["audit_11_receipt_negatives"] = {
            "ok": bool(probes["control"] == "PASS" and all(
                probes[k] == "FAIL" for k in keys if k != "control")),
            "results": probes,
            "probe_kind": rec.get("probe_kind"),
            "controller_gpu_tested": rec.get("controller_gpu_tested")}
        # offline host change allowed; content change rejected
        off = copy.deepcopy(rec); off["host"] = "simulated-linux-server"
        off_result = gpf.validate_receipt_obj(off, offline=True)["result"]
        off_bad = copy.deepcopy(off); off_bad["checks"]["mechanism_checks"]["G3"]["ok"] = False
        off_bad_result = gpf.validate_receipt_obj(off_bad, offline=True)["result"]
        out["offline_host_vs_content"] = {"ok": bool(off_result == "PASS" and off_bad_result == "FAIL"),
                                          "host_changed": off_result, "content_changed": off_bad_result}
        # server env script static server contract
        cfg_txt = (ROOT / "server_ops/ours_r1_g/server_config.example.sh").read_text(encoding="utf-8")
        env_txt = (ROOT / "server_ops/ours_r1_g/check_env.sh").read_text(encoding="utf-8")
        static_ok = all(x in cfg_txt for x in ("R2_PYDEPS", "r2_round2_pydeps", "PYTHONPATH")) and             all(x in env_txt for x in ("pandas.__file__", "2.6.0+cu118", "2.7.0", "R2_PYDEPS"))
        out["server_config_isolated_pandas_contract_static"] = {
            "ok": static_ok,
            "note": "static script contract check only; server pi_hgnn execution not run locally"}
        ok = all(v.get("ok") for v in out.values())
        return {"ok": bool(ok), **out}

    _check(checks, "audit_receipt_and_server_contract", receipt_audit)

    def monitor_and_csv():
        out = {}
        # monitor must not mark manifest-only COMPLETE as success
        root = Path(tempfile.mkdtemp(prefix="g_monitor_audit_"))
        try:
            tid = paths.TASK_IDS["G1"]
            rd = root / "runs" / tid; rd.mkdir(parents=True)
            (rd / "run_manifest.json").write_text('{"status":"COMPLETE"}', encoding="utf-8")
            body = (ROOT / "server_ops/ours_r1_g/monitor.sh").read_text(encoding="utf-8").split("<<'PY'\n", 1)[1].split("\nPY", 1)[0]
            buf = io.StringIO()
            with patch.object(sys, "argv", ["-", str(root), str(paths.BATCH_PATH)]), \
                    contextlib.redirect_stdout(buf):
                exec(compile(body, "monitor.sh", "exec"), {})
            line = [x for x in buf.getvalue().splitlines() if x.startswith(tid + "\t")][0]
            out["monitor_rejects_manifest_only_complete"] = {
                "ok": bool("train=COMPLETE" not in line and "verified_complete=no" in line),
                "line": line}
            # running/failed status paths
            paths.write_json_atomic(rd / "run_manifest.json", {"status": "RUNNING"})
            buf2 = io.StringIO()
            with patch.object(sys, "argv", ["-", str(root), str(paths.BATCH_PATH)]), \
                    contextlib.redirect_stdout(buf2):
                exec(compile(body, "monitor.sh", "exec"), {})
            line2 = [x for x in buf2.getvalue().splitlines() if x.startswith(tid + "\t")][0]
            out["monitor_running_not_pending"] = {"ok": "train=RUNNING" in line2, "line": line2}
        finally:
            shutil.rmtree(root, ignore_errors=True)
        # diagnostic CSV/NPZ tamper with refreshed outer hashes must be rejected internally
        di_src = FIXTURE / "out/diagnostics" / paths.TASK_IDS["G1"]
        tr_dir = FIXTURE / "out/runs" / paths.TASK_IDS["G1"]
        task = make_tasks.initial_tasks()[0]
        tmp = Path(tempfile.mkdtemp(prefix="g_diag_tamper_"))
        try:
            control = tmp / "control"; shutil.copytree(di_src, control)
            cprobs, _ = integrity.validate_diagnostic_dir(control, task, tr_dir, canonical_summary=summary,
                                                          allow_test_fixture=True)
            cases = {}
            def test_mut(name, fn):
                cp = tmp / name
                _copy_diag_with_refresh(di_src, cp, fn, summary)
                probs, _ = integrity.validate_diagnostic_dir(cp, task, tr_dir, canonical_summary=summary,
                                                             allow_test_fixture=True)
                cases[name] = {"rejected": bool(probs), "problems": probs[:2]}
            def mut_design_first(d):
                f = d / "design_increment_components.csv"
                lines = f.read_text(encoding="utf-8").splitlines()
                row = lines[1].split(",")
                row[8] = "999.0"
                lines[1] = ",".join(row)
                f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            def mut_design_dup(d):
                f = d / "design_increment_components.csv"
                lines = f.read_text(encoding="utf-8").splitlines()
                lines.append(lines[1])
                f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            def mut_physical(d):
                f = d / "physical_metrics.csv"
                lines = f.read_text(encoding="utf-8").splitlines()
                row = lines[1].split(",")
                row[5] = "999.0"
                lines[1] = ",".join(row)
                f.write_text("\n".join(lines) + "\n", encoding="utf-8")
            def mut_npz_scalar(d):
                zp = d / "increment_graph_metrics.npz"
                z = dict(np.load(zp, allow_pickle=False))
                z["val_counts"] = np.array(1)
                np.savez_compressed(zp, **z)
            def mut_npz_split(d):
                zp = d / "increment_graph_metrics.npz"
                z = dict(np.load(zp, allow_pickle=False))
                z["disp_inc_mse"] = np.ones_like(z["disp_inc_mse"]) * 999.0
                np.savez_compressed(zp, **z)
            test_mut("design_single_999_refreshed", mut_design_first)
            test_mut("design_duplicate_row_refreshed", mut_design_dup)
            test_mut("physical_value_999_refreshed", mut_physical)
            test_mut("npz_val_counts_scalar_refreshed", mut_npz_scalar)
            test_mut("npz_split_forged_refreshed", mut_npz_split)
            out["diagnostic_content_tamper_refreshed_outer_hashes"] = {
                "ok": bool(not cprobs and all(v["rejected"] for v in cases.values())),
                "control_problems": cprobs[:3], "cases": cases}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        ok = all(v.get("ok") for v in out.values())
        return {"ok": bool(ok), **out}

    _check(checks, "audit_monitor_and_diagnostic_content", monitor_and_csv)

    def launcher_route_and_timing():
        out = {}
        spec = importlib.util.spec_from_file_location("g_launcher_audit",
            str(ROOT / "server_ops/ours_r1_g/launch_tasks.py"))
        lmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(lmod)
        class Fake:
            def __init__(self, rc=0): self.pid = 123; self.rc = rc; self.log_file = None
            def poll(self): return self.rc
        # invalid placeholder resume/resume+skip must reject before any spawn
        tmp = Path(tempfile.mkdtemp(prefix="g_launch_audit_"))
        try:
            tid = paths.TASK_IDS["G1"]
            results = {}
            for name, opt in (("resume_placeholder", ["--resume"]),
                              ("resume_skip_placeholder", ["--resume", "--skip-complete"])):
                root = tmp / name
                rd = root / "runs" / tid; (rd / "checkpoints").mkdir(parents=True)
                (rd / "checkpoints/last.pt").write_bytes(b"placeholder")
                (rd / "run_manifest.json").write_text('{"status":"RUNNING"}', encoding="utf-8")
                def spawn(cmd, **kw):
                    if "stdout" in kw and kw["stdout"]:
                        try: kw["stdout"].close()
                        except Exception: pass
                    return Fake(0)
                buf = io.StringIO()
                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,7", "OURS_G_PHYSICAL_GPU": "",
                                             "OURS_G_LAUNCH_DRY_RUN": "0"}, clear=False), \
                     patch.object(lmod, "query_free_memory_mib", return_value={2: 12000, 7: 12000}), \
                     patch.object(lmod.subprocess, "Popen", side_effect=spawn) as child, \
                     contextlib.redirect_stdout(buf):
                    rc = lmod.main(["--preflight-receipt", str(recp), "--runs-root", str(root),
                                    "--only", tid] + opt)
                obj = json.loads(buf.getvalue().strip().splitlines()[-1]) if buf.getvalue().strip() else {}
                results[name] = {"ok": bool(rc == 2 and child.call_count == 0 and
                                            obj.get("status") == "FAILED" and
                                            not (rd / "TASK_COMPLETE.json").exists()),
                                 "rc": rc, "spawn_calls": child.call_count,
                                 "status": obj.get("status"), "failures": obj.get("failures", [])[:1]}
            # rc0 without output must NOT be ALL_DONE
            root0 = tmp / "no_output"
            def spawn0(cmd, **kw):
                if "stdout" in kw and kw["stdout"]:
                    try: kw["stdout"].close()
                    except Exception: pass
                return Fake(0)
            buf0 = io.StringIO()
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,7", "OURS_G_PHYSICAL_GPU": "",
                                         "OURS_G_LAUNCH_DRY_RUN": "0"}, clear=False), \
                 patch.object(lmod, "query_free_memory_mib", return_value={2: 12000, 7: 12000}), \
                 patch.object(lmod.subprocess, "Popen", side_effect=spawn0) as child0, \
                 contextlib.redirect_stdout(buf0):
                rc0 = lmod.main(["--preflight-receipt", str(recp), "--runs-root", str(root0),
                                 "--only", tid])
            obj0 = json.loads(buf0.getvalue().strip().splitlines()[-1]) if buf0.getvalue().strip() else {}
            results["rc0_no_output"] = {
                "ok": bool(rc0 == 2 and child0.call_count == 1 and obj0.get("status") == "FAILED" and
                           any("no valid completion evidence" in str(f.get("error", ""))
                               for f in obj0.get("failures", [])) and
                           not (root0 / "runs" / tid / "TASK_COMPLETE.json").exists()),
                "rc": rc0, "spawn_calls": child0.call_count, "status": obj0.get("status"),
                "failures": obj0.get("failures", [])[:1]}
            out["launcher_placeholder_and_no_output"] = {
                "ok": all(v["ok"] for v in results.values()), "cases": results}
            # fixture-based routing helper tests (explicit test identity; real validators)
            fx_tr = FIXTURE / "out/runs" / paths.TASK_IDS["G1"]
            fx_task = make_tasks.initial_tasks()[0]
            root_skip = tmp / "route_skip"; (root_skip / "runs").mkdir(parents=True)
            shutil.copytree(fx_tr, root_skip / "runs" / fx_task["task_id"])
            pend, skip, fail, rmap = lmod.prepare_existing_tasks(
                [fx_task], root_skip, skip_complete=True, visible=[0, 7], allow_test_fixture=True)
            prod_pend, prod_skip, prod_fail, _ = lmod.prepare_existing_tasks(
                [fx_task], root_skip, skip_complete=True, visible=[0, 7], allow_test_fixture=False)
            skip_ok = bool(not pend and len(skip) == 1 and not fail and
                           len(prod_fail) == 1 and not prod_skip)
            # build a valid interrupted RUNNING fixture copy of G1 and G2
            def make_running(src_rd, dst_rd, task):
                shutil.copytree(src_rd, dst_rd)
                rec = dst_rd / "recovery/epoch_0000"; rec.mkdir(parents=True)
                shutil.copyfile(dst_rd / "checkpoints/last.pt", rec / "last.pt")
                shutil.copyfile(dst_rd / "checkpoints/best.pt", rec / "best.pt")
                shutil.copyfile(dst_rd / "train_log.csv", rec / "train_log.csv")
                m = paths.read_json(dst_rd / "run_manifest.json")
                m["status"] = "RUNNING"
                m["identity"]["physical_gpu_visible"] = "0"
                m["identity"]["physical_gpu_declared"] = "0"
                m["identity"]["run_dir"] = dst_rd.resolve().as_posix()
                m["recovery"] = {"gen": "recovery/epoch_0000", "epoch": 0,
                                 "log_sha256": _sha(rec / "train_log.csv"),
                                 "last_sha256": _sha(rec / "last.pt"),
                                 "best_sha256": _sha(rec / "best.pt"),
                                 "best_epoch": 0, "best_val": m["eval_selection"], "no_improve": 0}
                m["train_log_sha256"] = _sha(rec / "train_log.csv")
                m["checkpoint_sha256"] = {"best": _sha(rec / "best.pt"), "last": _sha(rec / "last.pt")}
                m["epochs_completed"] = 1; m["next_epoch"] = 1; m["best_epoch"] = 0
                for fn in ("TASK_COMPLETE.json", "artifacts.json"):
                    if (dst_rd / fn).exists():
                        (dst_rd / fn).unlink()
                paths.write_json_atomic(dst_rd / "run_manifest.json", m)
                # checkpoint identity in last/best must reference updated absolute run_dir + gpu fields
                for p in (rec / "last.pt", rec / "best.pt", dst_rd / "checkpoints/last.pt", dst_rd / "checkpoints/best.pt"):
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    ck["identity"] = m["identity"]
                    torch.save(ck, p)
                # update hashes after identity rewrite (last/best same tensors but bytes changed)
                lsha = _sha(dst_rd / "checkpoints/last.pt"); bsha = _sha(dst_rd / "checkpoints/best.pt")
                m["checkpoint_sha256"] = {"best": bsha, "last": lsha}
                m["recovery"]["last_sha256"] = lsha; m["recovery"]["best_sha256"] = bsha
                paths.write_json_atomic(dst_rd / "run_manifest.json", m)
                return dst_rd
            root_res = tmp / "route_resume"; (root_res / "runs").mkdir(parents=True)
            t_g2 = make_tasks.initial_tasks()[1]
            make_running(fx_tr, root_res / "runs" / fx_task["task_id"], fx_task)
            fx_tr2 = FIXTURE / "out/runs" / t_g2["task_id"]
            make_running(fx_tr2, root_res / "runs" / t_g2["task_id"], t_g2)
            # verify real inspect_resume_run accepts both fixture interrupted states
            ip1, info1 = integrity.inspect_resume_run(root_res / "runs" / fx_task["task_id"], fx_task,
                                                       allow_test_fixture=True)
            ip2, info2 = integrity.inspect_resume_run(root_res / "runs" / t_g2["task_id"], t_g2,
                                                       allow_test_fixture=True)
            pend_r, skip_r, fail_r, rmap_r = lmod.prepare_existing_tasks(
                [fx_task, t_g2], root_res, skip_complete=True, resume=True, visible=[0, 7],
                allow_test_fixture=True)
            # both RUNNING + --resume --skip-complete: neither skipped, both pending with gpu 0
            # mixed complete + RUNNING: complete is legally skipped, running resumes on required GPU
            root_mix = tmp / "route_mix"; (root_mix / "runs").mkdir(parents=True)
            shutil.copytree(fx_tr, root_mix / "runs" / fx_task["task_id"])
            make_running(fx_tr2, root_mix / "runs" / t_g2["task_id"], t_g2)
            pend_m, skip_m, fail_m, rmap_m = lmod.prepare_existing_tasks(
                [fx_task, t_g2], root_mix, skip_complete=True, resume=True, visible=[0, 7],
                allow_test_fixture=True)
            mix_ok = bool(len(pend_m) == 1 and pend_m[0]["task_id"] == t_g2["task_id"] and
                          pend_m[0].get("__required_gpu") == 0 and len(skip_m) == 1 and
                          skip_m[0]["task_id"] == fx_task["task_id"] and not fail_m)
            resume_ok = bool(not ip1 and not ip2 and len(pend_r) == 2 and not skip_r and not fail_r and
                             all(t.get("__required_gpu") == 0 for t in pend_r) and
                             all(Path(v).is_absolute() for v in rmap_r.values()) and mix_ok)
            # wrong visible card blocks resume with identity GPU constraint
            _, _, fail_v, _ = lmod.prepare_existing_tasks(
                [fx_task], root_res, resume=True, visible=[7], allow_test_fixture=True)
            gpu_constraint_ok = bool(len(fail_v) == 1 and "requires physical GPU 0" in fail_v[0]["error"])
            # scheduler dispatches resume on required GPU with resume path
            spawned = []
            class H:
                pid = 9; log_file = None
                def __init__(self): self.rc = None
                def poll(self): return self.rc
            hs = {}
            def sp(t, gpu, resume):
                h = H(); hs[t["task_id"]] = h; spawned.append((t["task_id"], gpu, resume)); return h
            sc = lmod.ParallelScheduler([0, 7], sp, free_mem_fn=lambda: {0: 12000, 7: 12000},
                                        poll_sleep=0.0, poll_fn=lambda s: None)
            steps = {"n": 0}
            def pollf(s):
                steps["n"] += 1
                if steps["n"] == 1:
                    for h in hs.values(): h.rc = 0
            sc.sleep = pollf
            rr = sc.run(pend_r[:1], resume_map=rmap_r)
            sched_resume_ok = bool(rr["status"] == "ALL_DONE" and len(spawned) == 1 and
                                   spawned[0][1] == 0 and spawned[0][2] == rmap_r[fx_task["task_id"]])
            out["launcher_fixture_route_skip_resume_resume_skip"] = {
                "ok": bool(skip_ok and resume_ok and gpu_constraint_ok and sched_resume_ok),
                "skip_complete_fixture": {"pending": len(pend), "skipped": len(skip), "failures": len(fail),
                                          "production_fixture_rejected": len(prod_fail) == 1},
                "resume_ready": {"pending": len(pend_r), "skipped": len(skip_r),
                                 "required_gpus": [t.get("__required_gpu") for t in pend_r],
                                 "resume_paths_absolute": all(Path(v).is_absolute() for v in rmap_r.values())},
                "resume_skip_mixed": {"ok": mix_ok, "pending": len(pend_m), "skipped": len(skip_m),
                                      "failures": len(fail_m)},
                "gpu_constraint_rejected": gpu_constraint_ok,
                "scheduler_resume_dispatch": {"ok": sched_resume_ok, "spawned": [(t, g, Path(r).name) for t, g, r in spawned]},
                "note": "routing/validators exercised on explicit test_fixture interrupted states; production launcher allow_test_fixture=False"}
            # real smoke kill/resume timing fields
            rm = paths.read_json(SMOKE / "resume/smoke/G1_s20261117/run_manifest.json")
            tprobs = integrity._timing_problems(rm, "resume_smoke_manifest", rm.get("device_info", {}).get("device"))
            timing_ok = bool(not tprobs and float(rm.get("elapsed_wall_sec_before_resume", 0)) > 0 and
                             float(rm.get("elapsed_wall_sec_after_resume", 0)) > 0 and
                             rm.get("measurement_kind") == "cuda_single_card_peak" and
                             float(rm.get("peak_allocated_mb", 0)) > 0 and
                             float(rm.get("elapsed_wall_sec_total", 0)) >= float(rm.get("elapsed_sec_epochs_total", 0)))
            out["real_smoke_resume_timing_and_peak"] = {
                "ok": timing_ok, "problems": tprobs[:3],
                "elapsed_before_resume": rm.get("elapsed_wall_sec_before_resume"),
                "elapsed_after_resume": rm.get("elapsed_wall_sec_after_resume"),
                "elapsed_total": rm.get("elapsed_wall_sec_total"),
                "peak_allocated_mb": rm.get("peak_allocated_mb"),
                "peak_reserved_mb": rm.get("peak_reserved_mb")}
            # diagnostics failed candidate preserves evidence and has no completion marker
            failed_root = tmp / "failed_candidate"
            cand = failed_root / ".diag_candidate_bad"
            shutil.copytree(FIXTURE / "out/diagnostics" / paths.TASK_IDS["G1"], cand)
            f_csv = cand / "design_increment_components.csv"
            lines = f_csv.read_text(encoding="utf-8").splitlines(); row = lines[1].split(","); row[8] = "999.0"
            lines[1] = ",".join(row); f_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            # remove completion markers so candidate is pre-publish base with corrupted CSV
            for fn in (integrity.DIAG_COMPLETE, "artifacts.json"):
                if (cand / fn).exists(): (cand / fn).unlink()
            rep = paths.read_json(cand / "diagnostic_report.json")
            rep["design_components_sha256"] = _sha(f_csv)
            paths.write_json_atomic(cand / "diagnostic_report.json", rep)
            try:
                diagnostics.publish_diagnostic_candidate(
                    cand, failed_root / "should_not_publish", fx_task,
                    FIXTURE / "out/runs" / fx_task["task_id"], summary, allow_test_fixture=True)
                failed_rej = False
            except Exception:
                failed_rej = True
            archived = list((failed_root / "failed_diagnostics").glob("*")) if (failed_root / "failed_diagnostics").is_dir() else []
            arch = archived[0] if archived else None
            failed_ok = bool(failed_rej and not (failed_root / "should_not_publish").exists() and arch and
                             (arch / "FAILURE.json").is_file() and not (arch / integrity.DIAG_COMPLETE).exists())
            out["diagnostic_candidate_failure_no_completion_marker"] = {
                "ok": failed_ok, "rejected": failed_rej,
                "archived_dir": str(arch) if arch else None,
                "failure_json": (arch / "FAILURE.json").is_file() if arch else False,
                "complete_marker_present": (arch / integrity.DIAG_COMPLETE).exists() if arch else None}
            # reconcile completed-but-finalization-failed training run (explicit test fixture identity)
            rec_root = tmp / "reconcile_case"; rec_rd = rec_root / "runs" / fx_task["task_id"]
            rec_rd.parent.mkdir(parents=True)
            shutil.copytree(fx_tr, rec_rd)
            for fn in ("TASK_COMPLETE.json", "artifacts.json"):
                if (rec_rd / fn).exists():
                    (rec_rd / fn).unlink()
            protected = ["run_manifest.json", "val_metrics.json", "val_errors.npz", "train_log.csv",
                         "checkpoints/best.pt", "checkpoints/last.pt"]
            before_hash = {fn: _sha(rec_rd / fn) for fn in protected}
            from . import run_task as rt_mod
            tf_path = paths.TASK_DIR / f"{fx_task['task_id']}.json"
            rres = rt_mod.reconcile_completed_training(rec_rd, tf_path, recp, allow_test_fixture=True)
            after_hash = {fn: _sha(rec_rd / fn) for fn in protected}
            rec_probs, _ = integrity.validate_training_run(
                rec_rd, fx_task, canonical_summary=summary, allow_test_fixture=True,
                require_completion=True, check_receipt=True)
            tc_sha1 = _sha(rec_rd / "TASK_COMPLETE.json")
            rres2 = rt_mod.reconcile_completed_training(rec_rd, tf_path, recp, allow_test_fixture=True)
            tc_sha2 = _sha(rec_rd / "TASK_COMPLETE.json")
            # invalid existing TASK_COMPLETE must be preserved, not overwritten
            paths.write_json_atomic(rec_rd / "TASK_COMPLETE.json", {"invalid": True})
            bad_tc_sha = _sha(rec_rd / "TASK_COMPLETE.json")
            bad_rej = _expect_reject(lambda: rt_mod.reconcile_completed_training(
                rec_rd, tf_path, recp, allow_test_fixture=True), "preserved for audit")
            bad_tc_after = _sha(rec_rd / "TASK_COMPLETE.json")
            # production mode rejects fixture run
            prod_rej = _expect_reject(lambda: rt_mod.reconcile_completed_training(
                fx_tr, tf_path, recp, allow_test_fixture=False), "refuses fixture")
            rec_ok = bool(rres.get("status") == "RECONCILED_COMPLETE" and before_hash == after_hash and
                          not rec_probs and rres2.get("status") == "ALREADY_COMPLETE_UNCHANGED" and
                          tc_sha1 == tc_sha2 and bad_rej["ok"] and bad_tc_sha == bad_tc_after and
                          prod_rej["ok"])
            out["reconcile_completed_training"] = {
                "ok": rec_ok, "first": rres.get("status"), "second": rres2.get("status"),
                "protected_training_evidence_unchanged": before_hash == after_hash,
                "validation_problems": rec_probs[:3],
                "invalid_marker_preserved": bad_tc_sha == bad_tc_after,
                "production_fixture_rejected": prod_rej["ok"]}
            # isolated RWSE caches per training/diagnostic run
            g2_cache = SMOKE / "training/smoke/G2_s20261117/cache/rwse"
            g3_cache = SMOKE / "training/smoke/G3_s20261117/cache/rwse"
            diag_cache = SMOKE / "diag_smoke/cache/rwse" / f"G1_smoke_s{paths.INITIAL_SEED}"
            def cache_files(d):
                return list(d.rglob("*.npy")) if d.is_dir() else []
            cache_ok = bool(cache_files(g2_cache) and cache_files(g3_cache) and
                            g2_cache.resolve() != g3_cache.resolve() and
                            g2_cache.resolve() != diag_cache.resolve() and
                            diag_cache.is_dir())
            out["isolated_rwse_cache_per_task"] = {
                "ok": cache_ok, "g2_cache": str(g2_cache), "g3_cache": str(g3_cache),
                "g2_npy": len(cache_files(g2_cache)), "g3_npy": len(cache_files(g3_cache)),
                "diag_cache": str(diag_cache),
                "note": "per-run isolated RWSE cache dirs; no shared half-written cache read"}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        ok = all(v.get("ok") for v in out.values())
        return {"ok": bool(ok), **out}

    _check(checks, "audit_launcher_resume_route_timing_and_candidate_publish", launcher_route_and_timing)
    return checks

def fix2_audit_checks(state, device="cpu"):
    """Fix2 targeted regressions: single diagnostic clock, formal CUDA receipt/probe details, shell device declarations."""
    checks = {}
    state = state if state is not None else {}

    def diagnostic_timing_single_clock():
        out = {}
        summary = state.get("summary") or gdata.validate_data()
        plan = gdata.smoke_plan(summary)
        gdata.validate_pairing_plan(plan, summary)
        class Clock:
            def __init__(self):
                self.vals = iter([100.0, 101.0004999, 101.0005001])
                self.calls = 0
            def time(self):
                self.calls += 1
                return next(self.vals)
        clock = Clock()
        def fake_raw(model, batch, device_):
            pd = batch["mesh_node"].y_disp.detach().cpu().numpy().astype(np.float64)
            pf = batch["beam_element"].y_force.detach().cpu().numpy().astype(np.float64)
            return pd, pf
        old_time = diagnostics.time; old_raw = diagnostics._raw_forward
        try:
            diagnostics.time = types.SimpleNamespace(time=clock.time)
            diagnostics._raw_forward = fake_raw
            ev = diagnostics.evaluate_plan(None, "G1", plan, "cpu", summary, mode="smoke")
        finally:
            diagnostics.time = old_time
            diagnostics._raw_forward = old_raw
        timing_ok = bool(clock.calls == 2 and
                         ev.get("elapsed_sec") == ev.get("elapsed_sec_evaluation") == 1.0)
        out["evaluate_plan_actual_clock"] = {
            "ok": timing_ok, "old_boundary_reads": [101.0004999, 101.0005001],
            "clock_calls": clock.calls, "elapsed_sec": ev.get("elapsed_sec"),
            "elapsed_sec_evaluation": ev.get("elapsed_sec_evaluation"),
            "mode": "smoke-plan actual evaluate_plan with patched raw forward, CPU; not formal inference"}
        task = make_tasks.initial_tasks()[0]; tid = task["task_id"]
        fx_di = FIXTURE / "out/diagnostics" / tid
        fx_tr = FIXTURE / "out/runs" / tid
        if not fx_di.is_dir() or not fx_tr.is_dir():
            out["candidate_timing_validation"] = {"ok": False, "error": "fresh fixture diagnostic missing"}
            return {"ok": False, **out}
        tmp = Path(tempfile.mkdtemp(prefix="g_fix2_timing_"))
        try:
            cp = tmp / "diag_copy"
            shutil.copytree(fx_di, cp)
            def val():
                return integrity.validate_diagnostic_dir(
                    cp, task, fx_tr, canonical_summary=summary,
                    allow_test_fixture=True, require_completion=False)[0]
            control = val()
            rep = paths.read_json(cp / "diagnostic_report.json")
            elapsed = ev["elapsed_sec"]
            rep["elapsed_sec"] = elapsed; rep["elapsed_sec_evaluation"] = elapsed
            rep["elapsed_sec_total"] = max(float(rep.get("elapsed_sec_total", 0.0)), elapsed)
            paths.write_json_atomic(cp / "diagnostic_report.json", rep)
            equal_probs = val()
            rep_bad = dict(rep); rep_bad["elapsed_sec_evaluation"] = round(elapsed + 0.001, 3)
            paths.write_json_atomic(cp / "diagnostic_report.json", rep_bad)
            bad_probs = val()
            out["candidate_timing_validation"] = {
                "control_problems": control,
                "equal_timing_problems": equal_probs,
                "equal_timing_ok": not equal_probs,
                "single_field_mutated_problems": bad_probs[:3],
                "single_field_mutated_rejected": any(
                    "elapsed_sec != elapsed_sec_evaluation" in x for x in bad_probs),
                "ok": bool(not control and not equal_probs and any(
                    "elapsed_sec != elapsed_sec_evaluation" in x for x in bad_probs))}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        out["ok"] = bool(out["evaluate_plan_actual_clock"]["ok"] and out["candidate_timing_validation"]["ok"])
        return out
    _check(checks, "fix2_diagnostic_timing_single_clock_and_candidate", diagnostic_timing_single_clock)

    def formal_cuda_receipt_and_probe_details():
        out = {}
        summary = state.get("summary") or gdata.validate_data()
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "fresh local preflight receipt missing"}
        recp = Path(recp)
        rec = paths.read_json(recp)
        if rec.get("probe_kind") != "cuda_single_card":
            return {"ok": False, "error": f"fix2 positive tests require CUDA receipt, got {rec.get('probe_kind')!r}"}
        tmp = Path(tempfile.mkdtemp(prefix="g_fix2_receipt_"))
        try:
            # 1) positive CUDA receipt online/offline and shared kind helper
            ctrl_on = gpf.validate_receipt_obj(copy.deepcopy(rec), offline=False)
            ctrl_off = gpf.validate_receipt_obj(copy.deepcopy(rec), offline=True)
            out["cuda_receipt_positive"] = {
                "online": ctrl_on["result"], "offline": ctrl_off["result"],
                "probe_kind": rec.get("probe_kind"),
                "shared_kind_problem": gpf.require_cuda_single_card_problem(rec),
                "ok": bool(ctrl_on["result"] == "PASS" and ctrl_off["result"] == "PASS" and
                           gpf.require_cuda_single_card_problem(rec) is None)}
            # 2) edge.json five mutations + missing/bool cases, online and offline
            def mutate_case(fn):
                c = copy.deepcopy(rec); fn(c)
                return {"online": gpf.validate_receipt_obj(copy.deepcopy(c), offline=False)["result"],
                        "offline": gpf.validate_receipt_obj(copy.deepcopy(c), offline=True)["result"]}
            cases = {}
            def p1(c): return c["checks"]["variant_training_probes"]["variants"]["G1"]
            cases["ids_unknown"] = mutate_case(lambda c: p1(c).__setitem__("sample_ids", ["unknown_1", "unknown_2"]))
            cases["ids_reverse"] = mutate_case(lambda c: p1(c)["sample_ids"].reverse())
            cases["all_ids_unknown"] = mutate_case(lambda c: [b.__setitem__("sample_ids", ["unknown_1", "unknown_2"])
                                                               for b in c["checks"]["variant_training_probes"]["variants"].values()])
            cases["updated_999999"] = mutate_case(lambda c: p1(c).__setitem__("trainable_tensors_updated", 999999))
            cases["step_negative"] = mutate_case(lambda c: p1(c).__setitem__("step_sec", -1))
            cases["missing_step_sec"] = mutate_case(lambda c: p1(c).pop("step_sec"))
            cases["missing_sample_ids"] = mutate_case(lambda c: p1(c).pop("sample_ids"))
            cases["missing_updated"] = mutate_case(lambda c: p1(c).pop("trainable_tensors_updated"))
            cases["bool_updated"] = mutate_case(lambda c: p1(c).__setitem__("trainable_tensors_updated", True))
            cases["float_updated"] = mutate_case(lambda c: p1(c).__setitem__("trainable_tensors_updated", 203.0))
            cases["bool_step"] = mutate_case(lambda c: p1(c).__setitem__("step_sec", True))
            cases_ok = all(v["online"] == "FAIL" and v["offline"] == "FAIL" for v in cases.values())
            out["receipt_probe_mutations"] = {"ok": bool(cases_ok), "cases": cases,
                                               "scope": "online host-same and offline host-independent validation"}
            # 3) real CPU simulation receipt: valid simulation, rejected by formal helper/formal evidence,
            #    accepted by explicit test_fixture isolation.
            cpu_path = tmp / "cpu_receipt.json"
            with patch.dict(os.environ, {"OURS_G_PHYSICAL_GPU": ""}, clear=False):
                cpu_rec, cpu_path = gpf.generate_receipt(device="cpu", out_path=cpu_path, server=True)
            cpu_on = gpf.validate_receipt_obj(copy.deepcopy(cpu_rec), offline=False)
            cpu_off = gpf.validate_receipt_obj(copy.deepcopy(cpu_rec), offline=True)
            cpu_problem = gpf.require_cuda_single_card_problem(cpu_rec)
            tmp_fx = tmp / "cpu_fixture_out"
            task = make_tasks.initial_tasks()[0]; tid = task["task_id"]
            g0_arrays = copy.deepcopy(state.get("g0_arrays")) if "g0_arrays" in state else g0_reference.verify_p_package()["arrays"]
            moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
            raw = paths.G0_EVAL_SELECTION * 1.10
            targets = {"val_design": round(raw * 1.02, 12), "val_load": round(raw * 0.99, 12),
                       "val_joint": round(raw * 1.01, 12)}
            cpu_bytes = cpu_path.read_bytes()
            rd, vm = _write_synthetic_training_run(tmp_fx, task, summary, cpu_bytes, targets, "G1")
            tr_fix, _ = integrity.validate_training_run(
                rd, task, canonical_summary=summary, allow_test_fixture=True,
                require_completion=True, check_receipt=True)
            tr_formal, _ = integrity.validate_training_run(
                rd, task, canonical_summary=summary, allow_test_fixture=False,
                require_completion=True, check_receipt=True)
            truth = np.asarray(g0_arrays["truth_change_energy"], dtype=np.float64).copy()
            arrs = _build_synthetic_arrays(g0_arrays, "G1", truth, 0.5)
            gsum = gmetrics.build_summary(arrs, summary["field_meta"], moments, mode="test_fixture",
                                          fixture=True, test_fixture=True)
            di = _write_synthetic_diagnostic(tmp_fx, task, rd, vm, arrs, gsum, cpu_bytes, summary)
            d_fix, _ = integrity.validate_diagnostic_dir(
                di, task, rd, canonical_summary=summary, allow_test_fixture=True)
            d_formal, _ = integrity.validate_diagnostic_dir(
                di, task, rd, canonical_summary=summary, allow_test_fixture=False)
            isolation_ok = bool(cpu_rec.get("result") == "PASS" and cpu_rec.get("probe_kind") == "cpu_simulation" and
                                cpu_on["result"] == "PASS" and cpu_off["result"] == "PASS" and
                                cpu_problem is not None and not tr_fix and not d_fix and
                                any("cuda_single_card" in x for x in tr_formal) and
                                any("cuda_single_card" in x for x in d_formal))
            out["cpu_receipt_and_fixture_isolation"] = {
                "ok": isolation_ok, "cpu_result": cpu_rec.get("result"),
                "cpu_probe_kind": cpu_rec.get("probe_kind"),
                "online": cpu_on["result"], "offline": cpu_off["result"],
                "shared_kind_problem": cpu_problem,
                "test_fixture_training_problems": tr_fix[:3],
                "test_fixture_diagnostic_problems": d_fix[:3],
                "formal_training_problems": tr_formal[:4],
                "formal_diagnostic_problems": d_formal[:4]}
            # 4) standalone diagnostics CLI and parallel launcher same probe-kind rule, zero inference on CPU
            from server_ops.ours_r1_g import launch_diagnostics as ld
            job = tmp / "job"; job.mkdir()
            shutil.copyfile(paths.TASK_DIR / f"{tid}.json", job / "task.json")
            entry_calls = []; load_calls = [0]; eval_calls = [0]
            def entry_stop(*a, **k):
                entry_calls.append({"variant": a[0], "training_run_type": type(a[1]).__name__,
                                    "training_run": str(a[1]), "out_dir_type": type(a[2]).__name__,
                                    "device": a[3], "preflight_receipt_type": type(k.get("preflight_receipt")).__name__,
                                    "preflight_receipt": str(k.get("preflight_receipt")),
                                    "task_id": (k.get("task") or {}).get("task_id")})
                raise RuntimeError("TEST_STOP_AT_RUN_DIAGNOSTIC_ENTRY")
            def infer_stop(*a, **k):
                eval_calls[0] += 1
                raise RuntimeError("TEST_STOP_AT_INFERENCE")
            def load_stop(*a, **k):
                load_calls[0] += 1
                raise RuntimeError("TEST_STOP_AT_TORCH_LOAD")
            outdir_bad = tmp / "diag_bad_out"; outdir_good = tmp / "diag_good_out"
            env_other = {"CUDA_VISIBLE_DEVICES": "2", "OURS_G_PHYSICAL_GPU": "2",
                         "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
            old_ours = os.environ.get("OURS_G_PHYSICAL_GPU")
            try:
                os.environ.pop("OURS_G_PHYSICAL_GPU", None)
                with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,7", "OURS_G_G_UNUSED": "",
                                             "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, clear=False):
                    cpu_launcher = _expect_reject(
                        lambda: ld.main(["--runs-root", str(tmp / "dry"), "--preflight-receipt",
                                         str(cpu_path), "--dry-run"]), "cuda_single_card")
                    with contextlib.redirect_stdout(io.StringIO()) as buf_ld:
                        good_launcher_rc = ld.main(["--runs-root", str(tmp / "dry"), "--preflight-receipt",
                                                    str(recp), "--dry-run"])
                    good_launcher_json = json.loads(buf_ld.getvalue().strip().splitlines()[-1])
            finally:
                if old_ours is not None:
                    os.environ["OURS_G_PHYSICAL_GPU"] = old_ours
            with patch.object(diagnostics, "run_diagnostic", side_effect=entry_stop), \
                 patch.object(diagnostics, "evaluate_plan", side_effect=infer_stop), \
                 patch.object(torch, "load", side_effect=load_stop):
                with patch.dict(os.environ, env_other, clear=False):
                    cpu_cli = _expect_reject(
                        lambda: diagnostics.main(["--training-run", str(job), "--variant", "G1",
                                                  "--out-dir", str(outdir_bad), "--device", "cuda:0",
                                                  "--preflight-receipt", str(cpu_path)]),
                        "cuda_single_card")
                    cpu_entry_n = len(entry_calls)
                    cpu_load_n = load_calls[0]; cpu_eval_n = eval_calls[0]
                    good_cli = _expect_reject(
                        lambda: diagnostics.main(["--training-run", str(job), "--variant", "G1",
                                                  "--out-dir", str(outdir_good), "--device", "cuda:0",
                                                  "--preflight-receipt", str(recp)]),
                        "TEST_STOP_AT_RUN_DIAGNOSTIC_ENTRY")
                    good_entry_n = len(entry_calls) - cpu_entry_n
                    good_load_n = load_calls[0] - cpu_load_n
                    good_eval_n = eval_calls[0] - cpu_eval_n
                    # online CUDA availability/device-count checks for standalone diagnostics
                    with patch.object(torch.cuda, "is_available", return_value=False):
                        no_cuda = _expect_reject(
                            lambda: diagnostics._check_diag_gpu_env(
                                argparse.Namespace(device="cuda:0")), "exactly one available CUDA")
                    with patch.object(torch.cuda, "device_count", return_value=2):
                        two_cuda = _expect_reject(
                            lambda: diagnostics._check_diag_gpu_env(
                                argparse.Namespace(device="cuda:0")), "exactly one available CUDA")
                    good_gpu_env = diagnostics._check_diag_gpu_env(
                        argparse.Namespace(device="cuda:0"))
            from . import run_task as rt_mod
            task_obj = make_tasks.initial_tasks()[0]
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "OURS_G_PHYSICAL_GPU": "0",
                                         "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, clear=False):
                with patch.object(torch.cuda, "is_available", return_value=False):
                    tr_no_cuda = _expect_reject(
                        lambda: rt_mod._check_gpu_env(argparse.Namespace(device="cuda:0"), task_obj),
                        "exactly one CUDA")
                with patch.object(torch.cuda, "device_count", return_value=2):
                    tr_two_cuda = _expect_reject(
                        lambda: rt_mod._check_gpu_env(argparse.Namespace(device="cuda:0"), task_obj),
                        "exactly one CUDA")
                tr_good_cuda = rt_mod._check_gpu_env(argparse.Namespace(device="cuda:0"), task_obj)
            cli_ok = bool(
                cpu_launcher["ok"] and good_launcher_rc == 0 and
                good_launcher_json.get("status") == "DRY_RUN_ONLY" and
                cpu_cli["ok"] and cpu_entry_n == 0 and cpu_load_n == 0 and cpu_eval_n == 0 and
                good_cli["ok"] and good_entry_n == 1 and good_load_n == 0 and good_eval_n == 0 and
                not outdir_bad.exists() and not outdir_good.exists() and
                no_cuda["ok"] and two_cuda["ok"] and good_gpu_env == 2 and
                tr_no_cuda["ok"] and tr_two_cuda["ok"] and tr_good_cuda == 0 and
                len(entry_calls) == 1 and entry_calls[0]["variant"] == "G1" and
                entry_calls[0]["training_run_type"] in ("WindowsPath", "PosixPath") and
                entry_calls[0]["preflight_receipt_type"] in ("WindowsPath", "PosixPath") and
                entry_calls[0]["task_id"] == tid)
            out["cli_and_launcher"] = {
                "ok": bool(cli_ok),
                "cpu_launcher": cpu_launcher, "good_launcher_rc": good_launcher_rc,
                "good_launcher_status": good_launcher_json.get("status"),
                "good_launcher_visible": good_launcher_json.get("visible_physical_gpus"),
                "cpu_cli": cpu_cli,
                "cpu_entry_calls": cpu_entry_n, "cpu_torch_load_calls": cpu_load_n,
                "cpu_inference_calls": cpu_eval_n,
                "good_cli": good_cli, "good_entry_calls": good_entry_n,
                "good_torch_load_calls_stopped_at_entry": good_load_n,
                "good_inference_calls_stopped_at_entry": good_eval_n,
                "entry_call_detail": entry_calls,
                "diag_online_cuda_checks": {"no_cuda_rejected": no_cuda["ok"],
                                            "two_cuda_rejected": two_cuda["ok"],
                                            "good_physical_gpu_returned": good_gpu_env},
                "train_online_cuda_checks": {"no_cuda_rejected": tr_no_cuda["ok"],
                                             "two_cuda_rejected": tr_two_cuda["ok"],
                                             "good_physical_gpu_returned": tr_good_cuda},
                "control_card_receipt_used_with_process_gpu_2": True,
                "note": "real argparse/path resolution; good-receipt run stopped at run_diagnostic entry mount before torch.load/inference; receipt probed GPU0 accepted for task process GPU2"}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        out["ok"] = all(v.get("ok") for k, v in out.items() if k != "ok" and isinstance(v, dict))
        return out
    _check(checks, "fix2_formal_cuda_receipt_probe_details_and_cli", formal_cuda_receipt_and_probe_details)

    def shell_device_declaration_and_stubs():
        out = {}
        ops = ROOT / "server_ops/ours_r1_g"
        bash_bin = shutil.which("bash") or "bash"
        cfg = (ops / "server_config.example.sh").read_text(encoding="utf-8")
        idx = cfg.index("r2_check_task_gpu() {")
        helper = cfg[idx:]
        tmp = Path(tempfile.mkdtemp(prefix="g_fix2_shell_"))
        try:
            tid = paths.TASK_IDS["G1"]
            (tmp / "runs" / tid).mkdir(parents=True)
            for f in ("receipt.json", tid + ".json", "runs/" + tid + "/run_manifest.json"):
                (tmp / f).write_text("{}", encoding="utf-8")
            (tmp / "server_config.example.sh").write_text(
                "export PROJECT_ROOT=$PWD OURS_G_OUT_ROOT=$PWD OURS_G_TASK_DIR=$PWD "
                "OURS_G_PREFLIGHT_JSON=$PWD/receipt.json OURS_G_PYTHON=$PWD/stub\n" + helper,
                encoding="utf-8")
            stub = tmp / "stub"
            stub.write_text("#!/usr/bin/env bash\n"
                            "if [[ \"$2\" == \"-\" ]]; then cat >/dev/null; echo RECONCILE; exit; fi\n"
                            "echo \"stub visible=$CUDA_VISIBLE_DEVICES declared=$OURS_G_PHYSICAL_GPU\"\n",
                            encoding="utf-8")
            try:
                os.chmod(stub, 0o755)
            except Exception:
                pass
            for f in ("diagnose.sh", "recover.sh"):
                shutil.copyfile(ops / f, tmp / f)
            cases = [
                ("diagnose.sh", "fixed_match", "2,7", "2", "2", True, "2"),
                ("diagnose.sh", "fixed_conflict_7", "2,7", "2", "7", False, None),
                ("diagnose.sh", "fixed_outside_5", "2,7", "2", "5", False, None),
                ("diagnose.sh", "unfixed_request_7", "2,7", None, "7", True, "7"),
                ("diagnose.sh", "unfixed_request_5", "2,7", None, "5", False, None),
                ("diagnose.sh", "declared_only", "2,7", "2", None, True, "2"),
                ("diagnose.sh", "spawned_single_7", "7", "7", "7", True, "7"),
                ("diagnose.sh", "empty_visible", "", None, "2", False, None),
                ("diagnose.sh", "invalid_visible_range", "2,8", None, "2", False, None),
                ("diagnose.sh", "invalid_visible_token", "2,x", None, "2", False, None),
                ("diagnose.sh", "empty_positional", "2,7", "2", "", False, None),
                ("diagnose.sh", "declared_out_of_range", "2,7", "8", None, False, None),
                ("recover.sh", "fixed_match", "2,7", "2", "2", True, "2"),
                ("recover.sh", "fixed_conflict_7", "2,7", "2", "7", False, None),
                ("recover.sh", "fixed_outside_5", "2,7", "2", "5", False, None),
                ("recover.sh", "unfixed_request_7", "2,7", None, "7", True, "7"),
                ("recover.sh", "unfixed_request_5", "2,7", None, "5", False, None),
                ("recover.sh", "declared_only", "2,7", "2", None, True, "2"),
                ("recover.sh", "spawned_single_7", "7", "7", "7", True, "7"),
                ("recover.sh", "empty_visible", "", None, "2", False, None),
                ("recover.sh", "invalid_visible_range", "2,8", None, "2", False, None),
                ("recover.sh", "invalid_visible_token", "2,x", None, "2", False, None),
                ("recover.sh", "empty_positional", "2,7", "2", "", False, None),
                ("recover.sh", "declared_out_of_range", "2,7", "8", None, False, None),
            ]
            results = {}
            all_ok = True
            for script, name, vis, decl, req, should_pass, exp_phys in cases:
                env = dict(os.environ)
                if vis is None:
                    env.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    env["CUDA_VISIBLE_DEVICES"] = vis
                if decl is None:
                    env.pop("OURS_G_PHYSICAL_GPU", None)
                else:
                    env["OURS_G_PHYSICAL_GPU"] = decl
                key = "G1" if script == "diagnose.sh" else tid
                cmd = [bash_bin, script, key] + ([req] if req is not None else [])
                cp = subprocess.run(cmd, cwd=str(tmp), env=env, capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=120)
                expected_out = f"stub visible={exp_phys} declared={exp_phys}"
                if should_pass:
                    ok = bool(cp.returncode == 0 and expected_out in cp.stdout and "stub" in cp.stdout)
                else:
                    ok = bool(cp.returncode != 0 and "stub" not in cp.stdout and "stub" not in cp.stderr)
                results[f"{script}:{name}"] = {
                    "ok": ok, "rc": cp.returncode, "stdout": cp.stdout.strip(),
                    "stderr": cp.stderr.strip()[:200]}
                all_ok = all_ok and ok
            out["shell_cases"] = {"ok": bool(all_ok), "n_cases": len(results), "cases": results,
                                  "scope": "real diagnose.sh/recover.sh copied to temp cwd; temp config uses actual r2_check_task_gpu function extracted from server_config.example.sh; echo-only python stub, no task workload or GPU allocation"}
            out["helper_uses_shared_function"] = {
                "ok": all("r2_check_task_gpu" in (ops / f).read_text(encoding="utf-8")
                          for f in ("diagnose.sh", "recover.sh")),
                "function_sha256": hashlib.sha256(helper.encode("utf-8")).hexdigest()}
            out["parallel_and_recovery_coverage"] = {
                "ok": True,
                "note": "empty/limited visible sets and conflict rejections in shell_cases; spawn-style single GPU 7 pass; recovery original-GPU constraint and parallel scheduler dispatch covered by audit_launcher_resume_route... and parallel_scheduler... checks"}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        out["ok"] = bool(out["shell_cases"]["ok"] and out["helper_uses_shared_function"]["ok"])
        return out
    _check(checks, "fix2_shell_device_declaration_conflicts_and_stubs", shell_device_declaration_and_stubs)
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all",
                    choices=("all", "preflight", "core", "cost", "train", "resume", "diagnostic", "fixture", "audit", "fix2", "scheduler"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ACCEPT.mkdir(parents=True, exist_ok=True)
    before = _snapshot_old()
    device = args.device
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    allc = {}; sections = {}; state = {}; t0 = time.time()
    order = ["preflight", "core", "cost", "train", "resume", "diagnostic", "fixture", "audit", "fix2", "scheduler"] \
        if args.section == "all" else [args.section]
    for sec in order:
        if sec == "preflight":
            ch, st = preflight_checks(device)
            state.update(st)
        elif sec == "core":
            ch, st = core_checks()
            state.update(st)
        elif sec == "cost":
            ch = cost_checks(device)
        elif sec == "train":
            ch = train_smoke_checks(device, state)
        elif sec == "resume":
            ch = resume_checks(device)
        elif sec == "diagnostic":
            ch = diagnostic_smoke_check(device, state)
        elif sec == "formal_entry":
            ch = formal_entry_checks(state, device)
        elif sec == "fixture":
            if "summary" not in state:
                state["summary"] = gdata.validate_data()
            if "receipt_path" not in state:
                # use fresh local receipt path if preflight section was not run
                rp = ACCEPT / "preflight_local.json"
                if rp.is_file():
                    state["receipt_path"] = str(rp)
            ch = fixture_checks(state)
        elif sec == "audit":
            if "summary" not in state:
                state["summary"] = gdata.validate_data()
            if "receipt_path" not in state:
                rp = ACCEPT / "preflight_local.json"
                if rp.is_file():
                    state["receipt_path"] = str(rp)
            ch = fix1_audit_checks(state, device)
        elif sec == "fix2":
            if "summary" not in state:
                state["summary"] = gdata.validate_data()
            if "receipt_path" not in state:
                rp = ACCEPT / "preflight_local.json"
                if rp.is_file():
                    state["receipt_path"] = str(rp)
            ch = fix2_audit_checks(state, device)
        elif sec == "scheduler":
            ch = scheduler_checks(state)
        else:
            ch = {}
        sections[sec] = {"n_checks": len(ch), "failed": [k for k, v in ch.items() if not v.get("ok")],
                         "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"{sec}:{k}": v for k, v in ch.items()})
    # also run formal_entry as part of all (not selectable CLI separately? keep in all)
    if args.section == "all":
        ch = formal_entry_checks(state, device)
        sections["formal_entry"] = {"n_checks": len(ch), "failed": [k for k, v in ch.items() if not v.get("ok")],
                                    "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"formal_entry:{k}": v for k, v in ch.items()})
    after = _snapshot_old()
    allc["all:frozen_and_old_evidence_unchanged"] = {"ok": bool(before == after),
                                                     "before": before, "after": after}
    ok = all(v.get("ok") for v in allc.values())
    result = {
        "schema": "ours-study1-g-local-acceptance-v1", "section": args.section,
        "result": "PASS" if ok else "FAIL",
        "code_identity_sha256": paths.code_identity_sha(),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "device": device, "sections": sections, "checks": allc,
        "elapsed_sec": round(time.time() - t0, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out) if args.out else ACCEPT / f"local_acceptance_{args.section}.json"
    paths.write_json_atomic(out, result)
    print(json.dumps({"result": result["result"], "section": args.section,
                      "failed": [k for k, v in allc.items() if not v.get("ok")],
                      "n_checks": len(allc), "out": str(out), "elapsed_sec": result["elapsed_sec"]},
                     ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
