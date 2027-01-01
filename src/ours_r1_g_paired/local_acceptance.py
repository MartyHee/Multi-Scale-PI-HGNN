"""Paired-seed G local acceptance: G0 three seeds, six tasks, smoke/resume/diagnostics, fixture 12-instance pipeline, scheduler."""
from __future__ import annotations
import argparse, contextlib, copy, csv, hashlib, io, json, math, os, shutil, subprocess, sys, tempfile, time, types
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from . import paths, config, data as gdata, metrics as gmetrics, models as gmodels
from . import integrity, g0_reference, initial_screen, diagnostics, preflight as gpf
from . import package_results, verify_package, aggregate, make_tasks, reload_check, training, timing as gtiming, reference_stats
from src.r2_baseline import data as data_mod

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
    out = {}
    for rel in ("src/ours_r1_g/paths.py", "src/ours_r1_g/config.py", "src/ours_r1_g/training.py",
                "src/ours_r1_g/make_tasks.py", "src/ours_r1_g/integrity.py",
                "remote_jobs/ours_r1_g/batch_g.json",
                "remote_jobs/ours_r1_g/tasks/study1g_G1_s20261117.json",
                "remote_jobs/ours_r1_g/sync_manifest.json",
                "remote_jobs/ours_r1_g/sync_manifest.sha256",
                "configs/ours_r1_g/variants.yaml"):
        p = ROOT / rel
        out[rel] = paths.sha256_file(p) if p.is_file() else None
    for rel in ("ours_study1_g_fix1", "ours_study1_g_fix1_audit_20261231",
                "ours_study1_g_review", "ours_study1_g_audit_20261231"):
        d = paths.S1_ROOT / "docs/research_reset_20261209" / rel
        h = hashlib.sha256()
        for p in sorted(d.rglob("*")):
            if p.is_file():
                h.update(p.relative_to(d).as_posix().encode()); h.update(paths.sha256_file(p).encode())
        out["dir:" + rel] = h.hexdigest()
    return out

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
        "schema": "ours-study1-g-paired-run-identity-v1", "mode": "test_fixture",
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
    reload_details = {"schema": "ours-study1-g-paired-reload-check-v1", "variant_id": variant,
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
        "schema": "ours-study1-g-paired-test-fixture-v1", "fixture": True, "synthetic": True,
        "smoke": False, "task_id": tid,
        "note": "Explicit synthetic G training fixture; not model inference or formal results."})
    arts = {fn: {"sha256": _sha(rd / fn), "bytes": (rd / fn).stat().st_size}
            for fn in integrity.TRAIN_ARTIFACTS}
    paths.write_json_atomic(rd / "artifacts.json", {
        "schema": "ours-study1-g-paired-artifacts-v1", "task_id": tid, "variant_id": variant,
        "mode": "test_fixture", "fixture": True, "test_fixture": True,
        "code_identity_sha256": paths.code_identity_sha(), "artifacts": arts})
    tc = {
        "schema": "ours-study1-g-paired-task-complete-v1", "status": "COMPLETE",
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
        "schema": "ours-study1-g-paired-test-fixture-v1", "fixture": True, "synthetic": True,
        "smoke": False, "task_id": tid,
        "note": "Explicit synthetic G diagnostic fixture; not model inference or formal results."})
    arts = {fn: {"sha256": _sha(di / fn), "bytes": (di / fn).stat().st_size}
            for fn in integrity.DIAG_ARTIFACTS}
    paths.write_json_atomic(di / "artifacts.json", {
        "schema": "ours-study1-g-paired-artifacts-v1", "task_id": tid, "variant_id": variant,
        "mode": "test_fixture", "fixture": True, "test_fixture": True,
        "code_identity_sha256": paths.code_identity_sha(), "artifacts": arts})
    dc = {
        "schema": "ours-study1-g-paired-diagnostic-complete-v1", "status": "COMPLETE",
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



def _synthetic_val_errors(target_by_slice):
    val = data_mod.R2Data().val_slices()
    std = data_mod.R2Data().train_std()
    arrays = {"roles": np.asarray(paths.VAL_ROLES)}
    for role in paths.VAL_ROLES:
        ds = val[role].dataset; n = len(ds)
        target = float(target_by_slice[role])
        arrays[f"{role}_sample_ids"] = np.asarray(list(ds.sample_ids))
        arrays[f"{role}_n_nodes"] = np.full(n, ds.n_nodes, dtype=np.int64)
        arrays[f"{role}_n_beams"] = np.full(n, ds.n_beams, dtype=np.int64)
        arrays[f"{role}_disp_abs_sum"] = np.zeros((n, 6))
        arrays[f"{role}_force_abs_sum"] = np.zeros((n, 12))
        arrays[f"{role}_disp_sq_sum"] = np.tile(target * ds.n_nodes * std["y_disp"] ** 2, (n, 1))
        arrays[f"{role}_force_sq_sum"] = np.tile(target * ds.n_beams * std["y_force"] ** 2, (n, 1))
    return arrays


def _synthetic_g0_record(seed, base_rec, summary, moments):
    arrays = copy.deepcopy(base_rec["arrays"])
    rec = {
        "variant_id": "G0", "seed": int(seed), "mode": "test_fixture",
        "fixture": True, "test_fixture": True,
        "source_kind": "frozen_g0_test_fixture",
        "source": {"synthetic_test_fixture": True, "seed": int(seed),
                   "note": "test fixture reuses real frozen G0 arrays and val_errors with explicit synthetic markers"},
        "raw_validation": copy.deepcopy(base_rec["raw_validation"]),
        "roles_p0": copy.deepcopy(base_rec["roles_p0"]),
        "arrays": arrays,
        "summary": gmetrics.build_summary(arrays, summary["field_meta"], moments,
                                          mode="test_fixture", fixture=True, test_fixture=True),
        "canonical_arrays_sha256": g0_reference.canonical_arrays_digest(arrays),
        "timing": copy.deepcopy(base_rec["timing"]),
        "val_errors": copy.deepcopy(base_rec["val_errors"]),
        "verified": True,
    }
    return rec


def _synthetic_seed17_record(variant, base_arrays, factor, summary, moments):
    truth = np.asarray(base_arrays["truth_change_energy"], dtype=np.float64).copy()
    arrays = _build_synthetic_arrays(base_arrays, variant, truth, factor)
    raw = 0.02 + factor * 0.01
    targets = {"val_design": round(raw * 1.02, 12), "val_load": round(raw * 0.99, 12),
               "val_joint": round(raw * 1.01, 12)}
    selection = float(np.mean(list(targets.values())))
    roles = _synthetic_roles(variant, {"selection_metric": selection, "slice_selection": targets}, moments)
    timing = {
        "training_elapsed_sec_epochs": 0.01, "training_elapsed_wall_sec_total": 0.02,
        "training_peak_allocated_mb": None, "training_peak_reserved_mb": None,
        "diagnostic_elapsed_sec": 0.01, "diagnostic_elapsed_wall_sec_total": 0.02,
        "diagnostic_peak_allocated_mb": None, "diagnostic_peak_reserved_mb": None,
        "timing_sources": {"training": "synthetic fixture", "diagnostic": "synthetic fixture"},
        "timing_missing_fields": ["training_peak_allocated_mb", "training_peak_reserved_mb",
                                  "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb"],
    }
    return {
        "variant_id": variant, "seed": paths.INITIAL_SEED, "mode": "test_fixture",
        "fixture": True, "test_fixture": True,
        "source_kind": "initial_screen_test_fixture",
        "source": {"synthetic_test_fixture": True, "variant_id": variant},
        "raw_validation": {"selection_metric": selection, "slices": targets,
                           "comprehensive": selection, "best_epoch": 0,
                           "n_params": 1373466 if variant != "G3" else 846106,
                           "source": "synthetic test fixture"},
        "roles_p0": {r: float(roles[r]["selection_metric"]) for r in paths.ALL_ROLES},
        "arrays": arrays,
        "summary": gmetrics.build_summary(arrays, summary["field_meta"], moments,
                                          mode="test_fixture", fixture=True, test_fixture=True),
        "canonical_arrays_sha256": g0_reference.canonical_arrays_digest(arrays),
        "timing": timing,
        "val_errors": _synthetic_val_errors(targets),
    }


def preflight_and_identity_checks(device="cuda:0"):
    checks = {}; state = {}
    def identity_and_old():
        old_code = __import__("src.ours_r1_g.paths", fromlist=["code_identity_sha"]).code_identity_sha()
        old_sync = paths.sha256_file(ROOT / "remote_jobs/ours_r1_g/sync_manifest.json")
        ok = (old_code == paths.INITIAL_SCREEN_CODE_IDENTITY and
              old_sync == paths.INITIAL_SCREEN_SYNC_MANIFEST_SHA256)
        return {"ok": ok, "old_code_identity": old_code, "old_sync_manifest": old_sync,
                "new_code_identity": paths.code_identity_sha()}
    _check(checks, "old_identity_unchanged_and_new_identity", identity_and_old)
    def g0_all():
        out = {"seeds": {}}
        rows = list(csv.DictReader((paths.G0_FROZEN_CSV).open(encoding="utf-8-sig", newline="")))
        csv_map = {int(r["seed"]): r for r in rows}
        records = {}
        summary = gdata.validate_data(); state["summary"] = summary
        for seed in paths.ALL_SEEDS:
            rec = g0_reference.unified_g0_record(seed, summary)
            records[seed] = rec
            ref = paths.G0_SEED_REFERENCE[seed]
            row = csv_map[seed]
            tp = gtiming.validate_g0_timing(rec["timing"], expected={
                "training_elapsed_sec": ref["training_elapsed_sec"],
                "diagnostic_elapsed_sec": ref["diagnostic_elapsed_sec"],
                "diagnostic_peak_allocated_mb": ref["diagnostic_peak_allocated_mb"],
                "diagnostic_peak_reserved_mb": ref["diagnostic_peak_reserved_mb"]})
            ok = bool(int(row["best_epoch"]) == ref["best_epoch"] and
                      abs(float(row["selection"]) - ref["selection"]) <= 1e-15 and
                      row["best_sha256"] == ref["best_sha256"] and
                      row["p_report_sha256"] == ref["p_report_sha256"] and
                      row["r5"] == ref["r5_task_id"] and row["p0"] == ref["p_task_id"] and
                      not tp and rec["g0_reference_check"]["P"]["p_summary_p0"] == ref["p0"] and
                      rec["canonical_arrays_sha256"] == ref["canonical_arrays_sha256"] and
                      rec["roles_p0"] == ref["roles_p0"])
            moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
            agg_probs = aggregate._validate_g0_record_for_aggregate(rec, False, moments, summary["field_meta"])
            arr_b = package_results._npz_bytes(rec["arrays"])
            ve_b = package_results._raw_val_errors_bytes(seed, "G0", rec, False)
            meta = package_results._record_meta(rec, arr_b, ve_b, False)
            mtp = gtiming.validate_g0_timing(meta["timing"], expected={
                "training_elapsed_sec": ref["training_elapsed_sec"],
                "diagnostic_elapsed_sec": ref["diagnostic_elapsed_sec"],
                "diagnostic_peak_allocated_mb": ref["diagnostic_peak_allocated_mb"],
                "diagnostic_peak_reserved_mb": ref["diagnostic_peak_reserved_mb"]})
            path_free = str(paths.MODEL_ROOT) not in json.dumps(meta, ensure_ascii=False)
            ok = bool(ok and not agg_probs and not mtp and path_free)
            out["seeds"][str(seed)] = {
                "ok": ok, "selection": rec["raw_validation"]["selection_metric"],
                "best_epoch": rec["raw_validation"]["best_epoch"],
                "canonical_arrays_sha256": rec["canonical_arrays_sha256"],
                "timing": rec["timing"], "timing_problems": tp,
                "production_aggregate_validation_problems": agg_probs[:3],
                "production_record_meta_timing_problems": mtp[:3],
                "production_record_meta_path_free": path_free,
                "p0": rec["g0_reference_check"]["P"]["p_summary_p0"],
                "original_validation_comparison_problems": rec["g0_reference_check"]["P"]["original_validation_comparison_problems"],
            }
        # timing readback tamper cases
        t = copy.deepcopy(records[20261118]["timing"])
        negs = {}
        def tv(name, fn):
            c = copy.deepcopy(t); fn(c); negs[name] = gtiming.validate_g0_timing(c)
        negs["control"] = gtiming.validate_g0_timing(t)
        tv("unknown_training_source", lambda c: c.__setitem__("training_elapsed_source", "unknown source"))
        tv("fill_historical_peak", lambda c: c.__setitem__("training_peak_allocated_mb", 1.0))
        tv("missing_timing_sources", lambda c: c.pop("timing_sources"))
        tv("missing_field_not_declared", lambda c: c.__setitem__("diagnostic_peak_allocated_mb", None))
        negs["control_ok"] = not negs["control"]
        negs["negatives_ok"] = all(bool(negs[k]) for k in ("unknown_training_source", "fill_historical_peak", "missing_timing_sources", "missing_field_not_declared"))
        out["timing_tamper_readback"] = negs
        for sd in paths.ALL_SEEDS:
            records[sd]["val_errors"] = aggregate.load_val_errors_prod(sd, "G0")
        out["g0_records"] = records
        state["g0_records"] = records
        out["ok"] = bool(all(v["ok"] for v in out["seeds"].values()) and negs["control_ok"] and negs["negatives_ok"])
        return out
    # store records in state before checks via wrapper
    def g0_wrapper():
        r = g0_all()
        return r
    _check(checks, "three_frozen_g0_records_timing_and_readback", g0_wrapper)
    # remove non-serializable arrays from stored check output after computing
    if "three_frozen_g0_records_timing_and_readback" in checks and "g0_records" in checks["three_frozen_g0_records_timing_and_readback"]:
        # keep leak out of JSON output
        state["g0_records"] = checks["three_frozen_g0_records_timing_and_readback"].pop("g0_records")
    def initial_check():
        info = initial_screen.verify_initial_screen_package()
        recs = initial_screen.load_seed17_records(state["summary"])
        state["seed17_records_real"] = recs
        refs = paths.INITIAL_SCREEN_REFERENCE
        moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
        prod_ok = True; prod_detail = {}
        for v in paths.TRAIN_VARIANTS:
            probs = aggregate._validate_seed17_record(recs[v], False, moments, state["summary"]["field_meta"])
            arr_b = package_results._npz_bytes(recs[v]["arrays"])
            ve_b = package_results._raw_val_errors_bytes(paths.INITIAL_SEED, v, recs[v], False)
            meta = package_results._record_meta(recs[v], arr_b, ve_b, False)
            okm = bool(not probs and str(paths.MODEL_ROOT) not in json.dumps(meta, ensure_ascii=False) and
                       meta.get("val_errors_sha256") == refs[v]["val_errors_sha256"] and
                       meta.get("timing", {}).get("timing_sources") and
                       isinstance(meta.get("timing", {}).get("timing_missing_fields"), list))
            prod_detail[v] = {"ok": okm, "problems": probs[:3],
                              "timing_missing_fields": meta.get("timing", {}).get("timing_missing_fields"),
                              "timing_sources": meta.get("timing", {}).get("timing_sources")}
            prod_ok = prod_ok and okm
        ok = bool(info["ok"] and info["verify"]["result"] == "PASS" and prod_ok and
                  all(g0_reference.canonical_arrays_digest(recs[v]["arrays"]) == refs[v]["canonical"] and
                      abs(recs[v]["raw_validation"]["selection_metric"] - refs[v]["selection"]) <= 1e-15 and
                      recs[v]["raw_validation"]["best_epoch"] == refs[v]["best_epoch"] for v in paths.TRAIN_VARIANTS))
        return {"ok": ok, "package_sha256": info["package_sha256"],
                "production_meta_readback": prod_detail,
                "timing_conversion": info["timing_conversion"],
                "seed17": {v: {"selection": recs[v]["raw_validation"]["selection_metric"],
                               "best_epoch": recs[v]["raw_validation"]["best_epoch"],
                               "canonical": refs[v]["canonical"],
                               "timing_missing_fields": recs[v]["timing"]["timing_missing_fields"]} for v in paths.TRAIN_VARIANTS}}
    _check(checks, "initial_screen_repack1_verify_and_seed17_reuse", initial_check)
    def task_matrix():
        exp = make_tasks.paired_batch(); batch = paths.read_json(paths.BATCH_PATH)
        tasks = make_tasks.all_tasks()
        files = sorted(p.name for p in paths.TASK_DIR.glob("*.json"))
        ok = bool(batch == exp and len(tasks) == 6 and
                  [t["task_id"] for t in tasks] == ["study1g_G1_s20261118", "study1g_G2_s20261118", "study1g_G3_s20261118",
                                                    "study1g_G1_s20261119", "study1g_G2_s20261119", "study1g_G3_s20261119"] and
                  all(t["seed"] in paths.PAIRED_SEEDS and t["stage"] == "seed" and t["mode"] == "formal" and
                      t["fixture"] is False and t["smoke"] is False for t in tasks) and
                  files == sorted(f"{t['task_id']}.json" for t in tasks) and
                  not any("20261117" in f for f in files))
        # old config model fields equal new resolved model-relevant fields
        from src.r2_round5 import config as r5cfg
        old_cfg = __import__("src.ours_r1_g.config", fromlist=["resolved_for"])
        new_cfg = __import__("src.ours_r1_g_paired.config", fromlist=["resolved_for"])
        keys = ("width", "layers", "heads", "head_channels", "lr", "dropout", "checkpoint_blocks", "training")
        cfg_same = all(all(old_cfg.resolved_for(v).get(k) == new_cfg.resolved_for(v).get(k) for k in keys)
                       for v in paths.TRAIN_VARIANTS)
        return {"ok": bool(ok and cfg_same), "task_ids": [t["task_id"] for t in tasks],
                "batch_sha256": paths.sha256_file(paths.BATCH_PATH),
                "task_sha256": make_tasks.expected_batch_hashes()["task_sha256"],
                "config_hashes": {v: config.config_hash(v) for v in paths.ALL_VARIANTS},
                "formal_configs": {v: config.validate_formal_config(v) for v in paths.TRAIN_VARIANTS},
                "model_relevant_config_same_as_old": cfg_same}
    _check(checks, "paired_six_task_matrix_and_config_budget", task_matrix)
    def preflight_gen():
        out = ACCEPT / "preflight_local.json"
        if out.exists(): out.unlink()
        envp = ({"CUDA_VISIBLE_DEVICES": "0", "OURS_G_PHYSICAL_GPU": "0",
                 "CUBLAS_WORKSPACE_CONFIG": ":4096:8"} if str(device).startswith("cuda") else {})
        with patch.dict(os.environ, envp, clear=False):
            rec, p = gpf.generate_receipt(device=device, out_path=out, server=True)
        state["receipt_path"] = str(p)
        val_on = gpf.validate_receipt(p, offline=False)
        val_off = gpf.validate_receipt(p, offline=True)
        ev = {k: v.get("ok") for k, v in rec.get("checks", {}).items()}
        ok = bool(rec.get("result") == "PASS" and val_on.get("result") == "PASS" and
                  val_off.get("result") == "PASS" and rec.get("self_validation", {}).get("result") == "PASS" and
                  not rec.get("failed_checks") and all(ev.get(k) for k in gpf.REQUIRED_CHECKS))
        return {"ok": ok, "receipt": str(p), "receipt_sha256": _sha(p),
                "result": rec.get("result"), "self_validation": rec.get("self_validation"),
                "checks_ok": ev, "controller_environment": rec.get("controller_environment")}
    _check(checks, "paired_preflight_receipt_generation_and_validation", preflight_gen)
    def preflight_neg():
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "receipt missing"}
        rec = paths.read_json(recp)
        cases = {}
        def val(o, off=False): return gpf.validate_receipt_obj(o, offline=off)
        cases["control"] = {"ok": val(copy.deepcopy(rec))["result"] == "PASS"}
        def mut(name, fn):
            o = copy.deepcopy(rec); fn(o); r = val(o)
            cases[name] = {"ok": r["result"] == "FAIL", "result": r["result"], "problems": r["problems"][:2]}
        mut("missing_seed_18_frozen", lambda o: o["checks"]["frozen_references"]["seeds"].pop("20261118"))
        mut("seed18_uses_seed17_constants", lambda o: o["checks"]["frozen_references"]["seeds"]["20261118"].__setitem__(
            "reference", o["checks"]["frozen_references"]["seeds"]["20261117"]["reference"]))
        mut("initial_screen_hash_changed", lambda o: o["checks"]["frozen_references"]["initial_screen"].__setitem__(
            "package_sha256", "0" * 64))
        mut("probe_missing_seed_19", lambda o: o["checks"]["variant_training_probes"]["seeds"].pop("20261119"))
        mut("probe_unknown_id", lambda o: o["checks"]["variant_training_probes"]["seeds"]["20261118"]["variants"]["G1"].__setitem__(
            "sample_ids", ["unknown_1", "unknown_2"]))
        mut("probe_reverse_ids", lambda o: o["checks"]["variant_training_probes"]["seeds"]["20261118"]["variants"]["G1"]["sample_ids"].reverse())
        mut("probe_updated_999999", lambda o: o["checks"]["variant_training_probes"]["seeds"]["20261118"]["variants"]["G2"].__setitem__(
            "trainable_tensors_updated", 999999))
        mut("probe_step_negative", lambda o: o["checks"]["variant_training_probes"]["seeds"]["20261119"]["variants"]["G3"].__setitem__(
            "step_sec", -1))
        mut("probe_bool_updated", lambda o: o["checks"]["variant_training_probes"]["seeds"]["20261119"]["variants"]["G1"].__setitem__(
            "trainable_tensors_updated", True))
        mut("task_hash_changed", lambda o: o["checks"]["config_and_tasks"]["tasks"]["task_sha256"].__setitem__(
            "study1g_G1_s20261118", "0" * 64))
        mut("config_hash_changed", lambda o: o["checks"]["config_and_tasks"]["config_hashes"].__setitem__(
            "G1", "0" * 64))
        mut("mechanism_seed_missing", lambda o: o["checks"]["mechanism_checks"]["seeds"].pop("20261119"))
        mut("init_seed17_false", lambda o: o["checks"]["initialization_consistency"]["seeds"]["20261117"].__setitem__("ok", False))
        mut("initial_verify_fixture_true", lambda o: o["checks"]["frozen_references"]["initial_screen"]["verify"].__setitem__("fixture", True))
        mut("initial_verify_sha256_wrong", lambda o: o["checks"]["frozen_references"]["initial_screen"]["verify"].__setitem__("sha256", "0" * 64))
        mut("initial_timing_source_sha_wrong", lambda o: o["checks"]["frozen_references"]["initial_screen"]["timing_conversion"].__setitem__("source_sha256", "0" * 64))
        mut("seed18_r5_training_elapsed_wrong", lambda o: o["checks"]["frozen_references"]["seeds"]["20261118"]["R5"].__setitem__("training_elapsed_sec", 1.0))
        mut("seed19_drop_p_overall", lambda o: o["checks"]["frozen_references"]["seeds"]["20261119"]["P"].pop("p_overall_p0_selection"))
        mut("seed19_best_sha_wrong", lambda o: o["checks"]["frozen_references"]["seeds"]["20261119"]["R5"].__setitem__("best_sha256", "0" * 64))
        offh = copy.deepcopy(rec); offh["host"] = "simulated-other-host"
        cases["offline_host_change_allowed"] = {"ok": val(offh, True)["result"] == "PASS"}
        offb = copy.deepcopy(offh); offb["checks"]["frozen_references"]["seeds"]["20261119"]["timing"]["training_elapsed_sec"] = -1
        cases["offline_content_change_rejected"] = {"ok": val(offb, True)["result"] == "FAIL"}
        return {"ok": all(v["ok"] for v in cases.values()), "cases": cases}
    _check(checks, "paired_preflight_negative_cases", preflight_neg)
    return checks, state


def smoke_and_resume_checks(device="cuda:0", state=None):
    checks = {}; state = state if state is not None else {}
    def smoke():
        out_root = SMOKE / "training"
        if out_root.exists(): shutil.rmtree(out_root)
        env = _env(device)
        res = {}
        ok = True
        for seed in paths.PAIRED_SEEDS:
            for v in paths.TRAIN_VARIANTS:
                cmd = ["src.ours_r1_g_paired.train_model", "--smoke", "--variant", v, "--seed", str(seed),
                       "--epochs", "1", "--max-train-samples", "4", "--max-val-samples", "1",
                       "--max-train-batches", "1", "--device", device, "--out-root", str(out_root)]
                rc, out, err = _run(cmd, env=env, timeout=900)
                rd = out_root / "smoke" / f"{v}_s{seed}"
                man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
                vm = paths.read_json(rd / "val_metrics.json") if (rd / "val_metrics.json").is_file() else {}
                rows = list(csv.DictReader((rd / "train_log.csv").open(encoding="utf-8"))) if (rd / "train_log.csv").is_file() else []
                ck = torch.load(rd / "checkpoints/best.pt", map_location="cpu", weights_only=False) if (rd / "checkpoints/best.pt").is_file() else {}
                rec = None; rec_diff = None
                if (rd / "val_errors.npz").is_file():
                    rec = data_mod.recompute_selection_from_evidence(rd / "val_errors.npz", data_mod.R2Data().train_std())
                    rec_diff = abs(float(rec["selection"]) - float(vm.get("selection_metric", float("nan"))))
                rep = vm.get("param_report", {})
                state_keys = list(ck.get("model_state", {}).keys())
                ident = man.get("identity", {})
                good = (rc == 0 and man.get("status") == "COMPLETE" and ident.get("variant_id") == v and
                        ident.get("seed") == seed and ident.get("mode") == "smoke" and
                        ident.get("code_sha256") == paths.code_identity() and
                        vm.get("reload_ok") is True and math.isfinite(float(vm.get("selection_metric", float("nan")))) and
                        rec_diff is not None and rec_diff < 1e-9 and len(rows) == 1 and
                        man.get("frozen_params_unchanged") is True and rep.get("variant") == v)
                if v == "G1":
                    good = good and "rwse_proj.weight" in rep.get("frozen_parameter_names", [])
                if v == "G3":
                    good = good and not any(".attn." in k or ".norm2." in k for k in state_keys)
                res[f"{v}_s{seed}"] = {"ok": bool(good), "rc": rc, "status": man.get("status"),
                                       "seed": ident.get("seed"), "selection": vm.get("selection_metric"),
                                       "best_epoch": man.get("best_epoch"), "recompute_abs_diff": rec_diff,
                                       "reload_ok": vm.get("reload_ok"), "param_report": rep,
                                       "stderr": err[-200:]}
                ok = ok and good
        return {"ok": bool(ok), "variants_seeds": res, "note": "six tiny smoke runs (4 train graphs, 1 val, 1 epoch); not formal training"}
    _check(checks, "real_smoke_training_three_variants_two_seeds", smoke)
    def resume():
        out_root = SMOKE / "resume"
        if out_root.exists(): shutil.rmtree(out_root)
        env = _env(device)
        run_dir = out_root / "smoke" / "G1_s20261118"
        base = ["src.ours_r1_g_paired.train_model", "--smoke", "--variant", "G1", "--seed", "20261118",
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
            if proc.poll() is not None: break
            time.sleep(0.005)
        if proc.poll() is None: proc.kill()
        try: proc.communicate(timeout=30)
        except Exception: pass
        after_kill = paths.read_json(mp) if mp.is_file() else {}
        rc, out, err = _run(base + ["--resume", str(run_dir / "checkpoints/last.pt")], env=env)
        man = paths.read_json(mp) if mp.is_file() else {}
        rows = list(csv.DictReader((run_dir / "train_log.csv").open(encoding="utf-8"))) if (run_dir / "train_log.csv").is_file() else []
        epochs = [int(r["epoch"]) for r in rows]
        ck = torch.load(run_dir / "checkpoints/last.pt", map_location="cpu", weights_only=False) if (run_dir / "checkpoints/last.pt").is_file() else {}
        vals = [float(r["val_selection"]) for r in rows]
        first_best = min(range(len(vals)), key=lambda i: (vals[i], i)) if vals else -1
        early_ok = (len(epochs) == 20) or (len(epochs) < 20 and rows and int(rows[-1]["no_improve"]) >= 15)
        ok = (rc == 0 and man.get("status") == "COMPLETE" and man.get("identity", {}).get("seed") == 20261118 and
              epochs == list(range(len(epochs))) and 1 <= len(epochs) <= 20 and early_ok and bool(vals) and
              man.get("best_epoch") == first_best and int(man.get("epochs_completed", -1)) == len(epochs) and
              after_kill.get("status") != "COMPLETE" and isinstance(ck.get("optimizer_state"), dict) and
              "rng" in ck and man.get("frozen_params_unchanged") is True)
        outd = {"ok": bool(ok), "seed": 20261118, "killed_at": killed, "after_kill_status": after_kill.get("status"),
                "rc": rc, "status": man.get("status"), "epochs": epochs, "best_epoch": man.get("best_epoch"),
                "first_lowest_epoch": first_best, "early_stop_or_20_ok": bool(early_ok),
                "optimizer_state_present": isinstance(ck.get("optimizer_state"), dict), "rng_present": "rng" in ck}
        # wrong seed resume rejected and files unchanged
        tmp = SMOKE / "resume_wrong"
        if tmp.exists(): shutil.rmtree(tmp)
        cd = tmp / "run"; shutil.copytree(run_dir, cd)
        m = paths.read_json(cd / "run_manifest.json"); m["identity"]["seed"] = 20261119
        paths.write_json_atomic(cd / "run_manifest.json", m)
        files = [cd / "run_manifest.json", cd / "train_log.csv", cd / "checkpoints/best.pt", cd / "checkpoints/last.pt"]
        before = {str(p): _sha(p) for p in files}
        rc_w, _, _ = _run(base + ["--resume", str(cd / "checkpoints/last.pt")], env=env)
        after = {str(p): _sha(p) for p in files}
        # completed resume rejected
        cd2 = tmp / "run2"; shutil.copytree(run_dir, cd2)
        rc_c, _, _ = _run(base + ["--resume", str(cd2 / "checkpoints/last.pt")], env=env)
        outd["wrong_seed_resume_rejected_files_unchanged"] = bool(rc_w != 0 and before == after)
        outd["completed_resume_rejected"] = bool(rc_c != 0)
        outd["ok"] = bool(outd["ok"] and rc_w != 0 and before == after and rc_c != 0)
        return outd
    _check(checks, "non_initial_seed_interrupt_resume_and_guards", resume)
    return checks


def formal_entry_and_scheduler_checks(state, device="cuda:0"):
    checks = {}
    def entry():
        from . import run_task as rt
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "fresh preflight receipt missing"}
        recp = Path(recp)
        tmp = FIXTURE / "entry_probe"
        if tmp.exists(): shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        task = make_tasks.expected_task("G1", 20261118)
        tp = tmp / "task.json"; tp.write_bytes(make_tasks.canonical_json_bytes(task))
        out = {}
        def rej(name, fn, must=None):
            r = _expect_reject(fn, must)
            out[name] = r
            return r["ok"]
        ok = True
        # old seed17 task file rejected
        ok &= rej("old_seed17_task_rejected", lambda: rt.main([
            "--task-file", str(ROOT / "remote_jobs/ours_r1_g/tasks/study1g_G1_s20261117.json"),
            "--out-root", str(tmp / "out_old"), "--device", "cuda:0", "--preflight-receipt", str(recp)]),
            "seed")
        bad = copy.deepcopy(task); bad["seed"] = 20261119
        bp = tmp / "bad_seed.json"; bp.write_bytes(make_tasks.canonical_json_bytes(bad))
        ok &= rej("cross_seed_task_rejected", lambda: rt.main([
            "--task-file", str(bp), "--out-root", str(tmp / "out_bad"), "--device", "cuda:0",
            "--preflight-receipt", str(recp)]), "task")
        fx = copy.deepcopy(task); fx["fixture"] = True
        fp = tmp / "fixture.json"; fp.write_bytes(make_tasks.canonical_json_bytes(fx))
        ok &= rej("fixture_task_rejected", lambda: rt.main([
            "--task-file", str(fp), "--out-root", str(tmp / "out_fx"), "--device", "cuda:0",
            "--preflight-receipt", str(recp)]), "fixture")
        ok &= rej("missing_receipt_rejected", lambda: rt.main([
            "--task-file", str(tp), "--out-root", str(tmp / "out_miss"), "--device", "cuda:0",
            "--preflight-receipt", str(tmp / "nope.json")]), "missing preflight receipt")
        rec = paths.read_json(recp); rec2 = copy.deepcopy(rec); rec2["self_validation"]["result"] = "FAIL"
        br = tmp / "bad_rec.json"; paths.write_json_atomic(br, rec2)
        ok &= rej("bad_receipt_rejected", lambda: rt.main([
            "--task-file", str(tp), "--out-root", str(tmp / "out_badrec"), "--device", "cuda:0",
            "--preflight-receipt", str(br)]), "preflight receipt rejected")
        # shared CPU simulation requirement helper
        cpu_like = {"probe_kind": "cpu_simulation"}
        cpu_problem = gpf.require_cuda_single_card_problem(cpu_like)
        cpu_ok = bool(cpu_problem and "cuda_single_card" in cpu_problem)
        out["cpu_simulation_receipt_kind_rejected"] = {"ok": cpu_ok, "problem": cpu_problem}
        ok &= cpu_ok
        no_dirs = not any((tmp / n).exists() for n in ("out_old", "out_bad", "out_fx", "out_miss", "out_badrec"))
        out["no_output_dirs_created"] = {"ok": bool(no_dirs)}
        ok &= bool(no_dirs)
        return {"ok": bool(ok), "cases": out}
    _check(checks, "formal_entry_rejects_old_cross_seed_fixture_bad_receipt_cpu", entry)
    def scheduler():
        from server_ops.ours_r1_g_paired import launch_tasks as lt, launch_diagnostics as ld
        recp = Path(state.get("receipt_path"))
        out = {}
        out["gpu7_ok"] = lt.parse_visible_devices("7") == [7]
        out["subset_2_7_ok"] = lt.parse_visible_devices("2,7") == [2, 7]
        out["empty_rejected"] = _expect_reject(lambda: lt.parse_visible_devices(""), "empty CUDA_VISIBLE_DEVICES")
        out["invalid_8_rejected"] = _expect_reject(lambda: lt.parse_visible_devices("8"), "outside allowed 0-7")
        # dry run launch_tasks with subset visible 2,7 and six tasks
        old_ours = os.environ.get("OURS_G_PHYSICAL_GPU")
        try:
            os.environ.pop("OURS_G_PHYSICAL_GPU", None)
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,7", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, clear=False):
                with contextlib.redirect_stdout(io.StringIO()) as buf:
                    rc = lt.main(["--runs-root", str(FIXTURE / "dry_runs"), "--preflight-receipt", str(recp), "--dry-run"])
                j = json.loads(buf.getvalue().strip().splitlines()[-1])
                out["launch_tasks_dry_run"] = {"ok": bool(rc == 0 and j.get("status") == "DRY_RUN_ONLY" and
                    j.get("n_tasks") == 6 and j.get("visible_physical_gpus") == [2, 7] and
                    not (FIXTURE / "dry_runs").exists() and len(j.get("queue", [])) == 6), "result": j}
                with contextlib.redirect_stdout(io.StringIO()) as buf2:
                    rc2 = ld.main(["--runs-root", str(FIXTURE / "dry_diag"), "--preflight-receipt", str(recp), "--dry-run"])
                j2 = json.loads(buf2.getvalue().strip().splitlines()[-1])
                out["launch_diagnostics_dry_run"] = {"ok": bool(rc2 == 0 and j2.get("status") == "DRY_RUN_ONLY" and
                    j2.get("n_tasks") == 6 and j2.get("visible_physical_gpus") == [2, 7] and
                    not (FIXTURE / "dry_diag").exists() and len(j2.get("queue", [])) == 6), "result": j2}
        finally:
            if old_ours is not None: os.environ["OURS_G_PHYSICAL_GPU"] = old_ours
        # simulated scheduler six tasks dynamic refill over 8 GPUs; subset 2,7 max concurrency 2; memory missing no dispatch
        class H:
            pid = 9; log_file = None
            def __init__(self): self.rc = None
            def poll(self): return self.rc
        def run_sched(tasks, visible, free_map):
            hs = {}; spawned = []
            def spawn(t, gpu, resume):
                h = H(); hs[t["task_id"]] = h; spawned.append((t["task_id"], gpu, t.get("seed"))); return h
            sc = lt.ParallelScheduler(visible, spawn, free_mem_fn=lambda: free_map, poll_sleep=0.0, max_wall_sec=1.0)
            steps = {"n": 0}
            def pollf(s):
                steps["n"] += 1
                if steps["n"] >= 1:
                    for h in hs.values():
                        if h.rc is None: h.rc = 0
            sc.sleep = pollf
            return sc.run(tasks), spawned
        tasks6 = [dict(t) for t in make_tasks.all_tasks()]
        for i, t in enumerate(tasks6): t["__test_idx"] = i
        # dynamic refill: complete current running after dispatch; easiest visible 8 and tasks 10 synthetic
        tasks10 = [dict(t) for t in tasks6] + [
            dict(task_id=f"synth_extra_{i}", seed=20261118, variant_id="G1",
                 variant="test", variant_name="test", stage="seed", task_id_unique=f"synth_extra_{i}")
            for i in range(4)]
        for i, t in enumerate(tasks10):
            t["task_id"] = f"synth_{i}_unique"
        r10, sp10 = run_sched(tasks10, list(range(8)), {i: 12000 for i in range(8)})
        out["six_plus_refill"] = {"ok": bool(r10["status"] == "ALL_DONE" and len(sp10) == 10 and len({t[0] for t in sp10}) == 10), "status": r10["status"], "assignments": sp10}
        r27, sp27 = run_sched(tasks6, [2, 7], {2: 12000, 7: 12000})
        out["subset_27_six_tasks"] = {"ok": bool(r27["status"] == "ALL_DONE" and len(sp27) == 6 and
            all(g in (2, 7) for _, g, _ in sp27)), "status": r27["status"], "assignments": sp27}
        rnone, spnone = run_sched(tasks6, [2, 7], None)
        out["memory_unknown_no_dispatch"] = {"ok": bool(rnone["status"] != "ALL_DONE" and len(spnone) == 0), "status": rnone["status"]}
        rpart, sppart = run_sched(tasks6, [2, 7], {2: 12000})
        out["memory_partial_only_known_card"] = {"ok": bool(rpart["status"] == "ALL_DONE" and len(sppart) == 6 and
            all(g == 2 for _, g, _ in sppart)), "assignments": sppart}
        ok = all(v.get("ok") for v in out.values() if isinstance(v, dict) and "ok" in v)
        return {"ok": bool(ok), "details": out}
    _check(checks, "paired_gpu0_7_six_task_parallel_scheduler_and_dry_run", scheduler)
    return checks


def fixture_pipeline_check(state):
    checks = {}
    def pipeline():
        summary = state.get("summary") or gdata.validate_data()
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "fresh preflight receipt missing"}
        receipt_bytes = Path(recp).read_bytes()
        moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
        out_root = FIXTURE / "out"; base = FIXTURE / "pkg"
        if FIXTURE.exists(): shutil.rmtree(FIXTURE)
        (out_root / "diagnostics").mkdir(parents=True, exist_ok=True); base.mkdir(parents=True, exist_ok=True)
        tasks = make_tasks.all_tasks()
        g0_real = state.get("g0_records") or {s: g0_reference.unified_g0_record(s, summary) for s in paths.ALL_SEEDS}
        g0_fix = {s: _synthetic_g0_record(s, g0_real[s], summary, moments) for s in paths.ALL_SEEDS}
        base_arrays = g0_real[paths.INITIAL_SEED]["arrays"]
        factors = {"G1": 0.5, "G2": 0.25, "G3": 0.75}
        s17_fix = {v: _synthetic_seed17_record(v, base_arrays, factors[v], summary, moments) for v in paths.TRAIN_VARIANTS}
        paired_res = {}
        for t in tasks:
            v = t["variant_id"]; seed = t["seed"]; tid = t["task_id"]
            raw = paths.G0_SEED_REFERENCE[seed]["selection"] * {"G1": 1.10, "G2": 0.95, "G3": 1.05}[v]
            targets = {r: round(raw * f, 12) for r, f in (("val_design", 1.02), ("val_load", 0.99), ("val_joint", 1.01))}
            rd, vm = _write_synthetic_training_run(out_root, t, summary, receipt_bytes, targets, v)
            probs, _ = integrity.validate_training_run(
                rd, t, canonical_summary=summary, allow_test_fixture=True,
                require_completion=True, check_receipt=True)
            if probs:
                return {"ok": False, "error": f"fixture training invalid {tid}: {probs[:4]}"}
            formal_probs, _ = integrity.validate_training_run(
                rd, t, canonical_summary=summary, allow_test_fixture=False,
                require_completion=True, check_receipt=True)
            arrs = _build_synthetic_arrays(g0_fix[seed]["arrays"], v,
                                           np.asarray(g0_fix[seed]["arrays"]["truth_change_energy"], dtype=np.float64).copy(), factors[v])
            gsum = gmetrics.build_summary(arrs, summary["field_meta"], moments, mode="test_fixture",
                                          fixture=True, test_fixture=True)
            di = _write_synthetic_diagnostic(out_root, t, rd, vm, arrs, gsum, receipt_bytes, summary)
            dp, _ = integrity.validate_diagnostic_dir(di, t, rd, canonical_summary=summary, allow_test_fixture=True)
            dprod, _ = integrity.validate_diagnostic_dir(di, t, rd, canonical_summary=summary, allow_test_fixture=False)
            if dp or not dprod or not formal_probs:
                return {"ok": False, "error": f"fixture diagnostic validation mismatch {tid}: {dp[:3]} {dprod[:3]}"}
            paired_res[tid] = {"training_fixture_ok": True, "diagnostic_fixture_ok": True,
                               "formal_training_rejected": bool(formal_probs),
                               "formal_diagnostic_rejected": bool(dprod)}
        # aggregate 12 instances
        agg_dir = out_root / "aggregate"
        agg_rep = aggregate.aggregate(out_root, agg_dir, summary, allow_test_fixture=True,
                                      g0_records=g0_fix, seed17_records=s17_fix)
        rows = agg_rep["rows"]
        rows_ok = bool(rows["variant_seed_overall"] == 12 and rows["paired_contrasts"] == 12 and
                       rows["paired_summary"] == 63 and rows["increment_scopes"] == 960 and
                       rows["increment_components"] == 17280 and rows["ry_analysis"] == 84 and
                       rows["design_focus"] == 60 and rows["family_focus"] == 168 and
                       rows["load_sensitivity"] > 0 and rows["raw_group_focus"] > 0)
        # package test fixture + verify + tamper + formal rejection
        pkg = base / "test_fixture_results_full.tar.gz"
        pres = package_results.package_results(out_root, pkg, mode="test_fixture", summary=summary,
                                               g0_records=g0_fix, seed17_records=s17_fix)
        psha = _sha(pkg)
        vfix = verify_package.verify_package(pkg, psha, mode="test_fixture", summary=summary)
        vfull = verify_package.verify_package(pkg, psha, mode="full", summary=summary)
        cli = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_g_paired.verify_package",
                              "--package", str(pkg), "--expected-sha256", psha],
                             cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
        full_rej = _expect_reject(lambda: package_results.package_results(
            out_root, base / "should_not_full.tar.gz", mode="full", summary=summary), "")
        full_left = (base / "should_not_full.tar.gz").exists()
        # cross-path verify copy (different temp directory host-like path)
        other = Path(tempfile.mkdtemp(prefix="g_pair_other_host_")) / "elsewhere"
        other.mkdir(parents=True)
        for suffix in ("", ".sha256", ".expected.json"):
            shutil.copyfile(str(pkg) + suffix, other / (pkg.name + suffix))
        vother = verify_package.verify_package(other / pkg.name, psha, mode="test_fixture", summary=summary)
        # tamper embedded aggregate table and refresh manifest hash
        badpkg = base / "tampered_table.tar.gz"
        import tarfile
        with tarfile.open(pkg, "r:gz") as src, tarfile.open(badpkg, "w:gz") as dst:
            for m in src.getmembers():
                raw = src.extractfile(m).read()
                if m.name == "aggregate/paired_contrasts.csv":
                    raw = raw.replace(b"0.0", b"999.0", 1)
                if m.name == "PACKAGE_MANIFEST.json":
                    man = json.loads(raw)
                    for e in man["files"]:
                        if e["path"] == "aggregate/paired_contrasts.csv":
                            pass
                    # manifest updated after loop below via two-pass; defer
                ti = tarfile.TarInfo(m.name); ti.size = len(raw); ti.mode = 0o644; ti.mtime = 0
                if m.name == "aggregate/paired_contrasts.csv":
                    tampered = raw
                dst.addfile(ti, io.BytesIO(raw))
        # rebuild properly with updated manifest
        buf = io.BytesIO()
        with tarfile.open(pkg, "r:gz") as src:
            members = {m.name: src.extractfile(m).read() for m in src.getmembers()}
        members["aggregate/paired_contrasts.csv"] = members["aggregate/paired_contrasts.csv"].replace(b"0.0", b"999.0", 1)
        man = json.loads(members["PACKAGE_MANIFEST.json"])
        for e in man["files"]:
            if e["path"] == "aggregate/paired_contrasts.csv":
                e["sha256"] = hashlib.sha256(members[e["path"]]).hexdigest(); e["bytes"] = len(members[e["path"]])
        members["PACKAGE_MANIFEST.json"] = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        with tarfile.open(badpkg, "w:gz") as dst:
            for name in sorted(members):
                ti = tarfile.TarInfo(name); ti.size = len(members[name]); ti.mode = 0o644; ti.mtime = 0
                dst.addfile(ti, io.BytesIO(members[name]))
        vtamper = verify_package.verify_package(badpkg, check_adjacent=False, mode="test_fixture", summary=summary)
        pkg_ok = bool(pres["n_files"] > 80 and vfix["result"] == "PASS" and vfull["result"] == "FAIL" and
                      cli.returncode != 0 and full_rej["ok"] and not full_left and
                      vother["result"] == "PASS" and vtamper["result"] == "FAIL" and
                      any("embedded aggregate table differs" in p for p in vtamper["problems"]))
        # reconcile completed-but-finalization-failed synthetic paired run
        from . import run_task as rt_mod
        t0 = tasks[0]; fx_tr = out_root / "runs" / t0["task_id"]
        rec_root = FIXTURE / "reconcile"; rec_rd = rec_root / "runs" / t0["task_id"]
        shutil.copytree(fx_tr, rec_rd)
        for fn in ("TASK_COMPLETE.json", "artifacts.json"):
            if (rec_rd / fn).exists(): (rec_rd / fn).unlink()
        protected = ["run_manifest.json", "val_metrics.json", "val_errors.npz", "train_log.csv",
                     "checkpoints/best.pt", "checkpoints/last.pt"]
        before = {fn: _sha(rec_rd / fn) for fn in protected}
        tf_path = paths.TASK_DIR / f"{t0['task_id']}.json"
        r1 = rt_mod.reconcile_completed_training(rec_rd, tf_path, recp, allow_test_fixture=True)
        after = {fn: _sha(rec_rd / fn) for fn in protected}
        r2 = rt_mod.reconcile_completed_training(rec_rd, tf_path, recp, allow_test_fixture=True)
        paths.write_json_atomic(rec_rd / "TASK_COMPLETE.json", {"invalid": True})
        bad_sha = _sha(rec_rd / "TASK_COMPLETE.json")
        bad_rej = _expect_reject(lambda: rt_mod.reconcile_completed_training(
            rec_rd, tf_path, recp, allow_test_fixture=True), "preserved for audit")
        prod_rej = _expect_reject(lambda: rt_mod.reconcile_completed_training(
            fx_tr, tf_path, recp, allow_test_fixture=False), "refuses fixture")
        rec_ok = bool(r1.get("status") == "RECONCILED_COMPLETE" and r2.get("status") == "ALREADY_COMPLETE_UNCHANGED" and
                      before == after and bad_rej["ok"] and bad_sha == _sha(rec_rd / "TASK_COMPLETE.json") and prod_rej["ok"])
        return {"ok": bool(rows_ok and pkg_ok and rec_ok), "aggregate_rows": rows,
                "aggregate_ok": rows_ok, "paired_runs": paired_res,
                "package": {"n_files": pres["n_files"], "sha256": psha, "verify_test_fixture": vfix["result"],
                            "verify_full": vfull["result"], "cli_full_rc": cli.returncode,
                            "formal_full_rejected": bool(full_rej["ok"] and not full_left),
                            "cross_path_verify": vother["result"], "tamper_table_rejected": vtamper["result"],
                            "tamper_problems": vtamper["problems"][:3]},
                "reconcile": {"ok": rec_ok, "first": r1.get("status"), "second": r2.get("status"),
                              "training_evidence_unchanged": before == after,
                              "invalid_marker_preserved": bad_sha == _sha(rec_rd / "TASK_COMPLETE.json"),
                              "production_fixture_rejected": prod_rej["ok"]},
                "scope": "explicit synthetic test_fixture; G0 fixture reuses real frozen G0 arrays/val_errors with synthetic markers; not formal results"}
    _check(checks, "synthetic_12_instance_train_diag_aggregate_package_cross_path", pipeline)
    return checks


def environment_and_snapshot_checks(before):
    checks = {}
    def env():
        scripts = sorted((ROOT / "server_ops/ours_r1_g_paired").glob("*.sh"))
        out = {}
        bash_bin = shutil.which("bash") or "bash"
        for p in scripts:
            r = subprocess.run([bash_bin, "-n", str(p)], capture_output=True)
            out[p.name] = {"rc": r.returncode, "stderr": (r.stderr or b"").decode("utf-8", "replace")[-160:]}
        cfg = (ROOT / "server_ops/ours_r1_g_paired/check_env.sh").read_text(encoding="utf8")
        static = bool("2.6.0+cu118" in cfg and "2.7.0" in cfg and "R2_PYDEPS" in cfg and
                      "torch_geometric" in cfg and "pandas.__file__" in cfg)
        pre = (ROOT / "server_ops/ours_r1_g_paired/preflight_stop.sh").is_file()
        ok = all(v["rc"] == 0 for v in out.values()) and static and pre
        return {"ok": bool(ok), "scripts": out, "server_env_static_contract": static,
                "preflight_stop_present": pre, "n_scripts": len(scripts)}
    _check(checks, "server_paired_scripts_syntax_and_env_contract_static", env)
    def snap():
        after = _snapshot_old()
        return {"ok": bool(before == after), "before": before, "after": after}
    _check(checks, "old_code_tasks_deliveries_and_sync_unchanged", snap)
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all",
                    choices=("all", "preflight", "smoke", "formal", "fixture"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ACCEPT.mkdir(parents=True, exist_ok=True)
    before = _snapshot_old()
    allc = {}; sections = {}; state = {}; t0 = time.time()
    order = ["preflight", "smoke", "formal", "fixture"] if args.section == "all" else [args.section]
    for sec in order:
        if sec == "preflight":
            ch, st = preflight_and_identity_checks(args.device); state.update(st)
            ch.update(frozen_history_readback_checks(state))
        elif sec == "smoke":
            if "summary" not in state: state["summary"] = gdata.validate_data()
            if "receipt_path" not in state:
                rp = ACCEPT / "preflight_local.json"
                if rp.is_file(): state["receipt_path"] = str(rp)
            ch = smoke_and_resume_checks(args.device, state)
        elif sec == "formal":
            if "summary" not in state: state["summary"] = gdata.validate_data()
            if "receipt_path" not in state:
                rp = ACCEPT / "preflight_local.json"
                if rp.is_file(): state["receipt_path"] = str(rp)
            if "g0_records" not in state:
                state["g0_records"] = {s: g0_reference.unified_g0_record(s, state["summary"]) for s in paths.ALL_SEEDS}
                for sd in paths.ALL_SEEDS:
                    state["g0_records"][sd]["val_errors"] = aggregate.load_val_errors_prod(sd, "G0")
            ch = formal_entry_and_scheduler_checks(state, args.device)
            ch.update(dual_launcher_gpu_partition_checks(state))
        elif sec == "fixture":
            if "summary" not in state: state["summary"] = gdata.validate_data()
            if "receipt_path" not in state:
                rp = ACCEPT / "preflight_local.json"
                if rp.is_file(): state["receipt_path"] = str(rp)
            if "g0_records" not in state:
                state["g0_records"] = {s: g0_reference.unified_g0_record(s, state["summary"]) for s in paths.ALL_SEEDS}
                for sd in paths.ALL_SEEDS:
                    state["g0_records"][sd]["val_errors"] = aggregate.load_val_errors_prod(sd, "G0")
            ch = fixture_pipeline_check(state)
            ch.update(stats_reference_checks(state))
            ch.update(recovery_and_dual_launcher_checks(state, args.device))
        else:
            ch = {}
        sections[sec] = {"n_checks": len(ch), "failed": [k for k, v in ch.items() if not v.get("ok")],
                         "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"{sec}:{k}": v for k, v in ch.items()})
    if args.section == "all":
        ch = environment_and_snapshot_checks(before)
        sections["env"] = {"n_checks": len(ch), "failed": [k for k, v in ch.items() if not v.get("ok")],
                           "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"env:{k}": v for k, v in ch.items()})
    ok = all(v.get("ok") for v in allc.values())
    result = {"schema": "ours-study1-g-paired-local-acceptance-v1", "section": args.section,
              "result": "PASS" if ok else "FAIL", "code_identity_sha256": paths.code_identity_sha(),
              "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
              "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "device": args.device, "sections": sections, "checks": allc,
              "elapsed_sec": round(time.time() - t0, 2),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = Path(args.out) if args.out else ACCEPT / f"paired_acceptance_{args.section}.json"
    paths.write_json_atomic(out, result)
    print(json.dumps({"result": result["result"], "section": args.section,
                      "failed": [k for k, v in allc.items() if not v.get("ok")],
                      "n_checks": len(allc), "out": str(out), "elapsed_sec": result["elapsed_sec"]}, ensure_ascii=False))
    return 0 if ok else 2




def frozen_history_readback_checks(state):
    checks = {}
    def run():
        summary = state.get("summary") or gdata.validate_data()
        g0 = state.get("g0_records") or {}
        s17 = state.get("seed17_records_real") or {}
        if set(g0) != set(paths.ALL_SEEDS) or set(s17) != set(paths.TRAIN_VARIANTS):
            return {"ok": False, "error": "real frozen records missing in state"}
        tmp = Path(tempfile.mkdtemp(prefix="g_frozen_ctx_"))
        try:
            root = tmp / "ctx"; root.mkdir()
            for rec in [*g0.values(), *s17.values()]:
                seed, v = rec["seed"], rec["variant_id"]
                ap = package_results._npz_bytes(rec["arrays"])
                ve = package_results._raw_val_errors_bytes(seed, v, rec, False)
                meta = package_results._record_meta(rec, ap, ve, False)
                if v == "G0":
                    stem = f"G0_REFERENCES/G0_REFERENCE_s{seed}"
                    targets = (stem + ".json", stem + ".npz", stem + ".val_errors.npz")
                else:
                    stem = f"INITIAL_SEED/{v}/"
                    targets = (stem + "meta.json", stem + "arrays.npz", stem + "val_errors.npz")
                for key, b in zip(targets, (json.dumps(meta).encode(), ap, ve)):
                    f = root / key; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b)
            def check():
                probs, recs = verify_package._reconstruct_context(root, summary, False)
                assert len(recs) == 6
                return [x for x in probs if not x.startswith(("training ", "diagnostic "))]
            control = check()
            out = {"control": control, "mutations": {}}
            cases = [
                ("INITIAL_SEED/G2/meta.json", "timing", "training_elapsed_sec_epochs", 1.0),
                ("INITIAL_SEED/G2/meta.json", "source", "training_manifest_sha256", "0" * 64),
                ("INITIAL_SEED/G2/meta.json", "raw_validation", "selection_metric", None),
                ("INITIAL_SEED/G2/meta.json", "raw_validation", "comprehensive", 1.0),
                ("INITIAL_SEED/G2/meta.json", "source", "initial_screen_package_sha256", "0" * 64),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "raw_validation", "selection_metric", None),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "raw_validation", "comprehensive", 1.0),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "raw_validation", "slices", {"val_design": 999.0, "val_load": 1.0, "val_joint": 1.0}),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "roles_p0", "train", 999.0),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "timing", "training_elapsed_sec", 1.0),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "timing", "training_peak_allocated_mb", 1.0),
                ("G0_REFERENCES/G0_REFERENCE_s20261118.json", "source", "R5_member", "wrong_member"),
            ]
            for path_s, section, field, val in cases:
                target = root / path_s; orig = target.read_bytes()
                x = json.loads(orig)
                key = f"{path_s}:{section}.{field}"
                if val is None:
                    if field in x[section]:
                        del x[section][field]
                    else:
                        out["mutations"][key] = ["fixture field absent"]; continue
                else:
                    if field not in x[section]:
                        out["mutations"][key] = ["fixture field absent"]; continue
                    x[section][field] = val
                target.write_text(json.dumps(x), encoding="utf-8")
                try:
                    out["mutations"][key] = check()
                finally:
                    target.write_bytes(orig)
            ok = bool(control == [] and all(bool(v) for v in out["mutations"].values()))
            out["ok"] = ok
            out["scope"] = "real three G0 + real repack1 seed17 records via production serializer and _reconstruct_context; training/diagnostic missing-prefix ignored because no paired results"
            return out
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    _check(checks, "frozen_history_context_strict_readback_and_mutations", run)
    return checks


def stats_reference_checks(state):
    checks = {}
    def allref():
        agg_dir = FIXTURE / "out" / "aggregate"
        if not (agg_dir / "load_sensitivity.csv").is_file():
            return {"ok": False, "error": "fresh fixture aggregate missing"}
        load = reference_stats.verify_fixture_load_tables(agg_dir)
        comp = reference_stats.verify_fixture_component_and_summary(agg_dir)
        hist = reference_stats.compare_history_seed17()
        # edge cases for production load helper vs independent reference
        fmap = {r["field_id"]: r for r in csv.DictReader((paths.PROCESSED / "T3/fields/T3.csv").open(encoding="utf-8-sig"))}
        raw_rows = list(csv.DictReader((agg_dir / "raw_group_focus.csv").open(encoding="utf-8")))
        loads = sorted({r["group"] for r in raw_rows if r["role"] == "val_load" and r["group_type"] == "field"})
        if len(loads) != 13:
            return {"ok": False, "error": f"holdout load list {loads}"}
        sub_meta = {f: fmap[f] for f in loads}
        kin = {f: fmap[f]["pattern_group_id"] for f in loads}
        g0_scores = {f: 0.01 + 0.001 * i for i, f in enumerate(loads)}
        # sign cancellation, negative share and >1 share
        deltas = {f: -0.004 for f in loads}
        deltas[loads[0]] = 0.02
        deltas[loads[1]] = 0.01
        deltas[loads[2]] = 0.006
        # net = 0.02+0.01+0.006 - 0.004*10 = 0.0 -> adjust to small positive
        deltas[loads[3]] = 0.003
        var_scores = {f: g0_scores[f] + deltas[f] for f in loads}
        edge = {}
        for kind in ("field", "kinship"):
            prod = aggregate.build_load_group_rows(20261118, "G2", "val_load", var_scores, g0_scores, sub_meta, kind)
            ref = reference_stats.reference_group_rows(var_scores, g0_scores, kin, kind)
            mism = []
            shares = []
            for row in prod:
                e = ref[row["left_out_group"]]
                if row["fields_in_group"] != ";".join(e["fields"]): mism.append("fields")
                if row["group_delta_vs_G0"] != e["delta"]: mism.append("delta")
                if (row["group_share_of_total_delta"] == "") != (e["share"] is None): mism.append("share_blank")
                if e["share"] is not None:
                    if abs(float(row["group_share_of_total_delta"]) - e["share"]) > 1e-12: mism.append("share")
                    shares.append(float(row["group_share_of_total_delta"]))
                restored = e["group_sum"] + e["leave_mean"] * e["n_outside"]
                if abs(restored - e["net"]) > 1e-12: mism.append("restore")
                if row["leave_out_remaining_mean_delta"] != e["leave_mean"]: mism.append("leave_mean")
            edge[kind] = {"rows": len(prod), "mismatches": mism,
                          "share_sum": sum(shares) if shares else None,
                          "has_negative_share": any(x < 0 for x in shares),
                          "has_share_gt_one": any(x > 1 for x in shares),
                          "group_sizes": sorted({len(v["fields"]) for v in ref.values()})}
        # zero net and near-zero net + blank reasons
        zero_scores = dict(g0_scores)
        zrows = aggregate.build_load_group_rows(20261118, "G2", "val_load", zero_scores, g0_scores, sub_meta, "kinship")
        near_scores = {f: g0_scores[f] + 5e-21 for f in loads}
        nrows = aggregate.build_load_group_rows(20261118, "G2", "val_load", near_scores, g0_scores, sub_meta, "kinship")
        zero_g0 = {f: 0.0 for f in loads}
        zgb = aggregate.build_load_group_rows(20261118, "G2", "val_load", var_scores, zero_g0, sub_meta, "field")
        edge["zero_net"] = {"share_all_blank": all(r["group_share_of_total_delta"] == "" for r in zrows),
                            "reason_present": all(r["group_share_blank_reason"] for r in zrows)}
        edge["near_zero_net"] = {"share_all_blank": all(r["group_share_of_total_delta"] == "" for r in nrows),
                                 "reason_present": all(r["group_share_blank_reason"] for r in nrows)}
        edge["zero_g0_remaining"] = {"relative_all_blank": all(r["leave_out_remaining_relative_delta"] == "" for r in zgb),
                                     "reason_present": all(r["leave_out_relative_blank_reason"] for r in zgb)}
        # component contribution edge: cancellation, zero/near-zero, negative/>1
        c_edges = {"zero": aggregate.component_contribution_values(0.0, 1/12, 0.0),
                   "near": aggregate.component_contribution_values(1e-20, 1/12, 1e-19),
                   "negative": aggregate.component_contribution_values(-0.002, 1/12, 0.001),
                   "gt_one": aggregate.component_contribution_values(0.02, 1/12, 0.001)}
        # fixture package component tamper refreshed hash
        pkg = FIXTURE / "pkg" / "test_fixture_results_full.tar.gz"
        bad = FIXTURE / "pkg" / "tampered_component.tar.gz"
        import tarfile
        with tarfile.open(pkg, "r:gz") as src:
            members = {m.name: src.extractfile(m).read() for m in src.getmembers()}
        rows = list(csv.DictReader(io.StringIO(members["aggregate/increment_components.csv"].decode("utf-8"))))
        field_now = list(rows[0].keys())
        idx = next(i for i, r in enumerate(rows) if r["variant_id"] != "G0" and r["net_share"] != "")
        rows[idx]["net_share"] = str(float(rows[idx]["net_share"]) + 0.25)
        out = io.StringIO()
        w = csv.DictWriter(out, fieldnames=field_now); w.writeheader(); w.writerows(rows)
        members["aggregate/increment_components.csv"] = out.getvalue().encode("utf-8")
        man = json.loads(members["PACKAGE_MANIFEST.json"])
        for e in man["files"]:
            if e["path"] == "aggregate/increment_components.csv":
                e["sha256"] = hashlib.sha256(members[e["path"]]).hexdigest(); e["bytes"] = len(members[e["path"]])
        members["PACKAGE_MANIFEST.json"] = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        with tarfile.open(bad, "w:gz") as dst:
            for name in sorted(members):
                ti = tarfile.TarInfo(name); ti.size = len(members[name]); ti.mode = 0o644; ti.mtime = 0
                dst.addfile(ti, io.BytesIO(members[name]))
        tcomp = verify_package.verify_package(bad, check_adjacent=False, mode="test_fixture",
                                              summary=state.get("summary"))
        edge_ok = bool(all(not v["mismatches"] and abs((v["share_sum"] or 0) - 1.0) <= 1e-10 and
                           v["has_negative_share"] and v["has_share_gt_one"] for k, v in edge.items() if k in ("field", "kinship")) and
                       edge["field"]["rows"] == 13 and edge["kinship"]["rows"] == 7 and
                       edge["zero_net"]["share_all_blank"] and edge["zero_net"]["reason_present"] and
                       edge["near_zero_net"]["share_all_blank"] and edge["near_zero_net"]["reason_present"] and
                       edge["zero_g0_remaining"]["relative_all_blank"] and edge["zero_g0_remaining"]["reason_present"] and
                       c_edges["zero"]["net_share"] == "" and c_edges["zero"]["net_share_blank_reason"] and
                       c_edges["near"]["net_share"] == "" and c_edges["near"]["net_share_blank_reason"] and
                       c_edges["negative"]["net_share"] < 0 and c_edges["gt_one"]["net_share"] > 1 and
                       tcomp["result"] == "FAIL" and any("embedded aggregate table differs" in p for p in tcomp["problems"]))
        return {"ok": bool(load["ok"] and comp["ok"] and hist["ok"] and edge_ok),
                "fixture_load_sensitivity_independent": load,
                "fixture_component_and_paired_summary_independent": comp,
                "historical_seed17_reference": hist,
                "edge_cases": edge, "component_edge_values": c_edges,
                "component_tamper_package_rejected": tcomp["result"],
                "component_tamper_problems": tcomp["problems"][:3],
                "near_zero_threshold_norm_mse": aggregate.NORM_RATIO_EPS,
                "near_zero_rule": aggregate.NORM_RATIO_EPS_REASON}
    _check(checks, "independent_stats_reference_history_and_tamper_positives_negatives", allref)
    return checks


def _make_running_fixture(src_rd, dst_rd, task, gpu):
    shutil.copytree(src_rd, dst_rd)
    rec = dst_rd / "recovery" / "epoch_0000"; rec.mkdir(parents=True, exist_ok=True)
    m = paths.read_json(dst_rd / "run_manifest.json")
    m["status"] = "RUNNING"
    m["identity"]["physical_gpu_visible"] = str(gpu)
    m["identity"]["physical_gpu_declared"] = str(gpu)
    m["identity"]["run_dir"] = dst_rd.resolve().as_posix()
    for p in (dst_rd / "checkpoints/last.pt", dst_rd / "checkpoints/best.pt"):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck["identity"] = m["identity"]
        torch.save(ck, p)
    shutil.copyfile(dst_rd / "checkpoints/last.pt", rec / "last.pt")
    shutil.copyfile(dst_rd / "checkpoints/best.pt", rec / "best.pt")
    shutil.copyfile(dst_rd / "train_log.csv", rec / "train_log.csv")
    lsha = _sha(dst_rd / "checkpoints/last.pt"); bsha = _sha(dst_rd / "checkpoints/best.pt")
    m["recovery"] = {"gen": "recovery/epoch_0000", "epoch": 0,
                     "log_sha256": _sha(rec / "train_log.csv"),
                     "last_sha256": lsha, "best_sha256": bsha,
                     "best_epoch": 0, "best_val": m["eval_selection"], "no_improve": 0}
    m["train_log_sha256"] = _sha(rec / "train_log.csv")
    m["checkpoint_sha256"] = {"best": bsha, "last": lsha}
    m["epochs_completed"] = 1; m["next_epoch"] = 1; m["best_epoch"] = 0
    for fn in ("TASK_COMPLETE.json", "artifacts.json"):
        if (dst_rd / fn).exists(): (dst_rd / fn).unlink()
    paths.write_json_atomic(dst_rd / "run_manifest.json", m)
    return dst_rd


def _complete_fixture_for_gpu(src_rd, dst_rd, task, gpu, receipt_bytes):
    from . import run_task as rt
    shutil.copytree(src_rd, dst_rd)
    m = paths.read_json(dst_rd / "run_manifest.json")
    m["identity"]["physical_gpu_visible"] = str(gpu)
    m["identity"]["physical_gpu_declared"] = str(gpu)
    m["identity"]["run_dir"] = dst_rd.resolve().as_posix()
    for p in (dst_rd / "checkpoints/last.pt", dst_rd / "checkpoints/best.pt"):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ck["identity"] = m["identity"]
        torch.save(ck, p)
    m["checkpoint_sha256"] = {"best": _sha(dst_rd / "checkpoints/best.pt"),
                              "last": _sha(dst_rd / "checkpoints/last.pt")}
    for fn in ("TASK_COMPLETE.json", "artifacts.json"):
        if (dst_rd / fn).exists(): (dst_rd / fn).unlink()
    paths.write_json_atomic(dst_rd / "run_manifest.json", m)
    tf = paths.TASK_DIR / f"{task['task_id']}.json"
    rt.finalize_training_completion(dst_rd, task, tf.read_bytes(), receipt_bytes, allow_test_fixture=True)
    return dst_rd


def recovery_and_dual_launcher_checks(state, device="cuda:0"):
    checks = {}
    def recovery():
        from server_ops.ours_r1_g_paired import launch_tasks as lt
        summary = state.get("summary") or gdata.validate_data()
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "fresh receipt missing"}
        receipt_bytes = Path(recp).read_bytes()
        tasks = make_tasks.all_tasks()
        t0 = next(t for t in tasks if t["task_id"] == "study1g_G1_s20261118")
        t1 = next(t for t in tasks if t["task_id"] == "study1g_G2_s20261118")
        src0 = FIXTURE / "out/runs" / t0["task_id"]
        src1 = FIXTURE / "out/runs" / t1["task_id"]
        if not src0.is_dir() or not src1.is_dir():
            return {"ok": False, "error": "fixture runs missing"}
        tmp = Path(tempfile.mkdtemp(prefix="g_recover_"))
        try:
            # running fixtures on GPU 0 and 7
            root = tmp / "root"; (root / "runs").mkdir(parents=True)
            _make_running_fixture(src0, root / "runs" / t0["task_id"], t0, 0)
            _make_running_fixture(src1, root / "runs" / t1["task_id"], t1, 7)
            ip0, _ = integrity.inspect_resume_run(root / "runs" / t0["task_id"], t0, allow_test_fixture=True)
            ip1, _ = integrity.inspect_resume_run(root / "runs" / t1["task_id"], t1, allow_test_fixture=True)
            reqmap = {}
            pend, skipped, failures, rmap = lt.prepare_existing_tasks(
                [t0, t1], root, resume=True, skip_complete=True, visible=[0, 7],
                allow_test_fixture=True, required_gpu_map=reqmap)
            exact = bool(all(p in (t0, t1) and set(p) == set(t0 if p["variant_id"] == "G1" else t1)
                             and "__required_gpu" not in p for p in pend))
            req_ok = bool(reqmap == {t0["task_id"]: 0, t1["task_id"]: 7})
            prep_ok = bool(not ip0 and not ip1 and len(pend) == 2 and not skipped and not failures and
                           req_ok and exact and all(Path(v).is_absolute() for v in rmap.values()))
            # wrong card constraint for GPU0 and GPU7 tasks
            _, _, fail_wrong, _ = lt.prepare_existing_tasks(
                [t0], root, resume=True, visible=[1, 7], allow_test_fixture=True, required_gpu_map={})
            _, _, fail_wrong7, _ = lt.prepare_existing_tasks(
                [t1], root, resume=True, visible=[0, 1], allow_test_fixture=True, required_gpu_map={})
            wrong_ok = bool(len(fail_wrong) == 1 and "requires physical GPU 0" in fail_wrong[0]["error"] and
                            len(fail_wrong7) == 1 and "requires physical GPU 7" in fail_wrong7[0]["error"])
            # mixed complete + RUNNING with resume + skip-complete
            root_mix = tmp / "root_mix"; (root_mix / "runs").mkdir(parents=True)
            shutil.copytree(src0, root_mix / "runs" / t0["task_id"])
            _make_running_fixture(src1, root_mix / "runs" / t1["task_id"], t1, 7)
            mix_req = {}
            pm, sm, fm, _ = lt.prepare_existing_tasks(
                [t0, t1], root_mix, resume=True, skip_complete=True, visible=[0, 7],
                allow_test_fixture=True, required_gpu_map=mix_req)
            mix_ok = bool(len(pm) == 1 and pm[0] == t1 and len(sm) == 1 and sm[0]["task_id"] == t0["task_id"] and
                          not fm and mix_req == {t1["task_id"]: 7})
            # unknown task field rejected (no generic ignore)
            bad_task = dict(t0, __required_gpu=0)
            ut_probs = integrity.validate_task_obj(bad_task)
            ct_probs, _ = integrity.validate_training_run(
                src0, bad_task, canonical_summary=summary, allow_test_fixture=True,
                require_completion=True, check_receipt=True)
            unknown_ok = bool(ut_probs and any("embedded task.json != supplied task" in x for x in ct_probs))
            # scheduler with real completion validation callback and fake handles
            root_s = tmp / "root_sched"; (root_s / "runs").mkdir(parents=True)
            _make_running_fixture(src0, root_s / "runs" / t0["task_id"], t0, 0)
            _make_running_fixture(src1, root_s / "runs" / t1["task_id"], t1, 7)
            req_s = {}
            pend_s, skip_s, fail_s, rmap_s = lt.prepare_existing_tasks(
                [t0, t1], root_s, resume=True, skip_complete=True, visible=[0, 7],
                allow_test_fixture=True, required_gpu_map=req_s)
            class Fake:
                pid = 123; log_file = None
                def poll(self): return 0
            spawned = []
            def spawn_fn(t, gpu, resume_path):
                spawned.append((t["task_id"], gpu, resume_path))
                dst = root_s / "runs" / t["task_id"]
                shutil.rmtree(dst)
                _complete_fixture_for_gpu(src0 if t["task_id"] == t0["task_id"] else src1,
                                          dst, t, gpu, receipt_bytes)
                return Fake()
            def verify_fn(t, gpu, rc):
                rd = root_s / "runs" / t["task_id"]
                probs, info = integrity.validate_training_run(
                    rd, t, canonical_summary=summary, allow_test_fixture=True,
                    require_completion=True, check_receipt=True)
                if probs:
                    return {"ok": False, "problems": probs[:5]}
                man = paths.read_json(rd / "run_manifest.json")
                if req_s.get(t["task_id"]) is not None and str(man["identity"]["physical_gpu_visible"]) != str(gpu):
                    return {"ok": False, "problems": ["resumed GPU binding mismatch"]}
                return {"ok": True, "problems": []}
            sc = lt.ParallelScheduler([0, 7], spawn_fn, free_mem_fn=lambda: {0: 14000, 7: 14000},
                                      max_wall_sec=120.0, verify_fn=verify_fn)
            rr = sc.run(pend_s, resume_map=rmap_s, required_gpu_map=req_s)
            sched_ok = bool(rr["status"] == "ALL_DONE" and set(rr["completed"]) == {t0["task_id"], t1["task_id"]} and
                            len(rr["assignments"]) == 2 and
                            all(a["completion_verified"] is True for a in rr["assignments"]) and
                            sorted(a["gpu"] for a in rr["assignments"]) == [0, 7] and
                            all("__required_gpu" not in t for t, _, _ in spawned))
            # rc=0 missing output must not be ALL_DONE
            root_empty = tmp / "root_empty"; root_empty.mkdir()
            sc2 = lt.ParallelScheduler([2], lambda t, g, r: Fake(),
                                       free_mem_fn=lambda: {2: 14000}, max_wall_sec=3.0,
                                       verify_fn=lambda t, g, rc: {"ok": False, "problems": ["missing output"]})
            rr2 = sc2.run([t0], required_gpu_map={})
            rc0_ok = bool(rr2["status"] == "FAILED" and len(rr2["assignments"]) == 1 and
                          rr2["assignments"][0]["completion_verified"] is False)
            return {"ok": bool(prep_ok and wrong_ok and mix_ok and unknown_ok and sched_ok and rc0_ok),
                    "prepare_running_gpu0_gpu7": {"ok": prep_ok, "required_gpu_map": req_s,
                        "resume_tasks": len(rmap), "tasks_exact": exact,
                        "inspect_problems": [ip0[:2], ip1[:2]]},
                    "wrong_gpu_rejected": {"ok": wrong_ok, "gpu0": fail_wrong[:1], "gpu7": fail_wrong7[:1]},
                    "resume_skip_mixed": {"ok": mix_ok, "pending": [t["task_id"] for t in pm],
                                          "skipped": [s["task_id"] for s in sm], "required_gpu_map": mix_req},
                    "unknown_task_field_rejected": {"ok": unknown_ok, "validate_task_problems": ut_probs[:2],
                                                    "training_problems": ct_probs[:4]},
                    "scheduler_real_completion_callback": {"ok": sched_ok, "status": rr["status"],
                        "completed": rr["completed"],
                        "assignments": [{k: a.get(k) for k in ("task_id", "gpu", "completion_verified")}
                                        for a in rr["assignments"]],
                        "spawned": [(t, g, bool(r)) for t, g, r in spawned]},
                    "rc0_missing_output": {"ok": rc0_ok, "status": rr2["status"],
                                           "assignments": rr2["assignments"]}}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    _check(checks, "recovery_required_gpu_mapping_and_real_completion_validation", recovery)
    return checks


def dual_launcher_gpu_partition_checks(state):
    checks = {}
    def dual():
        from server_ops.ours_r1_g_paired import launch_tasks as lt, launch_diagnostics as ld
        recp = state.get("receipt_path")
        if not recp or not Path(recp).is_file():
            return {"ok": False, "error": "fresh receipt missing"}
        recp = Path(recp)
        tasks = make_tasks.all_tasks()
        out = {}
        out["parse_subset"] = {
            "full_visible_subset": lt.parse_gpu_subset([0, 1, 2, 3, 4, 5, 6, 7], "4,5,6,7") == [4, 5, 6, 7],
            "subset_2_7_2": lt.parse_gpu_subset([2, 7], "2") == [2],
            "subset_2_7_7": lt.parse_gpu_subset([2, 7], "7") == [7],
            "empty_rejected": _expect_reject(lambda: lt.parse_gpu_subset([2, 7], ""), "empty" if False else None)["rejected"],
            "outside_visible_rejected": _expect_reject(lambda: lt.parse_gpu_subset([2, 7], "0,2"))["rejected"],
            "out_of_range_rejected": _expect_reject(lambda: lt.parse_gpu_subset([2, 7], "8"))["rejected"],
        }
        out["parse_subset"]["ok"] = bool(all(v is True for k, v in out["parse_subset"].items() if k != "ok"))
        # dry-run CLI with disjoint explicit subsets and --only diagnostics
        def run_cli(module, argv, vis):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = vis
            env.pop("OURS_G_PHYSICAL_GPU", None)
            p = subprocess.run([sys.executable, "-B", f"server_ops/ours_r1_g_paired/{module}", *argv],
                               cwd=str(ROOT), env=env, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=120)
            j = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else {}
            return p, j
        d = FIXTURE / "partition_dry"
        if d.exists(): shutil.rmtree(d)
        p_tr, j_tr = run_cli("launch_tasks.py",
            ["--preflight-receipt", str(recp), "--runs-root", str(d / "train"), "--dry-run", "--gpus", "0,1,2,3"],
            "0,1,2,3,4,5,6,7")
        only = "study1g_G1_s20261118"
        p_dg, j_dg = run_cli("launch_diagnostics.py",
            ["--preflight-receipt", str(recp), "--runs-root", str(d / "diag"), "--dry-run",
             "--only", only, "--gpus", "4,5,6,7"], "0,1,2,3,4,5,6,7")
        out["disjoint_cli_dry_run"] = {
            "ok": bool(p_tr.returncode == 0 and j_tr.get("visible_physical_gpus") == [0, 1, 2, 3] and
                       p_dg.returncode == 0 and j_dg.get("visible_physical_gpus") == [4, 5, 6, 7] and
                       j_dg.get("queue") == [only] and not (d / "train").exists() and not (d / "diag").exists()),
            "training": {k: j_tr.get(k) for k in ("visible_physical_gpus", "queue")},
            "diagnostic": {k: j_dg.get(k) for k in ("visible_physical_gpus", "queue")}}
        p_ext_tr, j_ext_tr = run_cli("launch_tasks.py",
            ["--preflight-receipt", str(recp), "--runs-root", str(d / "ext_t"), "--dry-run", "--gpus", "2"],
            "2,7")
        p_ext_dg, j_ext_dg = run_cli("launch_diagnostics.py",
            ["--preflight-receipt", str(recp), "--runs-root", str(d / "ext_d"), "--dry-run",
             "--only", only, "--gpus", "7"], "2,7")
        p_empty, _ = run_cli("launch_diagnostics.py",
            ["--preflight-receipt", str(recp), "--runs-root", str(d / "empty"), "--dry-run", "--gpus", ""],
            "2,7")
        p_widen, _ = run_cli("launch_diagnostics.py",
            ["--preflight-receipt", str(recp), "--runs-root", str(d / "width"), "--dry-run", "--gpus", "0,2"],
            "2,7")
        out["external_visible_2_7_partition"] = {
            "ok": bool(p_ext_tr.returncode == 0 and j_ext_tr.get("visible_physical_gpus") == [2] and
                       p_ext_dg.returncode == 0 and j_ext_dg.get("visible_physical_gpus") == [7] and
                       p_empty.returncode != 0 and p_widen.returncode != 0 and
                       not any((d / n).exists() for n in ("ext_t", "ext_d", "empty", "width"))),
            "training_visible": j_ext_tr.get("visible_physical_gpus"),
            "diagnostic_visible": j_ext_dg.get("visible_physical_gpus"),
            "empty_subset_rc": p_empty.returncode, "empty_stderr": p_empty.stderr.strip()[-160:],
            "outside_visible_rc": p_widen.returncode, "outside_visible_stderr": p_widen.stderr.strip()[-160:]}
        # simulated overlapping schedulers on mutually exclusive subsets cannot share a card
        class H:
            pid = 1; log_file = None
            def poll(self): return 0
        events = []
        def train_spawn(t, gpu, resume_path):
            events.append(("training", gpu))
            diag_sched = lt.ParallelScheduler([4, 5, 6, 7], lambda u, g, r: events.append(("diagnostic", g)) or H(),
                                              free_mem_fn=lambda: {4: 14000, 5: 14000, 6: 14000, 7: 14000},
                                              max_wall_sec=3.0)
            diag_sched.run([tasks[0]])
            events.append(("training_spawn_return", gpu))
            return H()
        lt.ParallelScheduler([0, 1, 2, 3], train_spawn,
                             free_mem_fn=lambda: {0: 14000, 1: 14000, 2: 14000, 3: 14000},
                             max_wall_sec=3.0).run([tasks[0]])
        train_gpus = [g for k, g in events if k == "training"]
        diag_gpus = [g for k, g in events if k == "diagnostic"]
        out["simulated_parallel_disjoint"] = {
            "ok": bool(train_gpus and diag_gpus and not (set(train_gpus) & set(diag_gpus))),
            "events": events, "train_cards": train_gpus, "diag_cards": diag_gpus}
        out["ok"] = bool(all(v.get("ok") is True for k, v in out.items() if k != "ok" and isinstance(v, dict)))
        out["policy"] = "跨启动器交叠仅通过互斥 --gpus 子集分区（且必须包含于外层 CUDA_VISIBLE_DEVICES）；不扩展可见集，空子集/越界/外层外请求明确停止；默认仍分阶段授权"
        return out
    _check(checks, "dual_launcher_mutual_exclusion_gpu_subset_and_dry_run", dual)
    return checks


if __name__ == "__main__":
    raise SystemExit(main())
