"""G formal/smoke original-output (P0) diagnostics and P-compatible design-increment evidence."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, time, uuid
from pathlib import Path
import numpy as np
import torch

from . import paths, config, data as gdata, metrics as gmetrics, models as gmodels
from . import integrity, make_tasks, preflight as gpf, reload_check
from src.r2_baseline import data as data_mod


def _raw_forward(model, batch, device):
    model.eval()
    with torch.no_grad():
        pd, pf = model(batch)
    if not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
        raise RuntimeError("non-finite G diagnostic prediction")
    pd = pd.detach().cpu().numpy().astype(np.float64)
    pf = pf.detach().cpu().numpy().astype(np.float64)
    if pd.shape != (paths.N_MESH, 6) or pf.shape != (paths.N_BEAM, 12):
        raise RuntimeError(f"unexpected G output shapes {pd.shape} {pf.shape}")
    return pd, pf


def _roles_plan(plan, role):
    if role == "train":
        return gdata.build_role_plan("train", plan["fields"], plan["train_designs"])
    if role == "val_design":
        return gdata.build_role_plan("val_design", plan["fields"], plan["val_design_designs"])
    if role == "val_load":
        return gdata.build_role_plan("val_load", plan["val_load_fields"], plan["val_load_designs"])
    if role == "val_joint":
        return gdata.build_role_plan("val_joint", plan["val_joint_fields"], plan["val_joint_designs"])
    raise ValueError(role)


def evaluate_plan(model, variant, plan, device, summary, *, progress=None,
                  mode="formal", fixture=False, test_fixture=False):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    role_metrics = {r: gmetrics.RoleP0Metrics(moments) for r in paths.ALL_ROLES}
    inc = gmetrics.IncrementP0Accumulator(plan["fields"], plan["train_designs"],
                                          plan["val_design_designs"])
    sample_order = {}
    dataset_info = {}
    processed = 0
    t0 = time.time()
    with reload_check.deterministic_eval_context(device) as det:
        for role in paths.ALL_ROLES:
            entries = _roles_plan(plan, role)
            ds = gdata.get_dataset(role)
            idx = gdata.dataset_index(ds)
            role_ids = [str(e["sample_id"]) for e in entries]
            if len(role_ids) != len(set(role_ids)):
                raise RuntimeError(f"duplicate sample IDs in G plan for {role}")
            dataset_info[role] = {"n_selected": len(entries), "dataset_n": len(ds)}
            sample_order[role] = {
                "n": len(role_ids), "unique": True,
                "sample_ids_sha256": hashlib.sha256(
                    json.dumps(role_ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
            }
            for ent in entries:
                sid = ent["sample_id"]
                if sid not in idx:
                    raise RuntimeError(f"G diagnostic sample missing: {sid}")
                i = idx[sid]
                batch, ids = gdata.batch_indices(ds, [i], device=device)
                if ids != [sid]:
                    raise RuntimeError("G diagnostic batch order mismatch")
                role_val = batch.experiment_role
                role_val = role_val[0] if isinstance(role_val, (list, tuple)) else role_val
                if str(role_val) != role:
                    raise RuntimeError(f"G diagnostic role mismatch {role_val} != {role}")
                gdata.check_labels(batch)
                pd_all, pf_all = _raw_forward(model, batch, device)
                # For batch of one graph, outputs are the single graph's nodes/beams.
                pd = pd_all[:paths.N_MESH]; pf = pf_all[:paths.N_BEAM]
                if len(ids) != 1:
                    raise RuntimeError("G diagnostic requires one graph per forward")
                yd = batch["mesh_node"].y_disp.detach().cpu().numpy().astype(np.float64)
                yf = batch["beam_element"].y_force.detach().cpu().numpy().astype(np.float64)
                role_metrics[role].update(pd, pf, yd, yf)
                if role == "train":
                    inc.update_train(ent["field_id"], ent["design_id"], pd, yd, pf, yf)
                elif role == "val_design":
                    if not inc.ready:
                        inc.finalize_train()
                    inc.update_val_design(ent["field_id"], ent["design_id"], pd, yd, pf, yf)
                processed += 1
                if progress is not None:
                    progress(role, processed)
        if not inc.ready:
            inc.finalize_train()
    arrays = inc.graph_npz_arrays()
    summary_inc = gmetrics.build_summary(arrays, summary["field_meta"], moments,
                                         mode=mode, fixture=bool(fixture),
                                         test_fixture=bool(test_fixture))
    roles_out = {r: role_metrics[r].finalize() for r in paths.ALL_ROLES}
    peak_alloc = peak_res = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_alloc = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        peak_res = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
    elapsed_eval = round(time.time() - t0, 3)
    return {
        "roles": roles_out,
        "arrays": arrays,
        "increment_summary": summary_inc,
        "sample_order": sample_order,
        "dataset_info": dataset_info,
        "n_graphs_processed": processed,
        "elapsed_sec": elapsed_eval,
        "elapsed_sec_evaluation": elapsed_eval,
        "peak_allocated_mb": peak_alloc, "peak_reserved_mb": peak_res,
        "deterministic_eval": dict(det),
    }


def _write_physical_csv(path, roles):
    lines = ["role,scheme,task,component,unit,graph_equal_norm_mse,"
             "entity_weighted_phys_mae,entity_weighted_phys_rmse,n_entities,n_graphs"]
    for role in paths.ALL_ROLES:
        for task in ("disp", "force"):
            for c in roles[role][task]["components"]:
                lines.append(f"{role},P0,{task},{c['component']},{c['unit']},"
                             f"{c['graph_equal_norm_mse']:.17g},"
                             f"{c['entity_weighted_phys_mae']:.17g},"
                             f"{c['entity_weighted_phys_rmse']:.17g},"
                             f"{c['n_entities']},{c['n_graphs']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_design_csv(path, summary, variant, seed):
    rows = gmetrics.flatten_summary_rows(summary, variant, seed)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    return len(rows)


def _write_diag_failure_and_archive(candidate, failure):
    try:
        paths.write_json_atomic(candidate / "FAILURE.json", failure)
    except Exception:
        pass
    try:
        if (candidate / integrity.DIAG_COMPLETE).exists():
            (candidate / integrity.DIAG_COMPLETE).unlink()
    except Exception:
        pass
    failed_root = candidate.parent / "failed_diagnostics"
    failed_root.mkdir(parents=True, exist_ok=True)
    target = failed_root / f"{candidate.name}.{uuid.uuid4().hex[:8]}"
    try:
        os.rename(candidate, target)
    except Exception:
        pass
    return target


def publish_diagnostic_candidate(candidate, out_dir, task, training_run_dir, summary, *,
                                  allow_test_fixture=False):
    """Validate private diagnostic candidate core, write completion markers, revalidate, then atomically publish.

    Any failure archives the candidate under failed_diagnostics with FAILURE.json and no
    DIAGNOSTIC_COMPLETE marker; the public out_dir is never created on failure.
    """
    candidate = Path(candidate); out_dir = Path(out_dir)
    training_run_dir = Path(training_run_dir)
    core_probs, _ = integrity.validate_diagnostic_dir(
        candidate, task, training_run_dir, canonical_summary=summary,
        allow_test_fixture=bool(allow_test_fixture), require_completion=False)
    if core_probs:
        _write_diag_failure_and_archive(candidate, {
            "schema": "ours-study1-g-paired-diagnostic-failure-v1", "task_id": task["task_id"],
            "variant_id": task["variant_id"], "stage": "DIAGNOSTIC_CORE_VALIDATION",
            "problems": core_probs, "candidate_evidence_preserved": True,
            "completed_marker_written": False})
        raise RuntimeError("diagnostic core validation failed: " + "; ".join(core_probs[:5]))
    variant = task["variant_id"]; expected_mode = "test_fixture" if allow_test_fixture else "formal"
    arts = {}
    for fn in integrity.DIAG_ARTIFACTS:
        p = candidate / fn
        arts[fn] = {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}
    paths.write_json_atomic(candidate / "artifacts.json", {
        "schema": "ours-study1-g-paired-artifacts-v1", "task_id": task["task_id"],
        "variant_id": variant, "mode": expected_mode, "fixture": bool(allow_test_fixture),
        "test_fixture": bool(allow_test_fixture),
        "code_identity_sha256": paths.code_identity_sha(), "artifacts": arts})
    dc = {
        "schema": "ours-study1-g-paired-diagnostic-complete-v1", "status": "COMPLETE",
        "task_id": task["task_id"], "variant_id": variant, "seed": int(task["seed"]),
        "mode": expected_mode, "fixture": bool(allow_test_fixture),
        "test_fixture": bool(allow_test_fixture), "config_sha256": config.config_hash(variant),
        "training_run_manifest_sha256": paths.sha256_file(training_run_dir / "run_manifest.json"),
        "training_val_metrics_sha256": paths.sha256_file(training_run_dir / "val_metrics.json"),
        "checkpoint_best_sha256": paths.sha256_file(training_run_dir / "checkpoints/best.pt"),
        "task_file_sha256": paths.sha256_file(candidate / "task.json"),
        "preflight_receipt_sha256": paths.sha256_file(candidate / "preflight_receipt.json"),
        "code_identity_sha256": paths.code_identity_sha(),
        "artifacts": {**arts, "artifacts.json": {
            "sha256": paths.sha256_file(candidate / "artifacts.json"),
            "bytes": (candidate / "artifacts.json").stat().st_size}},
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(candidate / integrity.DIAG_COMPLETE, dc)
    full_probs, _ = integrity.validate_diagnostic_dir(
        candidate, task, training_run_dir, canonical_summary=summary,
        allow_test_fixture=bool(allow_test_fixture), require_completion=True)
    if full_probs:
        _write_diag_failure_and_archive(candidate, {
            "schema": "ours-study1-g-paired-diagnostic-failure-v1", "task_id": task["task_id"],
            "variant_id": variant, "stage": "DIAGNOSTIC_COMPLETION_VALIDATION",
            "problems": full_probs, "candidate_evidence_preserved": True,
            "completed_marker_written": False})
        raise RuntimeError("diagnostic completion validation failed: " + "; ".join(full_probs[:5]))
    if out_dir.exists():
        _write_diag_failure_and_archive(candidate, {
            "schema": "ours-study1-g-paired-diagnostic-failure-v1", "task_id": task["task_id"],
            "variant_id": variant, "stage": "PUBLISH_TARGET_EXISTS",
            "problems": [f"refusing to overwrite existing diagnostic directory: {out_dir}"],
            "candidate_evidence_preserved": True, "completed_marker_written": False})
        raise FileExistsError(f"diagnostic output dir exists: {out_dir}")
    os.rename(candidate, out_dir)
    return dc


def run_diagnostic(variant, training_run_dir, out_dir, device, summary, *,
                   smoke=False, preflight_receipt=None, task=None, test_fixture=False):
    t_start = time.time()
    training_run_dir = Path(training_run_dir); out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"diagnostic output dir exists: {out_dir}")
    if variant not in paths.TRAIN_VARIANTS:
        raise ValueError(variant)
    resolved = config.resolved_for(variant)
    tr_man_path = training_run_dir / "run_manifest.json"
    tr_vm_path = training_run_dir / "val_metrics.json"
    if not tr_man_path.is_file() or not tr_vm_path.is_file():
        raise RuntimeError("training run evidence missing")
    tr_man = paths.read_json(tr_man_path)
    tr_vm = paths.read_json(tr_vm_path)
    if tr_man.get("variant_id") != variant:
        raise RuntimeError("training run variant mismatch")
    if smoke:
        ident = tr_man.get("identity", {})
        if ident.get("mode") != "smoke" or ident.get("variant_id") != variant:
            raise RuntimeError("smoke diagnostic requires matching smoke training run")
        if tr_man.get("status") != "COMPLETE":
            raise RuntimeError("smoke training run is not COMPLETE")
    else:
        if task is None:
            task = paths.read_json(training_run_dir / "task.json")
        probs, info = integrity.validate_training_run(
            training_run_dir, task, canonical_summary=summary,
            allow_test_fixture=bool(test_fixture), require_completion=True, check_receipt=True)
        if probs:
            raise RuntimeError("training run invalid for diagnostic: " + "; ".join(probs[:5]))
        if not test_fixture:
            if preflight_receipt is None:
                preflight_receipt = training_run_dir / "preflight_receipt.json"
            recp_path = Path(preflight_receipt)
            if not recp_path.is_file():
                raise RuntimeError(f"formal diagnostic preflight receipt missing: {recp_path}")
            rv = gpf.validate_receipt(recp_path, offline=False)
            if rv.get("result") != "PASS":
                raise RuntimeError("formal diagnostic preflight receipt rejected: " +
                                   "; ".join(rv.get("problems", [])[:4]))
            probe_problem = gpf.require_cuda_single_card_problem(paths.read_json(recp_path))
            if probe_problem:
                raise RuntimeError(probe_problem)
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if not (vis.isdigit() and int(vis) in paths.ALLOWED_PHYSICAL_GPUS) or \
                    str(device) not in ("cuda:0", "cuda") or not torch.cuda.is_available() or \
                    torch.cuda.device_count() != 1:
                raise RuntimeError("formal diagnostic requires exactly one visible CUDA device (cuda:0)")
    plan = gdata.smoke_plan(summary) if smoke else gdata.formal_plan(summary)
    gdata.validate_pairing_plan(plan, summary)
    mode = "smoke" if smoke else ("test_fixture" if test_fixture else "formal")
    ck_path = training_run_dir / "checkpoints/best.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    if ck.get("identity") != tr_man.get("identity"):
        raise RuntimeError("diagnostic checkpoint identity mismatch")
    torch.manual_seed(0)
    model = gmodels.build_g_model(variant, resolved)
    model.load_state_dict(ck["model_state"], strict=True)
    diag_cache = (out_dir.parent / "cache" / "rwse" /
                  f"{variant}_{task['task_id'] if task else 'smoke_s' + str(paths.INITIAL_SEED)}").resolve()
    diag_cache.mkdir(parents=True, exist_ok=True)
    model.rwse_cache_dir = str(diag_cache)
    model.to(torch.device(device)).eval()
    ev = evaluate_plan(model, variant, plan, device, summary, mode=mode,
                       fixture=bool(test_fixture), test_fixture=bool(test_fixture))
    roles = ev["roles"]
    if smoke:
        cmp_probs = []
        cmp_info = {"skipped": "smoke subset; archived full validation evidence checked separately",
                    "mode": "smoke", "problems": [], "n_items": 0, "ok": False}
    else:
        cmp_probs, cmp_info = integrity.validate_original_validation_comparison(roles, tr_vm)
        if cmp_probs:
            raise RuntimeError("diagnostic vs training original validation mismatch: " +
                               "; ".join(cmp_probs[:5]))
    summary_inc = ev["increment_summary"]
    if smoke:
        candidate = out_dir
        candidate.mkdir(parents=True, exist_ok=False)
    else:
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        candidate = out_dir.parent / f".diag_candidate_{out_dir.name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        candidate.mkdir(parents=True, exist_ok=False)
    try:
        paths.write_json_atomic(candidate / "increment_summary.json", summary_inc)
        np.savez_compressed(candidate / "increment_graph_metrics.npz", **ev["arrays"])
        _write_physical_csv(candidate / "physical_metrics.csv", roles)
        n_rows = _write_design_csv(candidate / "design_increment_components.csv", summary_inc,
                                   variant, int(task["seed"]) if task else paths.INITIAL_SEED)
        elapsed_total = round(time.time() - t_start, 4)
        vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        physical_gpu = (int(vis_env) if (not smoke and vis_env.isdigit() and
                                         int(vis_env) in paths.ALLOWED_PHYSICAL_GPUS and
                                         str(device).startswith("cuda")) else None)
        rep = {
            "schema": paths.SCHEMA_DIAGNOSTIC, "ok": True,
            "variant_id": variant, "variant": paths.VARIANT_META[variant]["variant"],
            "seed": int(task["seed"]) if task else paths.INITIAL_SEED,
            "task_id": task["task_id"] if task else None,
            "mode": mode, "smoke": bool(smoke), "fixture": bool(test_fixture),
            "test_fixture": bool(test_fixture),
            "code_identity_sha256": paths.code_identity_sha(),
            "config_sha256": config.config_hash(variant), "base_config_sha256": paths.G0_CONFIG_SHA256,
            "training_run_manifest_sha256": paths.sha256_file(tr_man_path),
            "training_val_metrics_sha256": paths.sha256_file(tr_vm_path),
            "checkpoint_best_sha256": paths.sha256_file(ck_path),
            "training_best_epoch": int(tr_man.get("best_epoch", -1)),
            "training_selection_metric": float(tr_man.get("eval_selection", math.nan)),
            "plan": plan,
            "dataset_info": ev["dataset_info"], "sample_order": ev["sample_order"],
            "n_graphs_processed": int(ev["n_graphs_processed"]),
            "elapsed_sec": ev["elapsed_sec"],
            "elapsed_sec_evaluation": ev["elapsed_sec_evaluation"],
            "elapsed_sec_total": elapsed_total,
            "peak_allocated_mb": ev["peak_allocated_mb"],
            "peak_reserved_mb": ev["peak_reserved_mb"],
            "measurement_device": str(device),
            "measurement_kind": "cuda_single_card_peak" if str(device).startswith("cuda") else "cpu_no_gpu_peak",
            "device": str(device),
            "physical_gpu": physical_gpu,
            "process_device": str(device),
            "deterministic_eval": ev["deterministic_eval"],
            "roles": roles,
            "original_validation_comparison": cmp_info,
            "increment": summary_inc,
            "increment_summary_sha256": paths.sha256_file(candidate / "increment_summary.json"),
            "increment_npz_sha256": paths.sha256_file(candidate / "increment_graph_metrics.npz"),
            "physical_metrics_sha256": paths.sha256_file(candidate / "physical_metrics.csv"),
            "design_components_sha256": paths.sha256_file(candidate / "design_increment_components.csv"),
            "design_components_rows": n_rows,
            "units": {"disp": list(paths.DISP_UNITS), "force": list(paths.FORCE_UNITS),
                      "components18": list(paths.COMPONENTS18), "units18": list(paths.UNITS18)},
            "memory_note": "streaming field means; compact per-graph component metrics only; no full fields saved",
            "torch": torch.__version__,
        }
        paths.write_json_atomic(candidate / "diagnostic_report.json", rep)
        if smoke:
            return rep
        if task is None:
            task = paths.read_json(training_run_dir / "task.json")
        (candidate / "task.json").write_bytes((training_run_dir / "task.json").read_bytes())
        if preflight_receipt is None:
            preflight_receipt = training_run_dir / "preflight_receipt.json"
        (candidate / "preflight_receipt.json").write_bytes(Path(preflight_receipt).read_bytes())
        if test_fixture:
            paths.write_json_atomic(candidate / paths.TEST_FIXTURE_MARKER, {
                "schema": "ours-study1-g-paired-test-fixture-v1", "fixture": True,
                "synthetic": True, "smoke": False, "task_id": task["task_id"],
                "note": "Explicit synthetic G diagnostic fixture; not formal results."})
        publish_diagnostic_candidate(candidate, out_dir, task, training_run_dir, summary,
                                     allow_test_fixture=bool(test_fixture))
        return rep
    except BaseException:
        if candidate.exists():
            _write_diag_failure_and_archive(candidate, {
                "schema": "ours-study1-g-paired-diagnostic-failure-v1",
                "task_id": task["task_id"] if task else None, "variant_id": variant,
                "stage": "UNEXPECTED", "problems": ["diagnostic failed before publish"],
                "candidate_evidence_preserved": True, "completed_marker_written": False})
        raise

def resolve_cli_paths(args):
    """Convert argparse string arguments into resolved Paths (explicit or fallback receipt)."""
    training_run = Path(args.training_run).resolve()
    out_dir = Path(args.out_dir).resolve()
    if getattr(args, "preflight_receipt", None):
        receipt = Path(args.preflight_receipt).resolve()
    else:
        receipt = (training_run / "preflight_receipt.json").resolve()
    return training_run, out_dir, receipt


def _check_diag_gpu_env(args):
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (vis.isdigit() and int(vis) in paths.ALLOWED_PHYSICAL_GPUS):
        raise SystemExit("formal G diagnostic requires CUDA_VISIBLE_DEVICES set to one physical id 0-7")
    declared = os.environ.get("OURS_G_PHYSICAL_GPU", "")
    if declared not in ("", None) and declared != vis:
        raise SystemExit(f"OURS_G_PHYSICAL_GPU conflicts with CUDA_VISIBLE_DEVICES: {declared} vs {vis}")
    if args.device not in ("cuda:0", "cuda"):
        raise SystemExit("formal G diagnostic process device must be cuda:0")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SystemExit("CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise SystemExit("formal G diagnostic requires exactly one available CUDA device visible")
    return int(vis)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=paths.TRAIN_VARIANTS)
    ap.add_argument("--training-run", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight-receipt", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    training_run, out_dir, receipt = resolve_cli_paths(args)
    if args.smoke:
        if args.device not in ("cuda:0", "cuda", "cpu"):
            raise SystemExit("smoke device must be cpu/cuda:0/cuda")
        summary = gdata.validate_data()
        rep = run_diagnostic(args.variant, training_run, out_dir, args.device, summary,
                             smoke=True, task=None, preflight_receipt=None)
        print(json.dumps({"variant_id": args.variant, "mode": "smoke", "out": str(out_dir),
                          "n_graphs": rep["n_graphs_processed"],
                          "inc_equal": rep["increment"]["overall"]["selection_metric_inc_norm_mse"]},
                         ensure_ascii=False))
        return 0
    if not receipt.is_file():
        raise SystemExit(f"missing preflight receipt: {receipt}")
    rv = gpf.validate_receipt(receipt, offline=False)
    if rv.get("result") != "PASS":
        raise SystemExit("diagnostic preflight receipt rejected: " + "; ".join(rv.get("problems", [])[:4]))
    rec_obj = paths.read_json(receipt)
    probe_problem = gpf.require_cuda_single_card_problem(rec_obj)
    if probe_problem:
        raise SystemExit("diagnostic preflight receipt rejected: " + probe_problem)
    task_path = training_run / "task.json"
    if not task_path.is_file():
        raise SystemExit(f"training task.json missing before diagnostic: {task_path}")
    task = paths.read_json(task_path)
    probs = integrity.validate_task_obj(task, args.variant, task.get("seed"))
    if probs:
        raise SystemExit("training task identity invalid before diagnostic: " + "; ".join(probs[:4]))
    if task.get("variant_id") != args.variant:
        raise SystemExit("training task variant mismatch")
    if rec_obj.get("config_hashes", {}).get(args.variant) != task.get("config_sha256"):
        raise SystemExit("preflight receipt config hash does not bind training task variant")
    if rec_obj.get("task_package", {}).get("task_sha256", {}).get(task["task_id"]) != paths.sha256_file(task_path):
        raise SystemExit("preflight receipt task hash does not bind training task.json")
    _check_diag_gpu_env(args)
    summary = gdata.validate_data()
    rep = run_diagnostic(args.variant, training_run, out_dir, args.device, summary,
                         smoke=False, preflight_receipt=receipt, task=task)
    print(json.dumps({"variant_id": args.variant, "status": "COMPLETE",
                      "out": str(out_dir), "n_graphs": rep["n_graphs_processed"],
                      "inc_equal": rep["increment"]["overall"]["selection_metric_inc_norm_mse"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
