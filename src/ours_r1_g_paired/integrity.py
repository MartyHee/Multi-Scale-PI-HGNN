"""G batch production-grade validation of training runs, diagnostics and aggregate."""
from __future__ import annotations
import csv, hashlib, json, math
from pathlib import Path
import numpy as np

from . import paths, config, data as gdata, make_tasks, metrics as gmetrics
from src.r2_baseline import data as data_mod

ROLE_COUNTS = paths.ROLE_COUNTS
VAL_ROLES = paths.VAL_ROLES
ALL_ROLES = paths.ALL_ROLES
TRAIN_EVIDENCE_FILES = ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                        "train_log.csv", "checkpoints/best.pt", "checkpoints/last.pt",
                        "task.json", "preflight_receipt.json",
                        "TASK_COMPLETE.json", "artifacts.json")
TRAIN_ARTIFACTS = ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                   "train_log.csv", "checkpoints/best.pt", "checkpoints/last.pt",
                   "task.json", "preflight_receipt.json")
DIAG_ARTIFACTS = ("diagnostic_report.json", "increment_summary.json",
                  "increment_graph_metrics.npz", "physical_metrics.csv",
                  "design_increment_components.csv", "task.json", "preflight_receipt.json")
DIAG_COMPLETE = "DIAGNOSTIC_COMPLETE.json"


def _is_hex64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in c)


def _close(a, b, rtol=1e-10, atol=1e-12):
    return (isinstance(a, (int, float)) and not isinstance(a, bool) and
            isinstance(b, (int, float)) and not isinstance(b, bool) and
            math.isfinite(float(a)) and math.isfinite(float(b)) and
            abs(float(a) - float(b)) <= atol + rtol * abs(float(b)))


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


TIMING_KEYS = (
    "elapsed_wall_sec_total", "elapsed_wall_sec_this_run",
    "elapsed_wall_sec_before_resume", "elapsed_wall_sec_after_resume",
    "elapsed_sec_epochs_total", "elapsed_sec_epochs_before_resume",
    "elapsed_sec_epochs_after_resume", "peak_allocated_mb", "peak_reserved_mb",
    "peak_allocated_mb_this_run", "peak_reserved_mb_this_run",
    "measurement_device", "measurement_kind",
)


def _timing_problems(d, label, device):
    probs = []
    if not isinstance(d, dict):
        return [f"{label} timing missing"]
    for k in TIMING_KEYS:
        if k not in d:
            probs.append(f"{label} missing timing field {k}")
    if probs:
        return probs
    for k in ("elapsed_wall_sec_total", "elapsed_wall_sec_this_run",
              "elapsed_wall_sec_before_resume", "elapsed_wall_sec_after_resume",
              "elapsed_sec_epochs_total", "elapsed_sec_epochs_before_resume",
              "elapsed_sec_epochs_after_resume"):
        if not _fin(d.get(k)) or float(d[k]) < 0:
            probs.append(f"{label} {k} invalid")
    if probs:
        return probs
    if abs(float(d["elapsed_wall_sec_before_resume"]) + float(d["elapsed_wall_sec_after_resume"]) -
           float(d["elapsed_wall_sec_total"])) > 2e-3:
        probs.append(f"{label} elapsed wall total != before+after")
    if abs(float(d["elapsed_sec_epochs_before_resume"]) + float(d["elapsed_sec_epochs_after_resume"]) -
           float(d["elapsed_sec_epochs_total"])) > 2e-3:
        probs.append(f"{label} elapsed epochs total != before+after")
    if float(d["elapsed_wall_sec_total"]) < float(d["elapsed_sec_epochs_total"]) - 2e-3:
        probs.append(f"{label} wall total < epoch sum")
    dev = str(device)
    meas = str(d.get("measurement_device", ""))
    kind = d.get("measurement_kind")
    if dev != meas:
        probs.append(f"{label} measurement_device mismatch")
    if dev.startswith("cuda"):
        if kind != "cuda_single_card_peak":
            probs.append(f"{label} measurement_kind not cuda_single_card_peak")
        for k in ("peak_allocated_mb", "peak_reserved_mb",
                  "peak_allocated_mb_this_run", "peak_reserved_mb_this_run"):
            if not _fin(d.get(k)) or float(d[k]) <= 0:
                probs.append(f"{label} {k} must be positive finite on cuda")
        if _fin(d.get("peak_allocated_mb")) and _fin(d.get("peak_reserved_mb")) and \
                float(d["peak_reserved_mb"]) < float(d["peak_allocated_mb"]) - 1e-6:
            probs.append(f"{label} reserved peak < allocated peak")
    else:
        if kind != "cpu_no_gpu_peak":
            probs.append(f"{label} measurement_kind not cpu_no_gpu_peak")
        for k in ("peak_allocated_mb", "peak_reserved_mb",
                  "peak_allocated_mb_this_run", "peak_reserved_mb_this_run"):
            if d.get(k) is not None:
                probs.append(f"{label} {k} must be null on cpu")
    return probs


def expected_task_map(seed=None):
    tmap = make_tasks.expected_task_map()
    if seed is None:
        return tmap
    return {k: v for k, v in tmap.items() if int(v["seed"]) == int(seed)}


def validate_task_obj(task_obj, variant=None, seed=None):
    probs = []
    if not isinstance(task_obj, dict):
        return ["task.json not an object"]
    if variant is None:
        variant = task_obj.get("variant_id")
    if seed is None:
        seed = task_obj.get("seed")
    try:
        exp = make_tasks.expected_task(variant, int(seed), task_obj.get("stage"))
    except Exception as exc:
        return [f"task identity invalid: {exc}"]
    if set(task_obj) != set(exp):
        probs.append(f"task keys mismatch: extra={sorted(set(task_obj)-set(exp))} missing={sorted(set(exp)-set(task_obj))}")
    for k, v in exp.items():
        if k not in task_obj:
            continue
        a, b = task_obj[k], v
        if type(a) is not type(b) or a != b:
            probs.append(f"task field mismatch {k}: {a!r} != {b!r}")
            break
    return probs


def _expected_param_report(variant):
    from . import models as gmodels
    import torch
    with torch.no_grad():
        torch.manual_seed(paths.INITIAL_SEED)
        m = gmodels.build_g_model(variant, config.resolved_for(variant))
        return gmodels.parameter_report(m)


def _recompute_evidence_ids(vm, ev_path):
    probs = []
    z = np.load(ev_path, allow_pickle=False)
    roles = [str(x) for x in z["roles"]]
    if roles != list(VAL_ROLES):
        return ["val_errors roles/order mismatch"]
    ds_map = data_mod.R2Data().val_slices()
    for role in VAL_ROLES:
        ids = [str(x) for x in z[f"{role}_sample_ids"]]
        expected_ids = [str(x) for x in ds_map[role].dataset.sample_ids]
        try:
            gdata.validate_role_sample_ids(role, ids)
        except Exception as exc:
            probs.append(f"{role} evidence sample manifest invalid: {exc}")
        if ids != expected_ids:
            probs.append(f"{role} evidence IDs/order mismatch")
        if int(len(ids)) != paths.VAL_COUNTS[role]:
            probs.append(f"{role} evidence count mismatch")
        if not (np.isfinite(z[f"{role}_disp_sq_sum"]).all() and np.isfinite(z[f"{role}_force_sq_sum"]).all()):
            probs.append(f"{role} evidence non-finite")
    rec = data_mod.recompute_selection_from_evidence(ev_path, data_mod.R2Data().train_std())
    if not _close(rec["selection"], vm.get("selection_metric"), rtol=1e-9, atol=1e-9):
        probs.append("val evidence recomputation selection mismatch")
    for role in VAL_ROLES:
        if not _close(rec[role]["selection"], vm.get("slice_selection", {}).get(role), rtol=1e-9, atol=1e-9):
            probs.append(f"val slice recomputation selection mismatch {role}")
        metrics = vm.get("slices", {}).get(role, {}).get("metrics", {})
        for taskn in ("disp", "force"):
            val = metrics.get(taskn, {}).get("selection_component")
            if not _close(rec[role][taskn], val, rtol=1e-9, atol=1e-9):
                probs.append(f"val evidence recomputation mismatch {role}/{taskn}")
            if int(metrics.get(taskn, {}).get("n_graphs", -1)) != paths.VAL_COUNTS[role]:
                probs.append(f"val_metrics {role}/{taskn} n_graphs mismatch")
    return probs

def validate_training_run(run_dir, task, *, canonical_summary=None, allow_test_fixture=False,
                          require_completion=True, check_receipt=True):
    run_dir = Path(run_dir)
    probs = []
    if not run_dir.is_dir():
        return [f"training run dir missing: {run_dir}"], None
    if allow_test_fixture:
        mp = run_dir / paths.TEST_FIXTURE_MARKER
        if not mp.is_file():
            probs.append("missing TEST_FIXTURE.json marker")
        else:
            mk = paths.read_json(mp)
            if mk.get("fixture") is not True or mk.get("synthetic") is not True or mk.get("smoke") is not False:
                probs.append("TEST_FIXTURE marker invalid")
    for p in run_dir.rglob("*.tmp"):
        probs.append(f"residual temp file {p.name}")
    required = list(TRAIN_EVIDENCE_FILES)
    if not require_completion:
        required = [f for f in required if f not in ("TASK_COMPLETE.json", "artifacts.json",
                                                     "task.json", "preflight_receipt.json")]
    missing = [f for f in required if not (run_dir / f).is_file()]
    if missing:
        return probs + [f"missing required training files: {missing}"], None
    variant = task["variant_id"]; seed = int(task["seed"])
    task_file = paths.read_json(run_dir / "task.json")
    probs.extend(validate_task_obj(task_file, variant, seed))
    if task_file != task:
        probs.append("embedded task.json != supplied task")
    meta = paths.VARIANT_META[variant]
    try:
        resolved = config.resolved_for(variant)
        c_hash = config.config_hash(variant)
    except Exception as exc:
        return probs + [f"config invalid: {exc}"], None
    man = paths.read_json(run_dir / "run_manifest.json")
    expected_mode = "test_fixture" if allow_test_fixture else "formal"
    if man.get("schema") != paths.SCHEMA_TRAIN_RUN:
        probs.append("manifest schema mismatch")
    if man.get("status") != "COMPLETE":
        probs.append(f"manifest status {man.get('status')} != COMPLETE")
    if bool(man.get("fixture")) or bool(man.get("identity", {}).get("fixture")):
        if not allow_test_fixture:
            probs.append("fixture run in production validation")
    if allow_test_fixture and not (man.get("fixture") is True and
                                   man.get("identity", {}).get("fixture") is True and
                                   man.get("identity", {}).get("mode") == "test_fixture"):
        probs.append("test fixture training run missing explicit test_fixture identity")
    ident = man.get("identity", {})
    exp_ident = {
        "schema": "ours-study1-g-paired-run-identity-v1", "mode": expected_mode,
        "task_id": task["task_id"], "stage": task["stage"], "variant_id": variant,
        "variant_name": meta["variant"], "model": "graphgps", "config_id": "C4",
        "config_sha256": c_hash, "base_config_sha256": paths.G0_CONFIG_SHA256,
        "seed": seed,
        "dataset_manifest_sha256": paths.EXPECTED_DATA["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED_DATA["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED_DATA["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED_DATA["loader_sha256"],
        "train_sample_list_sha256": paths.ROLE_SAMPLE_LIST_SHA256["train"],
        "train_sample_count": 4655,
        "val_sample_list_sha256": {r: paths.ROLE_SAMPLE_LIST_SHA256[r] for r in VAL_ROLES},
        "val_sample_counts": paths.VAL_COUNTS,
        "fixture": bool(allow_test_fixture),
    }
    for k, v in exp_ident.items():
        a = ident.get(k)
        if isinstance(v, dict):
            if a != v:
                probs.append(f"identity {k} mismatch")
        elif type(a) is not type(v) or a != v:
            probs.append(f"identity {k} mismatch: {a!r} != {v!r}")
    if ident.get("code_sha256") != paths.code_identity():
        probs.append("identity code identity mismatch")
    if ident.get("caps") and any(v is not None for v in ident["caps"].values()):
        probs.append("smoke caps in formal run")
    if not allow_test_fixture:
        gpu_vis = ident.get("physical_gpu_visible")
        gpu_decl = ident.get("physical_gpu_declared")
        if not (isinstance(gpu_vis, str) and gpu_vis.isdigit() and
                int(gpu_vis) in paths.ALLOWED_PHYSICAL_GPUS):
            probs.append("formal training identity physical_gpu_visible invalid")
        elif gpu_decl not in ("", None, gpu_vis):
            probs.append("formal training identity physical_gpu_declared conflicts with visible")
        dev_info = man.get("device_info")
        if not isinstance(dev_info, dict) or str(dev_info.get("device", "")) not in ("cuda:0", "cuda") or \
                dev_info.get("cuda_available") is not True or \
                not (isinstance(dev_info.get("cuda_device_name"), str) and dev_info.get("cuda_device_name")):
            probs.append("formal training device_info must record single CUDA process device")
    if man.get("resolved_config") != resolved:
        probs.append("manifest resolved_config mismatch")
    # parameter / variant report
    exp_rep = _expected_param_report(variant)
    got_rep = man.get("param_report", {})
    for k in ("registered_parameter_elements", "trainable_parameter_elements",
              "frozen_parameter_elements", "frozen_parameter_names",
              "buffer_names", "buffer_elements", "variant"):
        if got_rep.get(k) != exp_rep.get(k):
            probs.append(f"param_report {k} mismatch")
    if int(man.get("n_params", -1)) != int(exp_rep["registered_parameter_elements"]):
        probs.append("n_params mismatch")
    if variant == "G1":
        if not got_rep.get("frozen_parameter_names") or "rwse_proj.weight" not in got_rep["frozen_parameter_names"]:
            probs.append("G1 rwse_proj not recorded frozen")
        if man.get("frozen_params_unchanged") is not True:
            probs.append("G1 frozen params changed/unverified")
    else:
        if got_rep.get("frozen_parameter_names"):
            probs.append(f"{variant} unexpected frozen params")
    if variant == "G3":
        if any("attn" in k or "norm2" in k for k in got_rep.get("buffer_names", [])):
            probs.append("G3 retained Performer buffers")
    # val_metrics + evidence
    vm = paths.read_json(run_dir / "val_metrics.json")
    if vm.get("schema") != paths.SCHEMA_VAL_METRICS or vm.get("variant_id") != variant or \
            vm.get("seed") != seed or vm.get("model") != "graphgps" or vm.get("config_id") != "C4" or \
            vm.get("config_sha256") != c_hash or vm.get("n_params") != man.get("n_params"):
        probs.append("val_metrics identity mismatch")
    if vm.get("param_report") != exp_rep:
        probs.append("val_metrics param_report mismatch")
    if not _fin(vm.get("selection_metric")):
        probs.append("val selection non-finite")
    if abs(float(vm.get("selection_metric", math.nan)) - float(man.get("eval_selection", math.nan))) > 1e-12:
        probs.append("val selection != manifest eval_selection")
    if vm.get("slice_selection") != man.get("slice_selection"):
        probs.append("val slice_selection != manifest")
    for role, n in paths.VAL_COUNTS.items():
        sl = vm.get("slices", {}).get(role, {})
        if int(sl.get("n_samples", -1)) != n:
            probs.append(f"val_metrics {role} count mismatch")
        for task_name in ("disp", "force"):
            if int(sl.get("metrics", {}).get(task_name, {}).get("n_graphs", -1)) != n:
                probs.append(f"val_metrics {role}/{task_name} n_graphs mismatch")
    if not _fin(vm.get("recompute_abs_diff")) or float(vm["recompute_abs_diff"]) >= 1e-9:
        probs.append("val recompute_abs_diff invalid")
    if vm.get("reload_ok") is not True or not (vm.get("reload_details") or {}).get("overall_passed"):
        probs.append("reload check not passed")
    if int(vm.get("best_epoch", -1)) != int(man.get("best_epoch", -2)):
        probs.append("best_epoch mismatch")
    dev_name = (man.get("device_info") or {}).get("device")
    probs.extend(_timing_problems(man, "run_manifest", dev_name))
    probs.extend(_timing_problems(vm, "val_metrics", dev_name))
    for k in TIMING_KEYS:
        if man.get(k) != vm.get(k):
            probs.append(f"manifest/val_metrics timing differs {k}")
            break
    if man.get("train_log_sha256") != paths.sha256_file(run_dir / "train_log.csv"):
        probs.append("train_log SHA mismatch")
    if man.get("val_metrics_sha256") != paths.sha256_file(run_dir / "val_metrics.json"):
        probs.append("val_metrics SHA mismatch")
    if man.get("val_evidence_sha256") != paths.sha256_file(run_dir / "val_errors.npz"):
        probs.append("val_errors SHA mismatch")
    ck = man.get("checkpoint_sha256", {})
    if paths.sha256_file(run_dir / "checkpoints/best.pt") != ck.get("best") or \
            paths.sha256_file(run_dir / "checkpoints/last.pt") != ck.get("last"):
        probs.append("checkpoint SHA binding mismatch")
    # train log continuity / earliest best
    try:
        rows = list(csv.DictReader((run_dir / "train_log.csv").open(encoding="utf-8", newline="")))
        if [int(r["epoch"]) for r in rows] != list(range(len(rows))):
            probs.append("train_log epoch continuity mismatch")
        if len(rows) != int(man.get("epochs_completed", -1)) or not rows:
            probs.append("train_log rows != epochs_completed")
        vals = [float(r["val_selection"]) for r in rows]
        first_best = min(range(len(vals)), key=lambda i: (vals[i], i))
        if first_best != int(man.get("best_epoch", -1)):
            probs.append("train_log earliest best epoch mismatch")
        else:
            if not _close(vals[first_best], man.get("eval_selection"), rtol=1e-6, atol=1e-9):
                probs.append("train_log best value drift")
        if any(not math.isfinite(float(r[k])) for r in rows for k in ("train_loss", "val_design", "val_load", "val_joint", "val_selection", "best_val", "grad_norm")):
            probs.append("train_log non-finite value")
    except Exception as exc:
        probs.append(f"train_log invalid: {exc}")
    # evidence IDs & recomputation
    probs.extend(_recompute_evidence_ids(vm, run_dir / "val_errors.npz"))
    # reload best checkpoint into fresh variant model (CPU)
    try:
        import torch
        from . import models as gmodels
        ckobj = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        if ckobj.get("identity") != ident:
            probs.append("best.pt identity mismatch")
        if int(ckobj.get("epoch", -1)) != int(man.get("best_epoch", -2)):
            probs.append("best.pt epoch mismatch")
        if not _close(ckobj.get("best_val"), man.get("eval_selection"), rtol=1e-6, atol=1e-9):
            probs.append("best.pt best_val drift")
        torch.manual_seed(0)
        fresh = gmodels.build_g_model(variant, resolved)
        fresh.load_state_dict(ckobj["model_state"], strict=True)
        if variant == "G3" and any(".attn." in k or ".norm2." in k for k in ckobj["model_state"]):
            probs.append("G3 checkpoint contains attn/norm2")
    except Exception as exc:
        probs.append(f"checkpoint reload invalid: {exc}")
    # completion + receipt
    if require_completion:
        if check_receipt:
            try:
                from . import preflight as gpf
                rec_path = run_dir / "preflight_receipt.json"
                rv = gpf.validate_receipt(rec_path, offline=True)
                if rv.get("result") != "PASS":
                    probs.extend(f"packaged receipt: {x}" for x in rv.get("problems", [])[:4])
                elif not allow_test_fixture:
                    probe_problem = gpf.require_cuda_single_card_problem(paths.read_json(rec_path))
                    if probe_problem:
                        probs.append(f"formal training receipt: {probe_problem}")
            except Exception as exc:
                probs.append(f"receipt validation failed: {exc}")
        tc = paths.read_json(run_dir / "TASK_COMPLETE.json")
        exp_sha = paths.sha256_file(run_dir / "task.json")
        rsha = paths.sha256_file(run_dir / "preflight_receipt.json")
        exp_tc = {
            "schema": "ours-study1-g-paired-task-complete-v1", "status": "COMPLETE",
            "task_id": task["task_id"], "variant_id": variant, "seed": seed,
            "mode": expected_mode, "fixture": bool(allow_test_fixture),
            "test_fixture": bool(allow_test_fixture),
            "config_sha256": c_hash, "best_epoch": int(man.get("best_epoch", -2)),
            "selection_metric": float(man.get("eval_selection", math.nan)),
            "n_params": int(man.get("n_params", -1)),
            "checkpoint_best_sha256": ck.get("best"),
            "checkpoint_last_sha256": ck.get("last"),
            "run_manifest_sha256": paths.sha256_file(run_dir / "run_manifest.json"),
            "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
            "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
            "train_log_sha256": paths.sha256_file(run_dir / "train_log.csv"),
            "task_file_sha256": exp_sha, "preflight_receipt_sha256": rsha,
            "code_identity_sha256": paths.code_identity_sha(),
        }
        for k, v in exp_tc.items():
            if type(tc.get(k)) is not type(v) or tc.get(k) != v:
                probs.append(f"TASK_COMPLETE field {k} mismatch")
        art = paths.read_json(run_dir / "artifacts.json")
        if art.get("schema") != "ours-study1-g-paired-artifacts-v1" or art.get("task_id") != task["task_id"] or \
                art.get("variant_id") != variant or art.get("mode") != expected_mode or \
                art.get("code_identity_sha256") != paths.code_identity_sha():
            probs.append("artifacts.json identity invalid")
        amap = art.get("artifacts", {})
        if set(amap) != set(TRAIN_ARTIFACTS):
            probs.append("artifacts map member set mismatch")
        else:
            for fn, e in amap.items():
                p = run_dir / fn
                if e != {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}:
                    probs.append(f"artifact hash/size mismatch {fn}")
        tca = tc.get("artifacts", {})
        exp_tca = sorted(TRAIN_ARTIFACTS + ("artifacts.json",))
        if not isinstance(tca, dict) or set(tca) != set(exp_tca):
            probs.append("TASK_COMPLETE artifacts set mismatch")
        else:
            for fn, e in tca.items():
                p = run_dir / fn
                if e != {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}:
                    probs.append(f"TASK_COMPLETE artifact mismatch {fn}")
    info = {
        "ok": not probs, "variant_id": variant, "task_id": task["task_id"], "seed": seed,
        "best_epoch": man.get("best_epoch"), "selection_metric": man.get("eval_selection"),
        "n_params": man.get("n_params"), "param_report": exp_rep,
        "run_manifest_sha256": paths.sha256_file(run_dir / "run_manifest.json"),
        "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
        "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
        "checkpoint_best_sha256": ck.get("best"), "checkpoint_last_sha256": ck.get("last"),
        "problems": probs[:10],
    }
    return probs, info


def validate_original_validation_comparison(diag_roles, val_metrics):
    """Compare G diagnostic original metric (fresh) with training val_metrics (archived), 10 items.

    Returns (problems, info); ``info`` is the single canonical JSON object written into
    diagnostic_report.original_validation_comparison and read back by validators
    (problems included, exactly 10 items for a complete comparison).
    """
    probs = []
    rtol, atol = 1e-6, 1e-9
    vm = val_metrics if isinstance(val_metrics, dict) else {}
    keys = ["total"] + [r for r in VAL_ROLES] + [f"{r}_disp" for r in VAL_ROLES] + \
           [f"{r}_force" for r in VAL_ROLES]
    archived = {}
    fresh = {}
    try:
        archived["total"] = float(vm["selection_metric"])
        for role in VAL_ROLES:
            sl = vm.get("slices", {}).get(role, {}).get("metrics", {})
            archived[role] = float(vm["slice_selection"][role])
            archived[f"{role}_disp"] = float(sl["disp"]["selection_component"])
            archived[f"{role}_force"] = float(sl["force"]["selection_component"])
    except Exception as exc:
        probs.append(f"archived val_metrics invalid/incomplete: {exc}")
    diag_roles = diag_roles if isinstance(diag_roles, dict) else {}
    for role in VAL_ROLES:
        om = diag_roles.get(role, {}).get("original_validation_metric") if isinstance(
            diag_roles.get(role), dict) else None
        if not isinstance(om, dict):
            probs.append(f"diagnostic role {role} missing original_validation_metric")
            continue
        try:
            fresh[role] = float(om["selection_metric"])
            fresh[f"{role}_disp"] = float(om["disp_selection_component"])
            fresh[f"{role}_force"] = float(om["force_selection_component"])
        except Exception as exc:
            probs.append(f"diagnostic role {role} original metric invalid: {exc}")
    if all(r in fresh for r in VAL_ROLES):
        fresh["total"] = float(np.mean([fresh[r] for r in VAL_ROLES]))
    details = {}
    mx = 0.0
    if all(k in archived for k in keys) and all(k in fresh for k in keys):
        for k in keys:
            f, a = fresh[k], archived[k]
            if not (_fin(f) and _fin(a)):
                probs.append(f"non-finite comparison {k}")
                continue
            diff = abs(f - a)
            tol = atol + rtol * abs(a)
            okc = bool(diff <= tol)
            details[k] = {"fresh": f, "archived": a, "abs_diff": diff,
                          "tolerance": tol, "ok": okc}
            if not okc:
                probs.append(f"validation drift {k}: diff={diff} tol={tol}")
            mx = max(mx, diff)
        if len(details) == 10:
            for role in VAL_ROLES:
                if not _close(fresh[role], 0.5 * (fresh[f"{role}_disp"] + fresh[f"{role}_force"]),
                              rtol=1e-10, atol=1e-12):
                    probs.append(f"fresh role selection != 0.5*(disp+force) {role}")
                if not _close(archived[role], 0.5 * (archived[f"{role}_disp"] + archived[f"{role}_force"]),
                              rtol=1e-10, atol=1e-12):
                    probs.append(f"archived role selection != 0.5*(disp+force) {role}")
            if not _close(fresh["total"], float(np.mean([fresh[r] for r in VAL_ROLES])),
                          rtol=1e-10, atol=1e-12):
                probs.append("fresh total != mean of three slices")
            if not _close(archived["total"], float(np.mean([archived[r] for r in VAL_ROLES])),
                          rtol=1e-10, atol=1e-12):
                probs.append("archived total != mean of three slices")
    info = {
        "details": details,
        "max_abs_diff": float(mx) if len(details) == 10 else None,
        "rtol": rtol, "atol": atol,
        "n_items": len(details),
        "problems": list(probs),
        "ok": bool(not probs and len(details) == 10),
    }
    return probs, info

def _validate_role_block(role, block, n_graphs, moments):
    probs = []
    if not isinstance(block, dict):
        return [f"role {role} block missing"]
    if int(block.get("n_graphs", -1)) != n_graphs or block.get("scheme") != "P0":
        probs.append(f"role {role} n_graphs/scheme mismatch")
    if block.get("units") != {"disp": list(paths.DISP_UNITS), "force": list(paths.FORCE_UNITS)} or \
            block.get("component_meta") != {"disp": list(paths.DISP_COMPONENTS),
                                            "force": list(paths.FORCE_COMPONENTS)}:
        probs.append(f"role {role} units/component_meta mismatch")
    for taskn, names, units, ncomp, nent in (
            ("disp", paths.DISP_COMPONENTS, paths.DISP_UNITS, 6, paths.N_MESH),
            ("force", paths.FORCE_COMPONENTS, paths.FORCE_UNITS, 12, paths.N_BEAM)):
        tb = block.get(taskn)
        if not isinstance(tb, dict):
            probs.append(f"role {role} missing {taskn}")
            continue
        comps = tb.get("components")
        if not isinstance(comps, list) or len(comps) != ncomp:
            probs.append(f"role {role}/{taskn} component count mismatch")
            continue
        if int(tb.get("n_graphs", -1)) != n_graphs or int(tb.get("n_entities", -1)) != nent * n_graphs:
            probs.append(f"role {role}/{taskn} n_graphs/n_entities mismatch")
        scale = moments[f"{taskn}_scale"]
        gvals = []
        for i, c in enumerate(comps):
            if not isinstance(c, dict) or c.get("component") != names[i] or c.get("unit") != units[i]:
                probs.append(f"role {role}/{taskn} component name/unit mismatch at {i}")
                continue
            if int(c.get("n_entities", -1)) != nent * n_graphs or int(c.get("n_graphs", -1)) != n_graphs:
                probs.append(f"role {role}/{taskn}/{names[i]} entity/graph count mismatch")
            for k in ("graph_equal_norm_mse", "graph_equal_phys_rmse",
                      "entity_weighted_norm_mse", "entity_weighted_phys_mse",
                      "entity_weighted_phys_mae", "entity_weighted_phys_rmse"):
                if not _fin(c.get(k)) or float(c[k]) < 0:
                    probs.append(f"role {role}/{taskn}/{names[i]} {k} invalid")
            if not all(_fin(c.get(k)) for k in ("graph_equal_norm_mse", "graph_equal_phys_rmse",
                                                 "entity_weighted_norm_mse", "entity_weighted_phys_mse",
                                                 "entity_weighted_phys_mae", "entity_weighted_phys_rmse")):
                continue
            if not _close(float(c["graph_equal_phys_rmse"]),
                          math.sqrt(float(c["graph_equal_norm_mse"])) * float(scale[i]),
                          rtol=1e-9, atol=1e-9):
                probs.append(f"role {role}/{taskn}/{names[i]} graph_equal_phys_rmse mismatch")
            if not _close(float(c["entity_weighted_phys_rmse"]),
                          math.sqrt(float(c["entity_weighted_norm_mse"])) * float(scale[i]),
                          rtol=1e-9, atol=1e-9):
                probs.append(f"role {role}/{taskn}/{names[i]} entity_weighted_phys_rmse mismatch")
            if float(c["entity_weighted_phys_rmse"]) + 1e-9 < float(c["entity_weighted_phys_mae"]):
                probs.append(f"role {role}/{taskn}/{names[i]} rmse < mae")
            gvals.append(float(c["graph_equal_norm_mse"]))
        if len(gvals) == ncomp:
            if not _close(tb.get("selection_component"), float(np.mean(gvals)), rtol=1e-10, atol=1e-12):
                probs.append(f"role {role}/{taskn} selection_component != mean components")
    disp_sel = (block.get("disp") or {}).get("selection_component")
    force_sel = (block.get("force") or {}).get("selection_component")
    if not (_fin(disp_sel) and _fin(force_sel) and _fin(block.get("selection_metric")) and
            _close(block["selection_metric"], 0.5 * (disp_sel + force_sel), rtol=1e-10, atol=1e-12)):
        probs.append(f"role {role} selection_metric != 0.5*(disp+force)")
    om = block.get("original_validation_metric")
    if not isinstance(om, dict) or int(om.get("n_graphs", -1)) != n_graphs or \
            not all(_fin(om.get(k)) for k in ("disp_selection_component", "force_selection_component", "selection_metric")) or \
            not _close(om["selection_metric"], 0.5 * (om["disp_selection_component"] + om["force_selection_component"]),
                       rtol=1e-10, atol=1e-12):
        probs.append(f"role {role} original_validation_metric invalid")
    return probs


def _validate_physical_csv(path, roles, moments):
    probs = []
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames
            rows = list(reader)
    except Exception as exc:
        return [f"physical_metrics.csv unreadable: {exc}"]
    exp_header = ["role", "scheme", "task", "component", "unit", "graph_equal_norm_mse",
                  "entity_weighted_phys_mae", "entity_weighted_phys_rmse", "n_entities", "n_graphs"]
    if header != exp_header:
        return ["physical_metrics.csv header mismatch"]
    if len(rows) != 4 * 18:
        probs.append(f"physical_metrics.csv rows {len(rows)} != 72")
    seen = set()
    for row in rows:
        role, taskn = row["role"], row["task"]
        key = (role, taskn, row["component"])
        if role not in paths.ALL_ROLES or taskn not in ("disp", "force"):
            probs.append(f"physical_metrics.csv invalid role/task {role}/{taskn}")
            continue
        if key in seen:
            probs.append(f"physical_metrics.csv duplicate row {key}")
            continue
        seen.add(key)
        comps = roles.get(role, {}).get(taskn, {}).get("components", [])
        hit = [c for c in comps if c.get("component") == row["component"]]
        if len(hit) != 1:
            probs.append(f"physical_metrics.csv row not in report {key}")
            continue
        c = hit[0]
        if row["scheme"] != "P0" or row["unit"] != c.get("unit"):
            probs.append(f"physical_metrics.csv scheme/unit mismatch {key}")
        try:
            for k in ("graph_equal_norm_mse", "entity_weighted_phys_mae", "entity_weighted_phys_rmse"):
                if not _close(float(row[k]), float(c[k]), rtol=1e-12, atol=1e-15):
                    probs.append(f"physical_metrics.csv value mismatch {key}/{k}")
            if int(row["n_entities"]) != int(c["n_entities"]) or int(row["n_graphs"]) != int(c["n_graphs"]):
                probs.append(f"physical_metrics.csv count mismatch {key}")
        except Exception as exc:
            probs.append(f"physical_metrics.csv invalid numeric {key}: {exc}")
    expected_keys = {(r, t, c["component"]) for r in paths.ALL_ROLES for t in ("disp", "force")
                     for c in roles.get(r, {}).get(t, {}).get("components", [])}
    if seen != expected_keys or len(seen) != 72:
        probs.append("physical_metrics.csv incomplete component set")
    return probs


def _validate_design_csv(path, summary, variant, seed):
    probs = []
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            header = reader.fieldnames
            rows = list(reader)
    except Exception as exc:
        return [f"design_increment_components.csv unreadable: {exc}"]
    exp_rows = gmetrics.flatten_summary_rows(summary, variant, seed)
    if not exp_rows:
        return ["expected design rows empty"]
    if header != list(exp_rows[0].keys()):
        return ["design_increment_components.csv header mismatch"]
    if len(rows) != len(exp_rows):
        probs.append(f"design_increment_components.csv rows {len(rows)} != {len(exp_rows)}")
    for idx, (got, exp) in enumerate(zip(rows, exp_rows)):
        for k, v in exp.items():
            gv = got.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                try:
                    if not _close(float(gv), float(v), rtol=1e-12, atol=1e-15):
                        probs.append(f"design CSV mismatch row {idx} {k}: {gv} != {v}")
                        return probs
                except Exception:
                    probs.append(f"design CSV invalid number row {idx} {k}: {gv!r}")
                    return probs
            elif str(gv) != str(v):
                probs.append(f"design CSV mismatch row {idx} {k}: {gv!r} != {v!r}")
                return probs
    return probs


def validate_diagnostic_dir(diag_dir, task, training_run_dir, *, canonical_summary=None,
                            allow_test_fixture=False, require_completion=True):
    diag_dir = Path(diag_dir); training_run_dir = Path(training_run_dir)
    probs = []
    if not diag_dir.is_dir():
        return [f"diagnostic dir missing: {diag_dir}"], None
    if allow_test_fixture:
        mp = diag_dir / paths.TEST_FIXTURE_MARKER
        if not mp.is_file() or paths.read_json(mp).get("fixture") is not True:
            probs.append("diagnostic missing/invalid TEST_FIXTURE marker")
    else:
        if (diag_dir / paths.TEST_FIXTURE_MARKER).exists():
            probs.append("test fixture marker in production diagnostic")
    required = list(DIAG_ARTIFACTS) + ([DIAG_COMPLETE, "artifacts.json"] if require_completion else [])
    missing = [f for f in required if not (diag_dir / f).is_file()]
    if missing:
        return probs + [f"missing diagnostic files: {missing}"], None
    variant = task["variant_id"]; seed = int(task["seed"])
    task_file = paths.read_json(diag_dir / "task.json")
    probs.extend(validate_task_obj(task_file, variant, seed))
    if task_file != task:
        probs.append("diagnostic task.json != supplied task")
    expected_mode = "test_fixture" if allow_test_fixture else "formal"
    # training run itself must be strict-valid (including fixture identity when allowed)
    tr_probs, tr_info = validate_training_run(
        training_run_dir, task, canonical_summary=canonical_summary,
        allow_test_fixture=allow_test_fixture, require_completion=True, check_receipt=True)
    probs.extend(f"training evidence: {x}" for x in tr_probs[:5])
    try:
        from . import preflight as gpf
        rec_path = diag_dir / "preflight_receipt.json"
        rv = gpf.validate_receipt(rec_path, offline=True)
        if rv.get("result") != "PASS":
            probs.extend(f"diagnostic receipt: {x}" for x in rv.get("problems", [])[:4])
        elif not allow_test_fixture:
            probe_problem = gpf.require_cuda_single_card_problem(paths.read_json(rec_path))
            if probe_problem:
                probs.append(f"formal diagnostic receipt: {probe_problem}")
    except Exception as exc:
        probs.append(f"diagnostic receipt invalid: {exc}")
    rep = paths.read_json(diag_dir / "diagnostic_report.json")
    if rep.get("schema") != paths.SCHEMA_DIAGNOSTIC:
        probs.append("diagnostic report schema mismatch")
    for k, v in (("variant_id", variant), ("seed", seed), ("task_id", task["task_id"]),
                 ("mode", expected_mode), ("fixture", bool(allow_test_fixture)),
                 ("test_fixture", bool(allow_test_fixture)), ("smoke", False), ("ok", True)):
        if type(rep.get(k)) is not type(v) or rep.get(k) != v:
            probs.append(f"diagnostic report {k} mismatch")
    if rep.get("code_identity_sha256") != paths.code_identity_sha():
        probs.append("diagnostic code identity mismatch")
    if rep.get("config_sha256") != config.config_hash(variant) or \
            rep.get("base_config_sha256") != paths.G0_CONFIG_SHA256:
        probs.append("diagnostic config hash mismatch")
    if int(rep.get("n_graphs_processed", -1)) != paths.N_GRAPHS_PER_INSTANCE:
        probs.append("diagnostic graph count != 5832")
    summary = canonical_summary or gdata.validate_data()
    if rep.get("plan") != gdata.formal_plan(summary):
        probs.append("diagnostic plan mismatch canonical formal plan")
    exp_ds = {r: {"n_selected": ROLE_COUNTS[r], "dataset_n": ROLE_COUNTS[r]} for r in ALL_ROLES}
    if rep.get("dataset_info") != exp_ds:
        probs.append("diagnostic dataset_info counts mismatch")
    # sample order from report must match canonical plan order for all four roles
    exp_order = {}
    plan = gdata.formal_plan(summary)
    for role in ALL_ROLES:
        if role == "train":
            entries = gdata.build_role_plan("train", plan["fields"], plan["train_designs"])
        elif role == "val_design":
            entries = gdata.build_role_plan("val_design", plan["fields"], plan["val_design_designs"])
        elif role == "val_load":
            entries = gdata.build_role_plan("val_load", plan["val_load_fields"], plan["val_load_designs"])
        else:
            entries = gdata.build_role_plan("val_joint", plan["val_joint_fields"], plan["val_joint_designs"])
        ids = [str(e["sample_id"]) for e in entries]
        exp_order[role] = {"n": len(ids), "unique": True,
                           "sample_ids_sha256": hashlib.sha256(
                               json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()}
    if rep.get("sample_order") != exp_order:
        probs.append("diagnostic sample_order IDs/order mismatch canonical plan")
    # training binding
    tr_man_path = training_run_dir / "run_manifest.json"
    tr_vm_path = training_run_dir / "val_metrics.json"
    if tr_man_path.is_file() and tr_vm_path.is_file():
        if rep.get("training_run_manifest_sha256") != paths.sha256_file(tr_man_path):
            probs.append("diagnostic training manifest binding mismatch")
        if rep.get("training_val_metrics_sha256") != paths.sha256_file(tr_vm_path):
            probs.append("diagnostic training val_metrics binding mismatch")
        vm = paths.read_json(tr_vm_path)
        if vm.get("best_epoch") != rep.get("training_best_epoch") or \
                not _close(vm.get("selection_metric"), rep.get("training_selection_metric"),
                           rtol=1e-12, atol=1e-12):
            probs.append("diagnostic training best/selection mismatch")
        ck_best = training_run_dir / "checkpoints/best.pt"
        if rep.get("checkpoint_best_sha256") != paths.sha256_file(ck_best):
            probs.append("diagnostic checkpoint binding mismatch")
        roles = rep.get("roles", {})
        if not isinstance(roles, dict) or set(roles) != set(ALL_ROLES):
            probs.append("diagnostic roles set mismatch")
        else:
            moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
            for role in ALL_ROLES:
                probs.extend(_validate_role_block(role, roles[role], ROLE_COUNTS[role], moments))
            # Unified ten-item comparison is mandatory for formal AND test_fixture diagnostics.
            cmp_probs, cmp_info = validate_original_validation_comparison(roles, vm)
            probs.extend(cmp_probs)
            if rep.get("original_validation_comparison") != cmp_info:
                probs.append("diagnostic original_validation_comparison does not match strict reader recomputation")
    # timing and peak evidence
    dev = rep.get("device")
    if not isinstance(dev, str) or not dev:
        probs.append("diagnostic device missing")
    else:
        if rep.get("measurement_device") != dev:
            probs.append("diagnostic measurement_device != device")
        if not allow_test_fixture:
            pg = rep.get("physical_gpu")
            if type(pg) is not int or pg not in paths.ALLOWED_PHYSICAL_GPUS:
                probs.append("formal diagnostic physical_gpu invalid/missing")
            if rep.get("process_device") != dev or not str(dev).startswith("cuda"):
                probs.append("formal diagnostic process_device must match cuda process device")
        if not _fin(rep.get("elapsed_sec_evaluation")) or float(rep["elapsed_sec_evaluation"]) < 0:
            probs.append("diagnostic elapsed_sec_evaluation invalid")
        if not _fin(rep.get("elapsed_sec_total")) or float(rep["elapsed_sec_total"]) < 0:
            probs.append("diagnostic elapsed_sec_total invalid")
        if rep.get("elapsed_sec") != rep.get("elapsed_sec_evaluation"):
            probs.append("diagnostic elapsed_sec != elapsed_sec_evaluation")
        if dev.startswith("cuda"):
            if rep.get("measurement_kind") != "cuda_single_card_peak":
                probs.append("diagnostic measurement_kind not cuda_single_card_peak")
            for k in ("peak_allocated_mb", "peak_reserved_mb"):
                if not _fin(rep.get(k)) or float(rep[k]) <= 0:
                    probs.append(f"diagnostic {k} invalid")
            if _fin(rep.get("peak_allocated_mb")) and _fin(rep.get("peak_reserved_mb")) and \
                    float(rep["peak_reserved_mb"]) < float(rep["peak_allocated_mb"]) - 1e-6:
                probs.append("diagnostic reserved peak < allocated peak")
        else:
            if rep.get("measurement_kind") != "cpu_no_gpu_peak":
                probs.append("diagnostic measurement_kind not cpu_no_gpu_peak")
            if rep.get("peak_allocated_mb") is not None or rep.get("peak_reserved_mb") is not None:
                probs.append("diagnostic cpu peaks must be null")
    # arrays / summary / CSV / physical evidence
    try:
        zp = diag_dir / "increment_graph_metrics.npz"
        z = dict(np.load(zp, allow_pickle=False))
        summary_inc = paths.read_json(diag_dir / "increment_summary.json")
        probs.extend(gmetrics.validate_arrays(
            z, fields=plan["fields"], train_designs=plan["train_designs"],
            val_designs=plan["val_design_designs"]))
        if len(z["fields"]) != 95 or len(z["train_designs"]) != 49 or len(z["val_designs"]) != 5 or \
                np.asarray(z["inc_mse"]).shape != (95, 5, 18):
            probs.append("formal 95x5x18 arrays mismatch")
        moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
        re_sum = gmetrics.build_summary(z, summary["field_meta"], moments,
                                        mode=summary_inc.get("mode"), fixture=summary_inc.get("fixture"),
                                        test_fixture=summary_inc.get("test_fixture"))
        if summary_inc != re_sum:
            probs.append("increment_summary inconsistent with NPZ recomputation")
        if summary_inc.get("schema") != paths.SCHEMA_INCREMENT_SUMMARY or \
                summary_inc.get("mode") != expected_mode or \
                summary_inc.get("test_fixture") is not bool(allow_test_fixture) or \
                summary_inc.get("fixture") is not bool(allow_test_fixture) or \
                summary_inc.get("smoke") is not False:
            probs.append("increment_summary identity/mode mismatch")
        if len(summary_inc.get("by_design", {})) != 5 or len(summary_inc.get("by_load_group", {})) != 60 or \
                len(summary_inc.get("by_load_family", {})) != 14:
            probs.append("increment_summary 80-scope counts mismatch")
        if rep.get("increment") != summary_inc:
            probs.append("report increment != increment_summary.json")
        if rep.get("increment_summary_sha256") != paths.sha256_file(diag_dir / "increment_summary.json"):
            probs.append("increment summary hash mismatch")
        if rep.get("increment_npz_sha256") != paths.sha256_file(zp):
            probs.append("increment npz hash mismatch")
        if rep.get("physical_metrics_sha256") != paths.sha256_file(diag_dir / "physical_metrics.csv"):
            probs.append("physical metrics hash mismatch")
        if rep.get("design_components_sha256") != paths.sha256_file(diag_dir / "design_increment_components.csv"):
            probs.append("design components hash mismatch")
        probs.extend(_validate_physical_csv(diag_dir / "physical_metrics.csv", rep.get("roles", {}), moments))
        probs.extend(_validate_design_csv(diag_dir / "design_increment_components.csv", summary_inc, variant, seed))
        if int(rep.get("design_components_rows", -1)) != 80 * 18:
            probs.append("design_components_rows != 1440")
    except Exception as exc:
        probs.append(f"diagnostic arrays/summary/CSV invalid: {exc}")
    if require_completion:
        dc = paths.read_json(diag_dir / DIAG_COMPLETE)
        exp_dc = {
            "schema": "ours-study1-g-paired-diagnostic-complete-v1", "status": "COMPLETE",
            "task_id": task["task_id"], "variant_id": variant, "seed": seed,
            "mode": expected_mode, "fixture": bool(allow_test_fixture),
            "test_fixture": bool(allow_test_fixture),
            "config_sha256": config.config_hash(variant),
            "training_run_manifest_sha256": paths.sha256_file(training_run_dir / "run_manifest.json"),
            "training_val_metrics_sha256": paths.sha256_file(training_run_dir / "val_metrics.json"),
            "checkpoint_best_sha256": paths.sha256_file(training_run_dir / "checkpoints/best.pt"),
            "task_file_sha256": paths.sha256_file(diag_dir / "task.json"),
            "preflight_receipt_sha256": paths.sha256_file(diag_dir / "preflight_receipt.json"),
            "code_identity_sha256": paths.code_identity_sha(),
        }
        for k, v in exp_dc.items():
            if type(dc.get(k)) is not type(v) or dc.get(k) != v:
                probs.append(f"DIAGNOSTIC_COMPLETE field {k} mismatch")
        art = paths.read_json(diag_dir / "artifacts.json")
        if art.get("schema") != "ours-study1-g-paired-artifacts-v1" or art.get("task_id") != task["task_id"] or \
                art.get("variant_id") != variant or art.get("mode") != expected_mode or \
                art.get("fixture") is not bool(allow_test_fixture) or \
                art.get("test_fixture") is not bool(allow_test_fixture) or \
                art.get("code_identity_sha256") != paths.code_identity_sha():
            probs.append("diagnostic artifacts identity invalid")
        amap = art.get("artifacts", {})
        if set(amap) != set(DIAG_ARTIFACTS):
            probs.append("diagnostic artifacts member set mismatch")
        else:
            for fn, e in amap.items():
                p = diag_dir / fn
                if e != {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}:
                    probs.append(f"diagnostic artifact mismatch {fn}")
        dca = dc.get("artifacts", {})
        exp_dca = sorted(DIAG_ARTIFACTS + ("artifacts.json",))
        if not isinstance(dca, dict) or set(dca) != set(exp_dca):
            probs.append("DIAGNOSTIC_COMPLETE artifacts set mismatch")
        else:
            for fn, e in dca.items():
                p = diag_dir / fn
                if e != {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}:
                    probs.append(f"DIAGNOSTIC_COMPLETE artifact mismatch {fn}")
    return probs, {"ok": not probs, "variant_id": variant, "task_id": task["task_id"],
                   "problems": probs[:10]}


def inspect_resume_run(run_dir, task, *, allow_test_fixture=False):
    """Read-only strict validation for explicit resume of an interrupted RUNNING G training run.

    Returns (problems, info).  Rejects COMPLETE/FAILED manifests, wrong identity,
    active locks, corrupt checkpoint bindings, stale absolute paths and wrong GPU bindings.
    """
    probs = []
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        return [f"resume run dir missing: {run_dir}"], {}
    mp = run_dir / "run_manifest.json"
    if not mp.is_file():
        return ["resume manifest missing"], {}
    try:
        man = paths.read_json(mp)
    except Exception as exc:
        return [f"resume manifest unreadable: {exc}"], {}
    if man.get("schema") != paths.SCHEMA_TRAIN_RUN:
        probs.append("resume manifest schema mismatch")
    if man.get("status") != "RUNNING":
        probs.append(f"resume requires status RUNNING, got {man.get('status')!r}")
    if allow_test_fixture:
        if not (diag_dir_marker := (run_dir / paths.TEST_FIXTURE_MARKER)).is_file() or \
                paths.read_json(diag_dir_marker).get("fixture") is not True:
            probs.append("test fixture resume missing TEST_FIXTURE marker")
        if man.get("fixture") is not True or (man.get("identity") or {}).get("fixture") is not True:
            probs.append("test fixture resume missing fixture flags")
    else:
        if man.get("fixture") is not False or (man.get("identity") or {}).get("fixture") is not False:
            probs.append("resume refuses fixture/smoke run")
    if (run_dir / DIAG_COMPLETE).exists():
        probs.append("unexpected diagnostic completion in training run")
    ident = man.get("identity", {})
    variant = task["variant_id"]; seed = int(task["seed"])
    try:
        resolved = config.resolved_for(variant)
        c_hash = config.config_hash(variant)
        exp_ident = {
            "schema": "ours-study1-g-paired-run-identity-v1",
            "mode": "test_fixture" if allow_test_fixture else "formal",
            "task_id": task["task_id"], "stage": task["stage"], "variant_id": variant,
            "variant_name": paths.VARIANT_META[variant]["variant"], "model": "graphgps",
            "config_id": "C4", "config_sha256": c_hash,
            "base_config_sha256": paths.G0_CONFIG_SHA256, "seed": seed,
            "dataset_manifest_sha256": paths.EXPECTED_DATA["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED_DATA["t3_stats_sha256"],
            "data_spec_sha256": paths.EXPECTED_DATA["data_spec_sha256"],
            "loader_sha256": paths.EXPECTED_DATA["loader_sha256"],
            "train_sample_list_sha256": paths.ROLE_SAMPLE_LIST_SHA256["train"],
            "train_sample_count": 4655,
            "val_sample_list_sha256": {r: paths.ROLE_SAMPLE_LIST_SHA256[r] for r in VAL_ROLES},
            "val_sample_counts": paths.VAL_COUNTS,
            "fixture": bool(allow_test_fixture),
            "code_sha256": paths.code_identity(),
        }
    except Exception as exc:
        return probs + [f"resume config/identity invalid: {exc}"], {}
    for k, v in exp_ident.items():
        a = ident.get(k)
        if isinstance(v, dict):
            if a != v:
                probs.append(f"resume identity {k} mismatch")
        elif type(a) is not type(v) or a != v:
            probs.append(f"resume identity {k} mismatch")
    caps = ident.get("caps")
    if not isinstance(caps, dict) or any(v is not None for v in caps.values()):
        probs.append("resume caps must be empty/formal")
    rd_ident = ident.get("run_dir")
    try:
        if not isinstance(rd_ident, str) or not Path(rd_ident).is_absolute() or \
                Path(rd_ident).resolve() != run_dir:
            probs.append("resume identity run_dir is not the absolute current run directory")
    except Exception:
        probs.append("resume identity run_dir invalid")
    if man.get("resolved_config") != resolved:
        probs.append("resume manifest resolved_config mismatch")
    # GPU binding from original attempt
    vis = ident.get("physical_gpu_visible")
    decl = ident.get("physical_gpu_declared")
    required_gpu = None
    if not (isinstance(vis, str) and vis.isdigit() and int(vis) in paths.ALLOWED_PHYSICAL_GPUS):
        probs.append("resume identity physical_gpu_visible invalid")
    else:
        required_gpu = int(vis)
        if decl not in ("", None, vis):
            probs.append("resume identity physical_gpu_declared conflicts with visible")
        if ident.get("run_dir") != run_dir.as_posix():
            probs.append("resume identity run_dir string mismatch")
    if (run_dir / "TASK_COMPLETE.json").exists():
        probs.append("TASK_COMPLETE exists; use completion reconciliation, not resume")
    lock = run_dir / ".g_lock"
    if lock.exists():
        try:
            txt = lock.read_text(encoding="utf-8").split()
            pid = int(txt[0]) if txt else -1
            from src.r2_round2 import locking as _locking
            if _locking._pid_alive(pid):
                probs.append(f"active lock held by pid {pid}")
        except Exception as exc:
            probs.append(f"lock file unreadable: {exc}")
    # checkpoint/generation bindings
    ck_dir = run_dir / "checkpoints"
    last = ck_dir / "last.pt"; best = ck_dir / "best.pt"
    rec = man.get("recovery")
    if not isinstance(rec, dict) or not rec.get("gen"):
        probs.append("resume manifest lacks recovery generation")
    if not last.is_file():
        probs.append("resume last.pt missing")
    else:
        last_sha = paths.sha256_file(last)
        ck_sha = man.get("checkpoint_sha256", {})
        if ck_sha.get("last") != last_sha or (isinstance(rec, dict) and rec.get("last_sha256") != last_sha):
            probs.append("resume last.pt hash binding mismatch")
        try:
            import torch
            ck = torch.load(last, map_location="cpu", weights_only=False)
            if ck.get("identity") != ident:
                probs.append("resume last.pt identity mismatch")
            if "optimizer_state" not in ck or "rng" not in ck:
                probs.append("resume last.pt missing optimizer/RNG")
            if not isinstance(ck.get("model_state"), dict) or not ck["model_state"]:
                probs.append("resume last.pt model_state empty")
            ep = int(ck.get("epoch", -2)); nxt = int(ck.get("next_epoch", -1))
            if nxt != ep + 1 or not isinstance(rec, dict) or ep != int(rec.get("epoch", -3)) or \
                    nxt != int(man.get("next_epoch", -1)):
                probs.append("resume checkpoint/epoch generation mismatch")
            if int(ck.get("best_epoch", -3)) != int(rec.get("best_epoch", -4)) if isinstance(rec, dict) else True:
                probs.append("resume best_epoch generation mismatch")
            if int(man.get("epochs_completed", -1)) != nxt:
                probs.append("resume manifest epochs_completed != next_epoch")
            if int(man.get("best_epoch", -2)) != int(ck.get("best_epoch", -3)):
                probs.append("resume manifest/checkpoint best_epoch mismatch")
            if not isinstance(ck.get("no_improve"), int) and "no_improve" not in ck:
                probs.append("resume checkpoint no_improve missing")
            gen_rel = rec.get("gen") if isinstance(rec, dict) else ""
            if not isinstance(gen_rel, str) or not gen_rel.startswith("recovery/"):
                probs.append("resume recovery generation path invalid")
            else:
                gd = (run_dir / gen_rel).resolve()
                if (run_dir / "recovery").resolve() not in gd.parents:
                    probs.append("resume recovery generation escapes root")
                for fn in ("last.pt", "best.pt", "train_log.csv"):
                    if not (gd / fn).is_file():
                        probs.append(f"resume generation missing {fn}")
        except Exception as exc:
            probs.append(f"resume last.pt unreadable: {exc}")
    if isinstance(rec, dict):
        if rec.get("log_sha256") != man.get("train_log_sha256") or \
                not (run_dir / "train_log.csv").is_file() or \
                paths.sha256_file(run_dir / "train_log.csv") != rec.get("log_sha256"):
            probs.append("resume train_log hash binding mismatch")
    if not best.is_file():
        probs.append("resume best.pt missing")
    else:
        if man.get("checkpoint_sha256", {}).get("best") != paths.sha256_file(best) or \
                (isinstance(rec, dict) and rec.get("best_sha256") != paths.sha256_file(best)):
            probs.append("resume best.pt hash binding mismatch")
    info = {"ok": not probs, "problems": probs[:10], "required_gpu": required_gpu,
            "last_path": str(last.resolve()), "run_dir": str(run_dir)}
    return probs, info
