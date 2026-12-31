"""G batch preflight: CPU/GPU mechanism & budget receipt with strict validation."""
from __future__ import annotations
import argparse, hashlib, json, math, os, platform, shutil, socket, sys, time
from pathlib import Path
import numpy as np
import torch

from . import paths, config, data as gdata, mechanisms, models as gmodels, make_tasks
from . import integrity, g0_reference
from src.r2_baseline import data as data_mod

REQUIRED_CHECKS = (
    "frozen_references", "release_and_data_124", "config_and_tasks",
    "initialization_consistency", "mechanism_checks",
    "variant_training_probes", "environment_versions", "disk",
    "sync_manifest",
)


def _check(checks, name, fn):
    try:
        res = fn()
        ok = bool(res.get("ok", True)) if isinstance(res, dict) else bool(res)
        checks[name] = {"ok": ok, **(res if isinstance(res, dict) else {"detail": res})}
    except BaseException as exc:
        import traceback
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1200:]}
    return checks[name]["ok"]


def _device_info(device):
    d = torch.device(device)
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    declared = os.environ.get("OURS_G_PHYSICAL_GPU", "")
    out = {"device": str(d), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cuda_available": bool(torch.cuda.is_available()),
           "visible_devices": vis, "physical_gpu_declared": declared,
           "device_count_visible": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
           "device_name": torch.cuda.get_device_name(0) if (torch.cuda.is_available() and d.type == "cuda") else None,
           "allowed_physical_gpus": list(paths.ALLOWED_PHYSICAL_GPUS)}
    if d.type == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("preflight GPU probe requires exactly one visible CUDA device")
        if not (vis.isdigit() and int(vis) in paths.ALLOWED_PHYSICAL_GPUS):
            raise RuntimeError(f"visible physical GPU invalid for G batch: {vis!r}")
        if declared not in ("", None) and declared != vis:
            raise RuntimeError(f"OURS_G_PHYSICAL_GPU conflicts with CUDA_VISIBLE_DEVICES: {declared} vs {vis}")
        out["probe_kind"] = "cuda_single_card"
        out["physical_gpu_probed"] = int(vis)
        out["physical_gpus_probed"] = [int(vis)]
        out["physical_gpu_allowed"] = int(vis) in paths.ALLOWED_PHYSICAL_GPUS
    else:
        if declared not in ("", None):
            raise RuntimeError("cpu preflight must not declare a physical GPU")
        out["probe_kind"] = "cpu_simulation"
        out["physical_gpu_probed"] = None
        out["physical_gpus_probed"] = []
        out["physical_gpu_allowed"] = None
    return out

def _variant_training_probes(device, summary):
    ds = data_mod.R2Data().train().dataset
    idx = list(range(2))
    sample_ids = list(paths.TRAIN_PROBE_SAMPLE_IDS)
    actual_ids = [str(ds.sample_ids[i]) for i in idx]
    if actual_ids != sample_ids:
        raise RuntimeError(f"frozen train probe order mismatch: {actual_ids} != {sample_ids}")
    info = {}
    ok = True
    for variant in paths.TRAIN_VARIANTS:
        resolved = config.resolved_for(variant)
        torch.manual_seed(paths.INITIAL_SEED)
        m = gmodels.build_g_model(variant, resolved).to(device)
        rep = gmodels.parameter_report(m)
        frozen = [(n, p) for n, p in m.named_parameters() if not p.requires_grad]
        trainable_params = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
        before_frozen = {n: p.detach().cpu().clone() for n, p in frozen}
        before_trainable = {n: p.detach().cpu().clone() for n, p in trainable_params}
        opt = torch.optim.Adam([p for _, p in trainable_params],
                               lr=float(resolved["lr"]), weight_decay=float(resolved["training"]["weight_decay"]))
        m.train(); opt.zero_grad(set_to_none=True)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        batch, batch_ids = data_mod.R2Data.batch(ds, idx, device=device)
        if [str(x) for x in batch_ids] != sample_ids:
            raise RuntimeError(f"train probe batch IDs mismatch: {batch_ids} != {sample_ids}")
        pd, pf = m(batch)
        yd = batch["mesh_node"].y_disp; yf = batch["beam_element"].y_force
        loss = ((pd - yd) ** 2).mean() + ((pf - yf) ** 2).mean()
        loss.backward()
        trainable = [p for _, p in trainable_params]
        grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
        frozen_grads = [n for n, p in frozen if p.grad is not None]
        frozen_ok = all(torch.equal(before_frozen[n], p.detach().cpu()) for n, p in frozen)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 5.0))
        opt.step()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
            peak_res = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
        else:
            peak = peak_res = None
        dt = time.time() - t0
        frozen_after = all(torch.equal(before_frozen[n], p.detach().cpu()) for n, p in frozen)
        updated = [n for n, p in trainable_params if not torch.equal(before_trainable[n], p.detach().cpu())]
        optimizer_updated = bool(len(updated) == len(trainable_params) and len(updated) > 0)
        item_ok = bool(torch.isfinite(pd).all() and torch.isfinite(pf).all() and
                       torch.isfinite(loss) and grads_ok and not frozen_grads and frozen_ok and
                       frozen_after and optimizer_updated and math.isfinite(gnorm) and gnorm > 0 and
                       tuple(pd.shape) == (2 * paths.N_MESH, 6) and
                       tuple(pf.shape) == (2 * paths.N_BEAM, 12))
        if str(device).startswith("cuda"):
            item_ok = item_ok and peak is not None and peak > 0 and peak_res is not None and peak_res >= peak
        else:
            item_ok = item_ok and peak is None and peak_res is None
        info[variant] = {
            "ok": item_ok, "n_graphs": 2, "sample_role": "train", "sample_ids": sample_ids,
            "device": str(device),
            "measurement_kind": "cuda_single_card_peak" if str(device).startswith("cuda") else "cpu_no_gpu_peak",
            "step_sec": round(dt, 4),
            "peak_allocated_mb": peak, "peak_reserved_mb": peak_res,
            "loss": float(loss.detach()), "grad_norm": gnorm,
            "param_report": rep, "frozen_with_grad": frozen_grads,
            "frozen_unchanged": bool(frozen_ok and frozen_after),
            "optimizer_updated": optimizer_updated,
            "trainable_tensors_updated": len(updated),
            "disp_shape": list(pd.shape), "force_shape": list(pf.shape),
        }
        ok = ok and item_ok
        del m, opt, batch, pd, pf
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"ok": ok, "variants": info}

def _task_check():
    batch = paths.read_json(paths.BATCH_PATH)
    exp_batch = make_tasks.initial_batch()
    if batch != exp_batch:
        raise RuntimeError("batch_g.json differs from frozen initial 3-task queue")
    files = sorted(p.name for p in paths.TASK_DIR.glob("*.json"))
    exp_files = sorted(f"{t['task_id']}.json" for t in exp_batch["tasks"])
    if files != exp_files:
        raise RuntimeError(f"task directory files mismatch: {files} != {exp_files}")
    hashes = {}
    exp_hashes = make_tasks.expected_initial_hashes()
    for t in exp_batch["tasks"]:
        tf = paths.TASK_DIR / f"{t['task_id']}.json"
        obj = paths.read_json(tf)
        probs = integrity.validate_task_obj(obj, t["variant_id"], t["seed"])
        if probs:
            raise RuntimeError("task file invalid: " + "; ".join(probs[:3]))
        if obj != t or tf.read_bytes() != make_tasks.canonical_json_bytes(t):
            raise RuntimeError(f"task file differs from frozen batch task {t['task_id']}")
        hashes[t["task_id"]] = paths.sha256_file(tf)
    if hashes != exp_hashes["task_sha256"] or \
            paths.sha256_file(paths.BATCH_PATH) != exp_hashes["batch_sha256"]:
        raise RuntimeError("task/batch canonical hashes mismatch")
    # reserved seed tasks must not already exist in this first queue directory
    reserved = [p.name for p in paths.TASK_DIR.glob("*.json")
                if any(f"_s{s}" in p.name for s in paths.RESERVED_SEEDS)]
    if reserved:
        raise RuntimeError(f"reserved paired-seed tasks prematurely present: {reserved}")
    return {"ok": True, "batch_sha256": paths.sha256_file(paths.BATCH_PATH),
            "n_tasks": len(exp_batch["tasks"]), "task_ids": [t["task_id"] for t in exp_batch["tasks"]],
            "task_sha256": hashes, "reserved_seed_tasks_absent": True,
            "allowed_physical_gpus": list(paths.ALLOWED_PHYSICAL_GPUS)}


def _sync_manifest_check():
    from . import verify_sync
    if not paths.SYNC_MANIFEST.is_file():
        raise RuntimeError("sync manifest missing")
    res = verify_sync.verify(str(paths.SYNC_MANIFEST))
    if res.get("result") != "PASS":
        raise RuntimeError(f"sync manifest verify failed: {res.get('problems', [])[:3]}")
    return {"ok": True, "manifest": str(paths.SYNC_MANIFEST),
            "manifest_sha256": res["manifest_sha256"],
            "sidecar_sha256": res["sidecar_sha256"],
            "code_identity_sha256": res["code_identity_sha256"]}


def generate_receipt(device="cpu", out_path=None, server=True):
    checks = {}
    tests = {}
    summary_holder = {}
    _check(checks, "frozen_references", lambda: {
        "ok": True, "r5": g0_reference.verify_r5_reference(),
        "p": {k: v for k, v in g0_reference.verify_p_package().items() if k != "arrays"},
        "g0_reference": paths.G0_P0_RECORD})
    def release_check():
        summary = gdata.validate_data()
        summary_holder["summary"] = summary
        rel = summary["g_data_spec_release"]
        return {"ok": True, "data_spec_mode": rel.get("mode"),
                "n_124_files": summary["g_subset_124"]["n_total_files"],
                "data_identity": summary["data_identity"],
                "portable_data_identity_sha256": summary["portable_data_identity_sha256"],
                "g_data_identity_sha256": summary["g_data_identity_sha256"],
                "subset_manifest_sha256": summary["g_subset_124"]["subset_manifest_sha256"],
                "t3_csv_sha256": summary["g_subset_124"]["t3_csv_sha256"],
                "controlled_roles_accessed": summary.get("controlled_roles_accessed", [])}
    _check(checks, "release_and_data_124", release_check)
    _check(checks, "config_and_tasks", lambda: {
        "ok": True, "config_hashes": {v: config.config_hash(v) for v in paths.ALL_VARIANTS},
        "base_config_sha256": paths.G0_CONFIG_SHA256,
        "tasks": _task_check(), "formal_configs": {v: config.validate_formal_config(v) for v in paths.TRAIN_VARIANTS}})
    _check(checks, "initialization_consistency", lambda: mechanisms.initialization_consistency())
    _check(checks, "mechanism_checks", lambda: mechanisms.mechanism_checks(device="cpu"))
    _check(checks, "variant_training_probes", lambda: _variant_training_probes(device, summary_holder.get("summary")))
    def env_check():
        out = _device_info(device)
        import torch_geometric, numpy as np2, scipy
        out.update({"python": sys.version.split()[0], "platform": platform.platform(),
                    "torch_geometric": torch_geometric.__version__,
                    "numpy": np2.__version__, "scipy": scipy.__version__})
        return {"ok": True, **out}
    _check(checks, "environment_versions", env_check)
    def disk_check():
        u = shutil.disk_usage(paths.MODEL_ROOT)
        return {"ok": True, "free_gib": round(u.free / 1024 ** 3, 2),
                "total_gib": round(u.total / 1024 ** 3, 2)}
    _check(checks, "disk", disk_check)
    _check(checks, "sync_manifest", _sync_manifest_check)
    failed = [k for k, v in checks.items() if not v.get("ok")]
    rec = {
        "schema": paths.SCHEMA_PREFLIGHT_RECEIPT,
        "result": "PASS" if not failed else "FAIL",
        "server_mode": bool(server), "fixture": False, "smoke": False,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": socket.gethostname(),
        "code_identity_sha256": paths.code_identity_sha(),
        "data_identity": {k: paths.EXPECTED_DATA[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "g_data_identity_sha256": (checks.get("release_and_data_124", {}).get("g_data_identity_sha256")
                                   if isinstance(checks.get("release_and_data_124"), dict) else None),
        "config_hashes": {v: config.config_hash(v) for v in paths.ALL_VARIANTS},
        "task_package": {k: checks.get("config_and_tasks", {}).get("tasks", {}).get(k)
                         for k in ("batch_sha256", "task_sha256", "n_tasks", "task_ids")},
        "allowed_physical_gpus": list(paths.ALLOWED_PHYSICAL_GPUS),
        "probe_kind": (checks.get("environment_versions") or {}).get("probe_kind"),
        "physical_gpus_probed": (checks.get("environment_versions") or {}).get("physical_gpus_probed", []),
        "controller_gpu_tested": (checks.get("environment_versions") or {}).get("device", device),
        "controller_environment": checks.get("environment_versions"),
        "failed_checks": failed, "skipped_checks": [],
        "checks": checks,
    }
    if rec["result"] == "PASS" and server:
        # self validation happens after creation
        sv = validate_receipt_obj(rec, producing=True)
        rec["self_validation"] = sv
        if sv["result"] != "PASS":
            rec["result"] = "FAIL"
            rec["failed_checks"] = failed + ["self_validation"]
    out = Path(out_path) if out_path else paths.G_OUT / "preflight" / "preflight_local.json"
    paths.write_json_atomic(out, rec)
    return rec, out


def _is_hex64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _is_fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def require_cuda_single_card_problem(rec):
    """Shared formal-production probe-kind requirement on top of full receipt validation."""
    kind = rec.get("probe_kind") if isinstance(rec, dict) else None
    if kind != "cuda_single_card":
        return f"formal production requires a cuda_single_card probed receipt, got {kind!r}"
    return None


def _param_report_problems(rep, variant):
    probs = []
    if not isinstance(rep, dict):
        return [f"{variant} param_report missing"]
    expected = {
        "G0": (213, 1373466, 205, 1373466, 0, 0, 8, 5632),
        "G1": (213, 1373466, 203, 1372314, 2, 1152, 8, 5632),
        "G2": (213, 1373466, 205, 1373466, 0, 0, 8, 5632),
        "G3": (149, 846106, 149, 846106, 0, 0, 0, 0),
    }
    state_n, reg_n, train_t_or_n, train_n, frozen_t_or_n, frozen_n, buf_n, buf_el = expected[variant]
    if variant in ("G1", "G2", "G3"):
        checks = [
            ("state_dict_key_count", state_n),
            ("registered_parameter_elements", reg_n),
            ("registered_parameter_tensors", 205 if variant in ("G1", "G2") else 149),
            ("trainable_parameter_tensors", train_t_or_n),
            ("trainable_parameter_elements", train_n),
            ("frozen_parameter_tensors", frozen_t_or_n),
            ("frozen_parameter_elements", frozen_n),
            ("buffer_elements", buf_el),
            ("variant", variant),
        ]
    else:
        checks = [
            ("state_dict_key_count", state_n),
            ("registered_parameter_elements", reg_n),
            ("registered_parameter_tensors", 205),
            ("trainable_parameter_tensors", 205),
            ("trainable_parameter_elements", train_n),
            ("frozen_parameter_tensors", 0),
            ("frozen_parameter_elements", 0),
            ("buffer_elements", buf_el),
            ("variant", "G0"),
        ]
    for k, v in checks:
        if rep.get(k) != v:
            probs.append(f"{variant} param_report {k}={rep.get(k)!r} != {v!r}")
    fnames = rep.get("frozen_parameter_names")
    if variant == "G1":
        if fnames != ["rwse_proj.weight", "rwse_proj.bias"]:
            probs.append("G1 frozen_parameter_names invalid")
    elif fnames != []:
        probs.append(f"{variant} frozen_parameter_names must be empty")
    bnames = rep.get("buffer_names")
    if variant == "G3":
        if bnames != []:
            probs.append("G3 buffer_names must be empty")
    else:
        if not isinstance(bnames, list) or len(bnames) != 8 or not all(
                isinstance(x, str) and ".gps.attn.fast_attn.projection_matrix" in x for x in bnames):
            probs.append(f"{variant} buffer_names invalid")
    return probs


def _initialization_problems(init):
    probs = []
    if not isinstance(init, dict) or init.get("ok") is not True:
        return ["initialization detail missing/ok false"]
    if init.get("seed") != paths.INITIAL_SEED:
        probs.append("initialization seed mismatch")
    probs.extend(_param_report_problems(init.get("base_param_report"), "G0"))
    vs = init.get("variants")
    if not isinstance(vs, dict) or set(vs) != {"G1", "G2", "G3"}:
        probs.append("initialization variants must be exactly G1,G2,G3")
        return probs
    for v in ("G1", "G2", "G3"):
        b = vs[v]
        if not isinstance(b, dict) or b.get("ok") is not True:
            probs.append(f"initialization {v} not ok")
            continue
        if b.get("shared_equal") is not True or b.get("different_shared") != [] or \
                b.get("extra_in_variant") != [] or b.get("removed_allowed_only") is not True:
            probs.append(f"initialization {v} shared tensor mismatch")
        n_shared = 213 if v in ("G1", "G2") else 149
        if b.get("n_shared_tensors") != n_shared:
            probs.append(f"initialization {v} n_shared_tensors mismatch")
        removed = b.get("removed_from_variant")
        if v in ("G1", "G2"):
            if removed != []:
                probs.append(f"initialization {v} removed keys unexpected")
        else:
            if not isinstance(removed, list) or not removed or not all(
                    isinstance(k, str) and (".attn." in k or ".norm2." in k) for k in removed):
                probs.append("initialization G3 removed keys invalid")
    return probs


def _mechanism_problems(m):
    probs = []
    if not isinstance(m, dict) or m.get("ok") is not True:
        return ["mechanism_checks detail missing/ok false"]
    probs.extend(_initialization_problems(m.get("initialization")))
    g1 = m.get("G1")
    if not isinstance(g1, dict) or g1.get("ok") is not True:
        probs.append("mechanism G1 missing/not ok")
    else:
        if not (_is_fin(g1.get("rwse_nontrivial_std")) and float(g1["rwse_nontrivial_std"]) > 1e-6):
            probs.append("mechanism G1 rwse_nontrivial_std invalid")
        if not (_is_fin(g1.get("original_response_to_rwse_perturbation_max")) and
                float(g1["original_response_to_rwse_perturbation_max"]) > 1e-6):
            probs.append("mechanism G1 original response missing/zero")
        if g1.get("g1_invariant_to_nonzero_bias_max") != 0.0:
            probs.append("mechanism G1 bias invariance failed")
        if g1.get("g1_rwse_proj_grads_present") != [False, False]:
            probs.append("mechanism G1 rwse_proj grads expected absent")
        if g1.get("g1_rwse_proj_unchanged_after_step") is not True:
            probs.append("mechanism G1 rwse_proj changed after step")
        if g1.get("rwse_proj_requires_grad") != [False, False]:
            probs.append("mechanism G1 rwse_proj requires_grad must be false")
    g2 = m.get("G2")
    if not isinstance(g2, dict) or g2.get("ok") is not True:
        probs.append("mechanism G2 missing/not ok")
    else:
        if not (_is_fin(g2.get("original_response_to_masked_edge_perturbation_max")) and
                float(g2["original_response_to_masked_edge_perturbation_max"]) > 1e-6):
            probs.append("mechanism G2 original response missing/zero")
        if g2.get("g2_invariant_to_masked_edge_perturbation_max") != 0.0:
            probs.append("mechanism G2 perturbation invariance failed")
        if g2.get("all_layers_receive_exact_zero_4d_edge_input") is not True:
            probs.append("mechanism G2 zero edge input flag false")
        li = g2.get("layer_gine_edge_inputs")
        if not isinstance(li, list) or len(li) != 8 or not all(
                isinstance(x, dict) and isinstance(x.get("shape"), list) and len(x["shape"]) == 2 and
                x["shape"][1] == 4 and x.get("non_zero") == 0 and x.get("max_abs") == 0.0 for x in li):
            probs.append("mechanism G2 per-layer zero edge input detail invalid")
        if g2.get("converted_edge_attr_not_mutated") is not True or g2.get("edge_dim") != 4:
            probs.append("mechanism G2 edge_attr mutation/edge_dim invalid")
    g3 = m.get("G3")
    if not isinstance(g3, dict) or g3.get("ok") is not True:
        probs.append("mechanism G3 missing/not ok")
    else:
        if g3.get("removed_attn_and_norm2") is not True or g3.get("kept_local_mlp_norm1_norm3") is not True:
            probs.append("mechanism G3 architecture preservation/removal invalid")
        if g3.get("explicit_formula_eval_max_abs_diff") != 0.0 or \
                g3.get("explicit_formula_train_dropout_max_abs_diff") != 0.0:
            probs.append("mechanism G3 explicit formula diff nonzero")
        if g3.get("performer_attention_called") is not False:
            probs.append("mechanism G3 Performer called")
        if g3.get("effective_removed_parameter_elements") != 527360 or \
                g3.get("effective_removed_buffer_elements") != 5632:
            probs.append("mechanism G3 effective removed capacity mismatch")
        gc = g3.get("gradient_check")
        if not isinstance(gc, dict) or gc.get("ok") is not True or gc.get("variant") != "G3" or \
                gc.get("finite_forward_loss") is not True or gc.get("trainable_missing_or_nonfinite_grad") != [] or \
                gc.get("frozen_with_grad") != [] or gc.get("frozen_unchanged_after_step") is not True or \
                gc.get("trainable_updated") != gc.get("trainable_tensors") or \
                not (_is_fin(gc.get("grad_norm")) and float(gc["grad_norm"]) > 0):
            probs.append("mechanism G3 gradient check invalid")
        probs.extend(_param_report_problems(gc.get("param_report") if isinstance(gc, dict) else None, "G3"))
        eg = g3.get("explicit_local_formula_gradients")
        if g3.get("explicit_local_formula_gradient_tensor_count") != 17 or \
                g3.get("explicit_local_formula_output_max_abs_diff") != 0.0 or \
                g3.get("explicit_local_formula_gradient_max_abs_diff") != 0.0:
            probs.append("mechanism G3 explicit local formula gradient summary invalid")
        for split in ("eval", "train"):
            d = eg.get(split) if isinstance(eg, dict) else None
            if not isinstance(d, dict) or d.get("output_max_abs_diff") != 0.0 or \
                    d.get("gradient_max_abs_diff") != 0.0 or d.get("gradient_tensors") != 17:
                probs.append(f"mechanism G3 explicit local formula gradient {split} invalid")
    return probs


def _variant_probe_problems(vp, controller, probe_kind):
    probs = []
    if not isinstance(vp, dict) or vp.get("ok") is not True:
        return ["variant_training_probes detail missing/ok false"]
    vs = vp.get("variants")
    if not isinstance(vs, dict) or set(vs) != set(paths.TRAIN_VARIANTS):
        return ["variant_training_probes variants must be exactly G1,G2,G3"]
    for v in paths.TRAIN_VARIANTS:
        b = vs[v]
        if not isinstance(b, dict) or b.get("ok") is not True:
            probs.append(f"training probe {v} not ok")
            continue
        if b.get("device") != controller or b.get("n_graphs") != 2 or b.get("sample_role") != "train":
            probs.append(f"training probe {v} device/role/n_graphs mismatch")
        ids = b.get("sample_ids")
        if type(ids) is not list or ids != list(paths.TRAIN_PROBE_SAMPLE_IDS):
            probs.append(f"training probe {v} sample_ids must equal frozen train first two IDs in order")
        if b.get("disp_shape") != [2 * paths.N_MESH, 6] or b.get("force_shape") != [2 * paths.N_BEAM, 12]:
            probs.append(f"training probe {v} output shapes mismatch")
        if not (_is_fin(b.get("loss")) and float(b["loss"]) >= 0):
            probs.append(f"training probe {v} loss finite/invalid")
        if not (_is_fin(b.get("grad_norm")) and float(b["grad_norm"]) > 0):
            probs.append(f"training probe {v} grad_norm invalid")
        exp_updated = paths.TRAIN_PROBE_TRAINABLE_TENSORS[v]
        upd = b.get("trainable_tensors_updated")
        if b.get("optimizer_updated") is not True or type(upd) is not int or upd != exp_updated:
            probs.append(f"training probe {v} optimizer update invalid: expected strict int {exp_updated}, got {upd!r}")
        if not (_is_fin(b.get("step_sec")) and float(b["step_sec"]) >= 0):
            probs.append(f"training probe {v} step_sec must be finite nonnegative")
        if b.get("frozen_with_grad") != [] or b.get("frozen_unchanged") is not True:
            probs.append(f"training probe {v} frozen branch violation")
        probs.extend(_param_report_problems(b.get("param_report"), v))
        if probe_kind == "cuda_single_card":
            if not (_is_fin(b.get("peak_allocated_mb")) and float(b["peak_allocated_mb"]) > 0 and
                    _is_fin(b.get("peak_reserved_mb")) and float(b["peak_reserved_mb"]) >= float(b["peak_allocated_mb"])):
                probs.append(f"training probe {v} cuda peaks invalid/missing")
            if b.get("measurement_kind") != "cuda_single_card_peak":
                probs.append(f"training probe {v} measurement_kind mismatch")
        else:
            if b.get("peak_allocated_mb") is not None or b.get("peak_reserved_mb") is not None or \
                    b.get("measurement_kind") != "cpu_no_gpu_peak":
                probs.append(f"training probe {v} cpu simulation peaks/kind invalid")
    return probs


def _frozen_reference_problems(fr, offline=False):
    probs = []
    if not isinstance(fr, dict) or fr.get("ok") is not True:
        return ["frozen_references detail missing/ok false"]
    r5 = fr.get("r5"); p = fr.get("p")
    if not isinstance(r5, dict) or not isinstance(p, dict):
        return ["frozen_references r5/p detail missing"]
    exp_r5 = {
        "archive_sha256": paths.ROUND5_ARCHIVE_SHA256, "task_id": paths.G0_TASK_ID,
        "config_sha256": paths.G0_CONFIG_SHA256, "best_sha256": paths.G0_BEST_SHA256,
        "best_epoch": paths.G0_BEST_EPOCH, "eval_selection": paths.G0_EVAL_SELECTION,
        "n_params": paths.G0_N_PARAMS, "verified": True,
    }
    for k, v in exp_r5.items():
        if r5.get(k) != v:
            probs.append(f"frozen_references r5 {k} mismatch")
    if r5.get("slice_selection") != paths.G0_SLICE_SELECTION:
        probs.append("frozen_references r5 slice_selection mismatch")
    rec = r5.get("val_errors_recompute")
    if not isinstance(rec, dict) or not _is_fin(rec.get("selection")) or \
            abs(float(rec["selection"]) - paths.G0_EVAL_SELECTION) > 1e-9:
        probs.append("frozen_references r5 evidence recompute invalid")
    if not isinstance(r5.get("archive"), str) or not r5.get("archive"):
        probs.append("frozen_references r5 archive field missing")
    elif not offline and r5.get("archive") != str(paths.ROUND5_ARCHIVE):
        probs.append("frozen_references r5 archive path mismatch (online)")
    exp_p = {
        "archive_sha256": paths.P_ARCHIVE_SHA256, "member": paths.P_RUN_ID,
        "task_id": paths.P_RUN_ID, "verified": True,
    }
    for k, v in exp_p.items():
        if p.get(k) != v:
            probs.append(f"frozen_references p {k} mismatch")
    if p.get("p_summary_p0") != {k: paths.G0_P0_RECORD[k] for k in ("inc_disp", "inc_force", "inc_equal")}:
        probs.append("frozen_references p P0 values mismatch")
    if p.get("roles_p0") != {r: paths.G0_P0_RECORD[k] for r, k in (
            ("train", "train"), ("val_design", "val_design"),
            ("val_load", "val_load"), ("val_joint", "val_joint"))}:
        probs.append("frozen_references p roles_p0 mismatch")
    if abs(float(p.get("p_overall_p0_selection", "nan")) - paths.G0_P0_RECORD["inc_equal"]) > 1e-12:
        probs.append("frozen_references p overall selection mismatch")
    if fr.get("g0_reference") != paths.G0_P0_RECORD:
        probs.append("frozen_references g0_reference constants mismatch")
    return probs


def _environment_problems(env, rec, offline):
    probs = []
    req = ("ok", "device", "torch", "torch_cuda", "cuda_available", "visible_devices",
           "physical_gpu_declared", "device_count_visible", "device_name",
           "allowed_physical_gpus", "probe_kind", "physical_gpu_probed",
           "physical_gpus_probed", "physical_gpu_allowed")
    if not isinstance(env, dict):
        return ["environment_versions detail missing"]
    for k in req:
        if k not in env:
            probs.append(f"environment_versions missing {k}")
    if probs:
        return probs
    if env.get("ok") is not True:
        probs.append("environment_versions ok false")
    kind = env.get("probe_kind")
    device = env.get("device")
    if env.get("allowed_physical_gpus") != list(paths.ALLOWED_PHYSICAL_GPUS):
        probs.append("environment allowed_physical_gpus must be 0-7")
    if rec.get("probe_kind") != kind or rec.get("controller_gpu_tested") != device or \
            rec.get("physical_gpus_probed") != env.get("physical_gpus_probed") or \
            rec.get("controller_environment") != env:
        probs.append("receipt controller probe fields inconsistent with environment detail")
    for k in ("python", "torch_geometric"):
        pass
    if not isinstance(env.get("torch"), str) or not env.get("torch") or \
            not isinstance(env.get("torch_cuda"), str) or env.get("torch_cuda") is None:
        probs.append("environment torch/torch_cuda invalid")
    if not isinstance(env.get("platform"), str) or not env.get("platform"):
        probs.append("environment platform missing")
    for k in ("torch_geometric", "numpy", "scipy", "python"):
        if k not in env or not isinstance(env.get(k), str) or not env.get(k):
            probs.append(f"environment {k} version missing")
    if kind == "cuda_single_card":
        if device != "cuda:0" or env.get("cuda_available") is not True or env.get("device_count_visible") != 1:
            probs.append("cuda probe device/count invalid")
        vis = env.get("visible_devices")
        if not (isinstance(vis, str) and vis.isdigit() and int(vis) in paths.ALLOWED_PHYSICAL_GPUS):
            probs.append("cuda probe visible_devices invalid")
        else:
            if env.get("physical_gpu_probed") != int(vis) or env.get("physical_gpus_probed") != [int(vis)] or \
                    env.get("physical_gpu_allowed") is not True:
                probs.append("cuda probe physical card mismatch")
            if env.get("physical_gpu_declared") not in ("", None, vis):
                probs.append("cuda probe physical_gpu_declared conflict")
        if not isinstance(env.get("device_name"), str) or not env.get("device_name"):
            probs.append("cuda probe device_name missing")
        if not offline and env.get("torch") != torch.__version__:
            probs.append("torch version mismatch with receipt")
    elif kind == "cpu_simulation":
        if device != "cpu" or env.get("physical_gpus_probed") != [] or \
                env.get("physical_gpu_probed") is not None or env.get("physical_gpu_allowed") is not None:
            probs.append("cpu simulation probe fields inconsistent")
        if env.get("physical_gpu_declared") not in ("", None):
            probs.append("cpu simulation must not declare physical GPU")
        if env.get("cuda_available") not in (False, True):
            probs.append("cpu simulation cuda_available type invalid")
        if not offline and env.get("torch") != torch.__version__:
            probs.append("torch version mismatch with receipt")
    else:
        probs.append(f"environment probe_kind invalid: {kind!r}")
    return probs


def validate_receipt_obj(rec, *, producing=False, offline=False):
    probs = []
    if not isinstance(rec, dict):
        return {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION, "result": "FAIL", "problems": ["receipt not object"]}
    if rec.get("schema") != paths.SCHEMA_PREFLIGHT_RECEIPT:
        probs.append("receipt schema mismatch")
    if rec.get("result") != "PASS" or rec.get("server_mode") is not True:
        probs.append("not server PASS")
    if rec.get("fixture") is not False or rec.get("smoke") is not False:
        probs.append("fixture/smoke receipt rejected")
    if rec.get("code_identity_sha256") != paths.code_identity_sha():
        probs.append("code identity changed")
    if rec.get("data_identity") != {k: paths.EXPECTED_DATA[k] for k in
                                    ("dataset_manifest_sha256", "t3_stats_sha256",
                                     "loader_sha256", "data_spec_sha256")}:
        probs.append("data identity mismatch")
    if rec.get("allowed_physical_gpus") != list(paths.ALLOWED_PHYSICAL_GPUS):
        probs.append("allowed physical GPU set must be 0-7")
    if rec.get("failed_checks") != [] or rec.get("skipped_checks") != []:
        probs.append("failed/skipped checks not empty")
    if not isinstance(rec.get("host"), str) or not rec.get("host"):
        probs.append("host missing")
    if not producing:
        sv = rec.get("self_validation")
        if not isinstance(sv, dict) or sv.get("schema") != paths.SCHEMA_PREFLIGHT_VALIDATION or \
                sv.get("result") != "PASS" or sv.get("problems") != []:
            probs.append("self_validation missing/invalid")
        if not offline and rec.get("host") != socket.gethostname():
            probs.append("host mismatch")
    checks = rec.get("checks")
    if not isinstance(checks, dict):
        return {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION, "result": "FAIL", "problems": probs + ["checks missing"]}
    if set(checks) != set(REQUIRED_CHECKS):
        probs.append(f"checks set mismatch missing={sorted(set(REQUIRED_CHECKS)-set(checks))} extra={sorted(set(checks)-set(REQUIRED_CHECKS))}")
    for name in REQUIRED_CHECKS:
        v = checks.get(name)
        if not isinstance(v, dict) or v.get("ok") is not True:
            probs.append(f"check {name} failed/missing")
        elif v.get("skipped") is True:
            probs.append(f"check {name} skipped")
    if probs:
        return {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION,
                "result": "FAIL", "problems": probs}
    # --- strict per-check detail validation (shared by producer, CLI, launcher, recovery, diagnose, offline) ---
    env = checks.get("environment_versions")
    probs.extend(_environment_problems(env, rec, offline))
    probe_kind = env.get("probe_kind") if isinstance(env, dict) else None
    controller = env.get("device") if isinstance(env, dict) else None
    probs.extend(_variant_probe_problems(checks.get("variant_training_probes"), controller, probe_kind))
    probs.extend(_mechanism_problems(checks.get("mechanism_checks")))
    probs.extend(_initialization_problems(checks.get("initialization_consistency")))
    if isinstance(checks.get("mechanism_checks"), dict) and \
            checks["mechanism_checks"].get("initialization") != checks.get("initialization_consistency"):
        probs.append("initialization_consistency differs from mechanism initialization detail")
    probs.extend(_frozen_reference_problems(checks.get("frozen_references"), offline=offline))
    # config and tasks
    c = checks.get("config_and_tasks")
    if not isinstance(c, dict) or c.get("ok") is not True:
        probs.append("config_and_tasks detail missing/ok false")
    else:
        exp_hashes = {v: config.config_hash(v) for v in paths.ALL_VARIANTS}
        if c.get("config_hashes") != exp_hashes:
            probs.append("config hashes mismatch")
        if c.get("base_config_sha256") != paths.G0_CONFIG_SHA256:
            probs.append("base config hash mismatch")
        exp_fc = {v: config.validate_formal_config(v) for v in paths.TRAIN_VARIANTS}
        if c.get("formal_configs") != exp_fc:
            probs.append("formal_configs detail mismatch")
        ts = c.get("tasks")
        exp_th = make_tasks.expected_initial_hashes()
        exp_ts_keys = {"ok", "batch_sha256", "n_tasks", "task_ids", "task_sha256",
                       "reserved_seed_tasks_absent", "allowed_physical_gpus"}
        if not isinstance(ts, dict) or set(ts) != exp_ts_keys or ts.get("ok") is not True:
            probs.append("task package detail missing/invalid")
        else:
            if ts.get("batch_sha256") != exp_th["batch_sha256"] or ts.get("n_tasks") != 3 or \
                    ts.get("task_ids") != exp_th["task_ids"] or ts.get("task_sha256") != exp_th["task_sha256"] or \
                    ts.get("reserved_seed_tasks_absent") is not True or \
                    ts.get("allowed_physical_gpus") != list(paths.ALLOWED_PHYSICAL_GPUS):
                probs.append("task package detail values mismatch frozen initial queue")
            if not paths.BATCH_PATH.is_file() or paths.sha256_file(paths.BATCH_PATH) != exp_th["batch_sha256"]:
                probs.append("current task batch hash != frozen canonical")
            for t in make_tasks.initial_tasks():
                tf = paths.TASK_DIR / f"{t['task_id']}.json"
                if not tf.is_file() or paths.sha256_file(tf) != exp_th["task_sha256"][t["task_id"]]:
                    probs.append(f"current task file hash mismatch {t['task_id']}")
    # release/data
    r = checks.get("release_and_data_124")
    if not isinstance(r, dict) or r.get("ok") is not True:
        probs.append("release_and_data_124 detail missing/ok false")
    else:
        exp_keys = {"ok", "data_spec_mode", "n_124_files", "data_identity",
                    "portable_data_identity_sha256", "g_data_identity_sha256",
                    "subset_manifest_sha256", "t3_csv_sha256", "controlled_roles_accessed"}
        if set(r) != exp_keys:
            probs.append(f"release_and_data_124 detail keys mismatch")
        if r.get("data_spec_mode") not in ("raw", "lf_equivalent_with_frozen_raw"):
            probs.append("release data_spec_mode invalid")
        if r.get("n_124_files") != paths.TOTAL_DATA_FILES:
            probs.append("124 data file count mismatch")
        if r.get("data_identity") != {k: paths.EXPECTED_DATA[k] for k in
                                      ("dataset_manifest_sha256", "t3_stats_sha256",
                                       "loader_sha256", "data_spec_sha256")}:
            probs.append("release data_identity mismatch")
        if r.get("portable_data_identity_sha256") != paths.PORTABLE_DATA_IDENTITY_SHA256:
            probs.append("portable data identity digest mismatch")
        if r.get("g_data_identity_sha256") != paths.G_DATA_IDENTITY_SHA256:
            probs.append("g data identity digest mismatch")
        if r.get("subset_manifest_sha256") != paths.SUBSET_MANIFEST_SHA256:
            probs.append("subset manifest sha mismatch")
        if r.get("t3_csv_sha256") != paths.T3_CSV_SHA256:
            probs.append("T3.csv sha mismatch")
        if r.get("controlled_roles_accessed") != []:
            probs.append("controlled roles accessed")
        if rec.get("g_data_identity_sha256") != r.get("g_data_identity_sha256"):
            probs.append("g_data_identity_sha256 top-level binding mismatch")
        if not offline:
            cur = gdata.validate_data()
            if cur["portable_data_identity_sha256"] != r.get("portable_data_identity_sha256") or \
                    cur["g_data_identity_sha256"] != r.get("g_data_identity_sha256") or \
                    cur["g_data_spec_release"]["mode"] != r.get("data_spec_mode"):
                probs.append("current data identity differs from receipt")
    # sync manifest
    sm = checks.get("sync_manifest")
    if not isinstance(sm, dict) or sm.get("ok") is not True:
        probs.append("sync_manifest detail missing/ok false")
    else:
        exp_keys = {"ok", "manifest", "manifest_sha256", "sidecar_sha256", "code_identity_sha256"}
        if set(sm) != exp_keys or not _is_hex64(sm.get("manifest_sha256")) or \
                not _is_hex64(sm.get("sidecar_sha256")) or \
                sm.get("code_identity_sha256") != rec.get("code_identity_sha256"):
            probs.append("sync_manifest detail invalid")
        else:
            if not paths.SYNC_MANIFEST.is_file():
                probs.append("current sync manifest missing")
            else:
                actual_msha = paths.sha256_file(paths.SYNC_MANIFEST)
                side = paths.SYNC_MANIFEST.with_name("sync_manifest.sha256")
                if sm.get("manifest_sha256") != actual_msha:
                    probs.append("sync manifest sha256 mismatch")
                if not side.is_file() or side.read_text(encoding="utf-8").strip().split() != [actual_msha, "sync_manifest.json"]:
                    probs.append("sync sidecar mismatch")
                else:
                    if sm.get("sidecar_sha256") != paths.sha256_file(side):
                        probs.append("sync sidecar file sha256 mismatch")
                try:
                    if paths.read_json(paths.SYNC_MANIFEST).get("code_identity_sha256") != rec.get("code_identity_sha256"):
                        probs.append("sync manifest code identity mismatch")
                except Exception as exc:
                    probs.append(f"sync manifest unreadable: {exc}")
                if not offline and sm.get("manifest") != str(paths.SYNC_MANIFEST):
                    probs.append("sync manifest path detail mismatch")
    # disk detail
    d = checks.get("disk")
    if not isinstance(d, dict) or d.get("ok") is not True:
        probs.append("disk detail missing/ok false")
    else:
        if set(d) != {"ok", "free_gib", "total_gib"} or not _is_fin(d.get("free_gib")) or \
                not _is_fin(d.get("total_gib")) or float(d["total_gib"]) <= 0 or \
                float(d["free_gib"]) < 0 or float(d["free_gib"]) > float(d["total_gib"]):
            probs.append("disk detail invalid")
    return {"schema": paths.SCHEMA_PREFLIGHT_VALIDATION,
            "result": "PASS" if not probs else "FAIL", "problems": probs}

def validate_receipt(path, offline=False):
    rec = paths.read_json(path)
    return validate_receipt_obj(rec, producing=False, offline=offline)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--validate-receipt", default=None)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args(argv)
    if args.validate_receipt:
        res = validate_receipt(args.validate_receipt, offline=args.offline)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res["result"] == "PASS" else 2
    out = Path(args.json_out) if args.json_out else paths.G_OUT / "preflight/preflight_local.json"
    if out.exists() and not args.replace:
        raise SystemExit(f"receipt exists: {out}")
    rec, out = generate_receipt(device=args.device, out_path=out, server=bool(args.server))
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in rec["checks"].items() if not v.get("ok")],
                      "json": str(out)}, ensure_ascii=False))
    return 0 if rec["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
