"""Round-3 preflight: CPU + physical GPU0 once, strict receipt binding.

Backward/optimizer preflight uses ONLY training samples.  Validation samples
are used only for eval/no_grad reload checks.  Frozen selections are
re-validated from real runs when validating seed receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import time
import uuid
from pathlib import Path

import torch

from . import config as cfg_mod
from . import graph as graph_mod
from . import make_tasks
from . import paths
from . import reload_check
from . import make_seed_tasks as seed_tasks_mod
from . import select as select_mod
from src.r2_baseline import data as data_mod


REQUIRED_CHECKS = (
    "frozen_identities", "release_identity", "stats_against_splits",
    "ownership_train", "ownership_val_design", "ownership_val_load",
    "ownership_val_joint", "config_matrix", "formal_config_probe",
    "geometry_cache", "model_params", "forward_backward_cpu",
    "forward_backward_gpu", "reload_cpu_gpu", "environment_versions",
    "task_package", "data_subset_123", "server_gpu_mapping", "disk",
    "effective_batch_resources_gpu",
)


def _probe_state_checksum(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode()); h.update(str(p.dtype).encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, b in sorted(model.named_buffers()):
        h.update(b"BUF:" + name.encode()); h.update(str(b.dtype).encode())
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _peak_memory_mb():
    if torch.cuda.is_available():
        return {
            "torch_cuda_peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1),
            "torch_cuda_peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1),
        }
    return {"torch_cuda_peak_allocated_mb": None, "torch_cuda_peak_reserved_mb": None}


def _train_effective_batch_probe(master, data, model_name, cid, device,
                                 expected_micro, batch_size=8):
    resolved = cfg_mod.resolve(master, model_name, cid)
    micro = int(resolved.get("micro_batch_size", batch_size))
    if micro != int(expected_micro):
        raise RuntimeError(f"{model_name}/{cid} micro_batch_size {micro} != {expected_micro}")
    train_ds = data.train().dataset
    torch.manual_seed(20261117)
    model = cfg_mod.build_model(model_name, resolved).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=float(resolved["lr"]),
                           weight_decay=float(resolved["training"]["weight_decay"]))
    chunk = list(range(batch_size))
    subchunks = [chunk[i:i + micro] for i in range(0, len(chunk), micro)]
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    loss_value = 0.0
    for sub in subchunks:
        batch = data_mod.R2Data.batch(train_ds, sub, device=device)[0]
        pd, pf = model(batch)
        if not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
            raise RuntimeError(f"{model_name}/{cid} non-finite probe forward")
        y_disp = batch["mesh_node"].y_disp
        y_force = batch["beam_element"].y_force
        loss = ((pd - y_disp) ** 2).mean() + ((pf - y_force) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"{model_name}/{cid} non-finite probe loss")
        weight = float(len(sub)) / float(len(chunk))
        (loss * weight).backward()
        loss_value += float(loss.detach()) * weight
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError(f"{model_name}/{cid} non-finite/missing probe grad")
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
    if not math.isfinite(gnorm):
        raise RuntimeError(f"{model_name}/{cid} non-finite probe grad norm")
    opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    out = {
        "ok": True, "model": model_name, "config_id": cid, "device": str(device),
        "sample_role": "train",
        "sample_ids": [str(train_ds.sample_ids[i]) for i in chunk],
        "n_train_graphs": len(chunk), "effective_batch_size": len(chunk),
        "micro_batch_size": micro, "micro_steps": len(subchunks),
        "graphs_per_micro_batch": [len(s) for s in subchunks],
        "optimizer_updated": True, "loss": float(loss_value),
        "loss_finite": bool(math.isfinite(loss_value)),
        "grad_norm": gnorm, "grad_finite": True,
        "step_sec": round(dt, 4),
        "step_sec_including_batching": round(dt, 4),
        "validation_updated": False,
        **_peak_memory_mb(),
    }
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _eval_batch8_probe(master, data, model_name, cid, device, batch_size=8):
    resolved = cfg_mod.resolve(master, model_name, cid)
    torch.manual_seed(20261117)
    model = cfg_mod.build_model(model_name, resolved).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    before = _probe_state_checksum(model)
    bundle = data.val_slices()["val_design"]
    ds = bundle.dataset
    sample_ids = [str(ds.sample_ids[i]) for i in range(min(batch_size, len(ds)))]
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        with reload_check.deterministic_eval_context(device) as det:
            out = data_mod.evaluate_slices(
                data, model, {"val_design": bundle}, device,
                batch_size=batch_size, max_samples=min(batch_size, len(ds)),
                collect_rows=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    after = _probe_state_checksum(model)
    res = out["val_design"]
    sel = res.get("selection_metric")
    if not (isinstance(sel, (int, float)) and math.isfinite(float(sel))):
        raise RuntimeError(f"{model_name}/{cid} non-finite eval probe metric")
    if int(res["n_samples"]) != len(sample_ids):
        raise RuntimeError(f"{model_name}/{cid} eval probe n_samples mismatch")
    for task in ("disp", "force"):
        if int(res["metrics"][task]["n_graphs"]) != len(sample_ids):
            raise RuntimeError(f"{model_name}/{cid} eval probe {task} graph count mismatch")
    if before != after:
        raise RuntimeError(f"{model_name}/{cid} eval probe changed state")
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError(f"{model_name}/{cid} eval probe requires_grad true")
    result = {
        "ok": True, "model": model_name, "config_id": cid, "device": str(device),
        "sample_role": "val_design", "sample_ids": sample_ids,
        "n_graphs": len(sample_ids), "batch_size": batch_size,
        "read_only": True, "state_unchanged": before == after,
        "grad_disabled": True, "selection_metric": float(sel),
        "eval_sec": round(dt, 4),
        "deterministic_eval": dict(det),
        **_peak_memory_mb(),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _gatv2_local_limited_probe(master, data, device):
    """Measure the largest feasible local GATv2 C4 batch when 8x does not fit.

    Registered effective batch remains 8; the batch-8 case is reported missing
    and must be completed in the server GPU0 preflight.
    """
    res = _train_effective_batch_probe(master, data, "gatv2", "C4", device, 8, 7)
    res.update({
        "limited_local": True,
        "target_effective_batch_size": 8,
        "measured_ceiling_batch_size": res["n_train_graphs"],
        "missing_cases": ["gatv2_C4_train_batch8"],
        "reason": ("local GPU memory < 10 GiB cannot complete GATv2 C4 effective "
                   "batch 8 backward; measured feasible batch ceiling recorded"),
    })
    return res


def run_resource_probes(master, data, device, catch_errors=False, allow_local_limited=False):
    """Measure GATv2 C4 batch8 and ECC C4 8x1 accumulation train + eval batch8."""
    cases = {}
    low_mem = False
    if torch.cuda.is_available():
        low_mem = torch.cuda.get_device_properties(0).total_memory < 10 * 1024 ** 3

    def gatv2_train_fn():
        if low_mem:
            if allow_local_limited:
                return _gatv2_local_limited_probe(master, data, device)
            raise RuntimeError("GPU memory < 10 GiB: GATv2 C4 effective batch 8 "
                               "requires the server GPU0 preflight (local limited mode not enabled)")
        return _train_effective_batch_probe(master, data, "gatv2", "C4", device, 8, 8)

    specs = [
        ("gatv2_C4_train_batch8", gatv2_train_fn),
        ("ecc_mpnn_C4_train_accum8x1",
         lambda: _train_effective_batch_probe(master, data, "ecc_mpnn", "C4", device, 1, 8)),
        ("gatv2_C4_eval_batch8",
         lambda: _eval_batch8_probe(master, data, "gatv2", "C4", device, 8)),
        ("ecc_mpnn_C4_eval_batch8",
         lambda: _eval_batch8_probe(master, data, "ecc_mpnn", "C4", device, 8)),
    ]
    for name, fn in specs:
        try:
            cases[name] = fn()
        except Exception as exc:  # noqa: BLE001
            if not catch_errors:
                raise
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            cases[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                           **_peak_memory_mb()}
    limited = any(v.get("limited_local") is True for v in cases.values())
    return {
        "schema": "r2-round4-effective-batch-resource-probe-v1",
        "device": str(device),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
        if torch.cuda.is_available() else None,
        "local_limited": limited,
        "missing_for_server_gpu0_preflight": ["gatv2_C4_train_batch8"] if limited else [],
        "cases": cases,
        "ok": all(v.get("ok") is True for v in cases.values()),
    }


def _check(checks, name, fn):
    try:
        checks[name] = {"ok": True, "detail": fn()}
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return checks[name]["ok"]


def _sample_batch(data, role: str, device):
    """Return one sample batch and identity; role is explicit and recorded."""
    if role == "train":
        ds = data.train().dataset
    elif role == "val_design":
        ds = data.val_slices()["val_design"].dataset
    else:
        raise ValueError(f"unsupported preflight sample role: {role!r}")
    batch = data_mod.R2Data.batch(ds, [0], device=device)[0]
    return batch, {"sample_role": role, "sample_id": str(ds.sample_ids[0]),
                   "n_graphs": 1}


def _model_fb_check(master, data, device, role="train"):
    if role != "train":
        raise RuntimeError("preflight backward/optimizer checks require train samples only")
    out = {}
    if device == "cpu":
        torch.set_num_threads(1)
    batch, info = _sample_batch(data, "train", device)
    for model in cfg_mod.MODELS:
        r = cfg_mod.resolve(master, model, "C1")
        m = cfg_mod.build_model(model, r).to(device)
        m.train()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        pd, pf = m(batch)
        if not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
            raise RuntimeError(f"{model} non-finite forward")
        loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
               ((pf - batch["beam_element"].y_force) ** 2).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"{model} non-finite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"{model} non-finite/missing grad")
        gnorm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0))
        if not math.isfinite(gnorm):
            raise RuntimeError(f"{model} non-finite grad norm")
        opt.step()
        out[model] = {"loss": float(loss.detach()),
                      "params": cfg_mod.parameter_count(m),
                      "grad_finite": True, "optimizer_step": True,
                      "grad_norm": gnorm}
        del m, opt
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
    del batch
    return {"sample_role": info["sample_role"], "sample_id": info["sample_id"],
            "n_graphs": info["n_graphs"], "device": str(device),
            "optimizer_updated": True, "models": out}


def _reload_check(master, data, devices):
    results = {}
    batch_cpu, info = _sample_batch(data, "val_design", "cpu")
    for model in cfg_mod.MODELS:
        r = cfg_mod.resolve(master, model, "C1")
        m = cfg_mod.build_model(model, r)
        state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        tmp = Path(tempfile.mkdtemp(prefix="r4_preflight_ckpt_"))
        ck = tmp / "best.pt"
        torch.save({"model_state": state,
                    "identity": {"model": model, "config_id": "C1",
                                 "preflight": True},
                    "epoch": 0, "best_val": 0.0}, ck)

        def factory(_r=r, _model=model):
            return cfg_mod.build_model(_model, _r)

        def loader(_ck=ck):
            return torch.load(_ck, map_location="cpu", weights_only=False)["model_state"]
        devres = {}
        for dev in devices:
            if str(dev).startswith("cuda") and not torch.cuda.is_available():
                continue
            chk = reload_check.check_device(factory, loader, batch_cpu, dev, rounds=2)
            if not chk["passed"]:
                raise RuntimeError(f"{model} preflight reload mismatch on {dev}")
            if not chk.get("deterministic_algorithms") or chk.get("warn_only"):
                raise RuntimeError(f"{model} deterministic eval not enabled on {dev}")
            if str(dev).startswith("cuda") and chk.get("cublas_workspace_config") != ":4096:8":
                raise RuntimeError(f"{model} missing CUBLAS deterministic env on GPU")
            devres[str(dev)] = {
                "passed": chk["passed"],
                "deterministic_algorithms": chk.get("deterministic_algorithms"),
                "warn_only": chk.get("warn_only"),
                "cublas_workspace_config": chk.get("cublas_workspace_config"),
                "cudnn_deterministic": chk.get("cudnn_deterministic"),
                "cudnn_benchmark": chk.get("cudnn_benchmark"),
                "max_abs_diff_disp": chk["outputs"]["disp"]["reload"]["max_abs_diff"],
                "max_abs_diff_force": chk["outputs"]["force"]["reload"]["max_abs_diff"],
                "finite_outputs": chk.get("finite_outputs"),
                "reload_state_equal": chk.get("reload_state_equal"),
                "state_check_before_after": chk.get("state_check_before_after"),
            }
        shutil.rmtree(tmp, ignore_errors=True)
        results[model] = devres
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"sample_role": info["sample_role"], "sample_id": info["sample_id"],
            "n_graphs": info["n_graphs"], "models": results}


def _search_expected_tasks(master):
    return {t["task_id"]: t for t in make_tasks.search_tasks(master)}


def _compare_task_dict(actual, expected, label, problems):
    for k, v in expected.items():
        if actual.get(k) != v:
            problems.append(f"{label} {k} mismatch: {actual.get(k)!r} != {v!r}")
    extra = set(actual) - set(expected)
    if extra:
        problems.append(f"{label} unexpected keys {sorted(extra)}")


def _validate_tasks(master, task_dir, batch):
    task_dir = Path(task_dir)
    if not task_dir.is_dir():
        raise RuntimeError(f"task dir missing: {task_dir}")
    if not batch or not Path(batch).is_file():
        raise RuntimeError(f"batch missing: {batch}")
    bobj = paths.read_json(Path(batch))
    if bobj.get("stage") != "search":
        raise RuntimeError("_validate_tasks expects search batch")
    expected = _search_expected_tasks(master)
    tasks = bobj.get("tasks", [])
    if len(tasks) != 24 or len(expected) != 24:
        raise RuntimeError(f"search batch must contain exactly 24 tasks, got {len(tasks)}")
    ids = [t.get("task_id") for t in tasks]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise RuntimeError("search batch task IDs differ from expected 24-task matrix")
    problems = []
    for t in tasks:
        tid = t["task_id"]
        _compare_task_dict(t, expected[tid], f"batch task {tid}", problems)
        p = task_dir / f"{tid}.json"
        if not p.is_file():
            problems.append(f"missing task file {p}")
            continue
        ft = paths.read_json(p)
        _compare_task_dict(ft, expected[tid], f"task file {tid}", problems)
    if problems:
        raise RuntimeError("; ".join(problems[:5]))
    return {"stage": "search", "n_tasks": len(tasks), "task_ids": sorted(ids),
            "batch_id": bobj.get("batch_id")}


def _fb_detail_problems(detail, label, expect_cuda):
    probs = []
    if not isinstance(detail, dict):
        return [f"{label} detail missing"]
    if detail.get("sample_role") != "train":
        probs.append(f"{label} sample_role must be train")
    if not detail.get("sample_id"):
        probs.append(f"{label} sample_id missing")
    if detail.get("optimizer_updated") is not True:
        probs.append(f"{label} optimizer_updated missing")
    dev = str(detail.get("device", ""))
    if expect_cuda and not dev.startswith("cuda"):
        probs.append(f"{label} device not cuda")
    if not expect_cuda and dev != "cpu":
        probs.append(f"{label} device not cpu")
    models = detail.get("models")
    if not isinstance(models, dict) or set(models) != set(cfg_mod.MODELS):
        probs.append(f"{label} models missing")
        return probs
    for m in cfg_mod.MODELS:
        v = models.get(m)
        if not isinstance(v, dict):
            probs.append(f"{label}/{m} detail missing")
            continue
        if v.get("grad_finite") is not True or v.get("optimizer_step") is not True:
            probs.append(f"{label}/{m} grad/optimizer detail invalid")
        if not (isinstance(v.get("loss"), (int, float))
                and math.isfinite(float(v["loss"]))):
            probs.append(f"{label}/{m} loss non-finite")
        if not (isinstance(v.get("params"), int) and int(v["params"]) > 0):
            probs.append(f"{label}/{m} params invalid")
    return probs


def _reload_detail_problems(detail):
    probs = []
    if not isinstance(detail, dict):
        return ["reload detail missing"]
    if detail.get("sample_role") != "val_design":
        probs.append("reload sample_role must be val_design")
    if not detail.get("sample_id"):
        probs.append("reload sample_id missing")
    models = detail.get("models")
    if not isinstance(models, dict) or set(models) != set(cfg_mod.MODELS):
        return probs + ["reload models missing"]
    for m in cfg_mod.MODELS:
        dv = models.get(m)
        if not isinstance(dv, dict):
            probs.append(f"reload/{m} missing")
            continue
        for dev in ("cpu", "cuda:0"):
            r = dv.get(dev)
            if not isinstance(r, dict):
                probs.append(f"reload/{m}/{dev} missing")
                continue
            if r.get("passed") is not True or r.get("deterministic_algorithms") is not True \
                    or r.get("warn_only") is not False:
                probs.append(f"reload/{m}/{dev} passed/deterministic flags invalid")
            for k in ("max_abs_diff_disp", "max_abs_diff_force"):
                v = r.get(k)
                if not (isinstance(v, (int, float)) and math.isfinite(float(v))
                        and float(v) >= 0.0):
                    probs.append(f"reload/{m}/{dev} {k} non-finite")
            if r.get("finite_outputs") is not True or r.get("reload_state_equal") is not True \
                    or r.get("state_check_before_after") is not True:
                probs.append(f"reload/{m}/{dev} state/finite flags invalid")
            if dev == "cuda:0" and r.get("cublas_workspace_config") != ":4096:8":
                probs.append(f"reload/{m}/{dev} CUBLAS config invalid")
    return probs


def _resource_detail_problems(detail, allow_limited=False):
    probs = []
    if not isinstance(detail, dict):
        return ["resource probe detail missing"]
    cases = detail.get("cases")
    if not isinstance(cases, dict):
        return ["resource probe cases missing"]
    if detail.get("local_limited") is True and not allow_limited:
        probs.append("local-limited resource probe cannot validate a launch receipt")
    train_specs = (("gatv2_C4_train_batch8", "gatv2", 8, 1),
                   ("ecc_mpnn_C4_train_accum8x1", "ecc_mpnn", 1, 8))
    eval_specs = (("gatv2_C4_eval_batch8", "gatv2"),
                  ("ecc_mpnn_C4_eval_batch8", "ecc_mpnn"))
    for name, model, micro, steps in train_specs:
        c = cases.get(name)
        if not isinstance(c, dict):
            probs.append(f"{name} missing")
            continue
        if c.get("ok") is not True or c.get("model") != model or c.get("config_id") != "C4":
            probs.append(f"{name} identity/ok invalid")
        if c.get("sample_role") != "train" or c.get("optimizer_updated") is not True                 or c.get("grad_finite") is not True or c.get("loss_finite") is not True:
            probs.append(f"{name} train-only update flags invalid")
        if c.get("limited_local") is True:
            if not (allow_limited and name == "gatv2_C4_train_batch8"):
                probs.append(f"{name} limited local case not allowed")
                continue
            ceil = c.get("measured_ceiling_batch_size")
            if int(c.get("target_effective_batch_size", -1)) != 8 or not isinstance(ceil, int)                     or ceil <= 0 or ceil >= 8:
                probs.append(f"{name} limited local ceiling invalid")
            if int(c.get("n_train_graphs", -1)) != ceil or int(c.get("effective_batch_size", -1)) != ceil:
                probs.append(f"{name} limited local measured graph count invalid")
            if int(c.get("micro_batch_size", -1)) != micro or int(c.get("micro_steps", -1)) != 1:
                probs.append(f"{name} limited local micro-batch plan invalid")
            gp = c.get("graphs_per_micro_batch")
            if not isinstance(gp, list) or gp != [ceil]:
                probs.append(f"{name} limited local graphs_per_micro_batch invalid")
            if c.get("missing_cases") != ["gatv2_C4_train_batch8"]:
                probs.append(f"{name} limited local missing_cases invalid")
        else:
            if int(c.get("n_train_graphs", -1)) != 8 or int(c.get("effective_batch_size", -1)) != 8:
                probs.append(f"{name} effective batch/graph count invalid")
            if int(c.get("micro_batch_size", -1)) != micro or int(c.get("micro_steps", -1)) != steps:
                probs.append(f"{name} micro-batch plan invalid")
            gp = c.get("graphs_per_micro_batch")
            if not isinstance(gp, list) or len(gp) != steps or sum(gp) != 8                 or any(int(x) != micro for x in gp):
                probs.append(f"{name} graphs_per_micro_batch invalid")
        want_ids = c.get("measured_ceiling_batch_size") if c.get("limited_local") is True else 8
        if len(c.get("sample_ids", [])) != want_ids or len(set(c.get("sample_ids", []))) != want_ids:
            probs.append(f"{name} sample IDs invalid")
        for k in ("loss", "grad_norm", "step_sec"):
            v = c.get(k)
            if not (isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0):
                probs.append(f"{name} {k} non-finite")
        pk = c.get("torch_cuda_peak_allocated_mb")
        if not (isinstance(pk, (int, float)) and math.isfinite(float(pk)) and float(pk) > 0):
            probs.append(f"{name} peak memory missing")
    for name, model in eval_specs:
        c = cases.get(name)
        if not isinstance(c, dict):
            probs.append(f"{name} missing")
            continue
        if c.get("ok") is not True or c.get("model") != model or c.get("config_id") != "C4":
            probs.append(f"{name} identity/ok invalid")
        if c.get("sample_role") != "val_design" or c.get("read_only") is not True                 or c.get("state_unchanged") is not True or c.get("grad_disabled") is not True:
            probs.append(f"{name} read-only/state flags invalid")
        if int(c.get("n_graphs", -1)) != 8 or len(c.get("sample_ids", [])) != 8:
            probs.append(f"{name} graph count invalid")
        det = c.get("deterministic_eval")
        if not isinstance(det, dict) or det.get("deterministic_algorithms") is not True                 or det.get("warn_only") is not False:
            probs.append(f"{name} deterministic eval flags invalid")
        for k in ("eval_sec", "selection_metric"):
            v = c.get(k)
            if not (isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0):
                probs.append(f"{name} {k} non-finite")
        pk = c.get("torch_cuda_peak_allocated_mb")
        if not (isinstance(pk, (int, float)) and math.isfinite(float(pk)) and float(pk) > 0):
            probs.append(f"{name} peak memory missing")
    return probs


def _preflight_record(args, checks):
    ok = all(v["ok"] for v in checks.values())
    return {
        "schema": "r2-round4-preflight-receipt-v1",
        "result": "PASS" if ok else "FAIL", "server_mode": bool(args.server),
        "preflight_id": uuid.uuid4().hex, "host": socket.gethostname(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checks": checks, "task_ids": args._task_ids,
        "batch_sha256": paths.sha256_file(Path(args.batch)) if args.batch and Path(args.batch).is_file() else None,
        "sync_manifest_sha256": paths.sha256_file(Path(args.sync_manifest)) if args.sync_manifest and Path(args.sync_manifest).is_file() else None,
        "code_sha256": paths.code_identity(),
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "physical_gpu": os.environ.get("R2_PHYSICAL_GPU"),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checked_scope": {"gpu_forward_backward": bool(args.server and torch.cuda.is_available()),
                          "gpu_index": os.environ.get("R2_PHYSICAL_GPU"),
                          "cpu_forward_backward": True,
                          "reload_devices": ["cpu", "cuda:0"],
                          "backward_sample_role": "train",
                          "reload_sample_role": "val_design"},
        "local_limited_resource": bool(
            checks.get("effective_batch_resources_gpu", {}).get("detail", {}).get("local_limited") is True),
    }


def _validate_seed_batch(args, master, bobj, rec):
    problems = []
    origin = Path(args.origin_batch) if args.origin_batch else None
    if not origin or not origin.is_file():
        return ["seed batch requires origin search batch"]
    if paths.sha256_file(origin) != rec.get("batch_sha256"):
        problems.append("origin search batch SHA mismatch")
    try:
        origin_obj = paths.read_json(origin)
        if origin_obj.get("stage") != "search" or len(origin_obj.get("tasks", [])) != 24:
            problems.append("origin batch is not the full 24-task search batch")
        else:
            expected_search = _search_expected_tasks(master)
            if {t.get("task_id") for t in origin_obj["tasks"]} != set(expected_search):
                problems.append("origin search task IDs mismatch")
            if set(rec.get("task_ids", [])) != set(expected_search) \
                    or len(rec.get("task_ids", [])) != 24:
                problems.append("receipt search task_ids not full 24-task matrix")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"origin search batch load failed: {exc}")
    if not args.selection_dir or not Path(args.selection_dir).is_dir():
        problems.append("seed batch requires selection dir")
        return problems
    if not args.runs_root or not Path(args.runs_root).is_dir():
        problems.append("seed batch requires caller runs-root")
        return problems
    selected = {}
    sel_shas = {}
    for model in cfg_mod.MODELS:
        sp = Path(args.selection_dir) / f"{model}.json"
        if not sp.is_file():
            problems.append(f"missing selection for {model}")
            continue
        try:
            info = select_mod.validate_selection(
                sp, master, model, Path(args.runs_root), allow_fixture=False)
            selected[model] = info["selected_config_id"]
            sel_shas[model] = paths.sha256_file(sp)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"selection validation failed {model}: {exc}")
    if set(selected) != set(cfg_mod.MODELS):
        return problems
    expected_tasks = {}
    counter = 0
    for model in cfg_mod.MODELS:
        cid = selected[model]
        r = cfg_mod.resolve(master, model, cid)
        for seed in paths.SEED_SEEDS:
            tid = f"r2_seed_{model}_{cid}_s{seed}"
            expected_tasks[tid] = {
                "schema": "r2-round4-task-v1", "task_id": tid,
                "batch_id": bobj.get("batch_id"), "stage": "seed",
                "model": model, "config_id": cid,
                "config_sha256": cfg_mod.config_hash(r),
                "seed": int(seed), "physical_gpu": counter % 7,
                "worker_type": "gpu", "queue_order": counter // 7,
                "depends_on_selection_sha256": sel_shas[model],
            }
            counter += 1
    tasks = bobj.get("tasks", [])
    if len(tasks) != 12 or {t.get("task_id") for t in tasks} != set(expected_tasks):
        problems.append("seed batch must contain exactly 12 tasks (6 models x 2 seeds)")
    else:
        task_dir = Path(args.task_dir) if args.task_dir else None
        for t in tasks:
            tid = t["task_id"]
            _compare_task_dict(t, expected_tasks[tid], f"seed batch task {tid}", problems)
            if task_dir is not None:
                p = task_dir / f"{tid}.json"
                if not p.is_file():
                    problems.append(f"missing seed task file {p}")
                else:
                    _compare_task_dict(paths.read_json(p), expected_tasks[tid],
                                       f"seed task file {tid}", problems)
    if args.task_file:
        tp = Path(args.task_file)
        if not tp.is_file():
            problems.append("task file missing")
        else:
            t = paths.read_json(tp)
            tid = t.get("task_id")
            if tid not in expected_tasks:
                problems.append(f"seed task {tid} not in expected 12-task batch")
            else:
                _compare_task_dict(t, expected_tasks[tid], f"task file {tid}", problems)
                if tp.name != f"{tid}.json":
                    problems.append("task file name mismatch")
                if args.task_dir and tp.resolve().parent != Path(args.task_dir).resolve():
                    problems.append("task file outside task dir")
                if args.physical_gpu is not None and \
                        int(args.physical_gpu) != int(t.get("physical_gpu", -1)):
                    problems.append("task GPU mismatch")
    return problems


def _validate_receipt(args, master):
    rec = paths.read_json(Path(args.receipt))
    problems = []
    if rec.get("result") != "PASS" or not rec.get("server_mode"):
        problems.append("not server PASS")
    if rec.get("host") != socket.gethostname():
        problems.append("host mismatch")
    if rec.get("code_sha256") != paths.code_identity():
        problems.append("code changed since preflight")
    scope = rec.get("checked_scope", {})
    if str(scope.get("gpu_index")) != "0" or scope.get("physical_gpu") == "1":
        problems.append("receipt not produced on physical GPU0")
    if scope.get("cpu_forward_backward") is not True \
            or scope.get("gpu_forward_backward") is not True \
            or scope.get("backward_sample_role") != "train" \
            or scope.get("reload_sample_role") != "val_design" \
            or set(scope.get("reload_devices", [])) != {"cpu", "cuda:0"}:
        problems.append("receipt checked_scope incomplete/not covering CPU+GPU0")
    if rec.get("physical_gpu") != "0":
        problems.append("receipt physical_gpu not 0")
    vis = str(rec.get("visible_devices", ""))
    if {x for x in vis.split(",") if x} != {"0"}:
        problems.append("receipt not produced with only visible GPU0")
    expected_data = {k: paths.EXPECTED[k] for k in (
        "dataset_manifest_sha256", "t3_stats_sha256",
        "loader_sha256", "data_spec_sha256")}
    if rec.get("data_identity") != expected_data:
        problems.append("receipt data_identity missing/incomplete/mismatch")
    checks = rec.get("checks", {})
    missing = sorted(set(REQUIRED_CHECKS) - set(checks))
    if missing:
        problems.append(f"receipt missing required checks: {missing}")
    if not all(checks.get(k, {}).get("ok") is True for k in REQUIRED_CHECKS):
        problems.append("receipt has missing/failed required checks")
    if checks.get("deeponet_forward", {}).get("detail", {}).get("device") == "cuda:0":
        pass
    probs_fb = _fb_detail_problems(
        checks.get("forward_backward_cpu", {}).get("detail"),
        "forward_backward_cpu", False)
    probs_fb += _fb_detail_problems(
        checks.get("forward_backward_gpu", {}).get("detail"),
        "forward_backward_gpu", True)
    probs_fb += _reload_detail_problems(
        checks.get("reload_cpu_gpu", {}).get("detail"))
    allow_limited = bool(rec.get("local_limited_resource") is True)
    if bool(rec.get("local_limited_resource")) != bool(
            checks.get("effective_batch_resources_gpu", {}).get("detail", {}).get("local_limited") is True):
        problems.append("local_limited_resource flag inconsistent with resource detail")
    probs_fb += _resource_detail_problems(
        checks.get("effective_batch_resources_gpu", {}).get("detail"),
        allow_limited=allow_limited)
    problems.extend(probs_fb)
    if not (args.sync_manifest and Path(args.sync_manifest).is_file()):
        problems.append("sync manifest missing")
    elif paths.sha256_file(Path(args.sync_manifest)) != rec.get("sync_manifest_sha256"):
        problems.append("sync manifest changed since preflight")
    if not args.batch or not Path(args.batch).is_file():
        problems.append("batch missing")
        return {"schema": "r2-round4-preflight-validation-v1",
                "result": "FAIL", "problems": problems}
    bobj = paths.read_json(Path(args.batch))
    stage = bobj.get("stage")
    tasks = bobj.get("tasks", [])
    if not tasks:
        problems.append("empty batch")
    if stage == "search":
        if paths.sha256_file(Path(args.batch)) != rec.get("batch_sha256"):
            problems.append("search batch SHA mismatch")
        expected = _search_expected_tasks(master)
        if len(tasks) != 24 or {t.get("task_id") for t in tasks} != set(expected):
            problems.append("search batch must be exact 24-task matrix")
        else:
            for t in tasks:
                _compare_task_dict(t, expected[t["task_id"]],
                                   f"search batch task {t['task_id']}", problems)
        if set(rec.get("task_ids", [])) != set(expected) or len(rec.get("task_ids", [])) != 24:
            problems.append("receipt task_ids not exact 24-task matrix")
        task_dir = Path(args.task_dir) if args.task_dir else None
        if task_dir is None or not task_dir.is_dir():
            problems.append("task dir missing")
        else:
            for tid in expected:
                p = task_dir / f"{tid}.json"
                if not p.is_file():
                    problems.append(f"missing task file {p}")
                else:
                    _compare_task_dict(paths.read_json(p), expected[tid],
                                       f"task file {tid}", problems)
        if args.task_file:
            tp = Path(args.task_file)
            if not tp.is_file():
                problems.append("task file missing")
            else:
                t = paths.read_json(tp)
                tid = t.get("task_id")
                if tid not in expected or tid not in rec.get("task_ids", []):
                    problems.append(f"task {tid} not in search batch/receipt")
                else:
                    _compare_task_dict(t, expected[tid], f"task {tid}", problems)
                    if tp.name != f"{tid}.json":
                        problems.append("task file name mismatch")
                    if task_dir and tp.resolve().parent != task_dir.resolve():
                        problems.append("task file outside task dir")
                    if args.physical_gpu is not None and \
                            int(args.physical_gpu) != int(t.get("physical_gpu", -1)):
                        problems.append("task GPU mismatch")
    elif stage == "seed":
        problems.extend(_validate_seed_batch(args, master, bobj, rec))
    else:
        problems.append("unknown batch stage")
    return {"schema": "r2-round4-preflight-validation-v1",
            "result": "PASS" if not problems else "FAIL", "problems": problems}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--task-dir", default="remote_jobs/r2_round4/tasks")
    ap.add_argument("--batch", default="remote_jobs/r2_round4/batch_search.json")
    ap.add_argument("--sync-manifest", default="remote_jobs/r2_round4/sync_manifest.json")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--validate-receipt", default=None)
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--task-file", default=None)
    ap.add_argument("--physical-gpu", default=None)
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--origin-batch", default=None)
    args = ap.parse_args(argv)
    args._task_ids = []
    master = cfg_mod.load_master(args.config)
    if args.validate_receipt or args.receipt:
        args.receipt = args.validate_receipt or args.receipt
        res = _validate_receipt(args, master)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res["result"] == "PASS" else 2
    checks = {}
    _check(checks, "frozen_identities", paths.check_frozen_identities)
    _check(checks, "release_identity", lambda: paths.check_release_identity(args.processed_root))
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    _check(checks, "stats_against_splits", data.verify_stats_against_splits)
    for role in ("train", "val_design", "val_load", "val_joint"):
        _check(checks, f"ownership_{role}", lambda r=role: data.verify_split_ownership(r))
    _check(checks, "config_matrix", lambda: {
        "n": len(cfg_mod.matrix(master)),
        "unique": len({r["config_sha256"] for r in cfg_mod.matrix(master)})})
    _check(checks, "formal_config_probe", lambda: cfg_mod.validate_formal_config(master))
    def graph_conversion_check():
        b, _ = data_mod.R2Data.batch(data.train().dataset, [0], device="cpu")
        info = graph_mod.convert_batch(b, need_edge_attr=True)
        sha = graph_mod.single_graph_edge_sha256(b)
        if sha != graph_mod.EXPECTED_SINGLE_EDGE_SHA256:
            raise RuntimeError("single graph edge hash mismatch")
        expected = dict(zip(graph_mod.ROLE_NAMES, graph_mod.EXPECTED_PER_GRAPH_COUNTS))
        if info["role_counts"] != expected or len(info["beam_i"]) != 3477:
            raise RuntimeError("homogeneous graph role/beam conversion mismatch")
        return {"geometry_sha256": paths.GEOMETRY_SHA256,
                "role_counts": info["role_counts"],
                "edge_index_sha256": sha,
                "ecc_edge_feature_dims": int(info["edge_attr"].shape[1])}
    _check(checks, "geometry_cache", graph_conversion_check)
    _check(checks, "model_params", lambda: {
        f"{m}/{c}": cfg_mod.parameter_stats(
            cfg_mod.build_model(m, cfg_mod.resolve(master, m, c)))
        for m in cfg_mod.MODELS for c in paths.CONFIG_IDS})
    _check(checks, "forward_backward_cpu",
           lambda: _model_fb_check(master, data, "cpu", role="train"))
    if args.server:
        def _gpu_fb():
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("need exactly one visible CUDA GPU")
            if os.environ.get("R2_PHYSICAL_GPU") != "0" or \
                    os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
                raise RuntimeError("server preflight requires visible/physical GPU0 only")
            return _model_fb_check(master, data, "cuda:0", role="train")
        _check(checks, "forward_backward_gpu", _gpu_fb)
        _check(checks, "reload_cpu_gpu", lambda: _reload_check(master, data, ("cpu", "cuda:0")))
        def server_gpu():
            free = torch.cuda.mem_get_info(0)[0] / 1024 ** 3
            if free < 2.0:
                raise RuntimeError(f"GPU free low: {free:.2f}")
            return {"physical_gpu": 0, "visible_devices": "0",
                    "device_name": torch.cuda.get_device_name(0),
                    "free_gib": round(float(free), 2)}
        _check(checks, "server_gpu_mapping", server_gpu)
        _check(checks, "effective_batch_resources_gpu",
               lambda: run_resource_probes(
                   master, data, "cuda:0",
                   allow_local_limited=os.environ.get("R2_LOCAL_LIMITED_RESOURCE") == "1"))
    else:
        _check(checks, "forward_backward_gpu", lambda: {"skipped": "non-server preflight"})
        _check(checks, "reload_cpu_gpu", lambda: _reload_check(master, data, ("cpu",)))
        _check(checks, "server_gpu_mapping", lambda: {"skipped": "non-server preflight"})
        _check(checks, "effective_batch_resources_gpu", lambda: {"skipped": "non-server preflight"})

    def versions():
        out = {"python": sys.version.split()[0], "torch": torch.__version__,
               "torch_cuda": torch.version.cuda, "cuda_available": torch.cuda.is_available()}
        try:
            import torch_geometric
            out["torch_geometric"] = torch_geometric.__version__
        except Exception as exc:  # noqa: BLE001
            out["torch_geometric"] = f"unavailable: {exc}"
        import numpy
        out["numpy"] = numpy.__version__
        return out
    _check(checks, "environment_versions", versions)

    def task_package():
        info = _validate_tasks(master, Path(args.task_dir), args.batch)
        args._task_ids = info["task_ids"]
        return info
    _check(checks, "task_package", task_package)
    _check(checks, "data_subset_123", _data_subset_check)

    def disk():
        u = shutil.disk_usage(paths.MODEL_ROOT)
        return {"free_gib": round(u.free / 1024 ** 3, 2)}
    _check(checks, "disk", disk)
    rec = _preflight_record(args, checks)
    out = Path(args.json_out) if args.json_out else (
        paths.ROUND4_OUT / "preflight" /
        f"preflight_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}.json")
    if out.exists() and not args.replace:
        raise SystemExit(f"receipt exists: {out}")
    paths.write_json_atomic(out, rec)
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "json": str(out)}, ensure_ascii=False))
    return 0 if rec["result"] == "PASS" else 2


def _data_subset_check():
    from src.r2_round2 import verify_sync as r2_verify
    cands = [paths.MODEL_ROOT / "SUBSET_MANIFEST.json",
             paths.MODEL_ROOT / "remote_jobs/r2_baseline/SUBSET_MANIFEST.json",
             paths.MODEL_ROOT / "remote_jobs/r2_baseline/sync_manifest.json"]
    for p in cands:
        if p.is_file():
            man = paths.read_json(p)
            res, n = r2_verify._verify_data_subset(man, paths.MODEL_ROOT)
            if not res["ok"]:
                raise RuntimeError(f"data subset mismatch: {res['problems'][:3]}")
            if n != 123:
                raise RuntimeError(f"data subset count {n} != 123")
            return {"manifest": str(p), "n_files": n, "ok": True}
    raise RuntimeError("no subset manifest found for 123-file check")


if __name__ == "__main__":
    raise SystemExit(main())
