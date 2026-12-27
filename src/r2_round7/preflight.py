"""Round-6 preflight: CPU + physical GPU0 once, strict receipt binding.

Backward/optimizer preflight uses ONLY training samples. Validation samples
are used only for eval/no_grad reload checks.  Frozen selections are
re-validated from real runs when validating seed receipts.  Receipt
validation re-checks per-config HGT initialization/global parameters and the
GPU0 construction RNG isolation/dropout-stream detail, not only top-level ok.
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

import numpy as np
import torch
import torch.nn.functional as F
from unittest.mock import patch

from . import config as cfg_mod
from . import graph as graph_mod
from . import geometry as geom_mod
from . import init_reference as init_ref_mod
from . import make_tasks
from . import paths
from . import reload_check
from . import models as model_mod
from . import training as training_mod
from . import make_seed_tasks as seed_tasks_mod
from . import select as select_mod
from src.r2_baseline import data as data_mod


REQUIRED_CHECKS = (
    "frozen_identities", "release_identity", "stats_against_splits",
    "ownership_train", "ownership_val_design", "ownership_val_load",
    "ownership_val_joint", "config_matrix", "formal_config_probe",
    "geometry_cache", "graph_relation_reference", "regional_geometry_reference",
    "regional_init_isolation",
    "model_params", "forward_backward_cpu", "forward_backward_gpu",
    "reload_cpu_gpu", "environment_versions", "task_package",
    "data_subset_123", "server_gpu_mapping", "disk",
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
    model = cfg_mod.build_model(model_name, resolved, init_seed=20261117).to(device)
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
    named_params = list(model.named_parameters())
    params = [p for _, p in named_params]
    none_names = sorted(n for n, p in named_params if p.grad is None)
    zero_names = sorted(n for n, p in named_params if p.grad is not None and
                        float(p.grad.abs().max()) == 0.0)
    exp_none, exp_zero = model_mod.structural_no_grad_names(model_name, int(resolved["layers"]))
    unexpected_none = sorted(set(none_names) - exp_none)
    unexpected_zero = sorted(set(zero_names) - exp_zero)
    missing_expected_none = sorted(exp_none - set(none_names))
    missing_expected_zero = sorted(exp_zero - set(zero_names))
    grad_params = [p for n, p in named_params if p.grad is not None]
    if not grad_params or not all(torch.isfinite(p.grad).all() for p in grad_params):
        raise RuntimeError(f"{model_name}/{cid} non-finite probe grad")
    if unexpected_none or unexpected_zero or missing_expected_none or missing_expected_zero:
        raise RuntimeError(f"{model_name}/{cid} unexpected grad coverage: "
                           f"none={unexpected_none} zero={unexpected_zero} "
                           f"missing_none={missing_expected_none} missing_zero={missing_expected_zero}")
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
    if not math.isfinite(gnorm):
        raise RuntimeError(f"{model_name}/{cid} non-finite probe grad norm")
    opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0
    state_by_id = {id(k): v for k, v in opt.state.items()}
    opt_covered = all(id(p) in state_by_id and "exp_avg" in state_by_id[id(p)]
                      and "exp_avg_sq" in state_by_id[id(p)] for p in grad_params)
    opt_group_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    all_in_groups = all(id(p) in opt_group_ids for p in params)
    if not opt_covered or not all_in_groups:
        raise RuntimeError(f"{model_name}/{cid} optimizer coverage incomplete")
    out = {
        "ok": True, "model": model_name, "config_id": cid, "device": str(device),
        "sample_role": "train",
        "sample_ids": [str(train_ds.sample_ids[i]) for i in chunk],
        "n_train_graphs": len(chunk), "effective_batch_size": len(chunk),
        "micro_batch_size": micro, "micro_steps": len(subchunks),
        "graphs_per_micro_batch": [len(s) for s in subchunks],
        "optimizer_updated": True, "optimizer_state_covered": bool(opt_covered),
        "all_params_in_optimizer_param_groups": bool(all_in_groups),
        "params_total": len(params), "params_with_grad": len(grad_params),
        "params_nonzero_grad": len(grad_params) - len(zero_names),
        "structural_none_observed": none_names, "structural_zero_observed": zero_names,
        "structural_none_expected": sorted(exp_none),
        "structural_zero_expected": sorted(exp_zero),
        "unexpected_none": unexpected_none, "unexpected_zero": unexpected_zero,
        "loss": float(loss_value),
        "loss_finite": bool(math.isfinite(loss_value)),
        "grad_norm": gnorm, "grad_finite": True,
        "step_sec": round(dt, 4),
        "step_sec_including_batching": round(dt, 4),
        "validation_updated": False,
        "alpha_after_step": model_mod.alpha_value(model),
        **_peak_memory_mb(),
    }
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _eval_batch8_probe(master, data, model_name, cid, device, batch_size=8):
    resolved = cfg_mod.resolve(master, model_name, cid)
    torch.manual_seed(20261117)
    model = cfg_mod.build_model(model_name, resolved, init_seed=20261117).to(device)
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


def run_resource_probes(master, data, device, catch_errors=False):
    """Measure C4 effective-batch train steps and eval batch8 for both models."""
    cases = {}
    specs = [
        (f"{m}_C4_train_effective_batch8",
         lambda m=m: _train_effective_batch_probe(master, data, m, "C4", device, 2, 8))
        for m in cfg_mod.MODELS
    ] + [
        (f"{m}_C4_eval_batch8",
         lambda m=m: _eval_batch8_probe(master, data, m, "C4", device, 8))
        for m in cfg_mod.MODELS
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
    failed = sorted(k for k, v in cases.items() if v.get("ok") is not True)
    return {
        "schema": "r2-round7-effective-batch-resource-probe-v1",
        "device": str(device),
        "torch": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
        if torch.cuda.is_available() else None,
        "local_limited": False,
        "missing_for_server_gpu0_preflight": failed,
        "cases": cases,
        "ok": not failed,
    }


def _graph_relation_preflight_check(data):
    b1 = data_mod.R2Data.batch(data.train().dataset, [0], device="cpu")[0]
    hom = graph_mod.build_homogeneous(b1)
    ed = graph_mod.build_hetero_edge_index_dict(b1)
    res = graph_mod.single_graph_reference_check(b1, hom, ed)
    with np.load(paths.PROCESSED / "T3/shared/T3_geometry.npz", allow_pickle=False) as z:
        nid2i = {int(n): i for i, n in enumerate(z["node_ids"])}
        bi = np.array([[nid2i[int(n)] for n in row] for row in z["beam_node_ids"]], dtype=np.int64)
    beam_ok = bool(torch.equal(hom["beam_i"], torch.tensor(bi[:, 0], dtype=torch.long)) and
                   torch.equal(hom["beam_j"], torch.tensor(bi[:, 1], dtype=torch.long)))
    if not beam_ok:
        raise RuntimeError("beam I/J endpoints differ from geometry order")
    return {**res, "beam_endpoints_match_geometry_IJ": beam_ok,
            "node_types": list(paths.NODE_TYPES),
            "no_edge_features_or_stiffness_sent_to_operator": True}


def _regional_geometry_preflight_check():
    st = geom_mod.static_geometry()
    # Equivalent anchor-column permutation check: simultaneous reorder of
    # anchors, region columns of all three matrices, and label indices.
    perm = torch.arange(paths.NUM_REGIONS - 1, -1, -1)
    anchors_p = st.anchors[perm]
    A_m_p, labels_p = geom_mod.nearest_one_hot(st.c, anchors_p)
    inv_perm = torch.empty_like(perm); inv_perm[perm] = torch.arange(perm.numel())
    labels_back = perm[labels_p]
    orig_labels = st.A_m.argmax(dim=1)
    perm_ok = bool(torch.equal(labels_back, orig_labels) and
                   torch.equal(A_m_p[:, inv_perm], st.A_m))
    types = {}
    for name, key, a in (("node", "mesh_node", st.A_m), ("beam", "beam_element", st.A_b),
                         ("plate", "plate_element", st.A_p)):
        types[name] = {
            "n": int(a.shape[0]),
            "ids_sha256": paths.TYPE_IDS_SHA[name],
            "matrix_sha256": geom_mod._sha_np(a.numpy(), "<f4"),
            "mass": [float(x) for x in a.sum(dim=0).tolist()],
            "multiple_regions": int(((a > 0).sum(dim=1) > 1).sum()),
        }
    return {
        "schema": "r2-round7-regional-geometry-reference-v1", "ok": True,
        "geometry_sha256": paths.GEOMETRY_SHA256,
        "algorithm": paths.GEOMETRY_ALGORITHM,
        "K": paths.NUM_REGIONS, "precision": "fp32",
        "mean": list(paths.GEOMETRY_MEAN), "scale": float(paths.GEOMETRY_SCALE),
        "normalized_coord_sha256": geom_mod._sha_np(st.c.numpy(), "<f4"),
        "labels_sha256": paths.LABELS_SHA256,
        "anchor_rows": [int(x) for x in paths.ANCHOR_ROWS],
        "anchor_ids": [int(x) for x in paths.ANCHOR_IDS],
        "types": types,
        "column_permutation_equivariant": perm_ok,
    }


def _rng_state_sha256(state):
    return hashlib.sha256(state.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _synthetic_hetero_batch(device):
    """Deterministic synthetic T3-shaped graph (random features, real topology)."""
    from torch_geometric.data import HeteroData
    g = HeteroData()
    gen = torch.Generator().manual_seed(20261223)
    for nt, n, dim in zip(paths.NODE_TYPES, paths.SINGLE_GRAPH_COUNTS, (15, 18, 9)):
        g[nt].x = torch.randn(int(n), int(dim), generator=gen)
        g[nt].batch = torch.zeros(int(n), dtype=torch.long)
    with np.load(paths.PROCESSED / "T3/shared/T3_geometry.npz", allow_pickle=False) as geo:
        for k, typ in ((0, "beam"), (2, "plate")):
            members = geo[typ + "_node_index"]
            u = torch.tensor(members.flatten(), dtype=torch.long)
            v = torch.arange(len(members)).repeat_interleave(members.shape[1])
            g[paths.EDGE_TYPES[k]].edge_index = torch.stack([u, v])
            g[paths.EDGE_TYPES[k + 1]].edge_index = torch.stack([v, u])
        g[paths.EDGE_TYPES[0]].edge_attr = torch.arange(2).repeat(
            len(geo["beam_node_index"])).view(-1, 1).float()
        g[paths.EDGE_TYPES[2]].edge_attr = torch.arange(4).repeat(
            len(geo["plate_node_index"])).view(-1, 1).float()
        g[paths.EDGE_TYPES[4]].edge_index = torch.tensor(
            geo["link_edge_index"], dtype=torch.long)
        raw_m = torch.zeros(len(geo["node_ids"]), 15, dtype=torch.float64)
        raw_m[:, :3] = torch.tensor(geo["node_xyz"], dtype=torch.float64)
        g["mesh_node"].raw_x = raw_m
        g["mesh_node"].raw_id = torch.tensor(geo["node_ids"], dtype=torch.long)
        g["beam_element"].raw_id = torch.tensor(geo["beam_ids"], dtype=torch.long)
        g["plate_element"].raw_id = torch.tensor(geo["plate_ids"], dtype=torch.long)
    return g.to(device)


def _cuda_seed_call_args(hook):
    return [int(call.args[0]) if call.args else None for call in hook.call_args_list]


EXPECTED_INIT_REFERENCE_CHECKS = (
    "r6_backbone_keys_shapes_dtype_values_equal",
    "r6_backbone_hash_equal",
    "r7_backbone_equals_r6",
    "same_machine_cpu_rebuild_equal",
    "cpu_model_vs_gpu_readback_equal",
    "v3_context_vs_independent_per_tensor_equal",
    "region_all_context_vs_independent_per_tensor_equal",
    "v3_context_keys_exact",
    "region_all_context_keys_exact",
    "common_context_equal_between_models",
    "unique_context_key_sets_exact",
    "gate_bias_minus_two",
    "alpha_zero_v3_absent_region_fixed",
    "full_state_hash_equal",
    "finite_values",
)


def _state_copy(state_dict):
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def _backbone_state(state_dict):
    return {k: v for k, v in state_dict.items() if not k.startswith("context.")}


def _local_context_state(state_dict):
    return {k[len("context."):]: v for k, v in state_dict.items() if k.startswith("context.")}


def _compare_states(observed, reference, label):
    if set(observed) != set(reference):
        return {"label": label, "kind": "keys",
                "missing": sorted(set(reference) - set(observed))[:8],
                "extra": sorted(set(observed) - set(reference))[:8]}
    for k in sorted(reference):
        x, y = observed[k], reference[k]
        if x.dtype != y.dtype or tuple(x.shape) != tuple(y.shape) or not torch.equal(x, y):
            return {"label": label, "kind": "tensor", "tensor": k,
                    "observed_sha256": init_ref_mod.tensor_sha256(x),
                    "reference_sha256": init_ref_mod.tensor_sha256(y),
                    "observed_dtype": str(x.dtype), "reference_dtype": str(y.dtype),
                    "observed_shape": list(x.shape), "reference_shape": list(y.shape)}
    return None


def _gate_bias_minus_two(context_state, width):
    b = context_state.get("gate.bias")
    return bool(b is not None and tuple(b.shape) == (int(width),) and
                torch.equal(b.detach().cpu(), torch.full_like(b.detach().cpu(), -2.0)))


def _tensor_maps_equal(observed_state, reference_state, label):
    obs_map = init_ref_mod.state_tensor_sha256_map(observed_state)
    ref_map = init_ref_mod.state_tensor_sha256_map(reference_state)
    if set(obs_map) != set(ref_map):
        return False, {"label": label, "kind": "keys",
                       "missing": sorted(set(ref_map) - set(obs_map))[:8],
                       "extra": sorted(set(obs_map) - set(ref_map))[:8]}
    for k in sorted(ref_map):
        if obs_map[k] != ref_map[k]:
            x, y = observed_state[k], reference_state[k]
            return False, {"label": label, "kind": "tensor", "tensor": k,
                           "observed_sha256": obs_map[k], "reference_sha256": ref_map[k],
                           "observed_dtype": str(x.dtype), "reference_dtype": str(y.dtype),
                           "observed_shape": list(x.shape), "reference_shape": list(y.shape)}
    return True, None


def _regional_init_isolation_preflight_check(master, device="cuda:0"):
    """GPU0 check: construction RNG isolation, paired dropout streams, and
    strict same-machine independent initial-state reference.

    The frozen Windows reference is reported separately; it is never a
    cross-platform byte-equality gate.  The launch gate is the independent
    same-machine CPU reference (frozen R6 backbone + standalone context module)
    plus CPU rebuild / GPU readback / per-tensor equality.
    """
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("regional init isolation check requires exactly one visible CUDA GPU")
    device = str(device)
    if not device.startswith("cuda"):
        raise RuntimeError("regional init isolation check requires GPU0 device")
    batch = _synthetic_hetero_batch(device)
    configs = {}
    all_ok = True
    problems = []
    observed_rows = {}
    reference_rows = {}
    windows_counts = {"backbone": 0, "v3_context": 0, "region_all_context": 0, "all": 0}
    independent_ok_seeds = 0
    overall_first_mismatch = None
    for cid in paths.CONFIG_IDS:
        r_v = cfg_mod.resolve(master, "v3", cid)
        r_r = cfg_mod.resolve(master, "region_all", cid)
        width = int(r_v["width"]); layers = int(r_v["layers"])
        per_seed = {}
        for seed in paths.SEEDS:
            gpu = {}
            for name, resolved in (("v3", r_v), ("region_all", r_r)):
                training_mod._seed(seed)
                cpu_before = torch.get_rng_state().clone()
                cuda_before = torch.cuda.get_rng_state().clone()
                with patch.object(torch.cuda, "manual_seed_all",
                                  wraps=torch.cuda.manual_seed_all) as hook:
                    net = cfg_mod.build_model(name, resolved, init_seed=seed).to(device)
                cpu_after = torch.get_rng_state().clone()
                cuda_after = torch.cuda.get_rng_state().clone()
                gpu[name] = {
                    "state": _state_copy(net.state_dict()),
                    "alpha": model_mod.alpha_value(net),
                    "cpu_preserved": bool(torch.equal(cpu_before, cpu_after)),
                    "cuda_preserved": bool(torch.equal(cuda_before, cuda_after)),
                    "cuda_seed_calls": _cuda_seed_call_args(hook),
                }
                del net
            # Same-machine CPU rebuild (twice per model) and CPU vs GPU readback.
            cpu_builds = {}
            for name, resolved in (("v3", r_v), ("region_all", r_r)):
                reps = []
                for _rep in range(2):
                    training_mod._seed(seed)
                    cb = torch.get_rng_state().clone()
                    gb = torch.cuda.get_rng_state().clone()
                    with patch.object(torch.cuda, "manual_seed_all",
                                      wraps=torch.cuda.manual_seed_all) as hook:
                        net = cfg_mod.build_model(name, resolved, init_seed=seed)
                    ce = torch.get_rng_state().clone()
                    ge = torch.cuda.get_rng_state().clone()
                    reps.append({
                        "state": _state_copy(net.state_dict()),
                        "alpha": model_mod.alpha_value(net),
                        "cpu_preserved": bool(torch.equal(cb, ce)),
                        "cuda_preserved": bool(torch.equal(gb, ge)),
                        "cuda_seed_calls": _cuda_seed_call_args(hook),
                    })
                    del net
                cpu_builds[name] = reps
            # Independent reference build (CPU-only, CUDA state/calls recorded).
            training_mod._seed(seed)
            r_cpu_before = torch.get_rng_state().clone()
            r_cuda_before = torch.cuda.get_rng_state().clone()
            with patch.object(torch.cuda, "manual_seed_all",
                              wraps=torch.cuda.manual_seed_all) as hook:
                ref_case = init_ref_mod.reference_case(master, cid, seed)
            ref_build = {
                "cpu_preserved": bool(torch.equal(r_cpu_before, torch.get_rng_state())),
                "cuda_preserved": bool(torch.equal(r_cuda_before, torch.cuda.get_rng_state())),
                "cuda_seed_calls": _cuda_seed_call_args(hook),
            }
            v3_state = gpu["v3"]["state"]
            ra_state = gpu["region_all"]["state"]
            v3_bb = _backbone_state(v3_state)
            ra_bb = _backbone_state(ra_state)
            v3_ctx = _local_context_state(v3_state)
            ra_ctx = _local_context_state(ra_state)
            ref_bb = ref_case["backbone_state"]
            ref_v3 = ref_case["v3_context_state"]
            ref_ra = ref_case["region_all_context_state"]
            m_v3_bb = _compare_states(v3_bb, ref_bb, "v3_backbone_vs_r6")
            m_ra_bb = _compare_states(ra_bb, ref_bb, "region_all_backbone_vs_r6")
            m_bb_cross = _compare_states(v3_bb, ra_bb, "v3_vs_region_all_backbone")
            m_v3_ctx = _compare_states(v3_ctx, ref_v3, "v3_context_vs_independent")
            m_ra_ctx = _compare_states(ra_ctx, ref_ra, "region_all_context_vs_independent")
            common_keys_ref = ref_case["common_context_keys"]
            m_common_v3 = _compare_states(
                {k: v3_ctx[k] for k in common_keys_ref if k in v3_ctx},
                {k: ref_v3[k] for k in common_keys_ref}, "v3_common_vs_independent")
            m_common_ra = _compare_states(
                {k: ra_ctx[k] for k in common_keys_ref if k in ra_ctx},
                {k: ref_v3[k] for k in common_keys_ref}, "region_all_common_vs_independent")
            cpu_mismatches = []
            for name in ("v3", "region_all"):
                reps = cpu_builds[name]
                m_rep = _compare_states(reps[0]["state"], reps[1]["state"],
                                        f"{name}_cpu_rebuild_pair")
                m_gpu = _compare_states(reps[0]["state"], gpu[name]["state"],
                                        f"{name}_cpu_vs_gpu_readback")
                if m_rep is not None:
                    cpu_mismatches.append(m_rep)
                if m_gpu is not None:
                    cpu_mismatches.append(m_gpu)
            v3_keys = sorted(v3_ctx)
            ra_keys = sorted(ra_ctx)
            v3_keys_ok = bool(v3_keys == ref_case["v3_context_keys"] == sorted(ref_v3))
            ra_keys_ok = bool(ra_keys == ref_case["region_all_context_keys"] == sorted(ref_ra))
            common_keys = sorted(set(v3_keys) & set(ra_keys))
            v3_only = sorted(set(v3_keys) - set(ra_keys))
            ra_only = sorted(set(ra_keys) - set(v3_keys))
            common_ok = bool(common_keys == common_keys_ref and
                             all(torch.equal(v3_ctx[k], ra_ctx[k]) for k in common_keys))
            unique_ok = bool(v3_only == ref_case["v3_only_context_keys"] and
                             ra_only == ref_case["region_all_only_context_keys"] and
                             ref_case["v3_only_context_keys"] == [] and
                             not any(k in ra_only for k in ("film_gamma.weight", "gate.bias",
                                                            "query_proj.weight")))
            gate_ok = bool(_gate_bias_minus_two(v3_ctx, width) and
                           _gate_bias_minus_two(ra_ctx, width) and
                           ref_case["gate_bias_minus_two"])
            alpha_ok = bool(gpu["v3"]["alpha"] is None and gpu["region_all"]["alpha"] == 0.0 and
                            cpu_builds["v3"][0]["alpha"] is None and
                            cpu_builds["region_all"][0]["alpha"] == 0.0 and
                            ref_case["v3_alpha"] is None and
                            ref_case["region_all_alpha"] == 0.0)
            finite_ok = bool(
                all(torch.isfinite(v).all() for v in list(v3_state.values()) + list(ra_state.values()) +
                    list(ref_bb.values()) + list(ref_v3.values()) + list(ref_ra.values())))
            obs_backbone_hash = init_ref_mod.state_sha256(v3_bb)
            obs_v3_ctx_hash = init_ref_mod.state_sha256(v3_ctx)
            obs_ra_ctx_hash = init_ref_mod.state_sha256(ra_ctx)
            obs_v3_full_hash = init_ref_mod.state_sha256(v3_state)
            obs_ra_full_hash = init_ref_mod.state_sha256(ra_state)
            full_equal = bool(
                obs_backbone_hash == ref_case["backbone_sha256"] and
                obs_v3_ctx_hash == ref_case["v3_context_local_sha256"] and
                obs_ra_ctx_hash == ref_case["region_all_context_local_sha256"] and
                obs_v3_full_hash == ref_case["v3_full_sha256"] and
                obs_ra_full_hash == ref_case["region_all_full_sha256"] and
                obs_backbone_hash == init_ref_mod.state_sha256(ra_bb))
            checks = {
                "r6_backbone_keys_shapes_dtype_values_equal": bool(m_v3_bb is None and m_ra_bb is None),
                "r6_backbone_hash_equal": bool(obs_backbone_hash == ref_case["backbone_sha256"]),
                "r7_backbone_equals_r6": bool(m_v3_bb is None and m_ra_bb is None and m_bb_cross is None),
                "same_machine_cpu_rebuild_equal": bool(all(
                    _compare_states(cpu_builds[n][0]["state"], cpu_builds[n][1]["state"],
                                    f"{n}_cpu_rebuild") is None for n in ("v3", "region_all"))),
                "cpu_model_vs_gpu_readback_equal": bool(all(
                    _compare_states(cpu_builds[n][0]["state"], gpu[n]["state"],
                                    f"{n}_cpu_vs_gpu") is None for n in ("v3", "region_all"))),
                "v3_context_vs_independent_per_tensor_equal": bool(m_v3_ctx is None and
                                                                   _compare_states({k: v3_ctx[k] for k in ref_v3 if k in v3_ctx}, ref_v3, "v3_ctx") is None),
                "region_all_context_vs_independent_per_tensor_equal": bool(m_ra_ctx is None and
                                                                           _compare_states({k: ra_ctx[k] for k in ref_ra if k in ra_ctx}, ref_ra, "ra_ctx") is None),
                "v3_context_keys_exact": v3_keys_ok,
                "region_all_context_keys_exact": ra_keys_ok,
                "common_context_equal_between_models": bool(common_ok and m_common_v3 is None and m_common_ra is None),
                "unique_context_key_sets_exact": unique_ok,
                "gate_bias_minus_two": gate_ok,
                "alpha_zero_v3_absent_region_fixed": alpha_ok,
                "full_state_hash_equal": full_equal,
                "finite_values": finite_ok,
            }
            mismatches = [m for m in (m_v3_bb, m_ra_bb, m_bb_cross, m_v3_ctx, m_ra_ctx,
                                      m_common_v3, m_common_ra, *cpu_mismatches) if m is not None]
            ref_internal_ok = bool(all(checks.values()) and v3_keys_ok and ra_keys_ok and
                                   unique_ok and gate_ok and alpha_ok and finite_ok)
            if ref_internal_ok:
                independent_ok_seeds += 1
            rng_ok = bool(
                gpu["v3"]["cpu_preserved"] and gpu["v3"]["cuda_preserved"] and
                gpu["region_all"]["cpu_preserved"] and gpu["region_all"]["cuda_preserved"] and
                not gpu["v3"]["cuda_seed_calls"] and not gpu["region_all"]["cuda_seed_calls"] and
                all(cpu_builds[n][r]["cpu_preserved"] and cpu_builds[n][r]["cuda_preserved"] and
                    not cpu_builds[n][r]["cuda_seed_calls"]
                    for n in ("v3", "region_all") for r in (0, 1)) and
                ref_build["cpu_preserved"] and ref_build["cuda_preserved"] and
                not ref_build["cuda_seed_calls"])
            seed_ok = bool(ref_internal_ok and rng_ok)
            w = paths.INITIAL_STATE_HASHES[f"{cid}_{seed}"]
            w_bb = bool(obs_backbone_hash == w["hgt"])
            w_v3 = bool(obs_v3_ctx_hash == w["context"])
            w_ra = bool(obs_ra_ctx_hash == w["context_with_load"])
            w_all = bool(w_bb and w_v3 and w_ra)
            windows_counts["backbone"] += int(w_bb)
            windows_counts["v3_context"] += int(w_v3)
            windows_counts["region_all_context"] += int(w_ra)
            windows_counts["all"] += int(w_all)
            row_key = f"{cid}_{seed}"
            observed_rows[row_key] = {
                "hgt": obs_backbone_hash, "context": obs_v3_ctx_hash,
                "context_with_load": obs_ra_ctx_hash}
            reference_rows[row_key] = {
                "hgt": ref_case["backbone_sha256"],
                "context": ref_case["v3_context_local_sha256"],
                "context_with_load": ref_case["region_all_context_local_sha256"]}
            observed_tensor_maps = {
                "backbone": init_ref_mod.state_tensor_sha256_map(v3_bb),
                "v3_context": init_ref_mod.state_tensor_sha256_map(v3_ctx),
                "region_all_context": init_ref_mod.state_tensor_sha256_map(ra_ctx),
            }
            if observed_tensor_maps != ref_case["tensor_sha256"] and not mismatches:
                for part in ("backbone", "v3_context", "region_all_context"):
                    if observed_tensor_maps[part] != ref_case["tensor_sha256"][part]:
                        obs_map = observed_tensor_maps[part]
                        ref_map = ref_case["tensor_sha256"][part]
                        for key in sorted(set(ref_map) | set(obs_map)):
                            if obs_map.get(key) != ref_map.get(key):
                                mismatches.append({"label": part, "kind": "tensor", "tensor": key,
                                                   "observed_sha256": obs_map.get(key),
                                                   "reference_sha256": ref_map.get(key)})
                                break
                        break
            ref_public = init_ref_mod.hashes_only(ref_case)
            ref_public.update({
                "ok": bool(ref_internal_ok),
                "checks": checks,
                "first_mismatch": mismatches[0] if mismatches else None,
                "mismatches": mismatches,
                "r6_frozen_identity": {
                    "round6_code_identity_sha256": paths.ROUND6_CODE_IDENTITY_SHA256,
                    "source": "frozen src.r2_round6 config.resolve + Round6HGT CPU build",
                },
            })
            per_seed[str(seed)] = {
                "ok": seed_ok,
                "backbone_sha256": obs_backbone_hash,
                "v3_context_local_sha256": obs_v3_ctx_hash,
                "region_all_context_local_sha256": obs_ra_ctx_hash,
                "v3_full_sha256": obs_v3_full_hash,
                "region_all_full_sha256": obs_ra_full_hash,
                "v3_alpha": gpu["v3"]["alpha"], "region_all_alpha": gpu["region_all"]["alpha"],
                "observed_tensor_sha256": observed_tensor_maps,
                "independent_reference": ref_public,
                "reference_backbone_match": bool(obs_backbone_hash == ref_case["backbone_sha256"]),
                "v3_reference_context_match": bool(obs_v3_ctx_hash == ref_case["v3_context_local_sha256"]),
                "region_all_reference_context_with_load_match": bool(
                    obs_ra_ctx_hash == ref_case["region_all_context_local_sha256"]),
                "independent_backbone_match": bool(obs_backbone_hash == ref_case["backbone_sha256"]),
                "independent_v3_context_match": bool(obs_v3_ctx_hash == ref_case["v3_context_local_sha256"]),
                "independent_region_all_context_with_load_match": bool(
                    obs_ra_ctx_hash == ref_case["region_all_context_local_sha256"]),
                "r7_backbone_and_head_equals_r6": bool(m_v3_bb is None and m_ra_bb is None),
                "same_machine_cpu_rebuild_equal": bool(checks["same_machine_cpu_rebuild_equal"]),
                "cpu_model_vs_gpu_readback_equal": bool(checks["cpu_model_vs_gpu_readback_equal"]),
                "common_context_equal_between_models": bool(checks["common_context_equal_between_models"]),
                "unique_context_key_sets_exact": bool(unique_ok),
                "gate_bias_minus_two": bool(gate_ok),
                "alpha_zero": bool(alpha_ok),
                "windows_frozen_reference_backbone_match": w_bb,
                "windows_frozen_reference_v3_context_match": w_v3,
                "windows_frozen_reference_region_all_context_with_load_match": w_ra,
                "windows_frozen_reference_all_match": w_all,
                "windows_frozen_reference_sha256": {
                    "hgt": w["hgt"], "context": w["context"],
                    "context_with_load": w["context_with_load"]},
                "cpu_preserved": bool(gpu["v3"]["cpu_preserved"] and gpu["region_all"]["cpu_preserved"]),
                "cuda_preserved": bool(gpu["v3"]["cuda_preserved"] and gpu["region_all"]["cuda_preserved"]),
                "cuda_manual_seed_calls_during_construction": (
                    gpu["v3"]["cuda_seed_calls"] + gpu["region_all"]["cuda_seed_calls"]),
                "cpu_build_cpu_preserved": bool(all(
                    cpu_builds[n][r]["cpu_preserved"] for n in ("v3", "region_all") for r in (0, 1))),
                "cpu_build_cuda_preserved": bool(all(
                    cpu_builds[n][r]["cuda_preserved"] for n in ("v3", "region_all") for r in (0, 1))),
                "cpu_build_cuda_manual_seed_calls": [
                    c for n in ("v3", "region_all") for r in (0, 1)
                    for c in cpu_builds[n][r]["cuda_seed_calls"]],
                "reference_build_cpu_preserved": ref_build["cpu_preserved"],
                "reference_build_cuda_preserved": ref_build["cuda_preserved"],
                "reference_build_cuda_manual_seed_calls": ref_build["cuda_seed_calls"],
            }
            if not seed_ok:
                problems.append({
                    "cid": cid, "seed": int(seed),
                    "first_mismatch": mismatches[0] if mismatches else None,
                    "checks": {k: v for k, v in checks.items() if not v},
                    "rng_ok": bool(rng_ok)})
                if overall_first_mismatch is None and mismatches:
                    overall_first_mismatch = {"cid": cid, "seed": int(seed), **mismatches[0]}
        # Caller-advanced stream preserved.
        training_mod._seed(paths.SEARCH_SEED)
        cpu_fresh = torch.get_rng_state().clone(); cuda_fresh = torch.cuda.get_rng_state().clone()
        torch.rand(37); torch.randn(23, device=device)
        cpu_adv = torch.get_rng_state().clone(); cuda_adv = torch.cuda.get_rng_state().clone()
        advanced = bool(not torch.equal(cpu_adv, cpu_fresh) and not torch.equal(cuda_adv, cuda_fresh))
        adv_calls = []
        for name, resolved in (("v3", r_v), ("region_all", r_r)):
            with patch.object(torch.cuda, "manual_seed_all", wraps=torch.cuda.manual_seed_all) as hook:
                net = cfg_mod.build_model(name, resolved, init_seed=paths.SEARCH_SEED).to(device)
            adv_calls += _cuda_seed_call_args(hook); del net
        adv_cpu_ok = bool(torch.equal(cpu_adv, torch.get_rng_state()))
        adv_cuda_ok = bool(torch.equal(cuda_adv, torch.cuda.get_rng_state()))
        advanced_rec = {"seed": paths.SEARCH_SEED, "advanced_before_build": advanced,
                        "cpu_preserved": adv_cpu_ok, "cuda_preserved": adv_cuda_ok,
                        "cuda_manual_seed_calls_during_construction": adv_calls,
                        "ok": bool(advanced and adv_cpu_ok and adv_cuda_ok and not adv_calls)}
        # Paired dropout traces on same synthetic input/random state.
        seqs = {}; finite = True
        for name, resolved in (("v3", r_v), ("region_all", r_r)):
            training_mod._seed(paths.SEARCH_SEED)
            net = cfg_mod.build_model(name, resolved, init_seed=paths.SEARCH_SEED).to(device)
            net.train(); seq = []; orig_dropout = F.dropout

            def capture(x, p=0.5, training=True, inplace=False):
                if training and p > 0:
                    seq.append({"shape": [int(v) for v in x.shape], "p": float(p),
                                "cpu_sha256": _rng_state_sha256(torch.get_rng_state()),
                                "cuda_sha256": _rng_state_sha256(torch.cuda.get_rng_state())})
                return orig_dropout(x, p, training, inplace)

            with torch.no_grad():
                with patch.object(F, "dropout", capture):
                    a, b = net(batch)
            finite = finite and bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
            seqs[name] = seq; del net
        v_seq = seqs["v3"]; r_seq = seqs["region_all"]
        expected_calls = layers * 3 + 4
        shapes_equal = (len(v_seq) == len(r_seq) and
                        all(x["shape"] == y["shape"] for x, y in zip(v_seq, r_seq)))
        p_equal = (len(v_seq) == len(r_seq) and
                   all(x["p"] == y["p"] for x, y in zip(v_seq, r_seq)))
        cuda_mism = sum(1 for x, y in zip(v_seq, r_seq)
                        if x["cuda_sha256"] != y["cuda_sha256"]) + abs(len(v_seq) - len(r_seq))
        cpu_mism = sum(1 for x, y in zip(v_seq, r_seq)
                       if x["cpu_sha256"] != y["cpu_sha256"]) + abs(len(v_seq) - len(r_seq))
        trace_ok = (len(v_seq) == expected_calls and len(r_seq) == expected_calls and
                    shapes_equal and p_equal and cuda_mism == 0 and cpu_mism == 0 and finite)
        trace = {
            "seed": paths.SEARCH_SEED, "calls_v3": len(v_seq), "calls_region_all": len(r_seq),
            "expected_calls": expected_calls, "shapes_equal": bool(shapes_equal),
            "p_equal": bool(p_equal), "cuda_pre_state_mismatches": int(cuda_mism),
            "cpu_pre_state_mismatches": int(cpu_mism),
            "call_shapes": [x["shape"] for x in v_seq],
            "call_p": [x["p"] for x in v_seq],
            "v3_cuda_pre_state_sha256": [x["cuda_sha256"] for x in v_seq],
            "region_all_cuda_pre_state_sha256": [y["cuda_sha256"] for y in r_seq],
            "v3_cpu_pre_state_sha256": [x["cpu_sha256"] for x in v_seq],
            "region_all_cpu_pre_state_sha256": [y["cpu_sha256"] for y in r_seq],
            "finite_outputs": bool(finite), "ok": bool(trace_ok),
        }
        config_ok = all(v["ok"] for v in per_seed.values()) and advanced_rec["ok"] and trace_ok
        configs[cid] = {"ok": bool(config_ok), "width": width, "layers": layers,
                        "per_seed": per_seed, "advanced_stream": advanced_rec,
                        "dropout_trace": trace}
        all_ok = all_ok and config_ok
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    del batch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    obs_profile = init_ref_mod.profile_sha256(observed_rows)
    ref_profile = init_ref_mod.profile_sha256(reference_rows)
    windows_profile = paths.WINDOWS_REFERENCE_PROFILE_SHA256
    if obs_profile == windows_profile:
        classification = "LOCAL_REFERENCE"
    elif obs_profile == paths.SINGLE_ROUND_SIMULATION_PROFILE_SHA256:
        classification = "SINGLE_ROUND_SIMULATION"
    else:
        classification = "OTHER"
    n_seeds = len(paths.CONFIG_IDS) * len(paths.SEEDS)
    windows_block = {
        "profile_sha256": windows_profile,
        "observed_profile_matches_windows_reference": bool(obs_profile == windows_profile),
        "all_match": bool(windows_counts["all"] == n_seeds),
        "n_seeds": int(n_seeds),
        "n_matched_seeds": int(windows_counts["all"]),
        "n_backbone_match": int(windows_counts["backbone"]),
        "n_v3_context_match": int(windows_counts["v3_context"]),
        "n_region_all_context_match": int(windows_counts["region_all_context"]),
    }
    if obs_profile != ref_profile:
        problems.append({"profile_mismatch": True, "observed": obs_profile,
                         "same_machine_reference": ref_profile})
        all_ok = False
    return {
        "schema": paths.REGIONAL_INIT_SCHEMA,
        "ok": bool(all_ok),
        "device": device, "seeds": list(paths.SEEDS),
        "gpu0_rng_check_executed": True, "torch": torch.__version__,
        "python": sys.version.split()[0],
        "cuda_rng_state_bytes": int(torch.cuda.get_rng_state().numel()),
        "configs": configs,
        "observed_profile_sha256": obs_profile,
        "independent_reference_profile_sha256": ref_profile,
        "windows_frozen_reference": windows_block,
        "profile_classification": classification,
        "independent_reference": {
            "schema": paths.INDEPENDENT_INIT_REFERENCE_SCHEMA,
            "engine": "frozen_round6_hgt_cpu_plus_standalone_context_cpu_init",
            "cpu_only": True,
            "gating_reference": "same_machine_independent_reference",
            "windows_frozen_reference_is_gating": False,
            "profile_sha256": ref_profile,
            "n_seeds": int(n_seeds),
            "n_matched_seeds": int(independent_ok_seeds),
            "all_match": bool(independent_ok_seeds == n_seeds),
        },
        "gating_reference": "same_machine_independent_reference",
        "windows_frozen_reference_is_gating": False,
        "first_mismatch": overall_first_mismatch,
        "problems": problems,
    }


def _find_false_ok(obj, path=""):
    """Recursively find explicit ``ok`` fields that are not True."""
    bad = []
    if isinstance(obj, dict):
        if "ok" in obj and obj.get("ok") is not True:
            bad.append({"path": path or "<root>", "value": obj.get("ok")})
        for k, v in obj.items():
            if k == "ok":
                continue
            sub = f"{path}.{k}" if path else str(k)
            bad.extend(_find_false_ok(v, sub))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(_find_false_ok(v, f"{path}[{i}]"))
    return bad


def _check(checks, name, fn):
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return False
    false_ok = _find_false_ok(result)
    if false_ok:
        checks[name] = {
            "ok": False,
            "error": f"detail ok is not true at {false_ok[0]['path']}: {false_ok[0]['value']!r}",
            "detail": result,
        }
        return False
    checks[name] = {"ok": True, "detail": result}
    return True


def _skip_check(checks, name, reason="non-server preflight"):
    checks[name] = {"ok": True, "skipped": True, "skip_reason": reason,
                    "detail": {"skipped": reason}}
    return True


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
        m = cfg_mod.build_model(model, r, init_seed=20261117).to(device)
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
        m = cfg_mod.build_model(model, r, init_seed=20261117)
        state = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        tmp = Path(tempfile.mkdtemp(prefix="r4_preflight_ckpt_"))
        ck = tmp / "best.pt"
        torch.save({"model_state": state,
                    "identity": {"model": model, "config_id": "C1",
                                 "preflight": True},
                    "epoch": 0, "best_val": 0.0}, ck)

        def factory(_r=r, _model=model):
            return cfg_mod.build_model(_model, _r, init_seed=20261117)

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
    if len(tasks) != 8 or len(expected) != 8:
        raise RuntimeError(f"search batch must contain exactly 8 tasks, got {len(tasks)}")
    ids = [t.get("task_id") for t in tasks]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise RuntimeError("search batch task IDs differ from expected 8-task matrix")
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


def _resource_detail_problems(detail):
    probs = []
    if not isinstance(detail, dict):
        return ["resource probe detail missing"]
    if detail.get("local_limited") is not False or \
            detail.get("missing_for_server_gpu0_preflight") != []:
        probs.append("restricted or incomplete resource probe cannot validate a launch receipt")
    cases = detail.get("cases")
    if not isinstance(cases, dict):
        return probs + ["resource probe cases missing"]
    expected_case_names = {f"{m}_C4_train_effective_batch8" for m in cfg_mod.MODELS} | \
                          {f"{m}_C4_eval_batch8" for m in cfg_mod.MODELS}
    if set(cases) != expected_case_names:
        probs.append(f"resource case set differs: {sorted(cases)}")
    for model in cfg_mod.MODELS:
        name = f"{model}_C4_train_effective_batch8"
        c = cases.get(name)
        if not isinstance(c, dict):
            probs.append(f"{name} missing")
            continue
        if c.get("ok") is not True or c.get("model") != model or c.get("config_id") != "C4":
            probs.append(f"{name} identity/ok invalid")
        if c.get("sample_role") != "train" or c.get("optimizer_updated") is not True \
                or c.get("optimizer_state_covered") is not True \
                or c.get("all_params_in_optimizer_param_groups") is not True \
                or c.get("grad_finite") is not True or c.get("loss_finite") is not True:
            probs.append(f"{name} train-only update/optimizer flags invalid")
        if int(c.get("n_train_graphs", -1)) != 8 or int(c.get("effective_batch_size", -1)) != 8:
            probs.append(f"{name} effective batch/graph count invalid")
        if int(c.get("micro_batch_size", -1)) != 2 or int(c.get("micro_steps", -1)) != 4:
            probs.append(f"{name} micro-batch plan invalid")
        if c.get("graphs_per_micro_batch") != [2, 2, 2, 2]:
            probs.append(f"{name} graphs_per_micro_batch invalid")
        if len(c.get("sample_ids", [])) != 8 or len(set(c.get("sample_ids", []))) != 8:
            probs.append(f"{name} sample IDs invalid")
        total = int(c.get("params_total", -1)); wg = int(c.get("params_with_grad", -2))
        nz = int(c.get("params_nonzero_grad", -3))
        sn = c.get("structural_none_observed") or []
        sz = c.get("structural_zero_observed") or []
        if total <= 0 or wg + len(sn) != total or nz + len(sz) != wg:
            probs.append(f"{name} parameter gradient classification counts invalid")
        if c.get("unexpected_none") != [] or c.get("unexpected_zero") != []:
            probs.append(f"{name} unexpected structural no-gradient parameters")
        exp_none, exp_zero = model_mod.structural_no_grad_names(model, 8)
        if sorted(sn) != sorted(exp_none) or sorted(sz) != sorted(exp_zero):
            probs.append(f"{name} structural no-grad/alpha0-zero sets differ from expected")
        if sorted(c.get("structural_none_expected") or []) != sorted(exp_none) or \
                sorted(c.get("structural_zero_expected") or []) != sorted(exp_zero):
            probs.append(f"{name} structural expected sets invalid")
        for k in ("loss", "grad_norm", "step_sec"):
            v = c.get(k)
            if not (isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0):
                probs.append(f"{name} {k} non-finite")
        pk = c.get("torch_cuda_peak_allocated_mb")
        if not (isinstance(pk, (int, float)) and math.isfinite(float(pk)) and float(pk) > 0):
            probs.append(f"{name} peak memory missing")
        name_e = f"{model}_C4_eval_batch8"
        ce = cases.get(name_e)
        if not isinstance(ce, dict):
            probs.append(f"{name_e} missing")
            continue
        if ce.get("ok") is not True or ce.get("model") != model or ce.get("config_id") != "C4":
            probs.append(f"{name_e} identity/ok invalid")
        if ce.get("sample_role") != "val_design" or ce.get("read_only") is not True \
                or ce.get("state_unchanged") is not True or ce.get("grad_disabled") is not True:
            probs.append(f"{name_e} read-only/state flags invalid")
        if int(ce.get("n_graphs", -1)) != 8 or len(ce.get("sample_ids", [])) != 8:
            probs.append(f"{name_e} graph count invalid")
        det = ce.get("deterministic_eval")
        if not isinstance(det, dict) or det.get("deterministic_algorithms") is not True \
                or det.get("warn_only") is not False:
            probs.append(f"{name_e} deterministic eval flags invalid")
        for k in ("eval_sec", "selection_metric"):
            v = ce.get(k)
            if not (isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0):
                probs.append(f"{name_e} {k} non-finite")
        pk = ce.get("torch_cuda_peak_allocated_mb")
        if not (isinstance(pk, (int, float)) and math.isfinite(float(pk)) and float(pk) > 0):
            probs.append(f"{name_e} peak memory missing")
    return probs

def _is_int_value(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_hex64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _regional_geometry_detail_problems(detail):
    if not isinstance(detail, dict):
        return ["regional_geometry_reference detail missing"]
    probs = []
    if detail.get("schema") != "r2-round7-regional-geometry-reference-v1":
        probs.append("regional geometry schema mismatch")
    if detail.get("ok") is not True:
        probs.append("regional geometry detail ok must be true")
    if detail.get("geometry_sha256") != paths.GEOMETRY_SHA256 or \
            detail.get("algorithm") != paths.GEOMETRY_ALGORITHM or \
            detail.get("K") != paths.NUM_REGIONS or detail.get("precision") != "fp32":
        probs.append("regional geometry identity/algorithm/K/precision mismatch")
    if detail.get("normalized_coord_sha256") != paths.NORMALIZED_COORD_SHA256 or \
            detail.get("labels_sha256") != paths.LABELS_SHA256:
        probs.append("regional geometry coordinate/label hash mismatch")
    if detail.get("anchor_rows") != [int(x) for x in paths.ANCHOR_ROWS] or \
            detail.get("anchor_ids") != [int(x) for x in paths.ANCHOR_IDS]:
        probs.append("regional geometry anchor rows/IDs mismatch")
    if detail.get("column_permutation_equivariant") is not True:
        probs.append("regional geometry column permutation check not true")
    try:
        st = geom_mod.static_geometry()
    except Exception as exc:  # noqa: BLE001
        return probs + [f"regional geometry rebuild failed: {exc}"]
    expected = {
        "node": ("mesh_node", st.A_m), "beam": ("beam_element", st.A_b),
        "plate": ("plate_element", st.A_p)}
    types = detail.get("types")
    if not isinstance(types, dict) or set(types) != set(expected):
        probs.append("regional geometry types must contain node/beam/plate")
        return probs
    for name, (_, a) in expected.items():
        t = types.get(name)
        if not isinstance(t, dict):
            probs.append(f"regional geometry {name} missing")
            continue
        if t.get("n") != int(a.shape[0]) or t.get("ids_sha256") != paths.TYPE_IDS_SHA[name] or \
                t.get("matrix_sha256") != geom_mod._sha_np(a.numpy(), "<f4") or \
                t.get("matrix_sha256") != paths.TYPE_MATRIX_SHA[name] or \
                t.get("mass") != [float(x) for x in a.sum(dim=0).tolist()] or \
                t.get("mass") != [float(x) for x in paths.TYPE_MASS[name]] or \
                t.get("multiple_regions") != int(((a > 0).sum(dim=1) > 1).sum()) or \
                t.get("multiple_regions") != int(paths.TYPE_MULTIPLE_REGIONS[name]):
            probs.append(f"regional geometry {name} hash/mass/multiple mismatch")
    return probs


def _expected_trace_shapes(resolved):
    mesh, beam, plate = (int(x) for x in paths.SINGLE_GRAPH_COUNTS)
    width = int(resolved["width"])
    layers = int(resolved["layers"])
    heads = [int(x) for x in resolved.get("head_hidden_dims", [64, 32])]
    shapes = []
    for _ in range(layers):
        shapes.extend([[mesh, width], [beam, width], [plate, width]])
    shapes.extend([[mesh, h] for h in heads])
    shapes.extend([[beam, h] for h in heads])
    return shapes


def _profile_classification(profile_sha256):
    if profile_sha256 == paths.WINDOWS_REFERENCE_PROFILE_SHA256:
        return "LOCAL_REFERENCE"
    if profile_sha256 == paths.SINGLE_ROUND_SIMULATION_PROFILE_SHA256:
        return "SINGLE_ROUND_SIMULATION"
    return "OTHER"


def _regional_init_detail_problems(detail, master):
    """Consumer-side full recheck of the regional init check detail.

    Rebuilds the independent same-machine CPU reference for every C1-C4 x
    three-seed entry and verifies observed per-tensor maps, full hashes, key
    sets, common/unique context parameters, alpha/gate values and RNG flags.
    Self-reported ``ok``/match booleans are never sufficient.
    """
    if not isinstance(detail, dict):
        return ["regional_init_isolation detail missing"]
    probs = []
    if detail.get("schema") != paths.REGIONAL_INIT_SCHEMA:
        probs.append("regional init schema mismatch (v2 required; old/failed receipts rejected)")
        if detail.get("schema") == "r2-round7-regional-init-isolation-v1":
            return probs
    if detail.get("ok") is not True:
        probs.append("regional init detail ok must be true")
    if detail.get("gpu0_rng_check_executed") is not True or \
            detail.get("device") not in ("cuda:0", "cuda"):
        probs.append("regional init GPU0 check not executed")
    if detail.get("seeds") != list(paths.SEEDS):
        probs.append("regional init seeds mismatch")
    if not (_is_int_value(detail.get("cuda_rng_state_bytes")) and
            int(detail["cuda_rng_state_bytes"]) > 0):
        probs.append("regional init CUDA state content missing")
    if detail.get("gating_reference") != "same_machine_independent_reference":
        probs.append("regional init gating reference must be same-machine independent reference")
    if detail.get("windows_frozen_reference_is_gating") is not False:
        probs.append("Windows frozen reference must not be a cross-platform gate")
    if detail.get("first_mismatch") is not None:
        probs.append(f"regional init reported first mismatch: {detail.get('first_mismatch')}")
    if detail.get("problems") != []:
        probs.append("regional init detail problems must be empty")
    rows_obs = {}
    rows_ref = {}
    cfgs = detail.get("configs")
    if not isinstance(cfgs, dict) or set(cfgs) != set(paths.CONFIG_IDS):
        return probs + ["regional init configs must contain exactly C1-C4"]
    for cid in paths.CONFIG_IDS:
        e = cfgs.get(cid)
        if not isinstance(e, dict):
            probs.append(f"regional init {cid} detail missing"); continue
        r_v = cfg_mod.resolve(master, "v3", cid)
        r_r = cfg_mod.resolve(master, "region_all", cid)
        width = int(r_v["width"]); layers = int(r_v["layers"])
        if e.get("ok") is not True or e.get("width") != width or e.get("layers") != layers:
            probs.append(f"regional init {cid} ok/width/layers invalid")
        per_seed = e.get("per_seed")
        if not isinstance(per_seed, dict) or set(per_seed) != {str(s) for s in paths.SEEDS}:
            probs.append(f"regional init {cid} per_seed must contain exactly three seeds")
        else:
            for seed in paths.SEEDS:
                se = per_seed.get(str(seed))
                if not isinstance(se, dict):
                    probs.append(f"regional init {cid} seed {seed} missing"); continue
                ref = init_ref_mod.reference_case(master, cid, seed)
                ref_hashes = {
                    "backbone_sha256": ref["backbone_sha256"],
                    "v3_context_local_sha256": ref["v3_context_local_sha256"],
                    "region_all_context_local_sha256": ref["region_all_context_local_sha256"],
                    "v3_full_sha256": ref["v3_full_sha256"],
                    "region_all_full_sha256": ref["region_all_full_sha256"],
                }
                rows_ref[f"{cid}_{seed}"] = {
                    "hgt": ref["backbone_sha256"],
                    "context": ref["v3_context_local_sha256"],
                    "context_with_load": ref["region_all_context_local_sha256"]}
                obs_fields = {k: se.get(k) for k in ref_hashes}
                rows_obs[f"{cid}_{seed}"] = {
                    "hgt": obs_fields["backbone_sha256"],
                    "context": obs_fields["v3_context_local_sha256"],
                    "context_with_load": obs_fields["region_all_context_local_sha256"]}
                if se.get("ok") is not True:
                    probs.append(f"regional init {cid} seed {seed} ok not true")
                for field, expected in ref_hashes.items():
                    if se.get(field) != expected:
                        probs.append(f"regional init {cid} seed {seed} {field} mismatch "
                                     f"observed={se.get(field)} reference={expected}")
                if se.get("v3_alpha") is not None or se.get("region_all_alpha") != 0.0:
                    probs.append(f"regional init {cid} seed {seed} alpha init mismatch")
                obs_maps = se.get("observed_tensor_sha256")
                if not isinstance(obs_maps, dict) or set(obs_maps) != set(ref["tensor_sha256"]):
                    probs.append(f"regional init {cid} seed {seed} observed tensor maps missing/incomplete")
                else:
                    for part in ("backbone", "v3_context", "region_all_context"):
                        got = obs_maps.get(part)
                        exp = ref["tensor_sha256"][part]
                        if not isinstance(got, dict):
                            probs.append(f"regional init {cid} seed {seed} observed tensor map {part} missing")
                            continue
                        if set(got) != set(exp):
                            probs.append(f"regional init {cid} seed {seed} observed tensor map {part} keys differ "
                                         f"missing={sorted(set(exp)-set(got))[:4]} extra={sorted(set(got)-set(exp))[:4]}")
                            continue
                        for name in sorted(exp):
                            if got[name] != exp[name]:
                                probs.append(f"regional init {cid} seed {seed} observed tensor {part}/{name} mismatch "
                                             f"observed={got[name]} reference={exp[name]}")
                                break
                iref = se.get("independent_reference")
                if not isinstance(iref, dict):
                    probs.append(f"regional init {cid} seed {seed} independent reference missing")
                else:
                    if iref.get("schema") != paths.INDEPENDENT_INIT_REFERENCE_SCHEMA:
                        probs.append(f"regional init {cid} seed {seed} independent reference schema mismatch")
                    if iref.get("ok") is not True:
                        probs.append(f"regional init {cid} seed {seed} independent reference ok not true")
                    for field in ref_hashes:
                        if iref.get(field) != ref_hashes[field]:
                            probs.append(f"regional init {cid} seed {seed} independent reference {field} mismatch")
                    if iref.get("tensor_sha256") != ref["tensor_sha256"]:
                        probs.append(f"regional init {cid} seed {seed} independent reference tensor map mismatch")
                    for key_name in ("v3_context_keys", "region_all_context_keys",
                                     "common_context_keys", "v3_only_context_keys",
                                     "region_all_only_context_keys"):
                        if iref.get(key_name) != ref[key_name]:
                            probs.append(f"regional init {cid} seed {seed} independent reference {key_name} mismatch "
                                         f"(changed branch/shared parameters or seed)")
                    checks = iref.get("checks")
                    if not isinstance(checks, dict) or set(checks) != set(EXPECTED_INIT_REFERENCE_CHECKS):
                        probs.append(f"regional init {cid} seed {seed} independent reference checks incomplete")
                    elif not all(checks.get(k) is True for k in EXPECTED_INIT_REFERENCE_CHECKS):
                        bad = [k for k in EXPECTED_INIT_REFERENCE_CHECKS if checks.get(k) is not True]
                        probs.append(f"regional init {cid} seed {seed} independent reference checks false: {bad}")
                    if iref.get("first_mismatch") is not None or iref.get("mismatches") != []:
                        probs.append(f"regional init {cid} seed {seed} independent reference carries mismatch evidence")
                    r6id = iref.get("r6_frozen_identity")
                    if not isinstance(r6id, dict) or \
                            r6id.get("round6_code_identity_sha256") != paths.ROUND6_CODE_IDENTITY_SHA256:
                        probs.append(f"regional init {cid} seed {seed} R6 frozen identity missing/mismatch")
                for k in (
                        "reference_backbone_match", "v3_reference_context_match",
                        "region_all_reference_context_with_load_match",
                        "independent_backbone_match", "independent_v3_context_match",
                        "independent_region_all_context_with_load_match",
                        "r7_backbone_and_head_equals_r6",
                        "same_machine_cpu_rebuild_equal", "cpu_model_vs_gpu_readback_equal",
                        "common_context_equal_between_models", "unique_context_key_sets_exact",
                        "gate_bias_minus_two", "alpha_zero", "cpu_preserved", "cuda_preserved"):
                    if se.get(k) is not True:
                        probs.append(f"regional init {cid} seed {seed} {k} invalid")
                for k in ("cpu_build_cpu_preserved", "cpu_build_cuda_preserved",
                          "reference_build_cpu_preserved", "reference_build_cuda_preserved"):
                    if se.get(k) is not True:
                        probs.append(f"regional init {cid} seed {seed} {k} invalid")
                for k in ("cuda_manual_seed_calls_during_construction",
                          "cpu_build_cuda_manual_seed_calls",
                          "reference_build_cuda_manual_seed_calls"):
                    if se.get(k) != []:
                        probs.append(f"regional init {cid} seed {seed} {k} must be empty")
                w = paths.INITIAL_STATE_HASHES[f"{cid}_{seed}"]
                w_bb = bool(se.get("backbone_sha256") == w["hgt"])
                w_v3 = bool(se.get("v3_context_local_sha256") == w["context"])
                w_ra = bool(se.get("region_all_context_local_sha256") == w["context_with_load"])
                for k, expected in (
                        ("windows_frozen_reference_backbone_match", w_bb),
                        ("windows_frozen_reference_v3_context_match", w_v3),
                        ("windows_frozen_reference_region_all_context_with_load_match", w_ra),
                        ("windows_frozen_reference_all_match", bool(w_bb and w_v3 and w_ra))):
                    if se.get(k) is not expected:
                        probs.append(f"regional init {cid} seed {seed} {k} inconsistent with observed hashes")
                if se.get("windows_frozen_reference_sha256") != {
                        "hgt": w["hgt"], "context": w["context"],
                        "context_with_load": w["context_with_load"]}:
                    probs.append(f"regional init {cid} seed {seed} windows reference hashes tampered")
        adv = e.get("advanced_stream")
        if not isinstance(adv, dict) or adv.get("ok") is not True or \
                adv.get("seed") != paths.SEARCH_SEED or adv.get("advanced_before_build") is not True or \
                adv.get("cpu_preserved") is not True or adv.get("cuda_preserved") is not True or \
                adv.get("cuda_manual_seed_calls_during_construction") != []:
            probs.append(f"regional init {cid} advanced stream invalid")
        tr = e.get("dropout_trace")
        if not isinstance(tr, dict):
            probs.append(f"regional init {cid} dropout trace missing"); continue
        expected_shapes = _expected_trace_shapes(r_v)
        expected_calls = len(expected_shapes)
        dropout = float(r_v.get("dropout", 0.1))
        if tr.get("ok") is not True or tr.get("seed") != paths.SEARCH_SEED:
            probs.append(f"regional init {cid} trace ok/seed invalid")
        for k in ("calls_v3", "calls_region_all", "expected_calls"):
            if not (_is_int_value(tr.get(k)) and int(tr[k]) == expected_calls):
                probs.append(f"regional init {cid} trace {k} mismatch")
        if tr.get("shapes_equal") is not True or tr.get("p_equal") is not True or \
                tr.get("finite_outputs") is not True:
            probs.append(f"regional init {cid} trace flags invalid")
        for k in ("cuda_pre_state_mismatches", "cpu_pre_state_mismatches"):
            if not (_is_int_value(tr.get(k)) and int(tr[k]) == 0):
                probs.append(f"regional init {cid} trace {k} nonzero")
        if tr.get("call_shapes") != expected_shapes or \
                tr.get("call_p") != [dropout] * expected_calls:
            probs.append(f"regional init {cid} trace shapes/p mismatch")
        for prefix in ("v3", "region_all"):
            for suffix in ("cuda", "cpu"):
                key = f"{prefix}_{suffix}_pre_state_sha256"
                vals = tr.get(key)
                if not (isinstance(vals, list) and len(vals) == expected_calls and
                        all(_is_hex64(v) for v in vals)):
                    probs.append(f"regional init {cid} trace {key} invalid")
        vc = tr.get("v3_cuda_pre_state_sha256"); rc = tr.get("region_all_cuda_pre_state_sha256")
        vcpu = tr.get("v3_cpu_pre_state_sha256"); rcpu = tr.get("region_all_cpu_pre_state_sha256")
        if not (isinstance(vc, list) and isinstance(rc, list) and vc == rc):
            probs.append(f"regional init {cid} trace CUDA pre-state hashes differ")
        if not (isinstance(vcpu, list) and isinstance(rcpu, list) and vcpu == rcpu):
            probs.append(f"regional init {cid} trace CPU pre-state hashes differ")
        if isinstance(vc, list) and len(vc) == expected_calls and len(set(vc)) != expected_calls:
            probs.append(f"regional init {cid} trace CUDA pre-state not advancing")
    n_seeds = len(paths.CONFIG_IDS) * len(paths.SEEDS)
    try:
        obs_profile = init_ref_mod.profile_sha256(rows_obs)
    except Exception as exc:  # noqa: BLE001
        obs_profile = None
        probs.append(f"regional init observed profile uncomputable: {exc}")
    ref_profile = init_ref_mod.profile_sha256(rows_ref) if rows_ref else None
    if obs_profile is not None and detail.get("observed_profile_sha256") != obs_profile:
        probs.append("regional init observed profile digest mismatch/tampered")
    if ref_profile is not None and detail.get("independent_reference_profile_sha256") != ref_profile:
        probs.append("regional init independent reference profile digest mismatch/tampered")
    if obs_profile is not None and detail.get("profile_classification") != _profile_classification(obs_profile):
        probs.append("regional init profile classification mismatch")
    w_block = detail.get("windows_frozen_reference")
    if not isinstance(w_block, dict):
        probs.append("regional init windows frozen reference summary missing")
    else:
        # Recompute counts directly from reported hashes.
        counts = {"backbone": 0, "v3_context": 0, "region_all_context": 0, "all": 0}
        for cid in paths.CONFIG_IDS:
            e = cfgs.get(cid) if isinstance(cfgs, dict) else None
            per_seed = e.get("per_seed") if isinstance(e, dict) else None
            if not isinstance(per_seed, dict):
                continue
            for seed in paths.SEEDS:
                se = per_seed.get(str(seed))
                if not isinstance(se, dict):
                    continue
                w = paths.INITIAL_STATE_HASHES[f"{cid}_{seed}"]
                a = se.get("backbone_sha256") == w["hgt"]
                b = se.get("v3_context_local_sha256") == w["context"]
                c = se.get("region_all_context_local_sha256") == w["context_with_load"]
                counts["backbone"] += int(a); counts["v3_context"] += int(b)
                counts["region_all_context"] += int(c); counts["all"] += int(a and b and c)
        expected_w = {
            "profile_sha256": paths.WINDOWS_REFERENCE_PROFILE_SHA256,
            "observed_profile_matches_windows_reference": bool(
                obs_profile == paths.WINDOWS_REFERENCE_PROFILE_SHA256),
            "all_match": bool(counts["all"] == n_seeds),
            "n_seeds": int(n_seeds),
            "n_matched_seeds": int(counts["all"]),
            "n_backbone_match": int(counts["backbone"]),
            "n_v3_context_match": int(counts["v3_context"]),
            "n_region_all_context_match": int(counts["region_all_context"]),
        }
        if w_block != expected_w:
            probs.append("regional init windows frozen reference summary mismatch/tampered")
    iref_top = detail.get("independent_reference")
    expected_top = {
        "schema": paths.INDEPENDENT_INIT_REFERENCE_SCHEMA,
        "engine": "frozen_round6_hgt_cpu_plus_standalone_context_cpu_init",
        "cpu_only": True,
        "gating_reference": "same_machine_independent_reference",
        "windows_frozen_reference_is_gating": False,
        "profile_sha256": ref_profile,
        "n_seeds": int(n_seeds),
        "n_matched_seeds": int(n_seeds),
        "all_match": True,
    }
    if not isinstance(iref_top, dict):
        probs.append("regional init independent reference summary missing")
    else:
        for k, v in expected_top.items():
            if iref_top.get(k) != v:
                probs.append(f"regional init independent reference summary {k} mismatch")
    return probs


def _model_params_detail_problems(detail, master):
    if not isinstance(detail, dict) or not isinstance(detail.get("models"), dict):
        return ["model_params detail missing"]
    probs = []
    expected_keys = {f"{m}/{c}" for m in cfg_mod.MODELS for c in paths.CONFIG_IDS}
    if set(detail["models"]) != expected_keys:
        probs.append("model_params model/config keys mismatch")
        return probs
    for m in cfg_mod.MODELS:
        for c in paths.CONFIG_IDS:
            key = f"{m}/{c}"
            e = detail["models"].get(key, {})
            model = cfg_mod.build_model(m, cfg_mod.resolve(master, m, c), init_seed=paths.SEARCH_SEED)
            cur = cfg_mod.parameter_stats(model)
            exp = int(paths.EXPECTED_PARAMS[(m, c)])
            extra = int(paths.EXPECTED_EXTRA_LOAD_PARAMS[c]) if m == "region_all" else 0
            if e.get("parameter_elements") != cur["parameter_elements"] or \
                    e.get("parameter_bytes_fp32") != cur["parameter_bytes_fp32"] or \
                    e.get("parameter_elements") != exp or e.get("expected_total_params") != exp or \
                    e.get("expected_extra_load_params") != extra or \
                    e.get("matches_reference") is not True:
                probs.append(f"model_params {key} mismatch")
    return probs


PEAK_HEADROOM_MIB = 1024
MIN_FREE_MIB_DEFAULT = 2000


def required_free_memory(receipt_path, min_free_mib=MIN_FREE_MIB_DEFAULT,
                         headroom_mib=PEAK_HEADROOM_MIB):
    """Compute per-task free-memory requirement from measured train/eval peaks."""
    min_free_mib = int(min_free_mib)
    headroom_mib = int(headroom_mib)
    if min_free_mib < 0 or headroom_mib < 0:
        raise ValueError("min_free_mib/headroom_mib must be non-negative")
    rec = paths.read_json(Path(receipt_path))
    detail = rec.get("checks", {}).get("effective_batch_resources_gpu", {}).get("detail")
    probs = _resource_detail_problems(detail)
    if probs:
        raise RuntimeError("resource probe detail invalid: " + "; ".join(probs[:5]))
    alloc = {}
    reserved = {}
    for name, c in sorted(detail["cases"].items()):
        alloc[name] = float(c["torch_cuda_peak_allocated_mb"])
        reserved[name] = float(c.get("torch_cuda_peak_reserved_mb",
                                     c["torch_cuda_peak_allocated_mb"]))
    peak_alloc = max(alloc.values())
    peak_reserved = max(reserved.values())
    required = max(int(min_free_mib), int(math.ceil(peak_alloc + headroom_mib)))
    return {
        "schema": "r2-round7-required-free-memory-v1",
        "receipt": str(receipt_path),
        "min_free_mib": min_free_mib,
        "headroom_mib": headroom_mib,
        "peak_allocated_mb": round(peak_alloc, 1),
        "peak_reserved_mb": round(peak_reserved, 1),
        "required_free_mib": required,
        "rule": "max(R2_MIN_FREE_MIB, ceil(max_train_eval_peak_allocated_mb + R2_HEADROOM_MIB))",
        "per_case_peak_allocated_mb": alloc,
        "per_case_peak_reserved_mb": reserved,
    }


def _detail_contract_problems(name, detail, master, *, processed_root=None):
    """Per-check contract validation shared by generation and consumption.

    The consumer rebuilds/recomputes every structured detail instead of
    trusting the producer's outer flag.
    """
    if not isinstance(detail, dict):
        return [f"{name} detail missing"]
    if "skipped" in detail:
        return [f"{name} is an expected skip in non-server mode and cannot validate a server receipt"]
    probs = []
    false_ok = _find_false_ok(detail)
    if false_ok:
        probs.append(f"{name} contains ok=false at {false_ok[0]['path']}: {false_ok[0]['value']!r}")
    if name == "frozen_identities":
        try:
            expected = paths.check_frozen_identities()
            if detail != expected:
                probs.append("frozen_identities detail mismatch")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"frozen identities recompute failed: {exc}")
    elif name == "release_identity":
        # Recompute from the caller's data root, never from paths in the receipt.
        # The release checker verifies the frozen raw copy for an LF data_spec.md.
        try:
            live = paths.check_release_identity(processed_root)
        except (OSError, RuntimeError) as exc:
            probs.append(f"release_identity verification failed: {exc}")
        else:
            for k in sorted(set(live) | set(detail)):
                if k not in live or detail.get(k) != live[k]:
                    probs.append(f"release_identity {k} mismatch")
    elif name == "stats_against_splits":
        if detail.get("n_train") != int(paths.TRAIN_COUNT) or \
                detail.get("stats_sha256") != paths.EXPECTED["t3_stats_sha256"] or \
                detail.get("train_sample_list_sha256") != paths.EXPECTED["train_sample_list_sha256"]:
            probs.append("stats_against_splits identity/count mismatch")
    elif name.startswith("ownership_"):
        role = name[len("ownership_"):]
        if detail.get("role") != role or detail.get("n") != int(paths.ROLE_COUNTS[role]) or \
                detail.get("shard_prefix") != f"arrays/{role}/" or \
                detail.get("unique_sample_ids") != detail.get("n"):
            probs.append(f"{name} ownership detail mismatch")
    elif name == "config_matrix":
        if detail.get("n") != 8 or detail.get("unique") != 8:
            probs.append("config_matrix detail mismatch")
    elif name == "formal_config_probe":
        try:
            expected = cfg_mod.validate_formal_config(master)
            if detail != expected:
                probs.append("formal_config_probe detail mismatch")
        except Exception as exc:  # noqa: BLE001
            probs.append(f"formal config recompute failed: {exc}")
    elif name == "geometry_cache":
        expected_counts = {
            "mesh_beam": paths.RELATION_COUNTS[0], "beam_mesh": paths.RELATION_COUNTS[1],
            "mesh_plate": paths.RELATION_COUNTS[2], "plate_mesh": paths.RELATION_COUNTS[3],
            "structural_link": paths.RELATION_COUNTS[4],
            "rev_structural_link": paths.RELATION_COUNTS[5]}
        if detail.get("geometry_sha256") != paths.GEOMETRY_SHA256 or \
                detail.get("edge_index_sha256") != paths.SINGLE_GRAPH_EDGES_SHA256 or \
                detail.get("edge_type_sha256") != paths.EDGE_TYPE_SHA256 or \
                detail.get("relation_hashes") != list(paths.RELATION_LOCAL_EDGE_SHA256) or \
                detail.get("role_counts") != expected_counts or \
                detail.get("edge_features_used") is not False:
            probs.append("geometry_cache detail mismatch")
    elif name == "graph_relation_reference":
        expected_counts = {
            "mesh_beam": paths.RELATION_COUNTS[0], "beam_mesh": paths.RELATION_COUNTS[1],
            "mesh_plate": paths.RELATION_COUNTS[2], "plate_mesh": paths.RELATION_COUNTS[3],
            "structural_link": paths.RELATION_COUNTS[4],
            "rev_structural_link": paths.RELATION_COUNTS[5]}
        if detail.get("edge_sha256") != paths.SINGLE_GRAPH_EDGES_SHA256 or \
                detail.get("edge_type_sha256") != paths.EDGE_TYPE_SHA256 or \
                detail.get("relation_hashes") != list(paths.RELATION_LOCAL_EDGE_SHA256) or \
                detail.get("role_counts") != expected_counts or \
                detail.get("beam_endpoints_match_geometry_IJ") is not True or \
                detail.get("node_types") != list(paths.NODE_TYPES) or \
                detail.get("no_edge_features_or_stiffness_sent_to_operator") is not True:
            probs.append("graph_relation_reference detail mismatch")
    elif name == "regional_geometry_reference":
        probs.extend(_regional_geometry_detail_problems(detail))
    elif name == "regional_init_isolation":
        probs.extend(_regional_init_detail_problems(detail, master))
    elif name == "model_params":
        probs.extend(_model_params_detail_problems(detail, master))
    elif name in ("forward_backward_cpu", "forward_backward_gpu"):
        probs.extend(_fb_detail_problems(detail, name, name == "forward_backward_gpu"))
    elif name == "reload_cpu_gpu":
        probs.extend(_reload_detail_problems(detail))
    elif name == "effective_batch_resources_gpu":
        probs.extend(_resource_detail_problems(detail))
    elif name == "environment_versions":
        for k in ("python", "torch", "torch_cuda", "cuda_available",
                  "torch_geometric", "numpy"):
            if k not in detail:
                probs.append(f"environment_versions missing {k}")
        if detail.get("cuda_available") is not True:
            probs.append("environment_versions cuda_available not true")
    elif name == "task_package":
        expected = _search_expected_tasks(master)
        if detail.get("stage") != "search" or detail.get("n_tasks") != 8 or \
                detail.get("task_ids") != sorted(expected) or \
                detail.get("batch_id") != paths.SEARCH_BATCH:
            probs.append("task_package detail mismatch")
    elif name == "data_subset_123":
        if detail.get("n_files") != 123 or detail.get("ok") is not True:
            probs.append("data_subset_123 detail mismatch")
    elif name == "server_gpu_mapping":
        if detail.get("physical_gpu") != 0 or detail.get("visible_devices") != "0" or \
                not isinstance(detail.get("device_name"), str) or not detail.get("device_name") or \
                not (isinstance(detail.get("free_gib"), (int, float)) and
                     math.isfinite(float(detail["free_gib"])) and float(detail["free_gib"]) >= 2.0):
            probs.append("server_gpu_mapping detail mismatch")
    elif name == "disk":
        if not (isinstance(detail.get("free_gib"), (int, float)) and
                math.isfinite(float(detail["free_gib"])) and float(detail["free_gib"]) >= 0.0):
            probs.append("disk detail invalid")
    return probs


def _preflight_record(args, checks):
    failed = []
    skipped = []
    for name, v in checks.items():
        if not isinstance(v, dict) or v.get("ok") is not True:
            failed.append({"name": name,
                           "error": v.get("error") if isinstance(v, dict) else repr(v)})
            continue
        if v.get("skipped") is True:
            skipped.append(name)
            if bool(getattr(args, "server", False)):
                failed.append({"name": name, "error": "skipped check in server preflight"})
            continue
        detail = v.get("detail")
        if isinstance(detail, dict) and "skipped" in detail:
            skipped.append(name)
            if bool(getattr(args, "server", False)):
                failed.append({"name": name, "error": "skipped detail in server preflight"})
            continue
        false_ok = _find_false_ok(detail)
        if false_ok:
            failed.append({"name": name,
                           "error": f"detail ok is not true at {false_ok[0]['path']}: {false_ok[0]['value']!r}"})
    if bool(getattr(args, "server", False)):
        missing = sorted(set(REQUIRED_CHECKS) - set(checks))
        if missing:
            failed.append({"name": "required_checks", "error": f"missing {missing}"})
    ok = not failed
    return {
        "schema": paths.PREFLIGHT_RECEIPT_SCHEMA,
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
        "local_limited_resource": False,
        "failed_checks": failed,
        "skipped_checks": sorted(skipped),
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
        if origin_obj.get("stage") != "search" or len(origin_obj.get("tasks", [])) != 8:
            problems.append("origin batch is not the full 8-task search batch")
        else:
            expected_search = _search_expected_tasks(master)
            if {t.get("task_id") for t in origin_obj["tasks"]} != set(expected_search):
                problems.append("origin search task IDs mismatch")
            if set(rec.get("task_ids", [])) != set(expected_search) \
                    or len(rec.get("task_ids", [])) != 8:
                problems.append("receipt search task_ids not full 8-task matrix")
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
            tid = f"r7_seed_{model}_{cid}_s{seed}"
            expected_tasks[tid] = {
                "schema": "r2-round7-task-v1", "task_id": tid,
                "batch_id": bobj.get("batch_id"), "stage": "seed",
                "model": model, "config_id": cid,
                "config_sha256": cfg_mod.config_hash(r),
                "seed": int(seed), "physical_gpu": counter % 7,
                "worker_type": "gpu", "queue_order": counter // 7,
                "depends_on_selection_sha256": sel_shas[model],
            }
            counter += 1
    tasks = bobj.get("tasks", [])
    if len(tasks) != 4 or {t.get("task_id") for t in tasks} != set(expected_tasks):
        problems.append("seed batch must contain exactly 4 tasks (2 models x 2 seeds)")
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
                problems.append(f"seed task {tid} not in expected 4-task batch")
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


def _validate_receipt_record(rec, args, master, *, _producing=False):
    problems = []
    if not isinstance(rec, dict):
        return {"schema": paths.PREFLIGHT_VALIDATION_SCHEMA, "result": "FAIL",
                "problems": ["receipt is not a JSON object"]}
    if rec.get("schema") != paths.PREFLIGHT_RECEIPT_SCHEMA:
        problems.append("receipt schema mismatch (v2 required; old/failed receipt rejected)")
    if rec.get("result") != "PASS" or rec.get("server_mode") is not True:
        problems.append("not server PASS")
    sv = rec.get("self_validation")
    if rec.get("fixture", False) is not False:
        problems.append("fixture receipt not allowed")
    for key in ("failed_checks", "skipped_checks"):
        if rec.get(key) != []:
            problems.append(f"receipt {key} missing or nonempty")
    if not _producing or "self_validation" in rec:
        if (not isinstance(sv, dict) or
                sv.get("schema") != paths.PREFLIGHT_VALIDATION_SCHEMA or
                sv.get("result") != "PASS" or sv.get("problems") != []):
            problems.append("receipt self_validation missing or invalid")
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
    if rec.get("local_limited_resource") is not False:
        problems.append("restricted local receipt cannot validate a launch")
    checks = rec.get("checks")
    if not isinstance(checks, dict):
        problems.append("receipt checks missing")
        checks = {}
    missing = sorted(set(REQUIRED_CHECKS) - set(checks))
    if missing:
        problems.append(f"receipt missing required checks: {missing}")
    for name in sorted(checks):
        v = checks.get(name)
        if not isinstance(v, dict):
            problems.append(f"receipt check {name} malformed")
            continue
        if v.get("ok") is not True:
            problems.append(f"receipt check {name} failed: {v.get('error')}")
        if v.get("skipped") is True:
            problems.append(f"receipt check {name} skipped; server receipt must execute it")
        detail = v.get("detail")
        if isinstance(detail, dict) and "skipped" in detail:
            problems.append(f"receipt check {name} detail skipped; server receipt must execute it")
            continue
        false_ok = _find_false_ok(detail)
        if false_ok:
            problems.append(f"receipt check {name} detail ok is not true at "
                            f"{false_ok[0]['path']}: {false_ok[0]['value']!r}")
        if name in REQUIRED_CHECKS:
            for p in _detail_contract_problems(
                    name, detail, master, processed_root=getattr(args, "processed_root", None)):
                problems.append(f"receipt check {name}: {p}")
    if not (args.sync_manifest and Path(args.sync_manifest).is_file()):
        problems.append("sync manifest missing")
    elif paths.sha256_file(Path(args.sync_manifest)) != rec.get("sync_manifest_sha256"):
        problems.append("sync manifest changed since preflight")
    if not args.batch or not Path(args.batch).is_file():
        problems.append("batch missing")
        return {"schema": paths.PREFLIGHT_VALIDATION_SCHEMA,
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
        if len(tasks) != 8 or {t.get("task_id") for t in tasks} != set(expected):
            problems.append("search batch must be exact 8-task matrix")
        else:
            for t in tasks:
                _compare_task_dict(t, expected[t["task_id"]],
                                   f"search batch task {t['task_id']}", problems)
        if set(rec.get("task_ids", [])) != set(expected) or len(rec.get("task_ids", [])) != 8:
            problems.append("receipt task_ids not exact 8-task matrix")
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
    return {"schema": paths.PREFLIGHT_VALIDATION_SCHEMA,
            "result": "PASS" if not problems else "FAIL", "problems": problems}


def _validate_receipt(args, master):
    rec = paths.read_json(Path(args.receipt))
    return _validate_receipt_record(rec, args, master)


def _finalize_preflight_receipt(args, checks, master, out, replace=False):
    """Apply the same success standard as consumers before any PASS receipt.

    Server-mode receipts are re-validated by the consumer-side checker before
    writing.  On failure the written record keeps result=FAIL, concrete
    failed fields and problems; no PASS receipt is ever written.
    """
    rec = _preflight_record(args, checks)
    if bool(getattr(args, "server", False)):
        if rec["result"] == "PASS":
            val = _validate_receipt_record(rec, args, master, _producing=True)
            rec["self_validation"] = val
            if val.get("result") != "PASS":
                rec["result"] = "FAIL"
                rec.setdefault("failed_checks", []).append({
                    "name": "self_validation",
                    "error": "; ".join(val.get("problems", [])[:5])})
                rec["self_validation"] = val
        else:
            rec["self_validation"] = {
                "schema": paths.PREFLIGHT_VALIDATION_SCHEMA,
                "result": "FAIL",
                "problems": ["generation checks failed: " + ", ".join(
                    sorted(x.get("name", "?") for x in rec.get("failed_checks", [])))],
            }
    out = Path(out)
    if out.exists() and not replace:
        raise SystemExit(f"receipt exists: {out}")
    paths.write_json_atomic(out, rec)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--task-dir", default="remote_jobs/r2_round7/tasks")
    ap.add_argument("--batch", default="remote_jobs/r2_round7/batch_search.json")
    ap.add_argument("--sync-manifest", default="remote_jobs/r2_round7/sync_manifest.json")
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
    ap.add_argument("--required-free-mib", default=None, metavar="RECEIPT")
    ap.add_argument("--min-free-mib", type=int, default=MIN_FREE_MIB_DEFAULT)
    ap.add_argument("--headroom-mib", type=int, default=PEAK_HEADROOM_MIB)
    args = ap.parse_args(argv)
    args._task_ids = []
    if args.required_free_mib:
        try:
            print(json.dumps(required_free_memory(
                args.required_free_mib, args.min_free_mib, args.headroom_mib),
                ensure_ascii=False))
            return 0
        except Exception as exc:  # noqa: BLE001
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False))
            return 2
    args.processed_root = str(Path(args.processed_root).resolve())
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
        info = graph_mod.build_homogeneous(b)
        ed = graph_mod.build_hetero_edge_index_dict(b)
        ref = graph_mod.single_graph_reference_check(b, info, ed)
        if len(info["beam_i"]) != 3477:
            raise RuntimeError("homogeneous graph beam conversion mismatch")
        return {"geometry_sha256": paths.GEOMETRY_SHA256,
                "role_counts": info["role_counts"],
                "edge_index_sha256": ref["edge_sha256"],
                "edge_type_sha256": ref["edge_type_sha256"],
                "relation_hashes": ref["relation_hashes"],
                "edge_features_used": False}
    _check(checks, "geometry_cache", graph_conversion_check)
    _check(checks, "graph_relation_reference", lambda: _graph_relation_preflight_check(data))
    _check(checks, "regional_geometry_reference", _regional_geometry_preflight_check)
    def model_params_check():
        out = {}
        for m in cfg_mod.MODELS:
            for c in paths.CONFIG_IDS:
                st = cfg_mod.parameter_stats(
                    cfg_mod.build_model(m, cfg_mod.resolve(master, m, c), init_seed=20261117))
                exp = int(paths.EXPECTED_PARAMS[(m, c)])
                extra = int(paths.EXPECTED_EXTRA_LOAD_PARAMS[c]) if m == "region_all" else 0
                out[f"{m}/{c}"] = {**st, "expected_total_params": exp,
                                   "expected_extra_load_params": extra,
                                   "matches_reference": bool(st["parameter_elements"] == exp)}
        return {"models": out}
    _check(checks, "model_params", model_params_check)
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
        _check(checks, "regional_init_isolation",
               lambda: _regional_init_isolation_preflight_check(master, "cuda:0"))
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
               lambda: run_resource_probes(master, data, "cuda:0"))
    else:
        _skip_check(checks, "forward_backward_gpu")
        _skip_check(checks, "regional_init_isolation")
        _check(checks, "reload_cpu_gpu", lambda: _reload_check(master, data, ("cpu",)))
        _skip_check(checks, "server_gpu_mapping")
        _skip_check(checks, "effective_batch_resources_gpu")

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
    out = Path(args.json_out) if args.json_out else (
        paths.ROUND7_OUT / "preflight" /
        f"preflight_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}.json")
    rec = _finalize_preflight_receipt(args, checks, master, out, replace=args.replace)
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "failed_checks": rec.get("failed_checks", []),
                      "self_validation": (rec.get("self_validation") or {}).get("result"),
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
