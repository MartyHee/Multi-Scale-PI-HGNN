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


def _regional_init_isolation_preflight_check(master, device="cuda:0"):
    """GPU0 check: construction RNG isolation, reference hashes and paired dropout streams."""
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("regional init isolation check requires exactly one visible CUDA GPU")
    device = str(device)
    if not device.startswith("cuda"):
        raise RuntimeError("regional init isolation check requires GPU0 device")
    batch = _synthetic_hetero_batch(device)
    configs = {}
    all_ok = True
    for cid in paths.CONFIG_IDS:
        r_v = cfg_mod.resolve(master, "v3", cid)
        r_r = cfg_mod.resolve(master, "region_all", cid)
        width = int(r_v["width"]); layers = int(r_v["layers"])
        per_seed = {}
        for seed in paths.SEEDS:
            recs = {}
            for name, resolved in (("v3", r_v), ("region_all", r_r)):
                training_mod._seed(seed)
                cpu_before = torch.get_rng_state().clone()
                cuda_before = torch.cuda.get_rng_state().clone()
                with patch.object(torch.cuda, "manual_seed_all",
                                  wraps=torch.cuda.manual_seed_all) as hook:
                    net = cfg_mod.build_model(name, resolved, init_seed=seed).to(device)
                cpu_after = torch.get_rng_state().clone()
                cuda_after = torch.cuda.get_rng_state().clone()
                recs[name] = {
                    "cpu_preserved": bool(torch.equal(cpu_before, cpu_after)),
                    "cuda_preserved": bool(torch.equal(cuda_before, cuda_after)),
                    "cuda_seed_calls": _cuda_seed_call_args(hook),
                    "backbone_sha256": model_mod.backbone_state_sha256(net),
                    "context_local_sha256": model_mod.legacy_context_state_sha256(net.context),
                    "full_sha256": model_mod.parameter_state_sha256(net),
                    "alpha": model_mod.alpha_value(net),
                }
                del net
            ref = paths.INITIAL_STATE_HASHES[f"{cid}_{seed}"]
            ref_ok = (recs["v3"]["backbone_sha256"] == ref["hgt"] == recs["region_all"]["backbone_sha256"] and
                      recs["v3"]["context_local_sha256"] == ref["context"] and
                      recs["region_all"]["context_local_sha256"] == ref["context_with_load"])
            alpha_ok = recs["v3"]["alpha"] is None and recs["region_all"]["alpha"] == 0.0
            calls = recs["v3"]["cuda_seed_calls"] + recs["region_all"]["cuda_seed_calls"]
            seed_ok = (ref_ok and alpha_ok and not calls and
                       recs["v3"]["cpu_preserved"] and recs["v3"]["cuda_preserved"] and
                       recs["region_all"]["cpu_preserved"] and recs["region_all"]["cuda_preserved"] and
                       recs["v3"]["backbone_sha256"] == recs["region_all"]["backbone_sha256"])
            per_seed[str(seed)] = {
                "ok": bool(seed_ok),
                "backbone_sha256": recs["v3"]["backbone_sha256"],
                "v3_context_local_sha256": recs["v3"]["context_local_sha256"],
                "region_all_context_local_sha256": recs["region_all"]["context_local_sha256"],
                "v3_full_sha256": recs["v3"]["full_sha256"],
                "region_all_full_sha256": recs["region_all"]["full_sha256"],
                "v3_alpha": recs["v3"]["alpha"], "region_all_alpha": recs["region_all"]["alpha"],
                "reference_backbone_match": bool(recs["v3"]["backbone_sha256"] == ref["hgt"] and
                                                 recs["region_all"]["backbone_sha256"] == ref["hgt"]),
                "v3_reference_context_match": bool(recs["v3"]["context_local_sha256"] == ref["context"]),
                "region_all_reference_context_with_load_match": bool(
                    recs["region_all"]["context_local_sha256"] == ref["context_with_load"]),
                "cpu_preserved": bool(recs["v3"]["cpu_preserved"] and recs["region_all"]["cpu_preserved"]),
                "cuda_preserved": bool(recs["v3"]["cuda_preserved"] and recs["region_all"]["cuda_preserved"]),
                "cuda_manual_seed_calls_during_construction": calls,
            }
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
    return {"schema": "r2-round7-regional-init-isolation-v1", "ok": bool(all_ok),
            "device": device, "seeds": list(paths.SEEDS),
            "gpu0_rng_check_executed": True, "torch": torch.__version__,
            "cuda_rng_state_bytes": int(torch.cuda.get_rng_state().numel()),
            "configs": configs}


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


def _regional_init_detail_problems(detail, master):
    if not isinstance(detail, dict):
        return ["regional_init_isolation detail missing"]
    probs = []
    if detail.get("schema") != "r2-round7-regional-init-isolation-v1":
        probs.append("regional init schema mismatch")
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
                v = cfg_mod.build_model("v3", r_v, init_seed=seed)
                r = cfg_mod.build_model("region_all", r_r, init_seed=seed)
                bb_v = model_mod.backbone_state_sha256(v)
                bb_r = model_mod.backbone_state_sha256(r)
                ctx_v = model_mod.legacy_context_state_sha256(v.context)
                ctx_r = model_mod.legacy_context_state_sha256(r.context)
                ref = paths.INITIAL_STATE_HASHES[f"{cid}_{seed}"]
                if se.get("ok") is not True or se.get("backbone_sha256") != bb_v or \
                        bb_v != bb_r or bb_v != ref["hgt"]:
                    probs.append(f"regional init {cid} seed {seed} backbone hash mismatch")
                if se.get("v3_context_local_sha256") != ctx_v or ctx_v != ref["context"]:
                    probs.append(f"regional init {cid} seed {seed} v3 context hash mismatch")
                if se.get("region_all_context_local_sha256") != ctx_r or \
                        ctx_r != ref["context_with_load"]:
                    probs.append(f"regional init {cid} seed {seed} region_all context hash mismatch")
                if se.get("v3_full_sha256") != model_mod.parameter_state_sha256(v) or \
                        se.get("region_all_full_sha256") != model_mod.parameter_state_sha256(r):
                    probs.append(f"regional init {cid} seed {seed} full hash mismatch")
                if se.get("v3_alpha") is not None or se.get("region_all_alpha") != 0.0:
                    probs.append(f"regional init {cid} seed {seed} alpha init mismatch")
                for k in ("reference_backbone_match", "v3_reference_context_match",
                          "region_all_reference_context_with_load_match", "cpu_preserved",
                          "cuda_preserved"):
                    if se.get(k) is not True:
                        probs.append(f"regional init {cid} seed {seed} {k} invalid")
                if se.get("cuda_manual_seed_calls_during_construction") != []:
                    probs.append(f"regional init {cid} seed {seed} CUDA seeding calls present")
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


def _preflight_record(args, checks):
    ok = all(v["ok"] for v in checks.values())
    return {
        "schema": "r2-round7-preflight-receipt-v1",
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
            tid = f"r6_seed_{model}_{cid}_s{seed}"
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
                problems.append(f"seed task {tid} not in expected 6-task batch")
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
    if rec.get("local_limited_resource") is not False:
        problems.append("restricted local receipt cannot validate a launch")
    probs_fb += _resource_detail_problems(
        checks.get("effective_batch_resources_gpu", {}).get("detail"))
    gr = checks.get("graph_relation_reference", {}).get("detail", {})
    if gr.get("edge_sha256") != paths.SINGLE_GRAPH_EDGES_SHA256 or \
            gr.get("edge_type_sha256") != paths.EDGE_TYPE_SHA256 or \
            gr.get("relation_hashes") != list(paths.RELATION_LOCAL_EDGE_SHA256) or \
            gr.get("beam_endpoints_match_geometry_IJ") is not True:
        problems.append("receipt graph relation reference detail mismatch")
    problems.extend(_regional_geometry_detail_problems(
        checks.get("regional_geometry_reference", {}).get("detail")))
    problems.extend(_regional_init_detail_problems(
        checks.get("regional_init_isolation", {}).get("detail"), master))
    problems.extend(_model_params_detail_problems(
        checks.get("model_params", {}).get("detail"), master))
    problems.extend(probs_fb)
    if not (args.sync_manifest and Path(args.sync_manifest).is_file()):
        problems.append("sync manifest missing")
    elif paths.sha256_file(Path(args.sync_manifest)) != rec.get("sync_manifest_sha256"):
        problems.append("sync manifest changed since preflight")
    if not args.batch or not Path(args.batch).is_file():
        problems.append("batch missing")
        return {"schema": "r2-round7-preflight-validation-v1",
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
    return {"schema": "r2-round7-preflight-validation-v1",
            "result": "PASS" if not problems else "FAIL", "problems": problems}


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
        _check(checks, "forward_backward_gpu", lambda: {"skipped": "non-server preflight"})
        _check(checks, "regional_init_isolation",
               lambda: {"skipped": "non-server preflight"})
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
        paths.ROUND7_OUT / "preflight" /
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
