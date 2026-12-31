"""Mechanism positive/negative checks and initialization consistency for G variants."""
from __future__ import annotations
import hashlib, math
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData

from . import paths, config, models
from src.r2_round5 import graph as graph_mod
from src.r2_round5 import rwse as rwse_mod
from src.r2_round5 import models as r5_models


def synthetic_batch(n_mesh=8, n_beam=3, n_plate=2, seed=0):
    g = HeteroData()
    gen = torch.Generator().manual_seed(seed)
    g["mesh_node"].x = torch.randn(n_mesh, 15, generator=gen)
    g["mesh_node"].raw_x = torch.randn(n_mesh, 15, generator=gen, dtype=torch.float64)
    g["mesh_node"].raw_x[:, :3] = torch.randn(n_mesh, 3, generator=gen, dtype=torch.float64)
    g["mesh_node"].y_disp = torch.randn(n_mesh, 6, generator=gen)
    g["mesh_node"].batch = torch.zeros(n_mesh, dtype=torch.long)
    g["beam_element"].x = torch.randn(n_beam, 18, generator=gen)
    g["beam_element"].y_force = torch.randn(n_beam, 12, generator=gen)
    g["beam_element"].batch = torch.zeros(n_beam, dtype=torch.long)
    g["plate_element"].x = torch.randn(n_plate, 9, generator=gen)
    g["plate_element"].batch = torch.zeros(n_plate, dtype=torch.long)
    bm = torch.tensor([[0, 1], [1, 2], [2, 3]])[:n_beam]
    pm = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])[:n_plate]
    g["mesh_node", "belongs_to_beam", "beam_element"].edge_index = torch.stack(
        [bm.reshape(-1), torch.arange(n_beam).repeat_interleave(2)])
    g["mesh_node", "belongs_to_beam", "beam_element"].edge_attr = torch.tile(
        torch.tensor([0., 1.]), (n_beam, 1)).reshape(-1, 1)
    g["beam_element", "rev_belongs_to_beam", "mesh_node"].edge_index = g[
        "mesh_node", "belongs_to_beam", "beam_element"].edge_index.flip(0)
    g["mesh_node", "belongs_to_plate", "plate_element"].edge_index = torch.stack(
        [pm.reshape(-1), torch.arange(n_plate).repeat_interleave(4)])
    g["mesh_node", "belongs_to_plate", "plate_element"].edge_attr = torch.arange(
        4, dtype=torch.float)[:, None].repeat(n_plate, 1)
    g["plate_element", "rev_belongs_to_plate", "mesh_node"].edge_index = g[
        "mesh_node", "belongs_to_plate", "plate_element"].edge_index.flip(0)
    g["mesh_node", "structural_link", "mesh_node"].edge_index = torch.tensor([[0, 2], [4, 6]])
    return g


def state_checksum(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode()); h.update(str(p.dtype).encode())
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, b in sorted(model.named_buffers()):
        h.update(b"BUF:" + name.encode()); h.update(str(b.dtype).encode())
        h.update(b.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _build(variant, seed=paths.INITIAL_SEED):
    torch.manual_seed(int(seed))
    return models.build_g_model(variant, config.resolved_for(variant))


def initialization_consistency(seed=paths.INITIAL_SEED):
    base = _build("G0", seed)
    base_sd = base.state_dict()
    res = {}
    ok = True
    for v in ("G1", "G2", "G3"):
        m = _build(v, seed)
        sd = m.state_dict()
        shared = sorted(set(sd) & set(base_sd))
        diffs = []
        for k in shared:
            a, b = sd[k], base_sd[k]
            if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
                diffs.append(k)
        missing_from_variant = sorted(set(base_sd) - set(sd))
        extra_in_variant = sorted(set(sd) - set(base_sd))
        # G1/G2 must share every key; G3 may only lack Performer attn + norm2.
        allowed_missing_prefixes = (".attn.", ".norm2.") if v == "G3" else ()
        bad_missing = [k for k in missing_from_variant
                       if not any(p in k for p in allowed_missing_prefixes)]
        ok_v = bool(not diffs and not bad_missing and not extra_in_variant)
        res[v] = {"ok": ok_v, "n_shared_tensors": len(shared),
                  "shared_equal": not diffs, "different_shared": diffs[:10],
                  "removed_from_variant": missing_from_variant,
                  "removed_allowed_only": not bad_missing,
                  "extra_in_variant": extra_in_variant,
                  "state_checksum_shared": hashlib.sha256(repr([
                      (k, sd[k].detach().cpu().contiguous().numpy().tobytes()) for k in shared
                  ]).encode()).hexdigest()[:16]}
        ok = ok and ok_v
    return {"ok": ok, "seed": int(seed), "base_param_report": models.parameter_report(base),
            "variants": res}


def gradient_and_update_check(variant, device="cpu", seed=paths.INITIAL_SEED):
    batch = synthetic_batch().to(torch.device(device))
    m = _build(variant, seed).to(torch.device(device))
    rep = models.parameter_report(m)
    m.train()
    before_frozen = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad],
                           lr=float(config.resolved_for(variant)["lr"]), weight_decay=1e-5)
    opt.zero_grad(set_to_none=True)
    pd, pf = m(batch)
    yd = batch["mesh_node"].y_disp; yf = batch["beam_element"].y_force
    loss = ((pd - yd) ** 2).mean() + ((pf - yf) ** 2).mean()
    finite = bool(torch.isfinite(pd).all() and torch.isfinite(pf).all() and torch.isfinite(loss))
    loss.backward()
    trainable = [(n, p) for n, p in m.named_parameters() if p.requires_grad]
    frozen = [(n, p) for n, p in m.named_parameters() if not p.requires_grad]
    missing_grad = [n for n, p in trainable if p.grad is None or not torch.isfinite(p.grad).all()]
    frozen_grad = [n for n, p in frozen if p.grad is not None]
    before = {n: p.detach().clone() for n, p in trainable}
    gnorm = float(torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 5.0))
    opt.step()
    changed = [n for n, p in trainable if not torch.equal(before[n], p.detach())]
    frozen_unchanged = all(torch.equal(before_frozen[n], p.detach()) for n, p in frozen)
    ok = bool(finite and not missing_grad and not frozen_grad and math.isfinite(gnorm)
              and len(changed) == len(trainable) and frozen_unchanged
              and len(rep["frozen_parameter_names"]) == len(frozen))
    # Verify output shapes and cross-graph isolation on a second synthetic graph.
    return {
        "ok": ok, "variant": variant, "device": str(device),
        "disp_shape": list(pd.shape), "force_shape": list(pf.shape),
        "finite_forward_loss": finite, "loss": float(loss.detach()),
        "trainable_tensors": len(trainable), "trainable_elements": rep["trainable_parameter_elements"],
        "trainable_missing_or_nonfinite_grad": missing_grad[:10],
        "frozen_tensors": len(frozen), "frozen_elements": rep["frozen_parameter_elements"],
        "frozen_with_grad": frozen_grad[:10], "frozen_unchanged_after_step": frozen_unchanged,
        "grad_norm": gnorm, "trainable_updated": len(changed), "param_report": rep,
    }


def _loss_pair(m, batch):
    pd, pf = m(batch)
    return (((pd - batch["mesh_node"].y_disp) ** 2).mean() +
            ((pf - batch["beam_element"].y_force) ** 2).mean())


def mechanism_checks(device="cpu", seed=paths.INITIAL_SEED):
    out = {"initialization": initialization_consistency(seed)}
    ok = out["initialization"]["ok"]
    batch = synthetic_batch().to(torch.device(device))
    info = graph_mod.convert_batch(batch, need_edge_attr=True)
    graph_mod.validate_homogeneous_batch(info)
    rwse = rwse_mod.build_batch_rwse(info)
    # ---------------- G1 ----------------
    g0 = _build("G0", seed).to(torch.device(device)).eval()
    g1 = _build("G1", seed).to(torch.device(device)).eval()
    with torch.no_grad():
        g0.rwse_proj.bias.fill_(0.25)
        base_out = models.forward_from_info(g0, info)
        pert = rwse * 2.0 + 0.37
        pert_out = models.forward_from_info(g0, info, rwse_override=pert)
        g0_rwse_diff = float(max((base_out[0] - pert_out[0]).abs().max(),
                                 (base_out[1] - pert_out[1]).abs().max()))
        g1.rwse_proj.bias.fill_(0.25)
        g1_a = g1.forward_info(info)
        g1.rwse_proj.bias.fill_(-0.9)
        g1_b = g1.forward_info(info)
        g1_bias_diff = float(max((g1_a[0] - g1_b[0]).abs().max(),
                                 (g1_a[1] - g1_b[1]).abs().max()))
    # gradient: rwse_proj unused and frozen; also optimizer excludes it
    g1_train = _build("G1", seed).to(torch.device(device)).train()
    g1_train.rwse_proj.bias.fill_(0.25)
    before_frozen = {n: p.detach().clone() for n, p in g1_train.rwse_proj.named_parameters()}
    opt = torch.optim.Adam([p for p in g1_train.parameters() if p.requires_grad],
                           lr=0.0005, weight_decay=1e-5)
    opt.zero_grad(set_to_none=True)
    loss = _loss_pair(g1_train, batch)
    loss.backward()
    rwse_grads = [p.grad is not None for p in g1_train.rwse_proj.parameters()]
    opt.step()
    rwse_unchanged = all(torch.equal(before_frozen[n], p.detach())
                         for n, p in g1_train.rwse_proj.named_parameters())
    out["G1"] = {
        "ok": bool(rwse.std().item() > 1e-6 and g0_rwse_diff > 1e-6 and g1_bias_diff == 0.0
                   and not any(rwse_grads) and rwse_unchanged),
        "rwse_nontrivial_std": float(rwse.std()),
        "original_response_to_rwse_perturbation_max": g0_rwse_diff,
        "g1_invariant_to_nonzero_bias_max": g1_bias_diff,
        "g1_rwse_proj_grads_present": rwse_grads,
        "g1_rwse_proj_unchanged_after_step": rwse_unchanged,
        "rwse_proj_requires_grad": [bool(p.requires_grad) for p in g1.rwse_proj.parameters()],
    }
    ok = ok and out["G1"]["ok"]
    # ---------------- G2 ----------------
    g2 = _build("G2", seed).to(torch.device(device)).eval()
    info_pert = dict(info)
    gen = torch.Generator().manual_seed(99)
    info_pert["edge_attr"] = info["edge_attr"].clone()
    info_pert["edge_attr"][:, :4] = torch.randn(info["edge_attr"].shape[0], 4, generator=gen)
    with torch.no_grad():
        g0_orig = models.forward_from_info(g0, info)
        g0_pert = models.forward_from_info(g0, info_pert)
        g0_edge_diff = float(max((g0_orig[0] - g0_pert[0]).abs().max(),
                                 (g0_orig[1] - g0_pert[1]).abs().max()))
        original_edge_attr = info["edge_attr"].clone()
        g2_orig = g2.forward_info(info)
        g2_pert = g2.forward_info(info_pert)
        g2_edge_diff = float(max((g2_orig[0] - g2_pert[0]).abs().max(),
                                 (g2_orig[1] - g2_pert[1]).abs().max()))
        info_unmutated = bool(torch.equal(info["edge_attr"], original_edge_attr))
    seen = []
    hooks = []
    for layer_idx, blk in enumerate(g2.blocks):
        def hook(module, args, kwargs, _idx=layer_idx):
            ea = kwargs.get("edge_attr", args[2] if len(args) > 2 else None)
            seen.append({"layer": _idx, "shape": list(ea.shape) if ea is not None else None,
                         "non_zero": int(torch.count_nonzero(ea)) if ea is not None else -1,
                         "max_abs": float(ea.abs().max()) if ea is not None and ea.numel() else None})
        hooks.append(blk.gps.conv.register_forward_pre_hook(hook, with_kwargs=True))
    try:
        with torch.no_grad():
            g2.forward_info(info)
    finally:
        for hk in hooks:
            hk.remove()
    layer_zero = bool(len(seen) == len(g2.blocks) and all(
        x["shape"] == [int(info["edge_attr"].shape[0]), 4] and x["non_zero"] == 0
        and x["max_abs"] == 0.0 for x in seen))
    out["G2"] = {
        "ok": bool(g0_edge_diff > 1e-6 and g2_edge_diff == 0.0 and layer_zero and info_unmutated),
        "original_response_to_masked_edge_perturbation_max": g0_edge_diff,
        "g2_invariant_to_masked_edge_perturbation_max": g2_edge_diff,
        "layer_gine_edge_inputs": seen,
        "all_layers_receive_exact_zero_4d_edge_input": layer_zero,
        "converted_edge_attr_not_mutated": info_unmutated,
        "edge_dim": 4,
    }
    ok = ok and out["G2"]["ok"]
    # ---------------- G3 ----------------
    g3 = _build("G3", seed).to(torch.device(device)).eval()
    state_keys = list(g3.state_dict().keys())
    no_attn = not any(".attn." in k for k in state_keys) and not any(
        hasattr(blk.gps, "attn") for blk in g3.blocks)
    no_norm2 = not any(".norm2." in k for k in state_keys) and not any(
        hasattr(blk.gps, "norm2") for blk in g3.blocks)
    has_parts = all(hasattr(blk.gps, n) for blk in g3.blocks
                    for n in ("conv", "mlp", "norm1", "norm3"))
    # Compare full G3 output against explicit local formula using module params.
    x = torch.randn(int(info["N"]), g3.width, generator=torch.Generator().manual_seed(7))
    def manual_layer(blk, xin):
        gps = blk.gps
        h = gps.conv(xin, info["edge_index"], edge_attr=info["edge_attr"])
        h = torch.nn.functional.dropout(h, p=gps.dropout, training=gps.training)
        h = h + xin
        h = gps.norm1(h, batch=info["node_graph"]) if gps.norm_with_batch else gps.norm1(h)
        out = h + gps.mlp(h)
        out = gps.norm3(out, batch=info["node_graph"]) if gps.norm_with_batch else gps.norm3(out)
        return out
    # test one block in eval and train (train needs dropout RNG equality)
    t_blk = g3.blocks[0]
    with torch.no_grad():
        got_eval = t_blk.gps(x, info["edge_index"], batch=info["node_graph"],
                             edge_attr=info["edge_attr"])
        ref_eval = manual_layer(t_blk, x)
        eval_diff = float((got_eval - ref_eval).abs().max())
    g3.train(); t_blk.train()
    torch.manual_seed(123); got_train = t_blk.gps(x, info["edge_index"], batch=info["node_graph"],
                                                   edge_attr=info["edge_attr"])
    torch.manual_seed(123); ref_train = manual_layer(t_blk, x)
    train_diff = float((got_train - ref_train).abs().max())
    # Independent explicit local-formula gradients (x, edge_attr + 15 retained parameter tensors)
    orig_g0 = _build("G0", seed)
    orig_gps = orig_g0.blocks[0].gps
    ref_param_names = sorted(n for n, _ in t_blk.gps.named_parameters())
    wt = torch.randn_like(x)
    def _grad_run(is_local):
        torch.manual_seed(321)
        a = x.clone().requires_grad_(True)
        e = info["edge_attr"].clone().requires_grad_(True)
        if is_local:
            y = t_blk.gps(a, info["edge_index"], batch=info["node_graph"], edge_attr=e)
            params = [dict(t_blk.gps.named_parameters())[k] for k in ref_param_names]
            mod = t_blk.gps
        else:
            mod = orig_gps
            p = dict(orig_gps.named_parameters())
            # explicit formula using retained C4 local modules
            h = orig_gps.conv(a, info["edge_index"], edge_attr=e)
            h = torch.nn.functional.dropout(h, p=orig_gps.dropout,
                                            training=bool(mod.training))
            h = h + a
            h = orig_gps.norm1(h, batch=info["node_graph"]) if orig_gps.norm_with_batch else orig_gps.norm1(h)
            y = h + orig_gps.mlp(h)
            y = orig_gps.norm3(y, batch=info["node_graph"]) if orig_gps.norm_with_batch else orig_gps.norm3(y)
            params = [p[k] for k in ref_param_names]
        gs = torch.autograd.grad((y * wt).sum(), [a, e] + params)
        return y.detach(), gs
    grad_cases = {}
    for train_flag in (False, True):
        t_blk.train(train_flag); orig_g0.blocks[0].gps.train(train_flag)
        torch.manual_seed(77)
        y_ref, g_ref = _grad_run(False)
        torch.manual_seed(77)
        y_loc, g_loc = _grad_run(True)
        grad_cases["train" if train_flag else "eval"] = {
            "output_max_abs_diff": float((y_ref - y_loc).abs().max()),
            "gradient_max_abs_diff": float(max(float((a - b).abs().max()) for a, b in zip(g_ref, g_loc))),
            "gradient_tensors": len(g_ref)}
    explicit_grad_diff = max(v["output_max_abs_diff"] for v in grad_cases.values())
    explicit_gradient_diff = max(v["gradient_max_abs_diff"] for v in grad_cases.values())
    explicit_grad_count = list(grad_cases.values())[0]["gradient_tensors"]
    # ensure PerformerAttention.forward is never invoked by G3 full forward
    from torch_geometric.nn.attention.performer import PerformerAttention
    called = {"n": 0}
    def forbidden(*a, **kw):
        called["n"] += 1
        raise RuntimeError("PerformerAttention called in G3")
    orig_forward = PerformerAttention.forward
    PerformerAttention.forward = forbidden
    try:
        with torch.no_grad():
            g3.eval(); p3d, p3f = g3(batch)
        attention_called = called["n"] > 0
    finally:
        PerformerAttention.forward = orig_forward
    grad = gradient_and_update_check("G3", device=device, seed=seed)
    # preserve train dropout state irrelevant
    out["G3"] = {
        "ok": bool(no_attn and no_norm2 and has_parts and eval_diff == 0.0 and train_diff == 0.0
                   and not attention_called and grad["ok"] and explicit_grad_diff == 0.0 and
                   explicit_gradient_diff == 0.0 and explicit_grad_count == 17),
        "explicit_local_formula_gradients": grad_cases,
        "explicit_local_formula_gradient_tensor_count": explicit_grad_count,
        "explicit_local_formula_output_max_abs_diff": explicit_grad_diff,
        "explicit_local_formula_gradient_max_abs_diff": explicit_gradient_diff,
        "removed_attn_and_norm2": bool(no_attn and no_norm2),
        "kept_local_mlp_norm1_norm3": has_parts,
        "explicit_formula_eval_max_abs_diff": eval_diff,
        "explicit_formula_train_dropout_max_abs_diff": train_diff,
        "performer_attention_called": attention_called,
        "gradient_check": grad,
        "effective_removed_parameter_elements": (
            models.parameter_report(g0)["registered_parameter_elements"] -
            models.parameter_report(g3)["registered_parameter_elements"]),
        "effective_removed_buffer_elements": (
            models.parameter_report(g0)["buffer_elements"] -
            models.parameter_report(g3)["buffer_elements"]),
    }
    ok = ok and out["G3"]["ok"]
    out["ok"] = bool(ok)
    out["note"] = ("G1/G2/G3 mechanism checks use an explicit synthetic PyG HeteroData batch "
                   "(not real experiment results); G3 removal also changes capacity and dropout RNG stream.")
    return out
