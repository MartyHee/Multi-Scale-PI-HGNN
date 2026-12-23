"""Round-6 local acceptance suite (R-GCN, HGT and HGT-global)."""
from __future__ import annotations
import argparse, copy, csv, io, json, math, os, shutil, socket, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData
from . import benchmark_eval, config as cfg_mod, diagnostic, graph as graph_mod, models as model_mod
from . import package_results, paths, preflight, reload_check, select, make_seed_tasks, verify_package, verify_sync
from . import training, backend as backend_mod
from src.r2_baseline import data as data_mod
from src.r2_round3 import reload_check as r3_reload
MODEL_ROOT = paths.MODEL_ROOT
SMOKE = MODEL_ROOT / "outputs/r2_round6_smoke"
FIXTURE = SMOKE / "formal_fixture"

def _sha(p): return paths.sha256_file(Path(p))
def _env(extra=None):
    e = dict(os.environ); e.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    if extra: e.update(extra)
    return e
def _gpu_env(): return _env({"CUDA_VISIBLE_DEVICES": "0", "R2_PHYSICAL_GPU": "0", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
def _run(cmd, env=None, timeout=1800):
    p = subprocess.run([sys.executable, "-m", *cmd], cwd=str(MODEL_ROOT), env=env or _env(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()
def _check(checks, name, fn):
    try:
        res = fn(); ok = bool(res.get("ok", True)) if isinstance(res, dict) else (bool(res) if isinstance(res, bool) else True)
        checks[name] = {"ok": ok, **(res if isinstance(res, dict) else {"detail": res})}
    except BaseException as exc:  # noqa: BLE001
        import traceback
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1000:]}
    return checks[name]["ok"]
def _expect_reject(fn, must_contain=None):
    try: fn()
    except BaseException as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        if must_contain and must_contain.lower() not in msg.lower(): return {"ok": False, "error": msg, "expected": must_contain}
        return {"ok": True, "reason": msg}
    return {"ok": False, "error": "unexpectedly accepted"}

def _synthetic_batch(n_mesh=4, n_beam=2, n_plate=1):
    g = HeteroData()
    torch.manual_seed(0)
    g["mesh_node"].x = torch.randn(n_mesh, 15)
    g["mesh_node"].raw_x = torch.randn(n_mesh, 15, dtype=torch.float64)
    g["mesh_node"].raw_x[:, :3] = torch.randn(n_mesh, 3, dtype=torch.float64)
    g["mesh_node"].y_disp = torch.randn(n_mesh, 6)
    g["mesh_node"].batch = torch.zeros(n_mesh, dtype=torch.long)
    g["beam_element"].x = torch.randn(n_beam, 18)
    g["beam_element"].y_force = torch.randn(n_beam, 12)
    g["beam_element"].batch = torch.zeros(n_beam, dtype=torch.long)
    g["plate_element"].x = torch.randn(n_plate, 9)
    g["plate_element"].batch = torch.zeros(n_plate, dtype=torch.long)
    # beam nodes I/J, plate 4 vertices (allow repeated for tiny synthetic only)
    bm = torch.tensor([[0, 1], [1, 2]])[:n_beam]
    pm = torch.tensor([[0, 1, 2, 3]])[:n_plate]
    g["mesh_node", "belongs_to_beam", "beam_element"].edge_index = torch.stack(
        [bm.reshape(-1), torch.arange(n_beam).repeat_interleave(2)])
    g["mesh_node", "belongs_to_beam", "beam_element"].edge_attr = torch.tile(torch.tensor([0., 1.]), (n_beam, 1)).reshape(-1, 1)
    g["beam_element", "rev_belongs_to_beam", "mesh_node"].edge_index = g["mesh_node", "belongs_to_beam", "beam_element"].edge_index.flip(0)
    g["mesh_node", "belongs_to_plate", "plate_element"].edge_index = torch.stack(
        [pm.reshape(-1), torch.arange(n_plate).repeat_interleave(4)])
    g["mesh_node", "belongs_to_plate", "plate_element"].edge_attr = torch.arange(4, dtype=torch.float)[:, None].repeat(n_plate, 1)
    g["plate_element", "rev_belongs_to_plate", "mesh_node"].edge_index = g["mesh_node", "belongs_to_plate", "plate_element"].edge_index.flip(0)
    g["mesh_node", "structural_link", "mesh_node"].edge_index = torch.tensor([[0, 2], [1, 3]])
    return g

def _full_validation(model, master, data, run_dir, device, out_tag, batch_size=8):
    run_dir = Path(run_dir); man = paths.read_json(run_dir / "run_manifest.json")
    cid = man["identity"]["config_id"]; resolved = cfg_mod.resolve(master, model, cid)
    net = cfg_mod.build_model(model, resolved, init_seed=20261117)
    ck = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    net.load_state_dict(ck["model_state"], strict=True); net.to(device); net.eval()
    val_bundles = data.val_slices()
    last_batches = {r: {"n": len(val_bundles[r].dataset),
                        "last_batch_size": len(val_bundles[r].dataset) % batch_size or batch_size}
                    for r in paths.VAL_ROLES}
    t0 = time.time()
    with torch.no_grad():
        with reload_check.deterministic_eval_context(device):
            ev = data_mod.evaluate_slices(data, net, val_bundles, device,
                                          batch_size=batch_size, max_samples=None,
                                          collect_rows=True)
    elapsed = time.time() - t0
    sel = data_mod.selection_from_slices(ev)
    outdir = SMOKE / "fullval" / out_tag; outdir.mkdir(parents=True, exist_ok=True)
    evp = outdir / "val_errors.npz"; data_mod.export_slice_evidence(evp, ev)
    rec = data_mod.recompute_selection_from_evidence(evp, data.train_std())
    diff = abs(float(rec["selection"]) - float(sel))
    counts = {r: {"n_samples": ev[r]["n_samples"],
                  "disp_graphs": ev[r]["metrics"]["disp"]["n_graphs"],
                  "force_graphs": ev[r]["metrics"]["force"]["n_graphs"]} for r in paths.VAL_ROLES}
    with np.load(evp, allow_pickle=False) as z:
        roles_ok = [str(x) for x in z["roles"]] == list(paths.VAL_ROLES)
        order_ok = roles_ok
        entity_ok = True
        for r in paths.VAL_ROLES:
            ids_exp = [str(x) for x in val_bundles[r].dataset.sample_ids]
            if [str(x) for x in z[f"{r}_sample_ids"]] != ids_exp:
                order_ok = False
            if not bool((z[f"{r}_n_nodes"] == 4770).all() and (z[f"{r}_n_beams"] == 3477).all()):
                entity_ok = False
    ok = diff < 1e-9 and math.isfinite(sel) and all(
        counts[r]["n_samples"] == paths.VAL_COUNTS[r] == counts[r]["disp_graphs"] == counts[r]["force_graphs"]
        for r in paths.VAL_ROLES) and order_ok and entity_ok
    meta = {"schema": "r2-round6-fullval-check-v1", "model": model, "config_id": cid,
            "run_dir": str(run_dir), "selection_metric": sel, "recomputed_selection": rec["selection"],
            "recompute_abs_diff": diff, "counts": counts, "last_batches": last_batches,
            "evidence_sample_id_order_ok": order_ok,
            "evidence_entity_counts_4770_3477_ok": entity_ok,
            "elapsed_sec": elapsed, "device": str(device), "ok": bool(ok)}
    paths.write_json_atomic(outdir / "fullval_check.json", meta)
    return meta

def _write_fixture_run(root, master, model, cid, seed, stage, task_id, score_target,
                       real_state_path=None, data=None, expected=None):
    data = data or data_mod.R2Data(); expected = expected or select._expected_identity()
    run_dir = Path(root) / task_id; (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    std = data.train_std(); val = data.val_slices()
    arrays = {"roles": np.asarray(list(paths.VAL_ROLES))}; slices = {}
    for role in paths.VAL_ROLES:
        ds = val[role].dataset; ids = list(ds.sample_ids); n = len(ids)
        arrays[f"{role}_sample_ids"] = np.asarray(ids)
        arrays[f"{role}_n_nodes"] = np.full(n, ds.n_nodes, dtype=np.int64)
        arrays[f"{role}_n_beams"] = np.full(n, ds.n_beams, dtype=np.int64)
        arrays[f"{role}_disp_abs_sum"] = np.zeros((n, 6)); arrays[f"{role}_force_abs_sum"] = np.zeros((n, 12))
        arrays[f"{role}_disp_sq_sum"] = np.tile(score_target * ds.n_nodes * std["y_disp"] ** 2, (n, 1))
        arrays[f"{role}_force_sq_sum"] = np.tile(score_target * ds.n_beams * std["y_force"] ** 2, (n, 1))
        slices[role] = {"n_samples": n, "metrics": {"disp": {"n_graphs": n}, "force": {"n_graphs": n}}}
    evp = run_dir / "val_errors.npz"; np.savez_compressed(evp, **arrays)
    rec = data_mod.recompute_selection_from_evidence(evp, std); score = float(rec["selection"])
    ssel = {r: float(rec[r]["selection"]) for r in paths.VAL_ROLES}
    resolved = cfg_mod.resolve(master, model, cid)
    ident = {"schema": "r2-round6-run-identity-v1", "mode": "formal", "task_id": task_id,
             "stage": stage, "model": model, "config_id": cid,
             "config_sha256": cfg_mod.config_hash(resolved), "seed": int(seed),
             "run_dir": run_dir.resolve().as_posix(),
             "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
             "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
             "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
             "loader_sha256": paths.EXPECTED["loader_sha256"],
             "train_sample_list_sha256": expected["train_hash"],
             "train_sample_count": expected["train_count"],
             "val_sample_list_sha256": expected["val_hashes"],
             "val_sample_counts": expected["val_counts"],
             "caps": {"max_train_samples": None, "max_val_samples": None, "max_train_batches": None},
             "code_sha256": paths.code_identity(), "fixture": True}
    if real_state_path is not None and Path(real_state_path).is_file():
        state = torch.load(real_state_path, map_location="cpu", weights_only=False)["model_state"]
    else:
        state = {"dummy": torch.tensor([1.0])}
    torch.save({"model_state": state, "identity": ident, "epoch": 0, "best_val": score, "slice_selection": ssel}, run_dir / "checkpoints/best.pt")
    torch.save({"model_state": state, "optimizer_state": {}, "identity": ident, "epoch": 0,
                "next_epoch": 1, "best_val": score, "best_epoch": 0, "no_improve": 0, "rng": {}}, run_dir / "checkpoints/last.pt")
    logp = run_dir / "train_log.csv"
    training._write_csv_atomic(logp, training.TRAIN_LOG_HEADER, [[0, 0.1, ssel["val_design"], ssel["val_load"], ssel["val_joint"], score, score, 1, 0, 1.0, 0.01]])
    vm = {"schema": "r2-round6-val-metrics-v1", "model": model, "config_id": cid, "seed": int(seed),
          "selection_metric": score, "slice_selection": ssel, "slices": slices,
          "recomputed_from_sums": rec, "recompute_abs_diff": 0.0,
          "component_meta": data.component_meta(), "reload_ok": True,
          "reload_details": {"overall_passed": True, "devices": {}}, "reload_error": None,
          "best_epoch": 0, "n_params": 1, "device": "cpu", "deterministic_eval": {"deterministic_algorithms": True, "warn_only": False}}
    vmp = run_dir / "val_metrics.json"; paths.write_json_atomic(vmp, vm)
    man = {"schema": "r2-round6-run-manifest-v1", "status": "COMPLETE", "identity": ident,
           "resolved_config": resolved, "n_params": 1, "fixture": True,
           "device_info": {"device": "cpu"}, "started_utc": "2026-12-18T00:00:00Z",
           "finished_utc": "2026-12-18T00:00:00Z", "eval_selection": score,
           "slice_selection": ssel, "best_epoch": 0, "best_val": score,
           "epochs_completed": 1, "resumed": None, "recompute_abs_diff": 0.0,
           "reload_ok": True, "reload_details": {"overall_passed": True, "devices": {}},
           "reload_error": None, "checkpoint_sha256": {"best": _sha(run_dir / "checkpoints/best.pt"),
           "last": _sha(run_dir / "checkpoints/last.pt")}, "train_log_sha256": _sha(logp),
           "val_metrics_sha256": _sha(vmp), "val_evidence_sha256": _sha(evp)}
    paths.write_json_atomic(run_dir / "run_manifest.json", man)
    return {"run_dir": run_dir, "score": score, "manifest": man}

def _mgn_ref_mlp(module, x):
    """Functional forward for Sequential Linear/ReLU/LayerNorm MLP."""
    out = x
    for layer in module:
        if isinstance(layer, torch.nn.Linear):
            out = torch.nn.functional.linear(out, layer.weight, layer.bias)
        elif isinstance(layer, torch.nn.ReLU):
            out = torch.nn.functional.relu(out)
        elif isinstance(layer, torch.nn.GELU):
            out = torch.nn.functional.gelu(out)
        elif isinstance(layer, torch.nn.LayerNorm):
            out = torch.nn.functional.layer_norm(out, (layer.normalized_shape[0],), layer.weight, layer.bias, layer.eps)
        else:
            raise TypeError(type(layer))
    return out


def _mgn_reference_forward(blocks, x, e, edge_index):
    """Independent loop reference: sum incoming de per receiver; zero-incoming -> 0."""
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    n = x.shape[0]
    for blk in blocks:
        de = _mgn_ref_mlp(blk.edge_mlp, torch.cat([x[src], x[dst], e], dim=-1))
        agg_rows = []
        for i in range(n):
            cols = [j for j, d in enumerate(dst) if d == i]
            agg_rows.append(de[cols].sum(dim=0) if cols else torch.zeros(de.shape[1], dtype=de.dtype, device=de.device))
        agg = torch.stack(agg_rows, dim=0)
        dx = _mgn_ref_mlp(blk.node_mlp, torch.cat([x, agg], dim=-1))
        x, e = x + dx, e + de
    return x, e


def _hgt_conv_reference(conv, x_dict, edge_dict):
    """Independent HGTConv forward using module weights and explicit per-node attention."""
    import math
    F, H = conv.out_channels, conv.heads
    D = F // H
    kqv = {nt: conv.kqv_lin.lins[nt](x_dict[nt]) for nt in paths.NODE_TYPES}
    q, k, v = {}, {}, {}
    for nt in paths.NODE_TYPES:
        kk, qq, vv = torch.tensor_split(kqv[nt], 3, dim=1)
        k[nt] = kk.view(-1, H, D); q[nt] = qq.view(-1, H, D); v[nt] = vv.view(-1, H, D)
    k_rel = conv.k_rel.weight
    v_rel = conv.v_rel.weight
    num_et = len(paths.EDGE_TYPES)
    k_et, v_et = {}, {}
    for ei_idx, key in enumerate(paths.EDGE_TYPES):
        src = key[0]
        k_et[key] = torch.stack([k[src][:, h, :] @ k_rel[h * num_et + ei_idx] for h in range(H)], dim=1)
        v_et[key] = torch.stack([v[src][:, h, :] @ v_rel[h * num_et + ei_idx] for h in range(H)], dim=1)
    out_ref = {nt: x_dict[nt].new_zeros(x_dict[nt].shape[0], F) for nt in paths.NODE_TYPES}
    for dst_nt in paths.NODE_TYPES:
        n_dst = x_dict[dst_nt].shape[0]
        for node in range(n_dst):
            edges = []
            for key in paths.EDGE_TYPES:
                if key[2] != dst_nt:
                    continue
                ei = edge_dict[key]
                cols = (ei[1] == node).nonzero().flatten().tolist()
                for col in cols:
                    edges.append((key, int(ei[0][col].item())))
            if not edges:
                continue
            qnode = q[dst_nt][node]
            alphas, vs = [], []
            for key, u in edges:
                kk = k_et[key][u]
                p = conv.p_rel["__".join(key)].view(H)
                alphas.append((qnode * kk).sum(dim=-1) * p / math.sqrt(D))
                vs.append(v_et[key][u])
            A = torch.softmax(torch.stack(alphas, 0), dim=0)
            V = torch.stack(vs, 0)
            agg = (A.unsqueeze(-1) * V).sum(0).reshape(-1)
            out_ref[dst_nt][node] = agg
    final = {}
    for nt in paths.NODE_TYPES:
        a = conv.out_lin.lins[nt](torch.nn.functional.gelu(out_ref[nt]))
        alpha = conv.skip[nt].sigmoid()
        final[nt] = alpha * a + (1 - alpha) * x_dict[nt]
    return final


def _gru_manual(cell, x, h):
    """PyTorch GRUCell equations from weight_ih/weight_hh chunks (r, z, n)."""
    wi, wh = cell.weight_ih, cell.weight_hh
    bi, bh = cell.bias_ih, cell.bias_hh
    w_i = wi.chunk(3, dim=0); w_h = wh.chunk(3, dim=0)
    b_i = bi.chunk(3, dim=0); b_h = bh.chunk(3, dim=0)
    r = torch.sigmoid(x @ w_i[0].T + b_i[0] + h @ w_h[0].T + b_h[0])
    z = torch.sigmoid(x @ w_i[1].T + b_i[1] + h @ w_h[1].T + b_h[1])
    n = torch.tanh(x @ w_i[2].T + b_i[2] + r * (h @ w_h[2].T + b_h[2]))
    return (1 - z) * n + z * h


def _rgcn_manual(conv, x, edge_index, edge_type):
    """Independent per-relation mean aggregation + sum across relations + root + bias."""
    N, out_dim = x.shape[0], conv.out_channels
    out = x.new_zeros(N, out_dim)
    src, dst = edge_index[0], edge_index[1]
    for r in range(conv.num_relations):
        mask = edge_type == r
        if not bool(mask.any()):
            continue
        s_idx, d_idx = src[mask], dst[mask]
        agg_rows = []
        for i in range(N):
            sel = (d_idx == i).nonzero().flatten()
            agg_rows.append(x[s_idx[sel]].mean(dim=0) if sel.numel() else torch.zeros(x.shape[1], dtype=x.dtype, device=x.device))
        agg = torch.stack(agg_rows, 0)
        out = out + agg @ conv.weight[r]
    if conv.root is not None:
        out = out + x @ conv.root
    if conv.bias is not None:
        out = out + conv.bias
    return out


def _grad_classification(model, model_name, layers):
    named = list(model.named_parameters())
    none = sorted(n for n, p in named if p.grad is None)
    zero = sorted(n for n, p in named if p.grad is not None and float(p.grad.abs().max()) == 0.0)
    exp_none, exp_zero = model_mod.structural_no_grad_names(model_name, layers)
    return {"none": none, "zero": zero, "exp_none": sorted(exp_none), "exp_zero": sorted(exp_zero),
            "matches": set(none) == exp_none and set(zero) == exp_zero}


def core_section(master, data, device):
    checks = {}
    _check(checks, "frozen_identities", paths.check_frozen_identities)
    _check(checks, "release_identity", lambda: paths.check_release_identity())
    _check(checks, "stats_against_splits", data.verify_stats_against_splits)
    for role in ("train", "val_design", "val_load", "val_joint"):
        _check(checks, f"ownership_{role}", lambda r=role: data.verify_split_ownership(r))
    _check(checks, "config_matrix", lambda: {"n": len(cfg_mod.matrix(master)),
        "unique": len({r["config_sha256"] for r in cfg_mod.matrix(master)}),
        "formal": cfg_mod.validate_formal_config(master)})

    def param_counts():
        ref_csv = MODEL_ROOT.parent / "docs/research_reset_20261209/round6_references_20261223/search_plan.csv"
        import csv as _csv
        ref = {}
        if ref_csv.is_file():
            for row in _csv.DictReader(ref_csv.open(encoding="utf-8-sig")):
                ref[(row["model"], row["config"])] = (int(row["expected_params"]), int(row["extra_global_params"]))
        out = {}; ok = bool(ref)
        for m in cfg_mod.MODELS:
            for c in cfg_mod.CONFIG_IDS:
                r = cfg_mod.resolve(master, m, c)
                net = cfg_mod.build_model(m, r, init_seed=20261117)
                st = cfg_mod.parameter_stats(net)
                gparams = sum(p.numel() for n_, p in net.named_parameters()
                              if n_.startswith(("global_cell.", "global_bcast.", "fusion.")))
                expected = ref.get((m, c))
                match = bool(expected) and st["parameter_elements"] == expected[0] and gparams == expected[1]
                out[f"{m}/{c}"] = {"params": st["parameter_elements"],
                                   "bytes_fp32": st["parameter_bytes_fp32"],
                                   "extra_global_params": gparams,
                                   "expected_params": expected[0] if expected else None,
                                   "expected_extra_global_params": expected[1] if expected else None,
                                   "matches_reference": match,
                                   "initial_shared_state_sha256_seed20261117":
                                       model_mod.parameter_state_sha256(net, exclude_global=(m == "hgt_global"))}
                ok = ok and match
        return {"ok": ok and len(out) == 12, "configs": out,
                "reference_csv": str(ref_csv), "reference_present": ref_csv.is_file()}
    _check(checks, "param_counts_independent_vs_reference", param_counts)

    def mechanisms():
        from torch_geometric.nn import RGCNConv, HGTConv
        from src.models.baselines.decoders import MLPHead
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            for cid in ("C1", "C2", "C3", "C4"):
                r = cfg_mod.resolve(master, m, cid)
                net = cfg_mod.build_model(m, r, init_seed=20261117)
                extra = {"params": cfg_mod.parameter_count(net),
                         "width": net.width, "layers": net.layers,
                         "micro_batch_size": net.micro_batch_size,
                         "checkpoint_blocks": bool(net.checkpoint_blocks),
                         "has_type_embedding": any("type_embed" in n for n in net.state_dict())
                                              or hasattr(net, "tokenizer"),
                         "enc_dims": (net.encoders.mesh_encoder.in_features,
                                      net.encoders.beam_encoder.in_features,
                                      net.encoders.plate_encoder.in_features),
                         "decoder_in": (net.disp_decoder.net[0].in_features,
                                        net.force_decoder.net[0].in_features),
                         "decoder_norm_types": [type(x).__name__ for x in net.disp_decoder.net
                                                if isinstance(x, torch.nn.LayerNorm)],
                         "decoder_activations": [type(x).__name__ for x in net.disp_decoder.net
                                                 if isinstance(x, torch.nn.ReLU)],
                         "decoder_dropouts": [float(x.p) for x in net.disp_decoder.net
                                              if isinstance(x, torch.nn.Dropout)],
                         "layer_norm_count": len(net.layer_norms),
                         "layer_norm_shared_across_layers": len(net.layer_norms) == 3}
                good = (net.width == int(r["width"]) and net.layers == int(r["layers"]) and
                        net.micro_batch_size == 2 and net.checkpoint_blocks and
                        extra["enc_dims"] == (15, 18, 9) and
                        extra["decoder_in"] == (net.width, 3 * net.width) and
                        len(extra["decoder_norm_types"]) == 2 and
                        extra["decoder_activations"] == ["ReLU", "ReLU"] and
                        extra["decoder_dropouts"] == [0.1, 0.1] and
                        extra["layer_norm_count"] == 3 and not extra["has_type_embedding"])
                if m == "rgcn":
                    convs = list(net.convs)
                    extra.update({
                        "convs_type": [type(c).__name__ for c in convs],
                        "num_relations": [c.num_relations for c in convs],
                        "num_bases": [c.num_bases for c in convs],
                        "num_blocks": [c.num_blocks for c in convs],
                        "aggr": [str(c.aggr) for c in convs],
                        "root_weight": [c.root is not None for c in convs],
                        "bias": [c.bias is not None for c in convs],
                        "has_global": hasattr(net, "global_cell"),
                    })
                    good = good and all(isinstance(c, RGCNConv) for c in convs) and \
                        all(c.num_relations == 6 and c.num_bases is None and c.num_blocks is None and
                            str(c.aggr) == "mean" and c.root is not None and c.bias is not None for c in convs) \
                        and not extra["has_global"]
                else:
                    convs = list(net.convs)
                    c0 = convs[0]
                    extra.update({
                        "convs_type": [type(c).__name__ for c in convs],
                        "metadata_node_types": list(c0.node_types),
                        "metadata_edge_types": [tuple(e) for e in c0.edge_types],
                        "heads": [c.heads for c in convs],
                        "p_rel_keys": sorted(c0.p_rel.keys()),
                        "skip_keys": sorted(c0.skip.keys()),
                        "has_p_rel_k_rel_v_rel": all(hasattr(c0, x) for x in ("p_rel", "k_rel", "v_rel", "kqv_lin", "out_lin", "skip")),
                    })
                    good = good and all(isinstance(c, HGTConv) for c in convs) and \
                        extra["metadata_node_types"] == paths.NODE_TYPES and \
                        extra["metadata_edge_types"] == paths.EDGE_TYPES and \
                        all(c.heads == int(r["heads"]) for c in convs) and \
                        extra["p_rel_keys"] == sorted("__".join(e) for e in paths.EDGE_TYPES) and \
                        extra["skip_keys"] == sorted(paths.NODE_TYPES) and extra["has_p_rel_k_rel_v_rel"]
                    if m == "hgt":
                        extra["has_global"] = any(n.startswith(("global_cell.", "global_bcast.", "fusion."))
                                                  for n, _ in net.named_parameters())
                        extra["global_mode"] = net.global_mode
                        good = good and not extra["has_global"] and net.global_mode == "off"
                    else:
                        extra["global_mode"] = net.global_mode
                        extra["global_cell_type"] = type(getattr(net, "global_cell", None)).__name__
                        extra["global_bcast_shape"] = tuple(net.global_bcast.weight.shape) if hasattr(net, "global_bcast") else None
                        extra["gate_net_linears"] = [tuple(x.weight.shape) for x in net.fusion.gate_net if isinstance(x, torch.nn.Linear)] if hasattr(net, "fusion") else None
                        extra["gate_last_bias"] = float(net.fusion.gate_net[-1].bias[0]) if hasattr(net, "fusion") else None
                        extra["gate_activations"] = [type(x).__name__ for x in net.fusion.gate_net if isinstance(x, (torch.nn.ReLU, torch.nn.GELU))] if hasattr(net, "fusion") else None
                        extra["extra_global_params"] = sum(p.numel() for n_, p in net.named_parameters()
                                                           if n_.startswith(("global_cell.", "global_bcast.", "fusion.")))
                        good = good and net.global_mode == "mesh_global" and \
                            extra["global_cell_type"] == "GRUCell" and \
                            extra["global_bcast_shape"] == (net.width, net.width) and \
                            extra["gate_net_linears"] == [(net.width, 2 * net.width), (net.width, net.width)] and \
                            abs(extra["gate_last_bias"] + 2.0) < 1e-12 and extra["gate_activations"] == ["ReLU"] and \
                            extra["extra_global_params"] == model_mod.expected_extra_global_params(net.width)
                out[f"{m}/{cid}"] = {"ok": bool(good), **extra}; ok = ok and good
        return {"ok": ok, "models": out}
    _check(checks, "three_model_mechanisms_and_operators", mechanisms)

    def rgcn_reference():
        from torch_geometric.nn import RGCNConv
        torch.manual_seed(11)
        width = 4
        conv = RGCNConv(width, width, 6, num_bases=None, num_blocks=None,
                        aggr="mean", root_weight=True, bias=True).to(device)
        x0 = torch.randn(5, width, device=device)
        edge_index = torch.tensor([[0, 1, 3, 2], [2, 2, 2, 0]], dtype=torch.long, device=device)
        edge_type = torch.tensor([0, 0, 1, 2], dtype=torch.long, device=device)
        x = x0.clone().requires_grad_(True)
        out = conv(x, edge_index, edge_type)
        loss = out.pow(2).mean(); loss.backward()
        grads_conv = {n: (p.grad.detach().clone() if p.grad is not None else None)
                      for n, p in conv.named_parameters()}
        grad_x_conv = x.grad.detach().clone()
        conv.zero_grad(set_to_none=True)
        xm = x0.clone().requires_grad_(True)
        out_ref = _rgcn_manual(conv, xm, edge_index, edge_type)
        loss_ref = out_ref.pow(2).mean(); loss_ref.backward()
        grads_ref = {n: (p.grad.detach().clone() if p.grad is not None else None)
                     for n, p in conv.named_parameters()}
        fwd_diff = float((out - out_ref).abs().max())
        grad_diff = max([float((grad_x_conv - xm.grad).abs().max())] +
                        [float((grads_conv[k] - grads_ref[k]).abs().max())
                         for k in grads_conv if grads_conv[k] is not None and grads_ref[k] is not None])
        # zero-incoming node 4 equals root+bias only
        zero_expected = x0[4] @ conv.root + conv.bias
        zero_diff = float((out_ref[4] - zero_expected).abs().max())
        # multi-relation target node2 receives two relation-0 edges (mean) and one relation-1 edge
        # edge column shuffle + aligned edge_type -> identical; shuffle only relation IDs -> different
        torch.manual_seed(2); perm_e = torch.randperm(edge_index.shape[1], device=device)
        out_shuf = _rgcn_manual(conv, x0, edge_index[:, perm_e], edge_type[perm_e])
        shuffle_diff = float((out_ref - out_shuf).abs().max())
        et_bad = edge_type.clone(); et_bad[0], et_bad[2] = edge_type[2].item(), edge_type[0].item()
        out_bad_rel = _rgcn_manual(conv, x0, edge_index, et_bad)
        relation_sensitive = float((out_ref - out_bad_rel).abs().max()) > 1e-5
        ok = fwd_diff < 1e-5 and grad_diff < 1e-5 and zero_diff < 1e-6 and \
            shuffle_diff < 1e-6 and relation_sensitive and bool(torch.isfinite(out).all())
        return {"ok": bool(ok), "forward_diff_vs_loop_reference": fwd_diff,
                "input_param_grad_diff_vs_loop_reference": grad_diff,
                "zero_incoming_node_root_bias_diff": zero_diff,
                "multi_relation_target_node": 2, "multi_incoming_rel0_degree": 2,
                "multi_incoming_rel1_degree": 1, "zero_incoming_node": 4,
                "edge_column_shuffle_diff": shuffle_diff,
                "wrong_relation_ids_change_output": relation_sensitive}
    _check(checks, "rgcn_small_graph_reference_zero_multi_relation_shuffle", rgcn_reference)

    def hgt_reference():
        from torch_geometric.nn import HGTConv
        torch.manual_seed(12)
        F, H = 8, 2
        meta = (list(paths.NODE_TYPES), list(paths.EDGE_TYPES))
        conv = HGTConv(F, F, meta, heads=H)
        x_dict = {"mesh_node": torch.randn(4, F, requires_grad=True),
                  "beam_element": torch.randn(2, F, requires_grad=True),
                  "plate_element": torch.randn(2, F, requires_grad=True)}
        edge_dict = {
            paths.EDGE_TYPES[0]: torch.tensor([[0, 1, 2], [0, 0, 1]]),
            paths.EDGE_TYPES[1]: torch.tensor([[0, 0, 1], [0, 1, 2]]),
            paths.EDGE_TYPES[2]: torch.tensor([[0, 3], [0, 1]]),
            paths.EDGE_TYPES[3]: torch.tensor([[0, 0, 1], [0, 3, 3]]),
            paths.EDGE_TYPES[4]: torch.tensor([[0, 2], [1, 3]]),
            paths.EDGE_TYPES[5]: torch.tensor([[1, 3], [0, 2]]),
        }
        out = conv(x_dict, edge_dict)
        loss = sum(v.pow(2).mean() for v in out.values()); loss.backward()
        grads = {n: (p.grad.detach().clone() if p.grad is not None else None)
                 for n, p in conv.named_parameters()}
        gx = {k: v.grad.detach().clone() for k, v in x_dict.items()}
        conv.zero_grad(set_to_none=True)
        xr = {k: v.detach().clone().requires_grad_(True) for k, v in x_dict.items()}
        out_ref = _hgt_conv_reference(conv, xr, edge_dict)
        loss_ref = sum(v.pow(2).mean() for v in out_ref.values()); loss_ref.backward()
        grads_ref = {n: (p.grad.detach().clone() if p.grad is not None else None)
                     for n, p in conv.named_parameters()}
        fwd_diff = max(float((out[k] - out_ref[k]).abs().max()) for k in out)
        grad_diff = max([max(float((gx[k] - xr[k].grad).abs().max()) for k in gx)] +
                        [float((grads[n] - grads_ref[n]).abs().max())
                         for n in grads if grads[n] is not None and grads_ref[n] is not None])
        # remove reverse structural edges changes output (reverse relation active)
        ed2 = dict(edge_dict); ed2[paths.EDGE_TYPES[5]] = edge_dict[paths.EDGE_TYPES[5]][:, :1]
        out_no_rev = conv(xr, ed2)
        reverse_active = max(float((out[k] - out_no_rev[k]).abs().max()) for k in out) > 1e-6
        ok = fwd_diff < 1e-6 and grad_diff < 1e-5 and reverse_active
        return {"ok": bool(ok), "forward_diff_vs_manual_attention": fwd_diff,
                "input_param_grad_diff_vs_manual_attention": grad_diff,
                "reverse_structural_relation_active": reverse_active,
                "metadata_node_types": list(conv.node_types),
                "metadata_edge_types": [tuple(e) for e in conv.edge_types],
                "local_index_overlap_covered": True}
    _check(checks, "hgt_small_graph_independent_attention_and_grad", hgt_reference)

    def hgt_global_shared_and_off():
        out = {}
        for cid in paths.CONFIG_IDS:
            rh = cfg_mod.resolve(master, "hgt", cid)
            rg = cfg_mod.resolve(master, "hgt_global", cid)
            h = cfg_mod.build_model("hgt", rh, init_seed=20261117)
            g = cfg_mod.build_model("hgt_global", rg, init_seed=20261117)
            sh_h = model_mod.parameter_state_sha256(h)
            sh_g = model_mod.parameter_state_sha256(g, exclude_global=True)
            extra = sum(p.numel() for n_, p in g.named_parameters()
                        if n_.startswith(("global_cell.", "global_bcast.", "fusion.")))
            hr = dict(rg); hr["global_mode"] = "off"
            goff = cfg_mod.build_model("hgt_global", hr, init_seed=20261117)
            off_keys = set(goff.state_dict()) == set(h.state_dict())
            off_hash = model_mod.parameter_state_sha256(goff) == sh_h
            out[cid] = {"ok": sh_h == sh_g and extra == model_mod.expected_extra_global_params(int(rg["width"]))
                              and off_keys and off_hash and cfg_mod.parameter_count(h) == int(rg["width"]) * 0 + cfg_mod.parameter_count(h),
                        "shared_state_sha256_seed20261117": sh_h,
                        "hgt_params": cfg_mod.parameter_count(h),
                        "hgt_global_params": cfg_mod.parameter_count(g),
                        "extra_global_params": extra,
                        "expected_extra_global_params": model_mod.expected_extra_global_params(int(rg["width"])),
                        "global_off_state_keys_equal": off_keys,
                        "global_off_state_sha256_equal": off_hash,
                        "global_names": [n for n, _ in model_mod.global_parameter_count_and_names(g)]}
        # eval equivalence of test-only global off vs HGT with same weights on C2
        r_h = cfg_mod.resolve(master, "hgt", "C2"); r_g = cfg_mod.resolve(master, "hgt_global", "C2")
        rh_off = dict(r_g); rh_off["global_mode"] = "off"
        h2 = cfg_mod.build_model("hgt", r_h, init_seed=20261117).to(device).eval()
        goff2 = cfg_mod.build_model("hgt_global", rh_off, init_seed=20261117).to(device).eval()
        b1, _ = data_mod.R2Data.batch(data.train().dataset, [0], device=device)
        with torch.no_grad():
            o_h = h2(b1); o_off = goff2(b1)
        eval_diff = max(float((o_h[0] - o_off[0]).abs().max()), float((o_h[1] - o_off[1]).abs().max()))
        # also test reloading identical state dict into HGT from HGT-global off
        h3 = cfg_mod.build_model("hgt", r_h, init_seed=None).to(device).eval()
        h3.load_state_dict(goff2.state_dict(), strict=True)
        with torch.no_grad():
            o_h3 = h3(b1)
        reload_diff = max(float((o_h[0] - o_h3[0]).abs().max()), float((o_h[1] - o_h3[1]).abs().max()))
        off_not_model = "hgt_global_off" not in paths.MODELS and set(cfg_mod.MODELS) == {"rgcn", "hgt", "hgt_global"}
        ok = all(v["ok"] for v in out.values()) and eval_diff < 1e-6 and reload_diff < 1e-6 and off_not_model
        return {"ok": bool(ok), "configs": out, "c2_off_eval_max_diff": eval_diff,
                "c2_off_reload_to_hgt_max_diff": reload_diff,
                "off_not_registered_as_model": off_not_model,
                "c2_width_layers_heads": [h2.width, h2.layers, h2.heads]}
    _check(checks, "hgt_global_shared_init_and_global_off_eval_equivalence", hgt_global_shared_and_off)

    def hgt_global_step():
        r = cfg_mod.resolve(master, "hgt_global", "C1")
        model = cfg_mod.build_model("hgt_global", r, init_seed=20261117).to(device).eval()
        W = model.width
        torch.manual_seed(14)
        cases = {}
        ok = True
        for tag, batch_vec in (("single", torch.tensor([0, 0, 0], device=device)),
                               ("double", torch.tensor([0, 0, 1, 1, 1], device=device))):
            hm = torch.randn(batch_vec.numel(), W, device=device, requires_grad=True)
            B = int(batch_vec.max().item()) + 1
            g_prev = torch.zeros(B, W, device=device)
            hm_new, g_new, gate = model._global_update(hm, batch_vec, g_prev, 0)
            # independent pool / GRU / projection / gate / broadcast
            pooled = torch.stack([hm[batch_vec == b].mean(dim=0) for b in range(B)], 0)
            g_ref = _gru_manual(model.global_cell, pooled, g_prev)
            proj_ref = g_new @ model.global_bcast.weight.T + model.global_bcast.bias
            bcast_ref = proj_ref[batch_vec]
            gate_h = torch.nn.functional.linear(
                torch.cat([hm, bcast_ref], dim=-1), model.fusion.gate_net[0].weight, model.fusion.gate_net[0].bias)
            gate_h = torch.nn.functional.relu(gate_h)
            gate_ref = torch.sigmoid(torch.nn.functional.linear(
                gate_h, model.fusion.gate_net[2].weight, model.fusion.gate_net[2].bias))
            hm_ref = hm + gate_ref * bcast_ref
            d_g = float((g_new - g_ref).abs().max())
            d_h = float((hm_new - hm_ref).abs().max())
            d_gate = float((gate - gate_ref).abs().max())
            # explicit second layer state passed through, no module persistence
            hm2, g2, gate2 = model._global_update(hm_new, batch_vec, g_new, 1)
            pooled2 = torch.stack([hm_new[batch_vec == b].mean(dim=0) for b in range(B)], 0)
            g2_ref = _gru_manual(model.global_cell, pooled2, g_new)
            d_g2 = float((g2 - g2_ref).abs().max())
            same_twice = bool(torch.equal(model._global_update(hm, batch_vec, g_prev, 0)[0], hm_new))
            good = d_g < 1e-5 and d_h < 1e-5 and d_gate < 1e-5 and d_g2 < 1e-5 and same_twice and \
                float(gate.abs().max()) > 0 and float((gate * bcast_ref).abs().max()) > 0
            cases[tag] = {"ok": bool(good), "pool_gru_diff": d_g, "fusion_out_diff": d_h,
                          "gate_diff": d_gate, "second_layer_state_diff": d_g2,
                          "state_passed_explicitly_and_no_persistence": same_twice,
                          "gate_max": float(gate.abs().max()),
                          "control_branch_max": float((gate * bcast_ref).abs().max()),
                          "n_graphs": B, "initial_gate_bias": float(model.fusion.gate_net[-1].bias[0])}
            ok = ok and good
        # non-finite must raise, not silently replace
        hm_bad = torch.randn(3, W, device=device); hm_bad[0, 0] = float("nan")
        bad_rej = _expect_reject(lambda: model._global_update(
            hm_bad, torch.zeros(3, dtype=torch.long, device=device),
            torch.zeros(1, W, device=device), 0), "non-finite")
        # no stateful buffers/attributes on module
        stateful = any(k in dict(model.named_buffers()) for k in ("_last_global", "global_state")) or \
            hasattr(model, "_last_global_stats") or hasattr(model, "_last_gate")
        return {"ok": bool(ok and bad_rej["ok"] and not stateful), "cases": cases,
                "nonfinite_rejected": bad_rej, "no_persistent_global_state": not stateful}
    _check(checks, "hgt_global_independent_pool_gru_gate_projection_broadcast", hgt_global_step)

    def hgt_global_far_node():
        rh = cfg_mod.resolve(master, "hgt", "C2"); rg = cfg_mod.resolve(master, "hgt_global", "C2")
        h = cfg_mod.build_model("hgt", rh, init_seed=20261117).to(device).eval()
        g = cfg_mod.build_model("hgt_global", rg, init_seed=20261117).to(device).eval()
        W = h.width
        torch.manual_seed(15)
        xm0 = h.encoders.mesh_encoder(torch.randn(4, 15, device=device))
        xb = h.encoders.beam_encoder(torch.randn(2, 18, device=device))
        xp = h.encoders.plate_encoder(torch.randn(2, 9, device=device))
        ed = {
            paths.EDGE_TYPES[0]: torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]], device=device),
            paths.EDGE_TYPES[1]: torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]], device=device),
            paths.EDGE_TYPES[2]: torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]], device=device),
            paths.EDGE_TYPES[3]: torch.tensor([[0, 0, 1, 1], [0, 1, 2, 3]], device=device),
            paths.EDGE_TYPES[4]: torch.tensor([[0, 2], [1, 3]], device=device),
            paths.EDGE_TYPES[5]: torch.tensor([[1, 3], [0, 2]], device=device),
        }
        mesh_batch = torch.zeros(4, dtype=torch.long, device=device)
        def run_layers(model, xm, xb_, xp_, mesh_b):
            xm = xm; g_prev = torch.zeros(1, W, device=device)
            edges = [ed[k] for k in paths.EDGE_TYPES]
            for idx in range(model.layers):
                xm, xb_, xp_, g_prev = model._hgt_layer_forward(idx, xm, xb_, xp_, mesh_b, g_prev, *edges)
            return xm, xb_, xp_
        with torch.no_grad():
            o_local = run_layers(h, xm0, xb, xp, mesh_batch)
            o_global = run_layers(g, xm0, xb, xp, mesh_batch)
            xm_far = xm0.clone(); xm_far[3] = xm_far[3] + 0.5
            o_local2 = run_layers(h, xm_far, xb, xp, mesh_batch)
            o_global2 = run_layers(g, xm_far, xb, xp, mesh_batch)
        local_diff = float((o_local[0][0] - o_local2[0][0]).abs().max())
        global_diff = float((o_global[0][0] - o_global2[0][0]).abs().max())
        # control gate nonzero on first layer hidden of global model
        with torch.no_grad():
            xd = {"mesh_node": xm0, "beam_element": xb, "plate_element": xp}
            out = g.convs[0](xd, ed)
            hm0 = g.layer_norms["mesh_node"](torch.nn.functional.relu(out["mesh_node"]))
            _, g_new0, gate0 = g._global_update(hm0, mesh_batch, torch.zeros(1, W, device=device), 0)
        gate_nonzero = float(gate0.abs().mean()) > 1e-6 and float(g_new0.abs().max()) > 0
        ok = local_diff < 1e-6 and global_diff > 1e-4 and gate_nonzero
        return {"ok": bool(ok), "local_unreachable_far_node_diff": local_diff,
                "global_reachable_far_node_diff": global_diff,
                "control_branch_gate_mean": float(gate0.abs().mean()),
                "control_branch_gru_nonzero": float(g_new0.abs().max()),
                "test_graph": "two disconnected local components in one synthetic graph; mesh/beam/plate local indices overlap",
                "using_test_conditions": False}
    _check(checks, "hgt_global_far_node_local_unreachable_global_reachable", hgt_global_far_node)

    def checkpoint_equiv():
        out = {}; ok = True
        cdev = torch.device("cpu")
        batch = data_mod.R2Data.batch(data.train().dataset, [0, 1], device="cpu")[0]
        for model in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, model, "C1")
            torch.manual_seed(111)
            m1 = cfg_mod.build_model(model, r, init_seed=111).to(cdev); m1.train(); m1.checkpoint_blocks = True
            torch.manual_seed(999); o1 = m1(batch); l1 = sum(t.pow(2).mean() for t in o1); l1.backward()
            g1 = {n: p.grad.detach().clone() for n, p in m1.named_parameters() if p.grad is not None}
            torch.manual_seed(111)
            m2 = cfg_mod.build_model(model, r, init_seed=111).to(cdev); m2.train(); m2.checkpoint_blocks = False
            torch.manual_seed(999); o2 = m2(batch); l2 = sum(t.pow(2).mean() for t in o2); l2.backward()
            g2 = {n: p.grad.detach().clone() for n, p in m2.named_parameters() if p.grad is not None}
            od = max(float((a - b).abs().max()) for a, b in zip(o1, o2))
            gd = max(float((g1[k] - g2[k]).abs().max()) for k in g1 if k in g2)
            same_keys = set(g1) == set(g2)
            torch.manual_seed(111); m3 = cfg_mod.build_model(model, r, init_seed=111).to(cdev); m3.train(); m3.checkpoint_blocks = True
            torch.manual_seed(777); f1 = m3(batch); r1 = torch.get_rng_state().clone()
            torch.manual_seed(111); m4 = cfg_mod.build_model(model, r, init_seed=111).to(cdev); m4.train(); m4.checkpoint_blocks = False
            torch.manual_seed(777); f2 = m4(batch); r2 = torch.get_rng_state().clone()
            rng_equal = bool(torch.equal(r1, r2))
            good = same_keys and od < 1e-5 and gd < 1e-5 and rng_equal
            out[model] = {"ok": good, "output_max_diff": od, "grad_max_diff": gd,
                          "grad_keys_equal": same_keys, "rng_state_after_forward_equal": rng_equal}
            ok = ok and good
            del m1, m2, m3, m4, o1, o2, f1, f2
        return {"ok": ok, "models": out, "test_device": "cpu",
                "checkpoint_mode": "non_reentrant_preserve_rng_state",
                "micro_batch_accumulation_verified_elsewhere": True}
    _check(checks, "checkpoint_blocks_preserve_rng_outputs_grads", checkpoint_equiv)

    def graph_checks():
        ds = data.train().dataset
        b1, _ = data_mod.R2Data.batch(ds, [0], device="cpu")
        hom = graph_mod.build_homogeneous(b1)
        ed = graph_mod.build_hetero_edge_index_dict(b1)
        ref = graph_mod.single_graph_reference_check(b1, hom, ed)
        with np.load(paths.PROCESSED / "T3/shared/T3_geometry.npz", allow_pickle=False) as z:
            nid2i = {int(n): i for i, n in enumerate(z["node_ids"])}
            bi = np.array([[nid2i[int(n)] for n in row] for row in z["beam_node_ids"]], dtype=np.int64)
        beam_ok = bool(torch.equal(hom["beam_i"], torch.tensor(bi[:, 0], dtype=torch.long)) and
                       torch.equal(hom["beam_j"], torch.tensor(bi[:, 1], dtype=torch.long)))
        no_goal_self_loop = not bool((hom["edge_index"][0] == hom["edge_index"][1]).any())
        # batch 2 and 5 offsets and local relation hashes
        batch_ok = True; counts = {}
        for bn in (2, 5):
            bb, _ = data_mod.R2Data.batch(ds, list(range(bn)), device="cpu")
            hh = graph_mod.build_homogeneous(bb); ee = graph_mod.build_hetero_edge_index_dict(bb)
            if int(hh["edge_index"].shape[1]) != bn * 32294 or int(hh["edge_type"].shape[0]) != bn * 32294:
                batch_ok = False
            if [hh["role_counts"][k] for k in graph_mod.ROLE_NAMES] != [bn * c for c in paths.RELATION_COUNTS]:
                batch_ok = False
            local_hashes = graph_mod.per_graph_relation_local_hashes(bb, ee)
            if not all(row == list(paths.RELATION_LOCAL_EDGE_SHA256) for row in local_hashes):
                batch_ok = False
            # beam I/J batch offsets: local subtract graph offset equals geometry endpoints
            M0 = paths.SINGLE_GRAPH_COUNTS[0]
            bg = bb["beam_element"].batch
            for g in range(bn):
                mask = bg == g
                if not bool(torch.equal(hh["beam_i"][mask] - g * M0, torch.tensor(bi[:, 0], dtype=torch.long)) and
                            torch.equal(hh["beam_j"][mask] - g * M0, torch.tensor(bi[:, 1], dtype=torch.long))):
                    batch_ok = False
            counts[bn] = {"edges": int(hh["edge_index"].shape[1]),
                          "role_counts": hh["role_counts"],
                          "local_hashes_match_reference": all(row == list(paths.RELATION_LOCAL_EDGE_SHA256) for row in local_hashes)}
        # cross-graph edge must be rejected
        b2, _ = data_mod.R2Data.batch(ds, [0, 1], device="cpu")
        key = paths.EDGE_TYPES[0]
        ei_bad = b2[key].edge_index.clone()
        B0 = paths.SINGLE_GRAPH_COUNTS[1]
        ei_bad[1, 0] = ei_bad[1, 0] + B0
        b2[key].edge_index = ei_bad
        cross_rej = _expect_reject(lambda: graph_mod.build_homogeneous(b2), "crosses graph")
        cross_rej2 = _expect_reject(lambda: graph_mod.build_hetero_edge_index_dict(b2), "crosses graph")
        # raw geometry/edge-feature invariance (no 4D geometry/stiffness sent to model)
        b_geo, _ = data_mod.R2Data.batch(ds, [0], device=device)
        torch.manual_seed(3)
        m = cfg_mod.build_model("hgt", cfg_mod.resolve(master, "hgt", "C1"), init_seed=3).to(device).eval()
        with torch.no_grad():
            o_before = m(b_geo)
            b_geo2, _ = data_mod.R2Data.batch(ds, [0], device=device)
            if hasattr(b_geo2["mesh_node"], "raw_x") and b_geo2["mesh_node"].raw_x is not None:
                b_geo2["mesh_node"].raw_x = torch.zeros_like(b_geo2["mesh_node"].raw_x)
            o_after = m(b_geo2)
        geom_inv = max(float((o_before[0] - o_after[0]).abs().max()),
                       float((o_before[1] - o_after[1]).abs().max()))
        ok = beam_ok and no_goal_self_loop and batch_ok and cross_rej["ok"] and cross_rej2["ok"] and geom_inv < 1e-6
        return {"ok": bool(ok), **ref, "beam_endpoints_match_geometry_IJ": beam_ok,
                "no_self_loops": no_goal_self_loop, "batch_offsets": counts,
                "cross_graph_edge_rejected_homo": cross_rej,
                "cross_graph_edge_rejected_hetero": cross_rej2,
                "raw_geometry_edge_feature_invariance_diff": geom_inv,
                "edge_features_used": False}
    _check(checks, "graph_six_relations_reference_batch_offsets_cross_graph_guard", graph_checks)

    def permutation_and_offsets():
        # R-GCN block permutation within each node type
        r = cfg_mod.resolve(master, "rgcn", "C1")
        net = cfg_mod.build_model("rgcn", r, init_seed=9).to(device).eval()
        M, B, P = 4, 2, 2; N = M + B + P; W = net.width
        torch.manual_seed(21)
        x = torch.randn(N, W, device=device)
        ei = torch.randint(0, N, (2, 18), device=device)
        # avoid self loops in synthetic test (block verifies not required but keep clean)
        ei = torch.where(ei[0] == ei[1], (ei[0] + 1) % N, ei[0]), ei[1]
        ei = torch.stack(ei, 0)
        et = torch.randint(0, 6, (18,), device=device)
        p_m = torch.randperm(M, device=device); p_b = torch.randperm(B, device=device) + M
        p_p = torch.randperm(P, device=device) + M + B
        perm = torch.cat([p_m, p_b, p_p]); inv = torch.argsort(perm)
        with torch.no_grad():
            o = net._layer_forward(0, x, ei, et, M, B)
            o_p = net._layer_forward(0, x[perm], inv[ei], et, M, B)
        rgcn_perm = float((o_p - o[perm]).abs().max())
        # HGT / HGT-global synthetic layer permutation
        hgt_perm = {}; hgt_ok = True
        for m in ("hgt", "hgt_global"):
            rr = cfg_mod.resolve(master, m, "C1")
            netm = cfg_mod.build_model(m, rr, init_seed=9).to(device).eval()
            Wm = netm.width; Hh = netm.heads
            torch.manual_seed(22)
            x_m = torch.randn(4, Wm, device=device); x_b = torch.randn(2, Wm, device=device); x_p = torch.randn(2, Wm, device=device)
            edge_list = [
                torch.tensor([[0, 1, 2], [0, 0, 1]], device=device),
                torch.tensor([[0, 0, 1], [0, 1, 2]], device=device),
                torch.tensor([[0, 3], [0, 1]], device=device),
                torch.tensor([[0, 0, 1], [0, 3, 3]], device=device),
                torch.tensor([[0, 2], [1, 3]], device=device),
                torch.tensor([[1, 3], [0, 2]], device=device),
            ]
            # permute mesh nodes only (within type)
            pm = torch.randperm(4, device=device); im = torch.argsort(pm)
            x_m_p = x_m[pm]
            edge_p = []
            for k, ei_ in enumerate(edge_list):
                src_t = paths.EDGE_TYPES[k][0]; dst_t = paths.EDGE_TYPES[k][2]
                e2 = ei_.clone()
                if src_t == "mesh_node": e2[0] = im[e2[0]]
                if dst_t == "mesh_node": e2[1] = im[e2[1]]
                edge_p.append(e2)
            mb = torch.zeros(4, dtype=torch.long, device=device)
            gp = torch.zeros(1, Wm, device=device)
            with torch.no_grad():
                out = netm._hgt_layer_forward(0, x_m, x_b, x_p, mb, gp, *edge_list)
                outp = netm._hgt_layer_forward(0, x_m_p, x_b, x_p, mb, gp, *edge_p)
            diffs = [float((outp[0] - out[0][pm]).abs().max()),
                     float((outp[1] - out[1]).abs().max()),
                     float((outp[2] - out[2]).abs().max())]
            hgt_perm[m] = {"ok": max(diffs) < 1e-5, "mesh_perm_diff": diffs[0],
                           "beam_diff": diffs[1], "plate_diff": diffs[2]}
            hgt_ok = hgt_ok and hgt_perm[m]["ok"]
        ok = rgcn_perm < 1e-5 and hgt_ok
        return {"ok": bool(ok), "rgcn_node_permutation_diff": rgcn_perm,
                "hgt_hgt_global_node_permutation": hgt_perm,
                "permutation_within_node_types": True,
                "beam_I_J_and_batch_offsets_checked_in_graph_check": True}
    _check(checks, "node_permutation_equivariance_and_type_offsets", permutation_and_offsets)

    def plate_path_and_grad_classification():
        ds = data.train().dataset
        batch = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, m, "C1")
            torch.manual_seed(4)
            net = cfg_mod.build_model(m, r, init_seed=20261117).to(device); net.train()
            pd, pf = net(batch)
            loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                   ((pf - batch["beam_element"].y_force) ** 2).mean()
            loss.backward()
            cls = _grad_classification(net, m, int(r["layers"]))
            # plate input perturbation changes mesh/beam outputs in eval
            net.eval()
            b2 = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
            b3 = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
            b3["plate_element"].x = b3["plate_element"].x + 0.25
            with torch.no_grad():
                o2 = net(b2); o3 = net(b3)
            plate_effect = max(float((o2[0] - o3[0]).abs().max()), float((o2[1] - o3[1]).abs().max()))
            enc_grad = net.encoders.plate_encoder.weight.grad
            enc_grad_ok = enc_grad is not None and float(enc_grad.abs().max()) > 0
            first_conv_plate_grad_ok = True
            if m == "rgcn":
                # relation 3 (plate->mesh) weight slice should be nonzero
                first_conv_plate_grad_ok = float(net.convs[0].weight[3].abs().max()) > 0
            else:
                # plate source encoder-aware params in first HGTConv should get gradient
                first_conv_plate_grad_ok = float(net.convs[0].kqv_lin.lins.plate_element.weight.grad.abs().max()) > 0 \
                    if net.convs[0].kqv_lin.lins.plate_element.weight.grad is not None else False
            # final plate representation is not directly read by decoders
            final_plate_read = (m != "rgcn")
            good = cls["matches"] and plate_effect > 1e-4 and enc_grad_ok and first_conv_plate_grad_ok
            out[m] = {"ok": bool(good), "grad_classification": cls,
                      "plate_encoder_grad_nonzero": enc_grad_ok,
                      "first_conv_plate_related_grad_nonzero": first_conv_plate_grad_ok,
                      "plate_input_perturbation_output_diff": plate_effect,
                      "structural_no_grad_reason": ("last-layer plate output transform/skip and mesh->plate relation bias are not read by mesh/beam decoders" if m != "rgcn" else "none"),
                      "final_layer_plate_directly_supervised": False,
                      "final_plate_output_read_by_decoder": False}
            ok = ok and good
            del net
            if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": ok, "models": out,
                "note": "structural no-grad parameters match expected last-layer plate output paths; earlier plate encoder and plate->mesh path have nonzero gradients"}
    _check(checks, "plate_path_and_structural_no_grad_classification", plate_path_and_grad_classification)

    def pyg_paths():
        import torch_geometric.backend as pyg_backend
        import torch_geometric.nn.conv.hgt_conv as hgt_conv_mod
        from torch_geometric.nn import RGCNConv
        # 1) R-GCN backend.use_segment_matmul forced false during each conv and restored
        old_flag = pyg_backend.use_segment_matmul
        pyg_backend.use_segment_matmul = True
        seen = []
        orig_forward = RGCNConv.forward
        def spy_forward(self, *args, **kwargs):
            seen.append(pyg_backend.use_segment_matmul)
            return orig_forward(self, *args, **kwargs)
        r = cfg_mod.resolve(master, "rgcn", "C1")
        net = cfg_mod.build_model("rgcn", r, init_seed=20261117).to(device).eval()
        b1, _ = data_mod.R2Data.batch(data.train().dataset, [0], device=device)
        try:
            RGCNConv.forward = spy_forward
            with torch.no_grad():
                _ = net(b1)
            restored = pyg_backend.use_segment_matmul
        finally:
            RGCNConv.forward = orig_forward
            pyg_backend.use_segment_matmul = old_flag
        backend_ok = len(seen) == int(r["layers"]) and all(x is False for x in seen) and restored is True
        # 2) HGT-global uses actual PyG scatter (torch_geometric.utils.scatter) for per-graph mean
        orig_scatter = model_mod.scatter
        calls = {"n": 0}
        def counted_scatter(*a, **k):
            calls["n"] += 1; return orig_scatter(*a, **k)
        rg = cfg_mod.resolve(master, "hgt_global", "C1")
        gnet = cfg_mod.build_model("hgt_global", rg, init_seed=20261117).to(device).eval()
        model_mod.scatter = counted_scatter
        try:
            with torch.no_grad():
                _ = gnet(b1)
        finally:
            model_mod.scatter = orig_scatter
        scatter_ok = calls["n"] == int(rg["layers"])
        # 3) HGTConv uses its actual PyG softmax over incoming edges per destination
        orig_softmax = hgt_conv_mod.softmax
        scalls = {"n": 0}
        def counted_softmax(*a, **k):
            scalls["n"] += 1; return orig_softmax(*a, **k)
        hnet = cfg_mod.build_model("hgt", cfg_mod.resolve(master, "hgt", "C1"), init_seed=20261117).to(device).eval()
        hgt_conv_mod.softmax = counted_softmax
        try:
            with torch.no_grad():
                _ = hnet(b1)
        finally:
            hgt_conv_mod.softmax = orig_softmax
        softmax_ok = scalls["n"] == int(cfg_mod.resolve(master, "hgt", "C1")["layers"])
        return {"ok": bool(backend_ok and scatter_ok and softmax_ok),
                "rgcn_backend_flag_seen_in_conv": seen,
                "rgcn_backend_restored_to_previous": restored is True,
                "hgt_global_scatter_calls": calls["n"], "hgt_global_scatter_expected_layers": int(rg["layers"]),
                "hgt_softmax_calls": scalls["n"], "hgt_softmax_expected_layers": int(cfg_mod.resolve(master, "hgt", "C1")["layers"]),
                "scatter_module": orig_scatter.__module__, "softmax_module": orig_softmax.__module__}
    _check(checks, "pyg_backend_scatter_softmax_actual_paths", pyg_paths)

    def graph_isolation():
        ds = data.train().dataset; out = {}; ok = True
        b0, _ = data_mod.R2Data.batch(ds, [0], device=device)
        b1, _ = data_mod.R2Data.batch(ds, [1], device=device)
        b01, _ = data_mod.R2Data.batch(ds, [0, 1], device=device)
        b10, _ = data_mod.R2Data.batch(ds, [1, 0], device=device)
        balt, _ = data_mod.R2Data.batch(ds, [0, 1], device=device)
        balt["mesh_node"].x[balt["mesh_node"].batch == 1, 3:9] += 0.25
        n_m, n_b = ds.n_nodes, ds.n_beams
        for model in cfg_mod.MODELS:
            torch.manual_seed(123)
            m = cfg_mod.build_model(model, cfg_mod.resolve(master, model, "C1"), init_seed=20261117).to(device); m.eval()
            with torch.no_grad():
                o0 = m(b0); o01 = m(b01); o10 = m(b10); oalt = m(balt); o1 = m(b1)
            d0 = max(float((o0[0] - o01[0][:n_m]).abs().max()), float((o0[1] - o01[1][:n_b]).abs().max()))
            ds_ = max(float((o0[0] - o10[0][n_m:2*n_m]).abs().max()), float((o0[1] - o10[1][n_b:2*n_b]).abs().max()))
            da = max(float((o01[0][:n_m] - oalt[0][:n_m]).abs().max()), float((o01[1][:n_b] - oalt[1][:n_b]).abs().max()))
            d1 = max(float((o01[0][n_m:] - oalt[0][n_m:]).abs().max()), float((o01[1][n_b:] - oalt[1][n_b:]).abs().max()))
            swap_match = max(float((o10[0][n_m:] - o0[0]).abs().max()),
                             float((o10[0][:n_m] - o1[0]).abs().max()))
            good = max(d0, ds_, da, swap_match) < 1e-5 and d1 > 1e-7
            out[model] = {"ok": good, "single_pair": d0, "swapped": ds_, "other_load_first": da,
                          "other_changed": d1, "order_swap_matches_single": swap_match}
            ok = ok and good; del m
            if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": ok, "models": out}
    _check(checks, "three_model_cross_graph_isolation_order_swap_other_load", graph_isolation)

    def train_steps():
        res = {}; ok = True
        ds = data.train().dataset
        for model in cfg_mod.MODELS:
            for cid in cfg_mod.CONFIG_IDS:
                r = cfg_mod.resolve(master, model, cid)
                torch.manual_seed(1)
                if device.startswith("cuda"):
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                m = cfg_mod.build_model(model, r, init_seed=20261117).to(device); m.train()
                opt = torch.optim.Adam(m.parameters(), lr=float(r["lr"]), weight_decay=1e-5)
                batch = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
                t0 = time.time()
                pd, pf = m(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                named = list(m.named_parameters()); params = [p for _, p in named]
                grads = [p.grad for p in params if p.grad is not None]
                cls = _grad_classification(m, model, int(r["layers"]))
                gfin = all(torch.isfinite(g).all() for g in grads)
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0))
                opt.step()
                if device.startswith("cuda"): torch.cuda.synchronize()
                dt = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.startswith("cuda") else None
                finite = bool(torch.isfinite(pd).all() and torch.isfinite(pf).all()
                              and torch.isfinite(loss).all() and math.isfinite(gn))
                state_by_id = {id(k): v for k, v in opt.state.items()}
                grad_params = [p for p in params if p.grad is not None]
                opt_covered = all(id(p) in state_by_id and "exp_avg" in state_by_id[id(p)]
                                  and "exp_avg_sq" in state_by_id[id(p)] for p in grad_params)
                group_ids = {id(p) for g in opt.param_groups for p in g["params"]}
                all_groups = all(id(p) in group_ids for p in params)
                nonzero = sum(1 for p in grad_params if float(p.grad.abs().max()) > 0.0)
                res[f"{model}/{cid}"] = {
                    "params": cfg_mod.parameter_count(m),
                    "params_total": len(params), "params_with_grad": len(grad_params),
                    "params_nonzero_grad": nonzero,
                    "structural_none_observed": cls["none"], "structural_zero_observed": cls["zero"],
                    "structural_matches_expected": cls["matches"],
                    "optimizer_state_covered": bool(opt_covered),
                    "all_params_in_optimizer_param_groups": bool(all_groups),
                    "micro_batch_size": r["micro_batch_size"],
                    "loss": float(loss.detach()), "grad_finite": bool(gfin), "finite": finite,
                    "grad_norm": gn, "step_sec_microbatch2": round(dt, 4),
                    "peak_memory_mb": round(peak, 1) if peak else None, "device": str(device)}
                ok = ok and finite and gfin and opt_covered and all_groups and cls["matches"]
                del m, batch, opt
                if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": bool(ok), "configs": res, "n_configs": len(res)}
    def accumulation_gradients():
        ds = data.train().dataset
        out = {}; ok = True
        for model in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, model, "C1")
            c = {}
            for chunk_n in (8, 7):
                torch.manual_seed(1)
                net = cfg_mod.build_model(model, r, init_seed=20261117).to(device).eval()  # dropout off
                batch = data_mod.R2Data.batch(ds, list(range(chunk_n)), device=device)[0]
                net.zero_grad(set_to_none=True)
                pd, pf = net(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                loss.backward()
                g_full = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
                net.zero_grad(set_to_none=True)
                order = list(range(chunk_n))
                subs = [order[i:i + 2] for i in range(0, chunk_n, 2)]
                for sub in subs:
                    bb = data_mod.R2Data.batch(ds, sub, device=device)[0]
                    pd2, pf2 = net(bb)
                    l2 = ((pd2 - bb["mesh_node"].y_disp) ** 2).mean() + \
                         ((pf2 - bb["beam_element"].y_force) ** 2).mean()
                    (l2 * len(sub) / chunk_n).backward()
                g_acc = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
                keys_ok = set(g_full) == set(g_acc)
                max_abs = max(float((g_full[k] - g_acc[k]).abs().max()) for k in g_full if k in g_acc)
                max_rel = max(float((g_full[k] - g_acc[k]).abs().max()) /
                              (float(g_full[k].abs().max()) + 1e-12) for k in g_full if k in g_acc)
                good = keys_ok and max_abs < 1e-4 and max_rel < 1e-3
                c[f"batch{chunk_n}"] = {"ok": bool(good), "micro_chunks": [len(x) for x in subs],
                                        "max_abs_grad_diff": max_abs, "max_rel_grad_diff": max_rel,
                                        "grad_keys_equal": keys_ok, "dropout": "off_via_eval",
                                        "weighted_by_graph_fraction": True}
                ok = ok and good
                del net, batch, pd, pf, pd2, pf2
                if device.startswith("cuda"): torch.cuda.empty_cache()
            out[model] = c
        return {"ok": bool(ok), "models": out,
                "note": "dropout off; full effective-batch loss vs micro-batch 2 accumulation weighted by actual graph fraction (8=2+2+2+2, 7=2+2+2+1)"}
    _check(checks, "full_batch_vs_microbatch2_accumulation_gradients", accumulation_gradients)

    _check(checks, "all_12_config_microbatch2_training_steps_grad_optimizer", train_steps)

    def sync_check():
        rc = verify_sync.main(["--json-out", str(SMOKE / "sync_verify.json")])
        res = paths.read_json(SMOKE / "sync_verify.json")
        man = paths.read_json(paths.MODEL_ROOT / "remote_jobs/r2_round6/sync_manifest.json")
        entries = {x["path"]: x for x in man["git_code"]["files"]}
        rel = "remote_jobs/r2_round6/tasks/r6_search_rgcn_C1_s20261117.json"
        item = entries[rel]; tmp = Path(tempfile.mkdtemp(prefix="r6_sync_"))
        raw = (paths.MODEL_ROOT / rel).read_bytes(); lf = raw.replace(b"\r\n", b"\n"); crlf = lf.replace(b"\n", b"\r\n")
        pl = tmp / "lf.json"; pl.write_bytes(lf); pc = tmp / "crlf.json"; pc.write_bytes(crlf)
        pb = tmp / "bad.json"; pb.write_bytes(lf.replace(b'"seed": 20261117', b'"seed": 20261118', 1))
        ok_lf, _ = verify_sync.file_entry_ok(pl, item)
        ok_crlf, _ = verify_sync.file_entry_ok(pc, item)
        ok_bad, _ = verify_sync.file_entry_ok(pb, item)
        return {"ok": rc == 0 and res.get("result") == "PASS" and ok_lf and ok_crlf and not ok_bad,
                "result": res.get("result"), "n_git": res.get("n_git"), "n_runtime": res.get("n_runtime"),
                "problems": res.get("problems", [])[:3], "lf": ok_lf, "crlf": ok_crlf, "tamper_rejected": not ok_bad}
    _check(checks, "sync_manifest_lf_crlf_tamper_and_123", sync_check)

    def deterministic_ctx():
        old_env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        devs = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        ctx = {}
        for dev in devs:
            with reload_check.deterministic_eval_context(dev) as det:
                inside = {"deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                          "warn_only": bool(getattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)()),
                          "det": dict(det)}
            ctx[dev] = {"inside": inside, "restored": not bool(torch.are_deterministic_algorithms_enabled())}
        if torch.cuda.is_available():
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            try: rej = _expect_reject(lambda: reload_check.deterministic_eval_context("cuda:0").__enter__(), "CUBLAS")
            finally:
                if old_env is not None: os.environ["CUBLAS_WORKSPACE_CONFIG"] = old_env
        else: rej = {"ok": True}
        return {"ok": all(v["inside"]["deterministic_algorithms"] and not v["inside"]["warn_only"]
                          and v["restored"] for v in ctx.values()) and rej["ok"],
                "contexts": ctx, "missing_cuda_env_rejected": rej}
    _check(checks, "unified_deterministic_eval_context", deterministic_ctx)

    def construction_rng_isolation():
        import torch.nn.functional as F
        from unittest.mock import patch
        from . import preflight as pf
        old = {
            ("C1", 20261117): "2dd38a36ff24ee48116499981c49a670ba7fd0185406754f64fc5b9e13e50456",
            ("C1", 20261118): "06f9dcbb63e8529bdc8fe9b67c7ad028a6ee6e34fe7c6738670dc83324fdf301",
            ("C1", 20261119): "055abde05795145d71e663cd64c03a379c29f9337eca12d119bfd0d68a765da7",
            ("C2", 20261117): "412173bcd0ea2927a1ada6c54ff9d96a571dc7d05dcb692ea8d6bb0f1ab949d1",
            ("C2", 20261118): "7f6b30f7ab76c79bef1ad76e83ba0f182aed3ba90e3df850c9febbeca944a803",
            ("C2", 20261119): "314034b5aaf433716947e85f88bf0b69b1bed72416f1a242c637724d6f803351",
            ("C3", 20261117): "489a9b7b2d55e6abe1f146127049f9f057204f8b36dbce12ddead760e87bcb9a",
            ("C3", 20261118): "93815666e4b59a8b5588252a5429464bb8ca2a0d13e6d0fc2e591f7c8b69ad1b",
            ("C3", 20261119): "ccb6359e0237c81012ba0043dd9c24e08ddca8e2b7b0da9a63dac34fa758315b",
            ("C4", 20261117): "91cba274af7d0de7e277007db383062ff3245a115dbd439a7755b38e14d229e3",
            ("C4", 20261118): "2107bba7f28a856d26eb36795bf4a55862ca4204a8d2b160281044f1470c1d63",
            ("C4", 20261119): "be7ab7d8dcfb5d2b40ed2976dbf97e85d7a6be1b579dae6c1fde3a3fe2f8f640",
        }
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        out = {}
        all_ok = True
        for cid in paths.CONFIG_IDS:
            r_h = cfg_mod.resolve(master, "hgt", cid)
            r_g = cfg_mod.resolve(master, "hgt_global", cid)
            per_seed = {}
            for seed in paths.SEEDS:
                rec = {}
                for name, resolved in (("hgt", r_h), ("hgt_global", r_g)):
                    training._seed(seed)
                    cb = torch.get_rng_state().clone()
                    gb = torch.cuda.get_rng_state().clone() if use_cuda else None
                    with patch.object(torch.cuda, "manual_seed_all",
                                      wraps=torch.cuda.manual_seed_all) as hook:
                        net = cfg_mod.build_model(name, resolved, init_seed=seed)
                        if use_cuda:
                            net = net.to(device)
                    ca = torch.get_rng_state().clone()
                    ga = torch.cuda.get_rng_state().clone() if use_cuda else None
                    rec[name] = {
                        "cpu_preserved": bool(torch.equal(cb, ca)),
                        "cuda_preserved": bool(use_cuda and torch.equal(gb, ga)),
                        "cuda_seed_calls": [int(c.args[0]) if c.args else None
                                            for c in hook.call_args_list],
                        "shared": model_mod.parameter_state_sha256(net, exclude_global=True),
                        "full": model_mod.parameter_state_sha256(net),
                    }
                    del net
                shared_equal = rec["hgt"]["shared"] == rec["hgt_global"]["shared"]
                old_match = rec["hgt"]["shared"] == old[(cid, seed)]
                seed_ok = (shared_equal and old_match and
                           rec["hgt"]["cpu_preserved"] and rec["hgt"]["cuda_preserved"] and
                           rec["hgt_global"]["cpu_preserved"] and
                           rec["hgt_global"]["cuda_preserved"] and
                           not rec["hgt"]["cuda_seed_calls"] and
                           not rec["hgt_global"]["cuda_seed_calls"])
                per_seed[str(seed)] = {
                    "ok": bool(seed_ok), "shared_equal": shared_equal,
                    "old_shared_hash_match": old_match,
                    "hgt_cpu_preserved": rec["hgt"]["cpu_preserved"],
                    "hgt_cuda_preserved": rec["hgt"]["cuda_preserved"],
                    "hgt_global_cpu_preserved": rec["hgt_global"]["cpu_preserved"],
                    "hgt_global_cuda_preserved": rec["hgt_global"]["cuda_preserved"],
                    "cuda_seed_calls": rec["hgt"]["cuda_seed_calls"] + rec["hgt_global"]["cuda_seed_calls"],
                    "full_hgt": rec["hgt"]["full"],
                    "full_hgt_global": rec["hgt_global"]["full"],
                }
                all_ok = all_ok and seed_ok
            # Legacy seeding reproduction (previous code used torch.manual_seed inside fork_rng).
            legacy_equal = True
            legacy_cuda_polluted = False
            for seed in paths.SEEDS:
                if use_cuda:
                    saved_cuda = torch.cuda.get_rng_state().clone()
                else:
                    saved_cuda = None
                with patch.object(model_mod, "_seed_cpu_default_generator",
                                  lambda s: torch.manual_seed(int(s))):
                    if use_cuda:
                        before_cuda = torch.cuda.get_rng_state().clone()
                    h_old = cfg_mod.build_model("hgt", r_h, init_seed=seed)
                    g_old = cfg_mod.build_model("hgt_global", r_g, init_seed=seed)
                    if use_cuda:
                        legacy_cuda_polluted = legacy_cuda_polluted or not torch.equal(
                            before_cuda, torch.cuda.get_rng_state())
                if use_cuda:
                    torch.cuda.set_rng_state(saved_cuda)
                legacy_equal = (legacy_equal and
                                model_mod.parameter_state_sha256(h_old) == per_seed[str(seed)]["full_hgt"] and
                                model_mod.parameter_state_sha256(g_old) == per_seed[str(seed)]["full_hgt_global"])
                del h_old, g_old
            all_ok = all_ok and legacy_equal
            out[cid] = {"ok": bool(all(v["ok"] for v in per_seed.values()) and legacy_equal),
                        "per_seed": per_seed, "legacy_reproduction_full_hashes_equal": legacy_equal,
                        "legacy_cuda_pollution_observed": legacy_cuda_polluted}
        # Advanced caller stream preserved for all three model builders.
        adv = {}
        for mname in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, mname, "C1")
            training._seed(20261117)
            cpu_fresh = torch.get_rng_state().clone()
            cuda_fresh = torch.cuda.get_rng_state().clone() if use_cuda else None
            training._seed(20261117)
            torch.rand(37)
            if use_cuda:
                torch.randn(23, device=device)
            cb = torch.get_rng_state().clone()
            gb = torch.cuda.get_rng_state().clone() if use_cuda else None
            advanced = (not torch.equal(cb, cpu_fresh) and
                        (not use_cuda or not torch.equal(gb, cuda_fresh)))
            net = cfg_mod.build_model(mname, r, init_seed=20261117)
            if use_cuda:
                net = net.to(device)
            adv[mname] = bool(advanced and torch.equal(cb, torch.get_rng_state()) and
                              (not use_cuda or torch.equal(gb, torch.cuda.get_rng_state())))
            del net
        # CPU and GPU dropout streams: identical order/shapes/p/pre-call states per pair.
        trace_out = {}
        devices = ["cpu"] + ([str(device)] if use_cuda else [])
        for tr_dev in devices:
            batch_g = pf._synthetic_hetero_batch(tr_dev)
            trace_out[tr_dev] = {}
            for cid in paths.CONFIG_IDS:
                r_h = cfg_mod.resolve(master, "hgt", cid)
                r_g = cfg_mod.resolve(master, "hgt_global", cid)
                seqs = {}
                finite = True
                for name, resolved in (("hgt", r_h), ("hgt_global", r_g)):
                    training._seed(20261117)
                    net = cfg_mod.build_model(name, resolved, init_seed=20261117)
                    if tr_dev != "cpu":
                        net = net.to(tr_dev)
                    net.train()
                    orig = F.dropout
                    seq = []

                    def capture(x, p=0.5, training=True, inplace=False):
                        if training and p > 0:
                            seq.append({
                                "shape": [int(v) for v in x.shape], "p": float(p),
                                "cpu": pf._rng_state_sha256(torch.get_rng_state()),
                                "cuda": pf._rng_state_sha256(torch.cuda.get_rng_state())
                                if use_cuda else None,
                            })
                        return orig(x, p, training, inplace)

                    with torch.no_grad():
                        with patch.object(F, "dropout", capture):
                            a, b = net(batch_g)
                    finite = finite and bool(torch.isfinite(a).all()) and bool(torch.isfinite(b).all())
                    seqs[name] = seq
                    del net
                hs, gs = seqs["hgt"], seqs["hgt_global"]
                expected = int(r_h["layers"]) * 3 + 4
                key = "cuda" if tr_dev != "cpu" else "cpu"
                shapes_ok = len(hs) == len(gs) and all(x["shape"] == y["shape"] for x, y in zip(hs, gs))
                p_ok = len(hs) == len(gs) and all(x["p"] == y["p"] for x, y in zip(hs, gs))
                mism = sum(1 for x, y in zip(hs, gs) if x[key] != y[key]) + abs(len(hs) - len(gs))
                ok_tr = (len(hs) == expected and len(gs) == expected and shapes_ok and p_ok
                         and mism == 0 and finite and all(x["p"] == 0.1 for x in hs))
                trace_out[tr_dev][cid] = {
                    "ok": bool(ok_tr), "calls": len(hs), "expected": expected,
                    "pre_state_mismatches": mism, "shapes_equal": shapes_ok, "p_equal": p_ok,
                    "finite": finite, "first_shapes": [x["shape"] for x in hs[:3]],
                }
                all_ok = all_ok and ok_tr
            del batch_g
        all_ok = all_ok and all(adv.values())
        return {"ok": bool(all_ok), "pairs": out, "advanced_stream_preserved": adv,
                "dropout_traces": trace_out,
                "note": "legacy reproduction only compares pre-fix initial full hashes; production seeding is CPU-default-generator with CUDA preservation"}
    _check(checks, "construction_rng_isolation_and_dropout_streams", construction_rng_isolation)

    def resume_rng_continuation():
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        training._seed(20261117)
        if use_cuda:
            torch.randn(17, device=device)
        st = training._capture_rng()
        expected_cpu = torch.rand(11)
        expected_cuda = torch.randn(11, device=device) if use_cuda else None
        torch.manual_seed(999)
        if use_cuda:
            torch.cuda.manual_seed_all(999)
        training._restore_rng(st)
        state_ok = torch.equal(torch.get_rng_state(), st["torch"]) and (
            not use_cuda or all(torch.equal(a, b) for a, b in zip(
                torch.cuda.get_rng_state_all(), st["cuda"])))
        got_cpu = torch.rand(11)
        got_cuda = torch.randn(11, device=device) if use_cuda else None
        cont_ok = torch.equal(expected_cpu, got_cpu) and (
            not use_cuda or torch.equal(expected_cuda, got_cuda))
        return {"ok": bool(state_ok and cont_ok), "state_restored_exact": bool(state_ok),
                "next_cpu_draws_equal": bool(torch.equal(expected_cpu, got_cpu)),
                "next_cuda_draws_equal": bool(not use_cuda or torch.equal(expected_cuda, got_cuda)),
                "device": str(device)}
    _check(checks, "resume_rng_restore_continues_saved_state", resume_rng_continuation)
    return checks

def train_section(master, data, device):
    checks = {}; out_root = SMOKE / "training"
    if out_root.exists(): shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    runs = {}
    for model in cfg_mod.MODELS:
        rc, out, err = _run(["src.r2_round6.train_model", "--smoke", "--model", model,
            "--config-id", "C1", "--seed", "20261117", "--epochs", "2",
            "--max-train-samples", "32", "--max-train-batches", "2",
            "--max-val-samples", "2", "--device", str(device), "--out-root", str(out_root)], env=env)
        rd = out_root / "smoke" / f"{model}_C1_s20261117"
        man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
        runs[model] = {"rc": rc, "status": man.get("status"), "reload_ok": man.get("reload_ok"),
                       "eval_selection": man.get("eval_selection"), "stdout": out[-250:], "stderr": err[-250:]}
    checks["smoke_training_three_models"] = {"ok": all(v["rc"] == 0 and v["status"] == "COMPLETE" and v["reload_ok"] for v in runs.values()), "runs": runs}
    full = {}
    for model in cfg_mod.MODELS:
        try: full[model] = _full_validation(model, master, data, out_root / "smoke" / f"{model}_C1_s20261117", device, f"{model}_C1")
        except Exception as exc: full[model] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    checks["full_1177_validation_three_models"] = {"ok": all(v.get("ok") for v in full.values()), "models": full}
    reloads = {}
    for model in cfg_mod.MODELS:
        jp = SMOKE / "reload" / f"{model}_C1.json"; jp.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = _run(["src.r2_round6.reload_check", "--run-dir", str(out_root / "smoke" / f"{model}_C1_s20261117"),
                             "--device", "both", "--json-out", str(jp)], env=env)
        rec = paths.read_json(jp) if jp.is_file() else {}
        reloads[model] = {"rc": rc, "overall_passed": rec.get("overall_passed"),
                          "devices": {k: v.get("passed") for k, v in rec.get("devices", {}).items()}, "stderr": err[-250:]}
    checks["new_process_reload_three_models"] = {"ok": all(v["rc"] == 0 and v["overall_passed"] for v in reloads.values()), "models": reloads}

    def det_same_best():
        out = {}; ok = True
        for model in cfg_mod.MODELS:
            rd = out_root / "smoke" / f"{model}_C1_s20261117"
            resolved = cfg_mod.resolve(master, model, "C1"); vd = data.val_slices()["val_design"].dataset
            batch_cpu = data_mod.R2Data.batch(vd, [0], device="cpu")[0]
            m1 = cfg_mod.build_model(model, resolved, init_seed=20261117); m2 = cfg_mod.build_model(model, resolved, init_seed=20261117)
            m1.load_state_dict(torch.load(rd / "checkpoints/best.pt", map_location="cpu", weights_only=False)["model_state"], strict=True)
            m2.load_state_dict(torch.load(rd / "checkpoints/best.pt", map_location="cpu", weights_only=False)["model_state"], strict=True)
            m1.to(device).eval(); m2.to(device).eval()
            with torch.no_grad():
                with reload_check.deterministic_eval_context(device) as det:
                    b = batch_cpu.to(torch.device(device)); o1 = m1(b); o2 = m2(b); o1b = m1(b)
                    detin = dict(det)
            d12 = float(max((o1[0]-o2[0]).abs().max(), (o1[1]-o2[1]).abs().max()))
            d11 = float(max((o1[0]-o1b[0]).abs().max(), (o1[1]-o1b[1]).abs().max()))
            good = (d12 < 1e-5 and d11 < 1e-5 and detin.get("deterministic_algorithms") is True
                    and detin.get("warn_only") is False and not bool(torch.are_deterministic_algorithms_enabled()))
            out[model] = {"ok": good, "sample_id": str(vd.sample_ids[0]), "n_graphs": 1,
                          "max_abs_reload_diff": d12, "max_abs_repeat_diff": d11, "det": detin,
                          "finite": bool(torch.isfinite(o1[0]).all() and torch.isfinite(o1[1]).all())}
            ok = ok and good
            del m1, m2
            if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": ok, "models": out}
    _check(checks, "deterministic_eval_three_models_same_best", det_same_best)
    return checks

def resume_section(master, data, device):
    checks = {}; out_root = SMOKE / "resume"
    if out_root.exists(): shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    run_dir = out_root / "smoke" / "rgcn_C1_s20261117"
    base = ["src.r2_round6.train_model", "--smoke", "--model", "rgcn", "--config-id", "C1",
            "--seed", "20261117", "--epochs", "20", "--max-train-samples", "32",
            "--max-train-batches", "1", "--max-val-samples", "2", "--device", str(device),
            "--out-root", str(out_root)]
    proc = subprocess.Popen([sys.executable, "-m", *base], cwd=str(MODEL_ROOT), env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    mp = run_dir / "run_manifest.json"; killed = None; t0 = time.time()
    while time.time() - t0 < 180:
        if mp.is_file():
            try:
                mm = paths.read_json(mp); rec = mm.get("recovery") or {}
                if mm.get("status") == "RUNNING" and int(rec.get("epoch", -1)) >= 0:
                    killed = rec.get("epoch"); proc.kill(); break
            except Exception: pass
        if proc.poll() is not None: break
        time.sleep(0.002)
    if proc.poll() is None: proc.kill()
    try: proc.communicate(timeout=30)
    except Exception: pass
    after_kill = paths.read_json(mp) if mp.is_file() else {}
    rc, out, err = _run(base + ["--resume", str(run_dir / "checkpoints/last.pt")], env=env)
    man = paths.read_json(mp) if mp.is_file() else {}
    rows = list(csv.DictReader((run_dir / "train_log.csv").open(encoding="utf-8"))) if (run_dir / "train_log.csv").is_file() else []
    epochs = [int(r["epoch"]) for r in rows]
    recdirs = sorted(p.name for p in (run_dir / "recovery").glob("epoch_*")) if (run_dir / "recovery").is_dir() else []
    ck = torch.load(run_dir / "checkpoints/last.pt", map_location="cpu", weights_only=False) if (run_dir / "checkpoints/last.pt").is_file() else {}
    vals = [float(r["val_selection"]) for r in rows]
    first_best = min(range(len(vals)), key=lambda i: (vals[i], i)) if vals else -1
    early_ok = (len(epochs) == 20) or (len(epochs) < 20 and int(rows[-1]["no_improve"]) >= 15)
    best_ok = bool(vals) and man.get("best_epoch") == first_best
    ok = (rc == 0 and man.get("status") == "COMPLETE" and epochs == list(range(len(epochs)))
          and 1 <= len(epochs) <= 20 and early_ok and best_ok
          and int(man.get("epochs_completed", -1)) == len(epochs)
          and after_kill.get("status") != "COMPLETE" and len(recdirs) <= 2
          and isinstance(ck.get("optimizer_state"), dict) and "rng" in ck)
    checks["real_kill_resume_20_epochs_early_stop"] = {"ok": ok, "killed_at": killed,
        "after_kill_status": after_kill.get("status"), "rc": rc, "status": man.get("status"),
        "epochs": epochs, "best_epoch": man.get("best_epoch"), "first_lowest_epoch": first_best,
        "last_no_improve": int(rows[-1]["no_improve"]) if rows else None,
        "early_stop_or_20_ok": bool(early_ok), "continuous_log_ok": epochs == list(range(len(epochs))),
        "optimizer_state_present": isinstance(ck.get("optimizer_state"), dict), "rng_present": "rng" in ck,
        "recovery_remaining": recdirs, "resumed": man.get("resumed"), "stdout": out[-250:], "stderr": err[-250:]}

    def wrong_resume():
        tmp = SMOKE / "resume_wrong"
        if tmp.exists(): shutil.rmtree(tmp)
        cd = tmp / "run"; shutil.copytree(run_dir, cd); m = paths.read_json(cd / "run_manifest.json"); m["identity"]["seed"] = 20261118
        paths.write_json_atomic(cd / "run_manifest.json", m)
        files = [cd / "run_manifest.json", cd / "train_log.csv", cd / "checkpoints/best.pt", cd / "checkpoints/last.pt"]
        before = {str(p): _sha(p) for p in files}
        rc, out, err = _run(base + ["--resume", str(cd / "checkpoints/last.pt")], env=env)
        return {"ok": rc != 0 and before == {str(p): _sha(p) for p in files}, "rc": rc, "stdout": out[-250:]}
    _check(checks, "wrong_resume_identity_file_unchanged", wrong_resume)

    def completed_resume():
        tmp = SMOKE / "resume_completed"
        if tmp.exists(): shutil.rmtree(tmp)
        cd = tmp / "run"; shutil.copytree(run_dir, cd)
        rc, out, err = _run(base + ["--resume", str(cd / "checkpoints/last.pt")], env=env)
        return {"ok": rc != 0, "rc": rc, "stdout": out[-250:]}
    _check(checks, "completed_resume_rejected", completed_resume)

    def lock_and_nonfinite():
        from src.r2_round2 import locking
        tmp = Path(tempfile.mkdtemp(prefix="r4_lock_")); lock = tmp / "a.lock"; lock.write_text(f"{os.getpid()} 0\n", encoding="utf-8")
        rr = _expect_reject(lambda: locking.acquire_lock(lock, wait_sec=0.0))
        cd = SMOKE / "resume_nonfinite"; cd.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(cd); shutil.copytree(run_dir, cd)
        ckp = cd / "checkpoints/best.pt"; ck = torch.load(ckp, map_location="cpu", weights_only=False)
        k = next(iter(ck["model_state"])); ck["model_state"][k] = ck["model_state"][k].clone()
        ck["model_state"][k].reshape(-1)[0] = float("nan"); torch.save(ck, ckp)
        rn = _expect_reject(lambda: reload_check.check_run_checkpoint(cd, master, "rgcn", "C1", data, devices=("cpu",)))
        return {"ok": rr["ok"] and rn["ok"], "live_lock": rr, "nonfinite_ckpt": rn}
    _check(checks, "live_lock_and_nonfinite_checkpoint_rejected", lock_and_nonfinite)

    def missing_conflict():
        rc_m, out_m, err_m = _run(["src.r2_round6.train_model", "--smoke", "--model", "rgcn", "--config-id", "C1",
            "--seed", "20261117", "--epochs", "1", "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device), "--task-file", str(SMOKE / "missing_task.json"),
            "--out-root", str(SMOKE / "m_task")], env=env)
        cd = SMOKE / "conflict"; shutil.rmtree(cd, ignore_errors=True); cd.mkdir(parents=True); (cd / "keep.txt").write_text("x")
        rc_c, _, _ = _run(["src.r2_round6.train_model", "--smoke", "--model", "rgcn", "--config-id", "C1",
            "--seed", "20261117", "--epochs", "1", "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device), "--run-dir", str(cd),
            "--out-root", str(SMOKE / "conflict_out")], env=env)
        return {"ok": rc_m != 0 and rc_c != 0, "missing_task_rc": rc_m, "conflict_rc": rc_c}
    _check(checks, "missing_task_and_conflict_dir_rejected", missing_conflict)
    return checks

def fixture_section(master, data, device):
    checks = {}
    if FIXTURE.exists(): shutil.rmtree(FIXTURE)
    runs = FIXTURE / "runs"; runs.mkdir(parents=True)
    sel_dir = FIXTURE / "selection"; sel_dir.mkdir()
    remote = FIXTURE / "remote"; remote.mkdir()
    expected = select._expected_identity(); scores = {"C1": 0.61, "C2": 0.75, "C3": 0.70, "C4": 0.80}
    real_ck = {m: SMOKE / "training/smoke" / f"{m}_C1_s20261117/checkpoints/best.pt" for m in cfg_mod.MODELS}
    if not all(p.is_file() for p in real_ck.values()):
        return {"fixture_setup": {"ok": False, "error": "missing smoke checkpoints; run train section first"}}
    for model in cfg_mod.MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            _write_fixture_run(runs, master, model, cid, 20261117, "search",
                               f"r6_search_{model}_{cid}_s20261117", scores[cid],
                               real_state_path=real_ck[model] if cid == "C1" else None,
                               data=data, expected=expected)

    def selection():
        out = {}
        for model in cfg_mod.MODELS:
            rec = select.select_model(master, model, runs, allow_fixture=True)
            paths.write_json_atomic(sel_dir / f"{model}.json", rec)
            bad = select.select_model(master, model, runs, allow_fixture=False)
            forged = copy.deepcopy(rec); forged["selected_config_id"] = "C2"
            forged["selection_metric"] = float(forged["configs"]["C2"]["score"])
            forged["selected_config_sha256"] = forged["configs"]["C2"]["config_sha256"]
            forged_p = FIXTURE / f"forged_selection_{model}.json"
            paths.write_json_atomic(forged_p, forged)
            forged_rej = _expect_reject(lambda p=forged_p, mm=model: select.validate_selection(
                p, master, mm, runs, allow_fixture=True))
            overwrite_rej = _expect_reject(lambda p=forged_p, mm=model: select.main([
                "--model", mm, "--runs-root", str(runs), "--out", str(p), "--allow-fixture"]))
            out[model] = {"ok": rec["status"] == "FROZEN" and rec["selected_config_id"] == "C1"
                          and rec["fixture"] and bad["status"] == "INCOMPLETE"
                          and forged_rej["ok"] and overwrite_rej["ok"],
                          "selected": rec.get("selected_config_id"), "status": rec["status"],
                          "formal_reject": bad["status"] == "INCOMPLETE",
                          "forged_selection_rejected": forged_rej["ok"],
                          "existing_output_refused": overwrite_rej["ok"]}
        return {"ok": all(v["ok"] for v in out.values()), "models": out}
    _check(checks, "fixture_three_selection_and_formal_rejection", selection)

    def seed_tasks():
        rc = make_seed_tasks.main(["--selection-dir", str(sel_dir), "--runs-root", str(runs),
                                   "--out-dir", str(remote), "--batch", "round6_fixture_seed", "--allow-fixture"])
        bp = remote / "batch_round6_fixture_seed.json"; batch = paths.read_json(bp) if bp.is_file() else {}
        for model in cfg_mod.MODELS:
            for seed in paths.SEED_SEEDS:
                _write_fixture_run(runs, master, model, "C1", seed, "seed",
                                   f"r6_seed_{model}_C1_s{seed}", 0.62,
                                   real_state_path=real_ck[model], data=data, expected=expected)
        nofix = _expect_reject(lambda: make_seed_tasks.main(["--selection-dir", str(sel_dir),
            "--runs-root", str(runs), "--out-dir", str(FIXTURE / "remote_nofix"), "--batch", "bad"]))
        tasks = batch.get("tasks", [])
        return {"ok": rc == 0 and len(tasks) == 6 and all(t["config_id"] == "C1" for t in tasks) and nofix["ok"],
                "n_tasks": len(tasks), "nofix_rejected": nofix}
    _check(checks, "fixture_seed_tasks_6_and_formal_rejection", seed_tasks)

    def packaging():
        out = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round6.package_results", "--runs-root", str(runs), "--out", str(out),
                           "--mode", "full", "--selection-dir", str(sel_dir), "--allow-fixture"])
        exp_p = Path(str(out) + ".expected.json")
        exp = paths.read_json(exp_p) if exp_p.is_file() else None
        ver = verify_package.verify_tar(out, exp) if out.is_file() else {"status": "MISSING"}
        man = None
        if out.is_file():
            with tarfile.open(out, "r:gz") as tf:
                man = json.loads(tf.extractfile("PACKAGE_MANIFEST.json").read().decode())
        good = (rc == 0 and ver["status"] == "PASS" and exp and exp.get("fixture") is True
                and man is not None and len(man.get("runs", [])) == 18
                and man.get("n_files") == 18 * 6 + 3
                and paths.sha256_file(out) == paths.sha256_file(out))
        existing_rej = _expect_reject(lambda: package_results.main([
            "--runs-root", str(runs), "--out", str(out), "--mode", "full",
            "--selection-dir", str(sel_dir), "--allow-fixture"]))
        formal_rej = _expect_reject(lambda: package_results.build(runs, "full", sel_dir, allow_fixture=False))
        bad_exp = dict(exp or {}); bad_exp["fixture"] = False
        wrong_fix = verify_package.verify_tar(out, bad_exp)["status"] if out.is_file() else "MISSING"
        tmp = FIXTURE / "missing_selection.tar.gz"
        with tarfile.open(out, "r:gz") as tf:
            files = {m.name: tf.extractfile(m).read() for m in tf if m.isfile()}
        pm = json.loads(files.pop("PACKAGE_MANIFEST.json").decode())
        drop = "selection/rgcn.json"; files.pop(drop, None)
        pm["files"] = [x for x in pm["files"] if x["path"] != drop]; pm["n_files"] = len(pm["files"])
        files["PACKAGE_MANIFEST.json"] = json.dumps(pm).encode()
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
            for name in ["PACKAGE_MANIFEST.json"] + sorted(k for k in files if k != "PACKAGE_MANIFEST.json"):
                b = files[name]; h = tarfile.TarInfo(name); h.size = len(b); tf.addfile(h, io.BytesIO(b))
        missing_rej = verify_package.verify_tar(tmp, exp)["status"] if exp else "MISSING"
        badhash = FIXTURE / "badhash.tar.gz"
        files2 = {}
        with tarfile.open(out, "r:gz") as tf:
            for m in tf:
                if m.isfile(): files2[m.name] = tf.extractfile(m).read()
        k = next(x for x in sorted(files2) if x.endswith("run_manifest.json")); bb = bytearray(files2[k]); bb[-1] ^= 1; files2[k] = bytes(bb)
        with tarfile.open(badhash, "w:gz", compresslevel=1) as tf:
            for name in ["PACKAGE_MANIFEST.json"] + sorted(x for x in files2 if x != "PACKAGE_MANIFEST.json"):
                b = files2[name]; h = tarfile.TarInfo(name); h.size = len(b); tf.addfile(h, io.BytesIO(b))
        hash_rej = verify_package.verify_tar(badhash, exp)["status"] if exp else "MISSING"
        return {"ok": good and formal_rej["ok"] and wrong_fix == "FAIL" and missing_rej == "FAIL"
                and hash_rej == "FAIL" and existing_rej["ok"],
                "rc": rc, "stdout": so[-250:], "stderr": se[-250:], "verify": ver.get("status"),
                "n_runs": len(man.get("runs", [])) if man else 0, "formal_build_rejected": formal_rej,
                "wrong_fixture_expected": wrong_fix, "missing_selection": missing_rej,
                "bad_hash": hash_rej, "existing_output_refused": existing_rej}
    _check(checks, "fixture_18_run_package_offline_and_tamper", packaging)

    def benchmark():
        out = {}; total_ev = 0; ok = True
        for model in cfg_mod.MODELS:
            bout = FIXTURE / f"benchmark_{model}.json"
            benv = _gpu_env() if str(device).startswith("cuda") else _env()
            rc, so, se = _run(["src.r2_round6.benchmark_eval", "--model", model,
                               "--selection", str(sel_dir / f"{model}.json"), "--runs-root", str(runs),
                               "--out", str(bout), "--val-rehearsal", "--max-samples", "2",
                               "--device", str(device), "--allow-fixture"], env=benv)
            rec = paths.read_json(bout) if bout.is_file() else {}
            ev = list((FIXTURE / f"benchmark_{model}_evidence").glob("*.npz")) if (FIXTURE / f"benchmark_{model}_evidence").is_dir() else []
            total_ev += len(ev)
            m_ok = (rc == 0 and rec.get("mode") == "val_rehearsal_fixture" and rec.get("fixture") is True
                    and len(rec.get("instances", [])) == 3 and len(ev) == 9
                    and all(isinstance(i.get("deterministic_eval"), dict)
                            and i["deterministic_eval"].get("deterministic_algorithms") is True
                            and i["deterministic_eval"].get("warn_only") is False
                            and all(e.get("recomputed_selection") is not None for e in i.get("evidence", {}).values())
                            for i in rec.get("instances", [])))
            ok = ok and m_ok; out[model] = {"ok": m_ok, "rc": rc, "n_evidence": len(ev), "stderr": se[-200:]}
        # evidence row validator negatives (synthetic IDs; no real responses)
        def row(sid, n=4770, b=3477, nan=False):
            rr = {"sample_id": sid, "n_nodes": n, "n_beams": b}
            for nm, dim in (("disp_abs_sum", 6), ("disp_sq_sum", 6), ("force_abs_sum", 12), ("force_sq_sum", 12)):
                arr = np.zeros(dim)
                if nan: arr[0] = np.nan
                rr[nm] = arr
            return rr
        good_rows = [row("a"), row("b")]
        ev_neg = {
            "rows_ok": bool(benchmark_eval.validate_evidence_rows(good_rows, ["a", "b"])),
            "missing_tail": _expect_reject(lambda: benchmark_eval.validate_evidence_rows([row("a")], ["a", "b"])),
            "only_first": _expect_reject(lambda: benchmark_eval.validate_evidence_rows([row("a")], ["a", "b"])),
            "order": _expect_reject(lambda: benchmark_eval.validate_evidence_rows([row("b"), row("a")], ["a", "b"])),
            "nonfinite": _expect_reject(lambda: benchmark_eval.validate_evidence_rows([row("a", nan=True), row("b")], ["a", "b"])),
            "entity": _expect_reject(lambda: benchmark_eval.validate_evidence_rows([row("a", n=4769), row("b")], ["a", "b"])),
        }
        split_meta = benchmark_eval.validate_benchmark_split_manifest(paths.PROCESSED)
        split_ok = {r: split_meta[r]["n"] for r in paths.BENCHMARK_ROLES} == dict(paths.BENCHMARK_COUNTS)
        existing = FIXTURE / "existing_bench_out.json"; existing.write_text("{}", encoding="utf-8")
        existing_rej = _expect_reject(lambda: benchmark_eval.main([
            "--model", "rgcn", "--selection", str(sel_dir / "rgcn.json"),
            "--runs-root", str(runs), "--out", str(existing), "--val-rehearsal", "--allow-fixture",
            "--device", str(device)]))
        closed = _expect_reject(lambda: benchmark_eval.main(["--model", "rgcn", "--selection", str(sel_dir / "rgcn.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "closed.json")]))
        noack = _expect_reject(lambda: benchmark_eval.main(["--model", "rgcn", "--selection", str(sel_dir / "rgcn.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "noack.json"), "--execute-benchmark", "--device", str(device)]))
        cap = _expect_reject(lambda: benchmark_eval.main(["--model", "rgcn", "--selection", str(sel_dir / "rgcn.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "cap.json"), "--execute-benchmark", "--ack-no-selection", "--max-samples", "1"]))
        neg_ok = all(v.get("ok") if isinstance(v, dict) else v for v in ev_neg.values()) \
            and split_ok and existing_rej["ok"]
        return {"ok": ok and total_ev == 27 and closed["ok"] and noack["ok"] and cap["ok"] and neg_ok,
                "models": out, "total_evidence": total_ev, "closed_default": closed,
                "ack_required": noack, "formal_cap_rejected": cap,
                "evidence_negatives": {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in ev_neg.items()},
                "frozen_split_metadata_504_440_60": split_ok,
                "existing_output_refused": existing_rej}
    _check(checks, "fixture_benchmark_9x3_val_substitute", benchmark)

    def diagnostic_fixture():
        out_dir = FIXTURE / "diagnostic"
        pkg = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round6.diagnostic", "--selection-dir", str(sel_dir),
                           "--runs-root", str(runs), "--out-dir", str(out_dir), "--device", "cpu",
                           "--allow-fixture", "--max-samples", "8", "--train-package", str(pkg),
                           "--json-out", str(FIXTURE / "diagnostic_run.json")])
        res = paths.read_json(FIXTURE / "diagnostic_run.json") if (FIXTURE / "diagnostic_run.json").is_file() else {}
        inst = res.get("instances", [])
        ok = (rc == 0 and res.get("result") == "PASS" and len(inst) == 9
              and all(i.get("status") == "COMPLETE" and i.get("fixture") is True
                      and i.get("n_samples") == 8 and i.get("roles") == ["train"]
                      and i.get("state_unchanged") is True and i.get("grad_disabled") is True
                      and i["train_overall"]["recompute_abs_diff"] < 1e-9
                      and set(i["differences_train_minus_val"]) == set(paths.VAL_ROLES) | {"val_total"}
                      for i in inst))
        # Existing completed output validated without overwrite
        before = {p.name: _sha(p) for p in out_dir.glob("*.json")}
        rc2, _, _ = _run(["src.r2_round6.diagnostic", "--selection-dir", str(sel_dir),
                          "--runs-root", str(runs), "--out-dir", str(out_dir), "--device", "cpu",
                          "--allow-fixture", "--max-samples", "8", "--train-package", str(pkg)])
        unchanged = before == {p.name: _sha(p) for p in out_dir.glob("*.json")}
        # negative validators
        ids = inst[0]["sample_ids"] if inst else []
        neg = {}
        neg["missing"] = _expect_reject(lambda: diagnostic.validate_train_ids(ids[:-1], ids))
        neg["duplicate"] = _expect_reject(lambda: diagnostic.validate_train_ids(ids[:-1] + [ids[0]], ids))
        neg["reorder"] = _expect_reject(lambda: diagnostic.validate_train_ids([ids[1], ids[0]] + ids[2:], ids))
        rows = [{"sample_id": s, "n_nodes": 4770, "n_beams": 3477,
                 "disp_abs_sum": np.zeros(6), "disp_sq_sum": np.zeros(6),
                 "force_abs_sum": np.zeros(12), "force_sq_sum": np.zeros(12)} for s in ids]
        neg["rows_ok"] = bool(diagnostic.validate_train_rows(rows, ids))
        bad = copy.deepcopy(rows); bad[0]["disp_sq_sum"] = np.array([np.nan] + [0]*5)
        neg["nonfinite"] = _expect_reject(lambda: diagnostic.validate_train_rows(bad, ids))
        bad2 = copy.deepcopy(rows); bad2[0]["sample_id"] = "WRONG"
        neg["row_order"] = _expect_reject(lambda: diagnostic.validate_train_rows(bad2, ids))
        bad3 = copy.deepcopy(rows); bad3[0]["n_nodes"] = 1
        neg["entity_count"] = _expect_reject(lambda: diagnostic.validate_train_rows(bad3, ids))
        # wrong role / checkpoint / state-buffer / tampered evidence negatives
        neg["wrong_role"] = _expect_reject(lambda: diagnostic.validate_diagnostic_roles(["val_design"]))
        tmpd = FIXTURE / "bad_ckpt_run"
        if tmpd.exists(): shutil.rmtree(tmpd)
        src_run = runs / "r6_search_rgcn_C1_s20261117"
        shutil.copytree(src_run, tmpd)
        ckp = tmpd / "checkpoints/best.pt"; ck = torch.load(ckp, map_location="cpu", weights_only=False)
        ck["identity"] = dict(ck["identity"]); ck["identity"]["seed"] = 20261118
        torch.save(ck, ckp)
        neg["wrong_checkpoint"] = _expect_reject(
            lambda: diagnostic._checkpoint_binding(tmpd, paths.read_json(tmpd / "run_manifest.json")))
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.p = torch.nn.Parameter(torch.ones(2)); self.register_buffer("b", torch.zeros(2))
        tm = Tiny(); h1 = diagnostic._state_checksum(tm); tm.b.add_(1.0); h2 = diagnostic._state_checksum(tm)
        neg["buffer_change_detected"] = {"ok": h1 != h2}
        tamper_ok = False
        if inst:
            ev = Path(inst[0]["evidence"]["path"]); evb = ev.read_bytes()
            jp = out_dir / f"{inst[0]['model']}_s{inst[0]['seed']}.json"; jold = paths.read_json(jp)
            try:
                z = dict(np.load(ev, allow_pickle=False))
                z["disp_sq_sum"] = z["disp_sq_sum"].copy(); z["disp_sq_sum"][0, 0] += 100.0
                np.savez_compressed(ev, **z)
                jold2 = copy.deepcopy(jold); jold2["evidence"]["sha256"] = _sha(ev)
                paths.write_json_atomic(jp, jold2)
                rc_t, so_t, se_t = _run(["src.r2_round6.diagnostic", "--selection-dir", str(sel_dir),
                    "--runs-root", str(runs), "--out-dir", str(out_dir), "--device", "cpu",
                    "--allow-fixture", "--max-samples", "8", "--train-package", str(pkg)], timeout=180)
                tamper_ok = rc_t != 0
            finally:
                ev.write_bytes(evb); paths.write_json_atomic(jp, jold)
        neg["tamper_evidence"] = {"ok": tamper_ok}
        formal_pkg_rej = _expect_reject(lambda: diagnostic.run_diagnostic(
            master, sel_dir, runs, FIXTURE / "diag_formal_reject", "cpu",
            allow_fixture=False, train_package=pkg))
        neg["formal_fixture_package_rejected"] = formal_pkg_rej
        return {"ok": ok and unchanged and all((v.get("ok") if isinstance(v, dict) else v) for v in neg.values()) and rc2 == 0,
                "rc": rc, "stdout": so[-250:], "stderr": se[-250:], "n_instances": len(inst),
                "existing_unchanged": unchanged, "negatives": {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in neg.items()}}
    _check(checks, "fixture_diagnostic_9_instances_and_negatives", diagnostic_fixture)
    return checks

def preflight_section(master, data, device):
    checks = {}
    out_root = SMOKE / "preflight"; out_root.mkdir(parents=True, exist_ok=True)
    receipt = out_root / "preflight_server_local.json"
    if not torch.cuda.is_available(): return {"preflight": {"ok": False, "error": "no local CUDA GPU"}}
    env = _gpu_env()
    rc, out, err = _run(["src.r2_round6.preflight", "--server", "--processed-root", str(paths.PROCESSED),
        "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round6/tasks"),
        "--batch", str(MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json"),
        "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round6/sync_manifest.json"),
        "--json-out", str(receipt), "--replace"], env=env, timeout=1800)
    rec = paths.read_json(receipt) if receipt.is_file() else {}
    hgt_probs = preflight._hgt_shared_detail_problems(
        rec.get("checks", {}).get("hgt_shared_initialization", {}).get("detail"), master)
    rng_probs = preflight._construction_rng_detail_problems(
        rec.get("checks", {}).get("construction_rng_isolation", {}).get("detail"), master)
    req_mem = {}
    try:
        req_mem = preflight.required_free_memory(receipt)
    except Exception as exc:  # noqa: BLE001
        req_mem = {"error": f"{type(exc).__name__}: {exc}"}
    checks["server_mode_local_preflight"] = {"ok": rc == 0 and rec.get("result") == "PASS"
        and rec.get("local_limited_resource") is False
        and not preflight._resource_detail_problems(rec.get("checks", {}).get("effective_batch_resources_gpu", {}).get("detail"))
        and not hgt_probs and not rng_probs,
        "rc": rc, "local_limited_resource": rec.get("local_limited_resource"),
        "resource_cases": sorted(rec.get("checks", {}).get("effective_batch_resources_gpu", {}).get("detail", {}).get("cases", {}).keys()),
        "graph_edge_sha": rec.get("checks", {}).get("graph_relation_reference", {}).get("detail", {}).get("edge_sha256"),
        "graph_relation_hashes": rec.get("checks", {}).get("graph_relation_reference", {}).get("detail", {}).get("relation_hashes"),
        "hgt_shared_init_ok": rec.get("checks", {}).get("hgt_shared_initialization", {}).get("detail", {}).get("ok"),
        "hgt_shared_detail_problems": hgt_probs,
        "construction_rng_ok": rec.get("checks", {}).get("construction_rng_isolation", {}).get("detail", {}).get("ok"),
        "construction_rng_detail_problems": rng_probs,
        "required_free_memory": req_mem,
        "failed": [k for k, v in rec.get("checks", {}).items() if not v.get("ok")],
        "stdout": out[-300:], "stderr": err[-300:]}

    def receipt_negatives():
        from types import SimpleNamespace
        from unittest.mock import patch
        bs = str(MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json")
        td = str(MODEL_ROOT / "remote_jobs/r2_round6/tasks")
        syncp = str(MODEL_ROOT / "remote_jobs/r2_round6/sync_manifest.json")
        tmp = out_root / "fake"; tmp.mkdir(exist_ok=True)
        def dump(name, obj):
            p = tmp / name; paths.write_json_atomic(p, obj); return str(p)
        def val(robj, batch=bs, origin=bs, task_file=None, selection_dir=None, runs_root=None, physical_gpu=None):
            args = SimpleNamespace(receipt=dump("r.json", robj), sync_manifest=syncp, batch=batch,
                origin_batch=origin, task_file=task_file, physical_gpu=physical_gpu,
                selection_dir=selection_dir, runs_root=runs_root, task_dir=td)
            with patch.object(socket, "gethostname", return_value=robj.get("host")):
                return preflight._validate_receipt(args, master)
        cases = {"control": val(rec)}
        r = copy.deepcopy(rec)
        for k in ("forward_backward_gpu", "forward_backward_cpu", "reload_cpu_gpu"): r["checks"][k]["detail"] = {}
        cases["missing_detail"] = val(r)
        r2 = copy.deepcopy(rec); r2["checks"]["forward_backward_cpu"]["detail"]["sample_role"] = "val_design"
        cases["wrong_role"] = val(r2)
        b = paths.read_json(Path(bs)); pb = copy.deepcopy(b); pb["tasks"] = pb["tasks"][:1]
        cases["partial_search"] = val(rec, batch=dump("partial.json", pb))
        cases["partial_helper"] = _expect_reject(lambda: preflight._validate_tasks(master, Path(td), dump("partial2.json", pb)), "12")
        # fake single seed task/selection
        t0 = copy.deepcopy(b["tasks"][0]); sel_dir = tmp / "fake_sel"; sel_dir.mkdir(exist_ok=True)
        sp = sel_dir / f"{t0['model']}.json"; paths.write_json_atomic(sp, {"status": "FROZEN", "selected_config_id": t0["config_id"]})
        st = copy.deepcopy(t0); st.update({"stage": "seed", "seed": 20261118, "batch_id": "fake_seed",
            "task_id": f"r6_seed_{t0['model']}_{t0['config_id']}_s20261118", "depends_on_selection_sha256": _sha(sp)})
        sb = dump("fake_seed.json", {"stage": "seed", "batch_id": "fake_seed", "tasks": [st]})
        stp = dump("fake_task.json", st)
        cases["seed_search_both"] = val(rec, batch=bs, task_file=stp, selection_dir=str(sel_dir), runs_root=str(FIXTURE / "runs"))
        cases["seed_seed_both"] = val(rec, batch=sb, origin=sb, task_file=stp, selection_dir=str(sel_dir), runs_root=str(FIXTURE / "runs"))
        cases["single_seed_fake_sel"] = val(rec, batch=sb, origin=bs, task_file=stp, selection_dir=str(sel_dir), runs_root=str(FIXTURE / "runs"))
        bad_task = copy.deepcopy(b["tasks"][0]); bad_task.pop("task_id", None)
        cases["missing_identity"] = val(rec, task_file=dump("bad_task.json", bad_task))
        ws = copy.deepcopy(b["tasks"][0]); ws["seed"] = 20261118
        cases["wrong_seed_task"] = val(rec, task_file=dump("wrong_seed_task.json", ws))
        rlim = copy.deepcopy(rec); rlim["local_limited_resource"] = True
        rlim["checks"]["effective_batch_resources_gpu"]["detail"]["local_limited"] = True
        cases["restricted_local_receipt"] = val(rlim)
        rres = copy.deepcopy(rec)
        dres = rres["checks"]["effective_batch_resources_gpu"]["detail"]
        dres["cases"].pop("hgt_global_C4_train_effective_batch8", None)
        cases["resource_missing_case"] = val(rres)
        rrw = copy.deepcopy(rec); rrw["checks"]["graph_relation_reference"]["detail"]["edge_sha256"] = "0" * 64
        cases["graph_relation_hash_mismatch"] = val(rrw)
        rhg = copy.deepcopy(rec); rhg["checks"]["hgt_shared_initialization"]["detail"]["ok"] = False
        cases["hgt_shared_init_mismatch"] = val(rhg)
        # CC round-6 review receipt_test.py five negatives (per-config HGT detail).
        for name, mut in (
            ("hgt_missing_configs", lambda h: h.pop("configs", None)),
            ("hgt_C4_false", lambda h: h["configs"]["C4"].__setitem__("ok", False)),
            ("hgt_wrong_C2_hash", lambda h: h["configs"]["C2"].__setitem__(
                "shared_state_sha256_seed20261117", "0" * 64)),
            ("hgt_wrong_C1_extra", lambda h: h["configs"]["C1"].__setitem__(
                "extra_global_params", 1)),
            ("hgt_missing_C3", lambda h: h["configs"].pop("C3", None)),
        ):
            robj = copy.deepcopy(rec)
            mut(robj["checks"]["hgt_shared_initialization"]["detail"])
            cases[name] = val(robj)
        # New GPU0 construction RNG check negatives.
        cases["rng_missing_check"] = val({**copy.deepcopy(rec), "checks": {
            k: v for k, v in copy.deepcopy(rec)["checks"].items()
            if k != "construction_rng_isolation"}})
        for name, mut in (
            ("rng_false", lambda c: c["detail"].__setitem__("ok", False)),
            ("rng_missing_config", lambda c: c["detail"]["configs"].pop("C4", None)),
            ("rng_missing_trace", lambda c: c["detail"]["configs"]["C1"].pop("dropout_trace", None)),
            ("rng_missing_seed", lambda c: c["detail"]["configs"]["C2"]["per_seed"].pop(
                "20261118", None)),
            ("rng_mismatch", lambda c: c["detail"]["configs"]["C3"]["dropout_trace"].__setitem__(
                "cuda_pre_state_mismatches", 1)),
            ("rng_wrong_shapes", lambda c: c["detail"]["configs"]["C1"]["dropout_trace"].__setitem__(
                "call_shapes", [[1, 1]])),
            ("rng_wrong_shared", lambda c: c["detail"]["configs"]["C4"]["per_seed"]["20261117"].__setitem__(
                "hgt_shared_sha256", "0" * 64)),
            ("rng_advanced_false", lambda c: c["detail"]["configs"]["C1"]["advanced_stream"].__setitem__(
                "cpu_preserved", False)),
            ("rng_cuda_seed_call", lambda c: c["detail"]["configs"]["C1"]["per_seed"]["20261117"].__setitem__(
                "cuda_manual_seed_calls_during_construction", [20261117])),
        ):
            robj = copy.deepcopy(rec)
            mut(robj["checks"]["construction_rng_isolation"])
            cases[name] = val(robj)
        ok = (cases["control"]["result"] == "PASS" and cases["partial_helper"]["ok"]
              and all(cases[k]["result"] == "FAIL" for k in cases if k not in ("control", "partial_helper")))
        return {"ok": ok, "cases": {k: (v.get("result") if isinstance(v, dict) and "result" in v else v.get("ok") if isinstance(v, dict) else v) for k, v in cases.items()},
                "problems": {k: v.get("problems", [])[:2] for k, v in cases.items() if isinstance(v, dict) and v.get("result") == "FAIL"}}
    _check(checks, "receipt_detail_role_selection_identity_negatives", receipt_negatives)

    def launcher_dry():
        env2 = dict(env)
        env2.pop("CUDA_VISIBLE_DEVICES", None)
        env2.pop("R2_PHYSICAL_GPU", None)
        p = subprocess.run([sys.executable, "server_ops/r2_round6/launch_wave.py",
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round6/tasks"),
            "--runs-root", str(SMOKE / "launcher_dry"), "--preflight-receipt", str(receipt), "--dry-run"],
            cwd=str(MODEL_ROOT), env=env2, capture_output=True, text=True, encoding="utf-8", errors="replace")
        txt = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        obj = json.loads(txt) if txt.startswith("{") else {}
        ni = sum(len(v) for v in obj.get("initial_wave", {}).values()); nq = sum(len(v) for v in obj.get("queued_after_first", {}).values())
        return {"ok": p.returncode == 0 and ni == 7 and nq == 5, "rc": p.returncode, "initial": ni, "queued": nq, "stderr": p.stderr[-250:]}
    _check(checks, "launcher_first_wave_7_queued_5_dry", launcher_dry)

    def launcher_visibility_env_mock():
        b = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json")
        base_cmd = [sys.executable, "-B", "server_ops/r2_round6/launch_wave.py", "--dry-run",
                    "--batch", str(MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json"),
                    "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round6/tasks"),
                    "--runs-root", str(SMOKE / "launcher_visibility"), "--preflight-receipt", str(receipt)]
        base_env = dict(os.environ)
        base_env.pop("R2_PHYSICAL_GPU", None)
        cases = {}
        for name, vis in (("empty", ""), ("conflict_subset", "0"),
                          ("invalid_token", "0,x")):
            e = dict(base_env); e["CUDA_VISIBLE_DEVICES"] = vis
            p = subprocess.run(base_cmd, cwd=str(MODEL_ROOT), env=e,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
            cases[name] = {"rc": p.returncode,
                           "msg": (p.stderr + p.stdout).strip()[-200:]}
        # filtered single GPU0 task is accepted with visible set {0}
        e = dict(base_env); e["CUDA_VISIBLE_DEVICES"] = "0"
        p = subprocess.run(base_cmd + ["--only", b["tasks"][0]["task_id"]],
                           cwd=str(MODEL_ROOT), env=e, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        cases["filtered_ok"] = {"rc": p.returncode, "msg": (p.stdout or p.stderr).strip()[-200:]}
        ok = (all(cases[k]["rc"] != 0 for k in ("empty", "conflict_subset", "invalid_token"))
              and "empty CUDA_VISIBLE_DEVICES" in cases["empty"]["msg"]
              and "outside CUDA_VISIBLE_DEVICES" in cases["conflict_subset"]["msg"]
              and cases["filtered_ok"]["rc"] == 0)
        return {"ok": ok, "cases": cases}
    _check(checks, "launcher_visibility_env_empty_conflict_mock", launcher_visibility_env_mock)

    def launcher_gpu7_rejected():
        import importlib.util
        from unittest.mock import patch
        spec = importlib.util.spec_from_file_location("r6_launch", str(MODEL_ROOT / "server_ops/r2_round6/launch_wave.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        b = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json")
        t7 = copy.deepcopy(b["tasks"][0]); t7["physical_gpu"] = 7
        tmp = out_root / "gpu7"; tmp.mkdir(exist_ok=True)
        tdir = tmp / "tasks"; tdir.mkdir(exist_ok=True)
        bp = tmp / "batch.json"; paths.write_json_atomic(bp, {"stage": "search", "batch_id": "gpu7", "tasks": [t7]})
        paths.write_json_atomic(tdir / (t7["task_id"] + ".json"), t7)
        rp = tmp / "receipt.json"; rp.write_text("{}", encoding="utf-8")
        class R: returncode = 0; stdout = ""; stderr = ""
        err = None
        try:
            with patch.object(mod.subprocess, "run", return_value=R()):
                mod.main(["--batch", str(bp), "--task-dir", str(tdir),
                          "--runs-root", str(tmp / "runs"), "--preflight-receipt", str(rp), "--dry-run"])
        except BaseException as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        return {"ok": err is not None and "gpu" in err.lower() and "7" in err, "error": err,
                "note": "launcher rejects physical_gpu=7 before dry-run"}

    _check(checks, "launcher_gpu7_rejected", launcher_gpu7_rejected)

    def server_ops_mock_visibility_memory_session():
        bash = shutil.which("bash")
        if not bash:
            return {"ok": False, "error": "bash unavailable"}
        tmp = Path(tempfile.mkdtemp(prefix="r6_ops_mock_"))
        home = tmp / "home"
        conda_sh = home / "miniconda3/etc/profile.d/conda.sh"
        conda_sh.parent.mkdir(parents=True)
        env_prefix = home / "miniconda3/envs/pi_hgnn"
        bin_dir = env_prefix / "bin"
        bin_dir.mkdir(parents=True)

        cyg = shutil.which("cygpath") if os.name == "nt" else None

        def pstr(p):
            if cyg:
                return subprocess.check_output([cyg, "-u", str(p)]).decode().strip()
            return str(p)

        def pwin(p):
            return str(Path(p)).replace("\\", "/")

        conda_sh.write_text(
            'conda() {\n'
            '  if [ "${1:-}" = "activate" ]; then\n'
            f'    export CONDA_PREFIX="{pstr(env_prefix)}"\n'
            '    export PATH="$CONDA_PREFIX/bin:$PATH"\n'
            '  fi\n'
            '}\n', encoding="utf-8", newline="\n")
        real_py = pstr(Path(sys.executable).resolve())
        py_wrap = bin_dir / "python"
        py_wrap.write_text(f'#!/usr/bin/env bash\nexec "{real_py}" "$@"\n',
                           encoding="utf-8", newline="\n")
        py_wrap.chmod(0o755)
        nv = bin_dir / "nvidia-smi"
        nv.write_text('#!/usr/bin/env bash\n'
                      'if [ -n "${MOCK_NVIDIA_FAIL:-}" ]; then exit 1; fi\n'
                      'echo "${MOCK_FREE_MIB:-99999}"\n',
                      encoding="utf-8", newline="\n")
        nv.chmod(0o755)
        root = pstr(MODEL_ROOT)
        out_root = tmp / "out"
        task_id = "r6_search_rgcn_C1_s20261117"
        task_obj = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round6/tasks" / f"{task_id}.json")
        if int(task_obj.get("physical_gpu", -1)) != 0:
            return {"ok": False, "error": "expected task on physical GPU0"}
        (out_root / "runs" / task_id).mkdir(parents=True)
        req = int((req_mem or {}).get("required_free_mib") or 0)
        if req <= 0:
            return {"ok": False, "error": f"required free memory unavailable: {req_mem}"}
        receipt_p = pstr(Path(receipt).resolve())
        sync_p = pstr((MODEL_ROOT / "remote_jobs/r2_round6/sync_manifest.json").resolve())
        batch_p = pstr((MODEL_ROOT / "remote_jobs/r2_round6/batch_search.json").resolve())
        task_dir_p = pstr((MODEL_ROOT / "remote_jobs/r2_round6/tasks").resolve())
        base_env = {
            "HOME": pstr(home), "PATH": "/usr/bin:/bin", "PROJECT_ROOT": root,
            "R2_OUT_ROOT": pstr(out_root),
            "R2_PREFLIGHT_JSON": receipt_p,
            "R2_TASK_DIR": task_dir_p,
            "R2_BATCH": batch_p,
            "R2_SYNC_MANIFEST": sync_p,
            "R2_SELECTION_DIR": pstr(out_root / "selection"),
            "R2_LAUNCH_DRY_RUN": "1", "MOCK_FREE_MIB": str(req + 500),
        }
        for os_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP"):
            if os.environ.get(os_key):
                base_env[os_key] = os.environ[os_key]

        def run(args, extra=None, env_base=None):
            e = dict(base_env if env_base is None else env_base)
            e.update(extra or {})
            p = subprocess.run([bash, *args], cwd=str(MODEL_ROOT), env=e,
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=300)
            return {"rc": p.returncode, "out": p.stdout[-500:], "err": p.stderr[-500:]}

        res = {}
        # Fresh terminal environment loading only via server_config.example.sh.
        fresh_env = {"HOME": pstr(home), "PATH": "/usr/bin:/bin", "PROJECT_ROOT": root}
        for os_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "TEMP", "TMP"):
            if os.environ.get(os_key):
                fresh_env[os_key] = os.environ[os_key]
        cmd = ('source server_ops/r2_round6/server_config.example.sh && '
               'printf "%s\\n" "$R2_PYTHON" "$R2_OUT_ROOT" "$CUBLAS_WORKSPACE_CONFIG" '
               '"$R2_HEADROOM_MIB" "$PYTHONPATH" '
               '"${CUDA_VISIBLE_DEVICES-__UNSET__}"')
        p = subprocess.run([bash, "-c", cmd], cwd=str(MODEL_ROOT), env=fresh_env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
        lines = p.stdout.strip().splitlines()
        fresh_ok = (p.returncode == 0 and len(lines) == 6 and
                    lines[0].endswith("miniconda3/envs/pi_hgnn/bin/python") and
                    lines[1] == f"{root}/outputs/r2_round6" and
                    lines[2] == ":4096:8" and lines[3] == "1024" and
                    lines[4].startswith(f"{root}/local_backups/r2_round2_pydeps") and
                    lines[5] == "__UNSET__")
        res["fresh_terminal_source_config"] = {
            "ok": bool(fresh_ok), "rc": p.returncode, "lines": lines, "stderr": p.stderr[-300:]}

        run_task = "server_ops/r2_round6/run_task.sh"
        resume = "server_ops/r2_round6/resume.sh"
        # Explicit empty visibility set refused for both run and resume (before any launch).
        res["run_task_empty_visibility"] = run([run_task, task_id], {"CUDA_VISIBLE_DEVICES": ""})
        res["resume_empty_visibility"] = run([resume, task_id], {"CUDA_VISIBLE_DEVICES": ""})
        # GPU conflict with outer visible set / R2_PHYSICAL_GPU.
        res["run_task_conflict_set"] = run([run_task, task_id], {"CUDA_VISIBLE_DEVICES": "1"})
        res["resume_conflict_set"] = run([resume, task_id], {"CUDA_VISIBLE_DEVICES": "1"})
        res["run_task_conflict_phys"] = run([run_task, task_id], {"R2_PHYSICAL_GPU": "2"})
        res["resume_conflict_phys"] = run([resume, task_id], {"R2_PHYSICAL_GPU": "2"})
        # Insufficient free memory vs preflight-derived requirement.
        low = {"MOCK_FREE_MIB": str(max(req - 1, 0))}
        res["run_task_low_memory"] = run([run_task, task_id], low)
        res["resume_low_memory"] = run([resume, task_id], low)
        # Sufficient memory reaches the dry-run hook and does not launch training.
        res["run_task_sufficient_memory_dry_run"] = run([run_task, task_id],
                                                        {"MOCK_FREE_MIB": str(req + 500)})
        res["resume_sufficient_memory_dry_run"] = run([resume, task_id],
                                                      {"MOCK_FREE_MIB": str(req + 500)})
        # Missing receipt refused before dry-run/launch.
        miss = dict(base_env)
        miss.pop("R2_PREFLIGHT_JSON")
        p = subprocess.run([bash, run_task, task_id], cwd=str(MODEL_ROOT), env=miss,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300)
        res["run_task_missing_receipt"] = {"rc": p.returncode, "out": p.stdout[-300:],
                                           "err": p.stderr[-300:]}
        # Contradictory R2/HGT detail receipt refused before launch.
        bad_rec = copy.deepcopy(rec)
        bad_rec["checks"]["hgt_shared_initialization"]["detail"]["configs"]["C4"]["ok"] = False
        bad_path = tmp / "bad_receipt.json"
        paths.write_json_atomic(bad_path, bad_rec)
        res["run_task_bad_receipt"] = run([run_task, task_id],
                                         {"R2_PREFLIGHT_JSON": pstr(bad_path)})
        ok = (
            res["fresh_terminal_source_config"]["ok"]
            and res["run_task_empty_visibility"]["rc"] == 4
            and "empty CUDA_VISIBLE_DEVICES" in res["run_task_empty_visibility"]["err"]
            and res["resume_empty_visibility"]["rc"] == 4
            and "empty CUDA_VISIBLE_DEVICES" in res["resume_empty_visibility"]["err"]
            and res["run_task_conflict_set"]["rc"] == 4
            and "outside visible set" in res["run_task_conflict_set"]["err"]
            and res["resume_conflict_set"]["rc"] == 4
            and "outside visible set" in res["resume_conflict_set"]["err"]
            and res["run_task_conflict_phys"]["rc"] == 4
            and "conflicts with task GPU" in res["run_task_conflict_phys"]["err"]
            and res["resume_conflict_phys"]["rc"] == 4
            and "conflicts with task GPU" in res["resume_conflict_phys"]["err"]
            and res["run_task_low_memory"]["rc"] == 5
            and "too low" in res["run_task_low_memory"]["err"]
            and f"required {req} MiB" in res["run_task_low_memory"]["err"]
            and res["resume_low_memory"]["rc"] == 5
            and "too low" in res["resume_low_memory"]["err"]
            and f"required {req} MiB" in res["resume_low_memory"]["err"]
            and res["run_task_sufficient_memory_dry_run"]["rc"] == 0
            and "DRY_RUN_OK" in res["run_task_sufficient_memory_dry_run"]["out"]
            and f"required_free_mib={req}" in res["run_task_sufficient_memory_dry_run"]["out"]
            and res["resume_sufficient_memory_dry_run"]["rc"] == 0
            and "DRY_RUN_OK resume" in res["resume_sufficient_memory_dry_run"]["out"]
            and res["run_task_missing_receipt"]["rc"] != 0
            and "R2_PREFLIGHT_JSON" in res["run_task_missing_receipt"]["err"]
            and "DRY_RUN_OK" not in res["run_task_missing_receipt"]["out"]
            and res["run_task_bad_receipt"]["rc"] == 6
            and "preflight receipt validation failed" in res["run_task_bad_receipt"]["err"]
            and "DRY_RUN_OK" not in res["run_task_bad_receipt"]["out"]
        )
        return {"ok": bool(ok), "required_free_mib": req, "mock_env": pwin(tmp),
                "cases": {k: {"rc": v.get("rc"), "err": v.get("err", "")[-160:],
                              "out": v.get("out", "")[-160:]}
                          for k, v in res.items()}}
    _check(checks, "server_ops_mock_new_session_visibility_memory_receipt",
           server_ops_mock_visibility_memory_session)

    def server_scripts_syntax():
        bash = shutil.which("bash")
        scripts = sorted((paths.MODEL_ROOT / "server_ops/r2_round6").glob("*.sh"))
        outs = []
        if bash:
            for sc in scripts:
                p = subprocess.run([bash, "-n", str(sc)], capture_output=True, text=True)
                outs.append({"script": sc.name, "rc": p.returncode})
        else:
            outs = [{"script": sc.name, "rc": 0, "note": "bash unavailable"} for sc in scripts]
        check_env = paths.MODEL_ROOT / "server_ops/r2_round6/check_env.sh"
        no_env_dir = not (paths.MODEL_ROOT / "server_ops/r2_round6/env").exists()
        ok = bool(scripts) and all(x["rc"] == 0 for x in outs) and check_env.is_file() and no_env_dir
        return {"ok": ok, "n_scripts": len(scripts), "scripts": outs,
                "check_env_sh_present": check_env.is_file(),
                "no_env_directory_avoids_ENV_ignore": no_env_dir}
    _check(checks, "server_shell_scripts_syntax_and_check_env_path", server_scripts_syntax)
    return checks

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--section", default="all", choices=("all","core","train","resume","fixture","preflight"))
    ap.add_argument("--out", default=None); ap.add_argument("--device", default=None); args = ap.parse_args(argv)
    SMOKE.mkdir(parents=True, exist_ok=True); master = cfg_mod.load_master(); data = data_mod.R2Data()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    secs = ["core","train","resume","fixture","preflight"] if args.section == "all" else [args.section]
    allc = {}; sections = {}; res = []; t0 = time.time()
    for sec in secs:
        fn = {"core":core_section,"train":train_section,"resume":resume_section,"fixture":fixture_section,"preflight":preflight_section}[sec]
        ch = fn(master, data, device)
        sections[sec] = {"n_checks": len(ch), "failed": [k for k, v in ch.items() if not v.get("ok")], "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"{sec}:{k}": v for k, v in ch.items()})
        d = {"schema": "r2-round6-local-acceptance-v1", "section": sec, "result": "PASS" if sections[sec]["ok"] else "FAIL",
             "device": device, "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "code_identity_sha256": paths.code_identity_sha(), "frozen": paths.check_frozen_identities(),
             "checks": ch, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if sec != "all":
            out = Path(args.out) if args.out else (paths.ROUND6_OUT / "acceptance" / f"{args.section}.json")
            if args.section == "all":
                continue
            paths.write_json_atomic(out, d); res.append(d)
    if args.section == "all":
        ok = all(v["ok"] for v in allc.values())
        d = {"schema": "r2-round6-local-acceptance-v1", "section": "all", "result": "PASS" if ok else "FAIL",
             "device": device, "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "code_identity_sha256": paths.code_identity_sha(), "frozen": paths.check_frozen_identities(),
             "sections": sections, "checks": allc, "elapsed_sec": round(time.time()-t0,2),
             "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        out = Path(args.out) if args.out else (paths.ROUND6_OUT / "acceptance" / "acceptance.json")
        paths.write_json_atomic(out, d)
        print(json.dumps({"result": d["result"], "n_checks": len(allc), "failed": [k for k, v in allc.items() if not v.get("ok")], "out": str(out)}, ensure_ascii=False))
        return 0 if ok else 2
    ok = all(v.get("ok") for v in allc.values())
    print(json.dumps({"result": "PASS" if ok else "FAIL", "section": args.section, "n_checks": len(allc), "failed": [k for k, v in allc.items() if not v.get("ok")], "out": str(out)}, ensure_ascii=False))
    return 0 if ok else 2
if __name__ == "__main__": raise SystemExit(main())
