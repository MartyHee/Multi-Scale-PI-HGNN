"""Round-6 local acceptance suite (R-GCN, HGT and HGT-global)."""
from __future__ import annotations
import argparse, copy, csv, hashlib, io, json, math, os, shutil, socket, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData
from . import benchmark_eval, config as cfg_mod, diagnostic, graph as graph_mod, models as model_mod
from . import package_results, paths, preflight, reload_check, select, make_seed_tasks, verify_package, verify_sync
from . import training, geometry as geom_mod, init_reference
from src.r2_baseline import data as data_mod
from src.r2_round3 import reload_check as r3_reload
MODEL_ROOT = paths.MODEL_ROOT
SMOKE = MODEL_ROOT / "outputs/r2_round7_smoke"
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
    meta = {"schema": "r2-round7-fullval-check-v1", "model": model, "config_id": cid,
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
    ident = {"schema": "r2-round7-run-identity-v1", "mode": "formal", "task_id": task_id,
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
    vm = {"schema": "r2-round7-val-metrics-v1", "model": model, "config_id": cid, "seed": int(seed),
          "selection_metric": score, "slice_selection": ssel, "slices": slices,
          "recomputed_from_sums": rec, "recompute_abs_diff": 0.0,
          "component_meta": data.component_meta(), "reload_ok": True,
          "reload_details": {"overall_passed": True, "devices": {}}, "reload_error": None,
          "best_epoch": 0, "n_params": 1, "device": "cpu", "deterministic_eval": {"deterministic_algorithms": True, "warn_only": False}}
    vmp = run_dir / "val_metrics.json"; paths.write_json_atomic(vmp, vm)
    man = {"schema": "r2-round7-run-manifest-v1", "status": "COMPLETE", "identity": ident,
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
    from types import SimpleNamespace
    checks = {}
    _check(checks, "frozen_identities", paths.check_frozen_identities)
    _check(checks, "release_identity", lambda: paths.check_release_identity())
    _check(checks, "stats_against_splits", data.verify_stats_against_splits)
    for role in ("train", "val_design", "val_load", "val_joint"):
        _check(checks, f"ownership_{role}", lambda r=role: data.verify_split_ownership(r))

    def config_matrix():
        rows = cfg_mod.matrix(master)
        return {"ok": len(rows) == 8 and len({r["config_sha256"] for r in rows}) == 8,
                "n": len(rows), "models": list(cfg_mod.MODELS),
                "config_ids": list(cfg_mod.CONFIG_IDS)}
    _check(checks, "config_matrix_8", config_matrix)

    def param_counts_and_initials():
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            for c in paths.CONFIG_IDS:
                r = cfg_mod.resolve(master, m, c)
                net = cfg_mod.build_model(m, r, init_seed=paths.SEARCH_SEED)
                stats = cfg_mod.parameter_stats(net)
                exp = int(paths.EXPECTED_PARAMS[(m, c)])
                extra_exp = int(paths.EXPECTED_EXTRA_LOAD_PARAMS[c]) if m == "region_all" else 0
                load_count = sum(p.numel() for n, p in net.named_parameters()
                                 if n.startswith("context.load_mlp.") or n.startswith("context.load_proj."))
                alpha_count = sum(1 for n, _ in net.named_parameters() if n == "context.alpha")
                # per-component parameter counts vs formulas
                h = int(r["width"])
                ctx_expected = model_mod.expected_context_params(h)
                load_expected = model_mod.expected_load_extra_params(h)
                context_params = sum(p.numel() for n, p in net.named_parameters()
                                     if n.startswith("context."))
                add_expected = load_expected if m == "region_all" else 0
                ok_c = (stats["parameter_elements"] == exp and
                        stats["parameter_elements"] == int(r6_bbase[(m, c)]) + ctx_expected + add_expected
                        and load_count == (load_expected - 1 if m == "region_all" else 0)
                        and alpha_count == (1 if m == "region_all" else 0)
                        and context_params == ctx_expected + (load_expected if m == "region_all" else 0))
                out[f"{m}/{c}"] = {"ok": bool(ok_c), "params": stats["parameter_elements"],
                                   "bytes_fp32": stats["parameter_bytes_fp32"],
                                   "expected_total_params": exp, "expected_extra_load_params": extra_exp,
                                   "context_params": context_params, "load_params": load_count,
                                   "alpha_count": alpha_count}
                if m == "region_all":
                    if model_mod.alpha_value(net) != 0.0:
                        ok_c = False
                elif hasattr(net.context, "alpha") or hasattr(net.context, "load_mlp") or hasattr(net.context, "load_proj"):
                    ok_c = False
                ok = ok and ok_c
        # Also verify all 12 config x seed reference initial hashes (backbone and context).
        ref_ok = True; refs = {}
        for c in paths.CONFIG_IDS:
            rv = cfg_mod.resolve(master, "v3", c); rr = cfg_mod.resolve(master, "region_all", c)
            for s in paths.SEEDS:
                v = cfg_mod.build_model("v3", rv, init_seed=s)
                rg = cfg_mod.build_model("region_all", rr, init_seed=s)
                ref = paths.INITIAL_STATE_HASHES[f"{c}_{s}"]
                good = (model_mod.backbone_state_sha256(v) == ref["hgt"] ==
                        model_mod.backbone_state_sha256(rg) and
                        model_mod.legacy_context_state_sha256(v.context) == ref["context"] and
                        model_mod.legacy_context_state_sha256(rg.context) == ref["context_with_load"] and
                        model_mod.alpha_value(v) is None and model_mod.alpha_value(rg) == 0.0)
                refs[f"{c}_{s}"] = bool(good)
                ref_ok = ref_ok and good
        return {"ok": bool(ok and ref_ok), "configs": out, "initial_state_reference": refs}
    # base HGT backbone parameter counts from the frozen R6 HGT reference table
    r6_bbase = {
        ("v3", "C1"): 592414, ("v3", "C2"): 786531, ("v3", "C3"): 935646, ("v3", "C4"): 1826730,
        ("region_all", "C1"): 592414, ("region_all", "C2"): 786531,
        ("region_all", "C3"): 935646, ("region_all", "C4"): 1826730}
    _check(checks, "param_counts_vs_reference_and_initial_hashes", param_counts_and_initials)

    def mechanisms():
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            for c in ("C1", "C4"):
                r = cfg_mod.resolve(master, m, c)
                net = cfg_mod.build_model(m, r, init_seed=20261117)
                conv_ok = (len(net.convs) == int(r["layers"]) and
                           all(type(cv).__name__ == "HGTConv" for cv in net.convs) and
                           all(int(cv.out_channels) == int(r["width"]) and
                               int(cv.heads) == int(r["heads"]) and
                               tuple(cv.node_types) == tuple(cfg_mod.paths.NODE_TYPES) and
                               tuple(cv.edge_types) == tuple(cfg_mod.paths.EDGE_TYPES)
                               for cv in net.convs))
                enc = net.encoders
                enc_ok = (enc.mesh_encoder.in_features == 15 and enc.beam_encoder.in_features == 18
                          and enc.plate_encoder.in_features == 9 and
                          enc.mesh_encoder.out_features == int(r["width"]))
                dec_ok = (net.force_decoder.net[0].in_features == 3 * int(r["width"]) and
                          net.disp_decoder.net[0].in_features == int(r["width"]) and
                          net.disp_decoder.net[-1].out_features == 6 and
                          net.force_decoder.net[-1].out_features == 12)
                ctx = net.context
                ctx_ok = (ctx.variant == "region_entity" and int(ctx.num_regions) == 8 and
                          ctx.q_mode == "normal" and ctx.membership_mode == "fps" and
                          ctx.q_mlp[0].in_features == 45 and ctx.q_mlp[0].out_features == int(r["width"]) and
                          ctx.anchor_mlp[0].in_features == 3 and ctx.gate.in_features == 2 * int(r["width"]) and
                          float(ctx.gate.bias.abs().min()) == 2.0 and
                          type(ctx.query_proj).__name__ == "Linear" and
                          type(ctx.key_proj).__name__ == "Linear" and
                          type(ctx.value_proj).__name__ == "Linear" and
                          type(ctx.out_proj).__name__ == "Linear" and
                          type(ctx.fuse_out).__name__ == "Linear")
                if m == "v3":
                    branch_ok = (ctx.load_mode == "off" and not hasattr(ctx, "load_mlp") and
                                 not hasattr(ctx, "load_proj") and not hasattr(ctx, "alpha"))
                else:
                    branch_ok = (ctx.load_mode == "region" and ctx.load_injection_target == "all" and
                                 ctx.load_mlp[0].in_features == 15 and
                                 ctx.load_mlp[0].out_features == int(r["width"]) and
                                 ctx.load_proj.in_features == int(r["width"]) and
                                 tuple(ctx.alpha.shape) == (1,) and float(ctx.alpha.detach()) == 0.0)
                id_ok = not any("type_emb" in n.lower() or "edge_attr" in n.lower()
                                for n, _ in net.named_parameters())
                good = conv_ok and enc_ok and dec_ok and ctx_ok and branch_ok and id_ok
                out[f"{m}/{c}"] = {"ok": bool(good), "conv": conv_ok, "enc": enc_ok, "dec": dec_ok,
                                   "context": ctx_ok, "branch": branch_ok, "no_type_embedding": id_ok}
                ok = ok and good
        return {"ok": bool(ok), "details": out}
    _check(checks, "model_mechanisms_hgt_regional_context", mechanisms)

    def geometry_reference():
        st = geom_mod.static_geometry()
        ref = {
            "geometry_sha256": paths.GEOMETRY_SHA256,
            "node_ids": geom_mod._sha_np(st.node_ids, "<i8") == paths.TYPE_IDS_SHA["node"] and
            (int(st.node_ids.max()) > len(st.node_ids)),
            "beam_ids": geom_mod._sha_np(st.beam_ids, "<i8") == paths.TYPE_IDS_SHA["beam"],
            "plate_ids": geom_mod._sha_np(st.plate_ids, "<i8") == paths.TYPE_IDS_SHA["plate"],
            "normalized": geom_mod._sha_np(st.c.numpy(), "<f4") == paths.NORMALIZED_COORD_SHA256,
            "labels": geom_mod._sha_np(st.A_m.argmax(1).numpy(), "<i8") == paths.LABELS_SHA256,
            "anchors": [int(st.node_ids[r]) for r in paths.ANCHOR_ROWS] == list(paths.ANCHOR_IDS),
            "matrices": {
                "node": geom_mod._sha_np(st.A_m.numpy(), "<f4") == paths.TYPE_MATRIX_SHA["node"],
                "beam": geom_mod._sha_np(st.A_b.numpy(), "<f4") == paths.TYPE_MATRIX_SHA["beam"],
                "plate": geom_mod._sha_np(st.A_p.numpy(), "<f4") == paths.TYPE_MATRIX_SHA["plate"]},
            "masses": {
                "node": [float(x) for x in st.A_m.sum(0).tolist()] == paths.TYPE_MASS["node"],
                "beam": [float(x) for x in st.A_b.sum(0).tolist()] == paths.TYPE_MASS["beam"],
                "plate": [float(x) for x in st.A_p.sum(0).tolist()] == paths.TYPE_MASS["plate"]},
            "multiple_regions": {
                "node": int(((st.A_m > 0).sum(1) > 1).sum()) == 0,
                "beam": int(((st.A_b > 0).sum(1) > 1).sum()) == 92,
                "plate": int(((st.A_p > 0).sum(1) > 1).sum()) == 67},
        }
        # FP64 diagnostic: swaps anchors 179/198, 1240 node changes, zero aligned-ID changes.
        with np.load(paths.PROCESSED / "T3/shared/T3_geometry.npz", allow_pickle=False) as z64:
            xyz64 = torch.tensor(z64["node_xyz"], dtype=torch.float64).contiguous()
        c64 = geom_mod.normalize_coords(xyz64)
        a64 = geom_mod.fps_anchors(c64, 8)
        _, lab64 = geom_mod.nearest_one_hot(c64, a64)
        rows64 = [int(torch.nonzero(torch.all(c64 == x, dim=1))[0, 0]) for x in a64]
        ids64 = [int(st.node_ids[r]) for r in rows64]
        aligned = torch.tensor([list(paths.ANCHOR_IDS).index(i) for i in ids64])[lab64]
        lab32 = st.A_m.argmax(1)
        fp64 = {"anchor_ids": ids64, "swapped": ids64 != list(paths.ANCHOR_IDS),
                "different_index": int((lab32 != lab64).sum()),
                "different_anchor_id": int((lab32 != aligned).sum())}
        # Column permutation equivalence of anchors/matrices/labels.
        perm = torch.arange(7, -1, -1)
        invp = torch.empty_like(perm); invp[perm] = torch.arange(8)
        A_p, lab_p = geom_mod.nearest_one_hot(st.c, st.anchors[perm])
        perm_ok = bool(torch.equal(perm[lab_p], lab32) and torch.equal(A_p[:, invp], st.A_m))
        ok = all(v is True for v in ref.values() if isinstance(v, bool)) and \
            all(all(v is True for v in d.values()) for d in (ref["matrices"], ref["masses"], ref["multiple_regions"])) and \
            fp64["swapped"] and fp64["different_index"] == 1240 and fp64["different_anchor_id"] == 0 and perm_ok
        return {"ok": bool(ok), "reference": ref, "fp64_diagnostic": fp64,
                "column_permutation_equivariant": perm_ok,
                "anchors_sha": geom_mod._sha_np(st.anchors.numpy(), "<f4")}
    _check(checks, "regional_geometry_hashes_anchors_fp32_fp64_permutation", geometry_reference)

    # ---------------- independent small-graph RegionalContext reference ----------------
    def _small_case_context(mode, width=16):
        with torch.random.fork_rng(devices=[]):
            model_mod._seed_cpu_default_generator(777 if mode == "off" else 778)
            ctx = model_mod.RegionalContextR7(
                width, load_mode=("off" if mode == "off" else "region"),
                load_init_seed=(None if mode == "off" else 4567))
        if mode == "region":
            ctx.alpha.data.fill_(0.37)
        return ctx

    def _make_small_inputs(G=2, nm=5, nb=3, np_=2, seed=321):
        gen = torch.Generator().manual_seed(seed)
        K = 8; H = 16
        anchors = torch.randn(K, 3, generator=gen)
        A_m = torch.zeros(G * nm, K); A_b = torch.zeros(G * nb, K); A_p = torch.zeros(G * np_, K)
        m_patterns = [[(0, 1.0)], [(1, 0.5), (2, 0.5)], [(2, 0.25), (3, 0.75)], [(4, 1.0)], [(5, 1.0)]]
        b_patterns = [[(0, 0.5), (1, 0.5)], [(2, 1.0)], [(4, 1.0)]]
        p_patterns = [[(0, 1.0)], [(5, 0.5), (6, 0.5)]]
        for g in range(G):
            for i in range(nm):
                pat = m_patterns[i]
                if g == 1 and i == 4:
                    pat = [(6, 1.0)]
                for r, w in pat:
                    A_m[g * nm + i, r] = w
            for j in range(nb):
                pat = b_patterns[j]
                if g == 1 and j == 2:
                    pat = [(5, 1.0)]
                for r, w in pat:
                    A_b[g * nb + j, r] = w
            for j in range(np_):
                pat = p_patterns[j]
                if g == 1 and j == 1:
                    pat = [(6, 1.0)]
                for r, w in pat:
                    A_p[g * np_ + j, r] = w
        g_m = torch.arange(G).repeat_interleave(nm)
        g_b = torch.arange(G).repeat_interleave(nb)
        g_p = torch.arange(G).repeat_interleave(np_)
        xm = torch.randn(G * nm, H, generator=gen)
        xb = torch.randn(G * nb, H, generator=gen)
        xp = torch.randn(G * np_, H, generator=gen)
        q = torch.randn(G, H, generator=gen)
        c_mesh = torch.randn(G * nm, 3, generator=gen)
        load_ctx = torch.randn(G, K, H, generator=gen)
        rb = geom_mod.make_synthetic_region_batch(anchors, A_m, A_b, A_p, g_m, g_b, g_p, G, c_mesh=c_mesh)
        return rb, {"mesh_node": xm, "beam_element": xb, "plate_element": xp}, q, load_ctx

    def _manual_layer(ctx, xdict, q, anchors, A_m, A_b, A_p, load_ctx, G, offsets):
        H = ctx.hidden_dim
        outs = {k: [] for k in ("mesh_node", "beam_element", "plate_element")}
        for g in range(G):
            m0, m1, b0, b1, p0, p1 = offsets[g]
            hm = xdict["mesh_node"][m0:m1]; hb = xdict["beam_element"][b0:b1]; hp = xdict["plate_element"][p0:p1]
            Am = A_m[m0:m1]; Ab = A_b[b0:b1]; Ap = A_p[p0:p1]
            tokens = []; masks = []
            for h, a in ((hm, Am), (hb, Ab), (hp, Ap)):
                count = a.sum(dim=0)
                tok = a.transpose(0, 1) @ h
                valid = count > 0
                denom = torch.where(valid, count, torch.ones_like(count))
                tok = tok / denom[:, None]
                tok = tok * valid[:, None]
                tokens.append(tok); masks.append(valid[:, None])
            mask = torch.cat(masks, dim=1).to(hm.dtype)
            stacked = torch.stack(tokens, dim=1)
            r = (stacked * mask[:, :, None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            qk = q[g:g + 1] + ctx.anchor_mlp(anchors)
            rp = (1.0 + torch.tanh(ctx.film_gamma(qk))) * r + ctx.film_beta(qk)
            if ctx.load_mode == "region":
                rp = rp + ctx.alpha * load_ctx[g]
            k = ctx.key_proj(rp); v = ctx.value_proj(rp)
            for key, h in (("mesh_node", hm), ("beam_element", hb), ("plate_element", hp)):
                qq = ctx.query_proj(h)
                scores = (qq @ k.transpose(0, 1)) / math.sqrt(H)
                attn = torch.softmax(scores, dim=1)
                c = ctx.out_proj(attn @ v)
                gate = torch.sigmoid(ctx.gate(torch.cat([h, c], dim=-1)))
                outs[key].append(h + gate * ctx.fuse_out(c))
        return {k: torch.cat(v, dim=0) for k, v in outs.items()}

    def context_small_reference():
        G, nm, nb, np_ = 2, 5, 3, 2
        offsets = [(g * nm, (g + 1) * nm, g * nb, (g + 1) * nb, g * np_, (g + 1) * np_)
                   for g in range(G)]
        rb0, x0, q0, l0 = _make_small_inputs()
        results = {}
        for mode in ("off", "region"):
            ctx = _small_case_context(mode)
            ctx_ref = copy.deepcopy(ctx)
            # ensure identical parameters
            assert all(torch.equal(a, b) for a, b in zip(ctx.state_dict().values(), ctx_ref.state_dict().values()))
            ctx.zero_grad(set_to_none=True); ctx_ref.zero_grad(set_to_none=True)
            # vectorized path with grad inputs
            xv = {k: v.clone().requires_grad_(True) for k, v in x0.items()}
            qv = q0.clone().requires_grad_(True)
            lv = (l0.clone().requires_grad_(True) if mode == "region" else None)
            out_v = ctx.layer_step(xv, qv, rb0, load_ctx=lv)
            # manual path with grad inputs, reusing manual implementation but calling ctx_ref submodules
            xm = {k: v.clone().requires_grad_(True) for k, v in x0.items()}
            qm = q0.clone().requires_grad_(True)
            lm = (l0.clone().requires_grad_(True) if mode == "region" else None)
            # manual function uses ctx_ref params
            out_m = _manual_layer(ctx_ref, xm, qm, rb0.anchors, rb0.A_m, rb0.A_b, rb0.A_p,
                                  lm, G, offsets)
            max_out = max(float((out_v[k] - out_m[k]).abs().max()) for k in out_v)
            # gradients from a weighted scalar loss on all three outputs
            loss_v = sum((out_v[k] * (0.7 + 0.1 * i)).sum() for i, k in enumerate(("mesh_node", "beam_element", "plate_element")))
            loss_m = sum((out_m[k] * (0.7 + 0.1 * i)).sum() for i, k in enumerate(("mesh_node", "beam_element", "plate_element")))
            loss_v.backward(); loss_m.backward()
            max_g_in = max(float((xv[k].grad - xm[k].grad).abs().max()) for k in xv)
            max_g_q = float((qv.grad - qm.grad).abs().max())
            max_g_l = float((lv.grad - lm.grad).abs().max()) if mode == "region" else 0.0
            max_g_p = 0.0
            for (n, p), (n2, p2) in zip(ctx.named_parameters(), ctx_ref.named_parameters()):
                assert n == n2
                if p.grad is None or p2.grad is None:
                    max_g_p = max(max_g_p, float("inf") if (p.grad is None) != (p2.grad is None) else 0.0)
                else:
                    max_g_p = max(max_g_p, float((p.grad - p2.grad).abs().max()))
            finite = all(bool(torch.isfinite(v).all()) for v in out_v.values())
            results[mode] = {"max_output_diff": max_out, "max_input_grad_diff": max_g_in,
                             "max_q_grad_diff": max_g_q, "max_load_grad_diff": max_g_l,
                             "max_param_grad_diff": max_g_p, "finite": finite,
                             "all_three_outputs_finite": finite,
                             "nan_free_empty_region": bool(torch.isfinite(out_v["mesh_node"]).all())}
        # summary descriptor check on small batch
        gen = torch.Generator().manual_seed(99)
        xs_m = torch.randn(G * nm, 15, generator=gen); xs_b = torch.randn(G * nb, 18, generator=gen)
        xs_p = torch.randn(G * np_, 9, generator=gen)
        batch_like = {
            "mesh_node": SimpleNamespace(x=xs_m, batch=torch.arange(G).repeat_interleave(nm)),
            "beam_element": SimpleNamespace(x=xs_b, batch=torch.arange(G).repeat_interleave(nb)),
            "plate_element": SimpleNamespace(x=xs_p, batch=torch.arange(G).repeat_interleave(np_)),
        }
        ctxs = _small_case_context("off")
        qv = ctxs.summary_descriptor(batch_like)
        descs = []
        for g in range(G):
            a, b_, p_ = xs_m[g * nm:(g + 1) * nm], xs_b[g * nb:(g + 1) * nb], xs_p[g * np_:(g + 1) * np_]
            f = a[:, 3:9]; sup = a[:, 9:15]
            d = torch.cat([f.mean(0), f.abs().mean(0), sup.mean(0), b_.mean(0), p_.mean(0)])
            descs.append(d)
        qm = ctxs.q_mlp(torch.stack(descs))
        qdiff = float((qv - qm).abs().max())
        # load pooling reference for region mode (manual per-graph pooling)
        ctxr = _small_case_context("region"); ctxr_ref = copy.deepcopy(ctxr)
        gen_l = torch.Generator().manual_seed(777)
        ftr = torch.randn(G * nm, 9, generator=gen_l)
        xs_mr = torch.zeros(G * nm, 15); xs_mr[:, 3:12] = ftr
        raw_mr = torch.zeros(G * nm, 15, dtype=torch.float64)
        rb_l = geom_mod.make_synthetic_region_batch(rb0.anchors, rb0.A_m, rb0.A_b, rb0.A_p,
                                                    rb0.g_m, rb0.g_b, rb0.g_p, G, c_mesh=rb0.c_mesh)
        base_batch = {
            "mesh_node": SimpleNamespace(x=xs_mr, raw_x=raw_mr,
                                         batch=torch.arange(G).repeat_interleave(nm)),
            "beam_element": SimpleNamespace(x=xs_b, batch=torch.arange(G).repeat_interleave(nb)),
            "plate_element": SimpleNamespace(x=xs_p, batch=torch.arange(G).repeat_interleave(np_)),
        }
        def with_grad_input():
            return {"mesh_node": SimpleNamespace(x=xs_mr.clone().requires_grad_(True), raw_x=raw_mr,
                                                  batch=base_batch["mesh_node"].batch),
                    "beam_element": base_batch["beam_element"], "plate_element": base_batch["plate_element"]}
        def manual_load(ctx_, batch_):
            fm_ = batch_["mesh_node"].x[:, 3:9]
            inp_ = torch.cat([fm_, fm_.abs(), rb_l.c_mesh], dim=1)
            lall = ctx_.load_mlp(inp_)
            outs_ = []
            for gg in range(G):
                m0, m1 = gg * nm, (gg + 1) * nm
                a_ = rb_l.A_m[m0:m1]
                count = a_.sum(0)
                tok = (a_.transpose(0, 1) @ lall[m0:m1]) / torch.where(
                    count > 0, count, torch.ones_like(count))[:, None]
                tok = tok * (count > 0)[:, None]
                outs_.append(ctx_.load_proj(tok))
            return torch.stack(outs_, dim=0)
        bv = with_grad_input(); bm_ = with_grad_input()
        lv = ctxr.build_load_context(bv, rb_l)
        lref = manual_load(ctxr_ref, bm_)
        ldiff = float((lv - lref).abs().max())
        ctxr.zero_grad(set_to_none=True); ctxr_ref.zero_grad(set_to_none=True)
        lv.sum().backward(); lref.sum().backward()
        gx_v = float(bv["mesh_node"].x.grad.abs().sum())
        gx_m = float(bm_["mesh_node"].x.grad.abs().sum())
        load_grad_diff = 0.0
        for (n, p), (n2, p2) in zip(ctxr.named_parameters(), ctxr_ref.named_parameters()):
            if not (n.startswith("load_mlp") or n.startswith("load_proj")):
                continue
            if p.grad is None or p2.grad is None:
                load_grad_diff = max(load_grad_diff, float("inf") if (p.grad is None) != (p2.grad is None) else 0.0)
            else:
                load_grad_diff = max(load_grad_diff, float((p.grad - p2.grad).abs().max()))
        gx = gx_v; gx_ref = gx_m
        load_input_ok = abs(gx_v - gx_m) < 1e-5 and gx_v > 0
        ok = (max(results["off"]["max_output_diff"], results["region"]["max_output_diff"]) < 1e-5 and
              max(results["off"]["max_input_grad_diff"], results["region"]["max_input_grad_diff"]) < 1e-5 and
              max(results["off"]["max_q_grad_diff"], results["region"]["max_q_grad_diff"]) < 1e-5 and
              results["region"]["max_load_grad_diff"] < 1e-5 and
              max(results["off"]["max_param_grad_diff"], results["region"]["max_param_grad_diff"]) < 1e-4 and
              qdiff < 1e-5 and ldiff < 1e-5 and load_grad_diff < 1e-4 and
              load_input_ok and gx > 0 and
              all(r["finite"] for r in results.values()))
        return {"ok": bool(ok), "small_graph": results, "summary_descriptor_diff": qdiff,
                "load_pooling_diff": ldiff, "load_param_grad_diff": load_grad_diff,
                "load_input_grad_diff": abs(gx - gx_ref),
                "load_path_input_grad_nonzero": bool(gx > 0)}
    _check(checks, "regional_context_small_graph_reference_grads_alpha", context_small_reference)

    def load_branch_isolation():
        # Same overall summary but different regional load distribution at context layer.
        K, H, nm, nb, np_ = 8, 16, 4, 2, 2
        gen = torch.Generator().manual_seed(444)
        anchors = torch.randn(K, 3, generator=gen)
        A_m = torch.zeros(nm, K); A_m[:, 0] = 1.0; A_m[:, 1] = 1.0
        A_m[:2, 0] = 1; A_m[:2, 1] = 0; A_m[2:, 0] = 0; A_m[2:, 1] = 1
        A_b = torch.zeros(nb, K); A_b[0, 0] = 1; A_b[1, 1] = 1
        A_p = torch.zeros(np_, K); A_p[0, 0] = 1; A_p[1, 1] = 1
        g_m = torch.zeros(nm, dtype=torch.long); g_b = torch.zeros(nb, dtype=torch.long); g_p = torch.zeros(np_, dtype=torch.long)
        c_mesh = torch.zeros(nm, 3)
        rb = geom_mod.make_synthetic_region_batch(anchors, A_m, A_b, A_p, g_m, g_b, g_p, 1, c_mesh=c_mesh)
        xm = torch.randn(nm, H, generator=gen); xb = torch.randn(nb, H, generator=gen); xp = torch.randn(np_, H, generator=gen)
        q = torch.randn(1, H, generator=gen)
        f0 = torch.rand(nm, 6, generator=gen) + 0.2
        # Swap node load vectors between region0/region1 while keeping same multiset -> same global summary.
        perm = torch.arange(nm)
        perm[0], perm[2] = 2, 0
        f1 = f0[perm]
        def batch_for(f):
            x = torch.zeros(nm, 15); x[:, 3:9] = f
            return {"mesh_node": SimpleNamespace(x=x, raw_x=torch.zeros(nm, 15, dtype=torch.float64),
                                                  batch=torch.zeros(nm, dtype=torch.long)),
                    "beam_element": SimpleNamespace(x=torch.zeros(nb, 18), batch=torch.zeros(nb, dtype=torch.long)),
                    "plate_element": SimpleNamespace(x=torch.zeros(np_, 9), batch=torch.zeros(np_, dtype=torch.long))}
        ctxv = _small_case_context("off"); ctxr = _small_case_context("region")
        ctxr.alpha.data.fill_(1.0)
        q1 = ctxv.summary_descriptor(batch_for(f0)); q2 = ctxv.summary_descriptor(batch_for(f1))
        lc0 = ctxr.build_load_context(batch_for(f0), rb); lc1 = ctxr.build_load_context(batch_for(f1), rb)
        xd = {"mesh_node": xm, "beam_element": xb, "plate_element": xp}
        v0 = ctxv.layer_step(xd, q1, rb); v1 = ctxv.layer_step(xd, q1, rb)
        r0 = ctxr.layer_step(xd, q1, rb, load_ctx=lc0); r1 = ctxr.layer_step(xd, q1, rb, load_ctx=lc1)
        qdiff = float((q1 - q2).abs().max())
        ldiff = float((lc0 - lc1).abs().max())
        vdiff = max(float((v0[k] - v1[k]).abs().max()) for k in v0)
        rdiff = {k: float((r0[k] - r1[k]).abs().max()) for k in r0}
        ok = qdiff < 1e-6 and ldiff > 1e-4 and vdiff < 1e-6 and all(v > 1e-6 for v in rdiff.values())
        return {"ok": bool(ok), "summary_diff": qdiff, "load_ctx_diff": ldiff,
                "v3_output_diff": vdiff, "region_all_output_diff_by_type": rdiff}
    _check(checks, "regional_explicit_load_branch_isolation_same_summary", load_branch_isolation)

    def alpha_zero_equivalence_and_update():
        ds = data.train().dataset
        b = data_mod.R2Data.batch(ds, [0], device=device)[0]
        rv = cfg_mod.resolve(master, "v3", "C1"); rr = cfg_mod.resolve(master, "region_all", "C1")
        v = cfg_mod.build_model("v3", rv, init_seed=20261117).to(device).eval()
        r = cfg_mod.build_model("region_all", rr, init_seed=20261117).to(device).eval()
        with torch.no_grad():
            pv = v(b); pr = r(b)
        eq = max(float((pv[0] - pr[0]).abs().max()), float((pv[1] - pr[1]).abs().max()))
        v.zero_grad(set_to_none=True); r.zero_grad(set_to_none=True)
        pdv, pfv = v(b)
        lossv = ((pdv - b["mesh_node"].y_disp) ** 2).mean() + ((pfv - b["beam_element"].y_force) ** 2).mean()
        lossv.backward()
        pdr, pfr = r(b)
        lossr = ((pdr - b["mesh_node"].y_disp) ** 2).mean() + ((pfr - b["beam_element"].y_force) ** 2).mean()
        lossr.backward()
        vy = {n: p.grad for n, p in v.named_parameters()}
        ry = {n: p.grad for n, p in r.named_parameters()}
        max_shared_grad = 0.0; shared_cmp = 0
        for n, gy in vy.items():
            if n in ry and gy is not None and ry[n] is not None:
                shared_cmp += 1
                max_shared_grad = max(max_shared_grad, float((gy - ry[n]).abs().max()))
        load_names = model_mod.load_branch_param_names(r)
        load_grads_zero = len(load_names) == 6 and all(
            ry[n] is not None and float(ry[n].abs().max()) == 0.0 for n in load_names)
        alpha_grad = float(r.context.alpha.grad.abs().max()) if r.context.alpha.grad is not None else 0.0
        opt = torch.optim.Adam(r.parameters(), lr=float(rr["lr"]), weight_decay=0.0)
        r.zero_grad(set_to_none=True)
        pdr2, pfr2 = r(b)
        loss2 = ((pdr2 - b["mesh_node"].y_disp) ** 2).mean() + ((pfr2 - b["beam_element"].y_force) ** 2).mean()
        loss2.backward(); opt.step()
        alpha_after = model_mod.alpha_value(r)
        r.zero_grad(set_to_none=True)
        pdr3, pfr3 = r(b)
        loss3 = ((pdr3 - b["mesh_node"].y_disp) ** 2).mean() + ((pfr3 - b["beam_element"].y_force) ** 2).mean()
        loss3.backward()
        load_grads_after = {n: float(r.get_parameter(n).grad.abs().max()) if r.get_parameter(n).grad is not None else None
                            for n in load_names}
        grads_nonzero_after = all(val is not None and val > 0.0 for val in load_grads_after.values())
        ok = eq < 1e-5 and shared_cmp == len(vy) and max_shared_grad < 1e-5 and load_grads_zero and \
            alpha_grad > 0.0 and alpha_after != 0.0 and grads_nonzero_after
        return {"ok": bool(ok), "alpha0_eval_max_diff": eq,
                "alpha0_shared_grad_max_diff": max_shared_grad,
                "shared_grad_params_compared": shared_cmp, "v3_param_tensors": len(vy),
                "load_branch_grad_zero_at_alpha0": bool(load_grads_zero),
                "load_branch_grad_zero_count": len(load_names),
                "alpha_grad_at_init": alpha_grad, "alpha_after_optimizer_step": alpha_after,
                "load_grads_after_step": load_grads_after,
                "load_grads_nonzero_after_update": bool(grads_nonzero_after)}
    _check(checks, "alpha_zero_equivalence_and_load_branch_after_update", alpha_zero_equivalence_and_update)

    def _permuted_graph(b1, seed=123):
        b1 = b1.clone().cpu()
        gen = torch.Generator().manual_seed(seed)
        perm = {nt: torch.randperm(b1[nt].x.shape[0], generator=gen)
                for nt in ("mesh_node", "beam_element", "plate_element")}
        inv = {}
        for nt, p in perm.items():
            q = torch.empty_like(p); q[p] = torch.arange(p.numel()); inv[nt] = q
        g = HeteroData()
        for nt in ("mesh_node", "beam_element", "plate_element"):
            src = b1[nt]
            g[nt].x = src.x[perm[nt]].clone()
            g[nt].raw_x = src.raw_x[perm[nt]].clone()
            g[nt].raw_id = src.raw_id[perm[nt]].clone()
            g[nt].batch = torch.zeros(perm[nt].numel(), dtype=torch.long)
        for et in b1.edge_types:
            src_t, dst_t = et[0], et[2]
            ei = b1[et].edge_index
            g[et].edge_index = torch.stack([inv[src_t][ei[0]], inv[dst_t][ei[1]]], dim=0)
            if getattr(b1[et], "edge_attr", None) is not None:
                g[et].edge_attr = b1[et].edge_attr.clone()
        return g, perm, inv

    def geometry_permutation_and_negatives():
        ds = data.train().dataset
        b = data_mod.R2Data.batch(ds, [0], device=device)[0]
        gp, perm, inv = _permuted_graph(b)
        gp = gp.to(device)
        res = {}
        ok = True
        for m in cfg_mod.MODELS:
            net = cfg_mod.build_model(m, cfg_mod.resolve(master, m, "C1"), init_seed=20261117).to(device)
            net.eval()
            with torch.no_grad():
                p0 = net(b); p1 = net(gp)
            d = float((p0[0] - p1[0][inv["mesh_node"].to(device)]).abs().max())
            f = float((p0[1] - p1[1][inv["beam_element"].to(device)]).abs().max())
            res[m] = {"node_perm_output_diff": d, "beam_perm_output_diff": f}
            ok = ok and d < 1e-5 and f < 1e-5
            del net
        # Negative geometry cases on a synthetic canonical graph (CPU).
        def sneg(mut):
            g = preflight._synthetic_hetero_batch("cpu")
            mut(g)
            try:
                geom_mod.prepare_batch_regions(g, device="cpu")
            except RuntimeError as exc:
                return {"ok": True, "error": str(exc)[:140]}
            return {"ok": False, "error": "accepted"}
        def dup_id(g):
            g["mesh_node"].raw_id = g["mesh_node"].raw_id.clone()
            g["mesh_node"].raw_id[0] = g["mesh_node"].raw_id[1]
        def missing_id(g):
            g["mesh_node"].raw_id = g["mesh_node"].raw_id.clone()
            g["mesh_node"].raw_id[0] = 999999
        def wrong_coord(g):
            g["mesh_node"].raw_x = g["mesh_node"].raw_x.clone()
            g["mesh_node"].raw_x[0, 0] += 1.0
        def wrong_beam(g):
            k = ("mesh_node", "belongs_to_beam", "beam_element")
            g[k].edge_index = g[k].edge_index.clone()
            g[k].edge_index[0, 0], g[k].edge_index[0, 1] = g[k].edge_index[0, 1].clone(), g[k].edge_index[0, 0].clone()
        def wrong_plate(g):
            k = ("mesh_node", "belongs_to_plate", "plate_element")
            g[k].edge_index = g[k].edge_index.clone()
            g[k].edge_index[0, 0] = (g[k].edge_index[0, 0] + 1) % g["mesh_node"].x.shape[0]
        def wrong_link(g):
            k = ("mesh_node", "structural_link", "mesh_node")
            g[k].edge_index = g[k].edge_index.clone()
            g[k].edge_index[0, 0] = (g[k].edge_index[0, 0] + 1) % g["mesh_node"].x.shape[0]
        negs = {"duplicate_id": sneg(dup_id), "missing_id": sneg(missing_id),
                "wrong_coords": sneg(wrong_coord), "wrong_beam_membership": sneg(wrong_beam),
                "wrong_plate_membership": sneg(wrong_plate), "wrong_structural_link": sneg(wrong_link)}
        ok = ok and all(v["ok"] for v in negs.values())
        return {"ok": bool(ok), "permutation": res, "negatives": negs}
    _check(checks, "geometry_entity_permutation_and_wrong_geometry_rejected", geometry_permutation_and_negatives)

    def graph_relations_and_batch_offsets():
        ds = data.train().dataset
        b1 = data_mod.R2Data.batch(ds, [0], device="cpu")[0]
        hom = graph_mod.build_homogeneous(b1)
        ed = graph_mod.build_hetero_edge_index_dict(b1)
        ref = graph_mod.single_graph_reference_check(b1, hom, ed)
        b2 = data_mod.R2Data.batch(ds, [0, 1], device="cpu")[0]
        ed2 = graph_mod.build_hetero_edge_index_dict(b2)
        per = graph_mod.per_graph_relation_local_hashes(b2, ed2)
        single_ok = (len(per) == 2 and per[0] == per[1] == list(paths.RELATION_LOCAL_EDGE_SHA256))
        with np.load(paths.PROCESSED / "T3/shared/T3_geometry.npz", allow_pickle=False) as z:
            nid2i = {int(n): i for i, n in enumerate(z["node_ids"])}
            bi = np.array([[nid2i[int(n)] for n in row] for row in z["beam_node_ids"]], dtype=np.int64)
        bi1, bj1 = graph_mod.beam_endpoints(b1)
        beam_ok = bool(torch.equal(bi1, torch.tensor(bi[:, 0])) and torch.equal(bj1, torch.tensor(bi[:, 1])))
        k = ("mesh_node", "structural_link", "mesh_node")
        bad2 = data_mod.R2Data.batch(ds, [0, 1], device="cpu")[0]
        ei = bad2[k].edge_index.clone(); ei[0, 0] = ei[0, 0] + 4770
        bad2[k].edge_index = ei
        cross_rej = _expect_reject(lambda: graph_mod.build_homogeneous(bad2))
        ok = single_ok and beam_ok and cross_rej["ok"] and ref["edge_sha256"] == paths.SINGLE_GRAPH_EDGES_SHA256
        return {"ok": bool(ok), "single_graph_hashes_from_batch_offsets": single_ok,
                "edge_sha256": ref["edge_sha256"], "edge_type_sha256": ref["edge_type_sha256"],
                "relation_hashes": ref["relation_hashes"],
                "beam_endpoints_match_geometry_IJ": beam_ok, "cross_graph_edge_rejected": cross_rej}
    _check(checks, "graph_six_relations_batch_offsets_cross_graph_I_J", graph_relations_and_batch_offsets)

    def cross_graph_isolation():
        ds = data.train().dataset
        b01 = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
        b10 = data_mod.R2Data.batch(ds, [1, 0], device=device)[0]
        # change only neighbor (second graph) load features
        bmod = b01.clone()
        xm = bmod["mesh_node"].x.clone()
        M = 4770
        xm[M:, 3:9] = xm[M:, 3:9] + 0.75
        bmod["mesh_node"].x = xm
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            net = cfg_mod.build_model(m, cfg_mod.resolve(master, m, "C1"), init_seed=20261117).to(device)
            net.eval()
            with torch.no_grad():
                p01 = net(b01); p10 = net(b10); pm = net(bmod)
            first_same = float((p01[0][:M] - pm[0][:M]).abs().max())
            second_changed = float((p01[0][M:] - pm[0][M:]).abs().max())
            swap_d = max(float((p01[0][:M] - p10[0][M:]).abs().max()),
                         float((p01[0][M:] - p10[0][:M]).abs().max()))
            swap_f = max(float((p01[1][:3477] - p10[1][3477:]).abs().max()),
                         float((p01[1][3477:] - p10[1][:3477]).abs().max()))
            good = first_same < 1e-5 and second_changed > 1e-4 and swap_d < 1e-5 and swap_f < 1e-5
            out[m] = {"first_graph_unchanged_when_neighbor_load_changes": first_same,
                      "second_graph_changed": second_changed, "order_swap_node_diff": swap_d,
                      "order_swap_force_diff": swap_f}
            ok = ok and good
            del net
        return {"ok": bool(ok), "models": out}
    _check(checks, "cross_graph_isolation_order_swap_neighbor_load", cross_graph_isolation)

    def checkpoint_equivalence():
        ds = data.train().dataset
        b = data_mod.R2Data.batch(ds, [0], device=device)[0]
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, m, "C1")
            res = {}
            for ck_on in (True, False):
                torch.manual_seed(111)
                if device.startswith("cuda"):
                    torch.cuda.manual_seed_all(111)
                net = cfg_mod.build_model(m, r, init_seed=111).to(device)
                if m == "region_all":
                    net.context.alpha.data.fill_(0.2)
                net.train(); net.checkpoint_blocks = ck_on
                torch.manual_seed(999)
                if device.startswith("cuda"):
                    torch.cuda.manual_seed_all(999)
                pd, pf = net(b)
                loss = sum(t.pow(2).mean() for t in (pd, pf))
                loss.backward()
                cpu_rng = torch.get_rng_state().clone()
                cuda_rng = torch.cuda.get_rng_state().clone() if device.startswith("cuda") else None
                res[ck_on] = {"out": (pd.detach().clone(), pf.detach().clone()),
                              "grads": {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None},
                              "cpu_rng": cpu_rng, "cuda_rng": cuda_rng}
                del net
                if device.startswith("cuda"): torch.cuda.empty_cache()
            o_diff = max(float((res[True]["out"][i] - res[False]["out"][i]).abs().max()) for i in range(2))
            g_diff = max(float((res[True]["grads"][n] - res[False]["grads"][n]).abs().max())
                         for n in res[True]["grads"])
            keys_eq = set(res[True]["grads"]) == set(res[False]["grads"])
            rng_eq = torch.equal(res[True]["cpu_rng"], res[False]["cpu_rng"]) and (
                not device.startswith("cuda") or torch.equal(res[True]["cuda_rng"], res[False]["cuda_rng"]))
            branch_ok = True
            if m == "region_all":
                load_names = ["context.load_mlp.0.weight", "context.load_mlp.0.bias",
                              "context.load_mlp.2.weight", "context.load_mlp.2.bias",
                              "context.load_proj.weight", "context.load_proj.bias"]
                branch_ok = all(n in res[True]["grads"] and float(res[True]["grads"][n].abs().max()) > 0
                                for n in load_names + ["context.alpha"])
            good = o_diff < 1e-6 and g_diff < 1e-5 and keys_eq and rng_eq and branch_ok
            out[m] = {"ok": bool(good), "output_max_diff": o_diff, "grad_max_diff": g_diff,
                      "grad_keys_equal": keys_eq, "rng_state_equal": rng_eq,
                      "alpha_nz_branch_grads_under_checkpoint": bool(branch_ok)}
            ok = ok and good
        return {"ok": bool(ok), "models": out}
    _check(checks, "checkpoint_on_off_same_rng_outputs_grads_branch", checkpoint_equivalence)

    def accumulation_gradients():
        ds = data.train().dataset
        out = {}; ok = True
        for model in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, model, "C1")
            c = {}
            for chunk_n in (8, 7):
                net = cfg_mod.build_model(model, r, init_seed=20261117).to(device).eval()
                batch = data_mod.R2Data.batch(ds, list(range(chunk_n)), device=device)[0]
                net.zero_grad(set_to_none=True)
                pd, pf = net(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                loss.backward()
                g_full = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
                net.zero_grad(set_to_none=True)
                subs = [list(range(i, min(i + 2, chunk_n))) for i in range(0, chunk_n, 2)]
                for sub in subs:
                    bb = data_mod.R2Data.batch(ds, sub, device=device)[0]
                    pd2, pf2 = net(bb)
                    l2 = ((pd2 - bb["mesh_node"].y_disp) ** 2).mean() + \
                         ((pf2 - bb["beam_element"].y_force) ** 2).mean()
                    (l2 * len(sub) / chunk_n).backward()
                g_acc = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}
                keys_ok = set(g_full) == set(g_acc)
                max_abs = max(float((g_full[k] - g_acc[k]).abs().max()) for k in g_full if k in g_acc)
                sig = [k for k in g_full if k in g_acc and float(g_full[k].abs().max()) > 1e-5]
                max_rel_sig = max([float((g_full[k] - g_acc[k]).abs().max()) /
                                   (float(g_full[k].abs().max()) + 1e-12) for k in sig] or [0.0])
                max_rel = max(float((g_full[k] - g_acc[k]).abs().max()) /
                              (float(g_full[k].abs().max()) + 1e-12) for k in g_full if k in g_acc)
                good = keys_ok and max_abs < 1e-4 and max_rel_sig < 1e-3
                c[f"batch{chunk_n}"] = {"ok": bool(good), "micro_chunks": [len(x) for x in subs],
                                        "max_abs_grad_diff": max_abs, "max_rel_grad_diff": max_rel,
                                        "max_rel_grad_diff_significant": max_rel_sig,
                                        "significant_grad_params": len(sig), "grad_keys_equal": keys_ok}
                ok = ok and good
                del net, batch
                if device.startswith("cuda"): torch.cuda.empty_cache()
            out[model] = c
        return {"ok": bool(ok), "models": out}
    _check(checks, "full_batch_vs_microbatch2_accumulation_gradients", accumulation_gradients)

    def train_steps_8():
        res = {}; ok = True
        ds = data.train().dataset
        batch = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
        for model in cfg_mod.MODELS:
            for cid in paths.CONFIG_IDS:
                r = cfg_mod.resolve(master, model, cid)
                torch.manual_seed(1)
                if device.startswith("cuda"):
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                m = cfg_mod.build_model(model, r, init_seed=20261117).to(device); m.train()
                opt = torch.optim.Adam(m.parameters(), lr=float(r["lr"]), weight_decay=1e-5)
                t0 = time.time()
                pd, pf = m(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                named = list(m.named_parameters()); params = [p for _, p in named]
                grads = [p.grad for p in params if p.grad is not None]
                cls = _grad_classification(m, model, int(r["layers"]))
                last = int(r["layers"]) - 1
                plate_names = [n for n, p in named if n.startswith(f"convs.{last}.") and
                               ("plate" in n or "belongs_to_plate" in n or "rev_belongs_to_plate" in n)]
                plate_grads = {n: (float(dict(named)[n].grad.abs().max()) if dict(named)[n].grad is not None else None)
                               for n in plate_names}
                plate_ok = len(plate_names) > 0 and all(v is not None and v > 0 for v in plate_grads.values())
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
                good = finite and gfin and opt_covered and all_groups and cls["matches"] and plate_ok
                res[f"{model}/{cid}"] = {
                    "ok": bool(good), "params": cfg_mod.parameter_count(m),
                    "params_total": len(params), "params_with_grad": len(grad_params),
                    "params_nonzero_grad": nonzero,
                    "structural_none_observed": cls["none"], "structural_zero_observed": cls["zero"],
                    "structural_matches_expected": cls["matches"],
                    "last_layer_plate_names_count": len(plate_names),
                    "last_layer_plate_all_nonzero": bool(plate_ok),
                    "last_layer_plate_min_absmax_grad": min([v for v in plate_grads.values() if v is not None] or [0.0]),
                    "optimizer_state_covered": bool(opt_covered),
                    "all_params_in_optimizer_param_groups": bool(all_groups),
                    "micro_batch_size": r["micro_batch_size"], "loss": float(loss.detach()),
                    "grad_finite": bool(gfin), "finite": finite, "grad_norm": gn,
                    "step_sec_microbatch2": round(dt, 4),
                    "peak_memory_mb": round(peak, 1) if peak else None, "device": str(device)}
                ok = ok and good
                del m, opt
                if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": bool(ok), "configs": res, "n_configs": len(res),
                "note": "region_all expected zero-grad set at alpha=0 is only the explicit load branch (6 tensors); alpha and all last-layer plate path params are nonzero; no R6 last-layer plate exemption used"}
    _check(checks, "all_8_config_microbatch2_training_steps_grad_coverage", train_steps_8)

    def last_layer_plate_affects_both_tasks():
        ds = data.train().dataset
        b = data_mod.R2Data.batch(ds, [0], device=device)[0]
        out = {}; ok = True
        for m in cfg_mod.MODELS:
            r = cfg_mod.resolve(master, m, "C1")
            net = cfg_mod.build_model(m, r, init_seed=20261117).to(device).eval()
            last = int(r["layers"]) - 1
            names = [n for n, _ in net.named_parameters() if n.startswith(f"convs.{last}.") and
                     ("plate" in n or "belongs_to_plate" in n or "rev_belongs_to_plate" in n)]
            pd, pf = net(b)
            net.zero_grad(set_to_none=True)
            ((pd - b["mesh_node"].y_disp) ** 2).mean().backward()
            disp_g = {n: float(net.get_parameter(n).grad.abs().max()) if net.get_parameter(n).grad is not None else None
                      for n in names}
            net.zero_grad(set_to_none=True)
            pd_f, pf_f = net(b)
            ((pf_f - b["beam_element"].y_force) ** 2).mean().backward()
            force_g = {n: float(net.get_parameter(n).grad.abs().max()) if net.get_parameter(n).grad is not None else None
                       for n in names}
            disp_ok = len(names) > 0 and all(v is not None and v > 0 for v in disp_g.values())
            force_ok = len(names) > 0 and all(v is not None and v > 0 for v in force_g.values())
            bp = b.clone()
            xp = bp["plate_element"].x.clone(); xp[0, 0] = xp[0, 0] + 1.0
            bp["plate_element"].x = xp
            with torch.no_grad():
                p2 = net(bp)
            dd = float((pd - p2[0]).abs().max()); df = float((pf - p2[1]).abs().max())
            good = disp_ok and force_ok and dd > 1e-6 and df > 1e-6
            out[m] = {"ok": bool(good), "last_layer_plate_param_count": len(names),
                      "disp_loss_last_layer_plate_all_nonzero": bool(disp_ok),
                      "force_loss_last_layer_plate_all_nonzero": bool(force_ok),
                      "plate_feature_perturb_disp_diff": dd, "plate_feature_perturb_force_diff": df,
                      "last_layer_plate_names": names[:8]}
            ok = ok and good
            del net
            if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": bool(ok), "models": out,
                "note": "no R6 last-layer plate no-grad exemption; last-layer plate path feeds regional context and both decoders"}
    _check(checks, "last_layer_plate_path_gradients_both_tasks", last_layer_plate_affects_both_tasks)

    def construction_rng_and_paired_dropout():
        import torch.nn.functional as F
        from unittest.mock import patch
        old = paths.INITIAL_STATE_HASHES
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        out = {}; ok = True
        for cid in paths.CONFIG_IDS:
            rv = cfg_mod.resolve(master, "v3", cid); rr = cfg_mod.resolve(master, "region_all", cid)
            per_seed = {}; legacy_ok = True
            for seed in paths.SEEDS:
                rec = {}
                for name, resolved in (("v3", rv), ("region_all", rr)):
                    training._seed(seed)
                    cb = torch.get_rng_state().clone()
                    gb = torch.cuda.get_rng_state().clone() if use_cuda else None
                    with patch.object(torch.cuda, "manual_seed_all", wraps=torch.cuda.manual_seed_all) as hook:
                        net = cfg_mod.build_model(name, resolved, init_seed=seed)
                        if use_cuda:
                            net = net.to(device)
                    ca = torch.get_rng_state().clone()
                    ga = torch.cuda.get_rng_state().clone() if use_cuda else None
                    rec[name] = {"cpu_preserved": bool(torch.equal(cb, ca)),
                                 "cuda_preserved": bool(use_cuda and torch.equal(gb, ga)),
                                 "cuda_seed_calls": [int(c.args[0]) for c in hook.call_args_list],
                                 "backbone": model_mod.backbone_state_sha256(net),
                                 "context": model_mod.legacy_context_state_sha256(net.context),
                                 "full": model_mod.parameter_state_sha256(net)}
                    del net
                ref = old[f"{cid}_{seed}"]
                good = (rec["v3"]["backbone"] == rec["region_all"]["backbone"] == ref["hgt"] and
                        rec["v3"]["context"] == ref["context"] and
                        rec["region_all"]["context"] == ref["context_with_load"] and
                        rec["v3"]["cpu_preserved"] and rec["v3"]["cuda_preserved"] and
                        rec["region_all"]["cpu_preserved"] and rec["region_all"]["cuda_preserved"] and
                        not rec["v3"]["cuda_seed_calls"] and not rec["region_all"]["cuda_seed_calls"])
                per_seed[str(seed)] = {"ok": bool(good), **{k: v for k, v in rec["v3"].items() if k != "full"},
                                       "region_cpu_preserved": rec["region_all"]["cpu_preserved"],
                                       "region_cuda_preserved": rec["region_all"]["cuda_preserved"]}
                legacy_ok = legacy_ok and good
            # Advanced stream preserved.
            training._seed(20261117); torch.rand(37)
            if use_cuda: torch.randn(23, device=device)
            cb = torch.get_rng_state().clone(); gb = torch.cuda.get_rng_state().clone() if use_cuda else None
            nv = cfg_mod.build_model("v3", rv, init_seed=20261117)
            nr = cfg_mod.build_model("region_all", rr, init_seed=20261117)
            adv = bool(torch.equal(cb, torch.get_rng_state()) and
                       (not use_cuda or torch.equal(gb, torch.cuda.get_rng_state())))
            del nv, nr
            # CPU and GPU paired dropout traces.
            tr = {}
            tr_devs = ["cpu"] + ([str(device)] if use_cuda else [])
            for td in tr_devs:
                batch_g = preflight._synthetic_hetero_batch(td)
                seqs = {}
                finite = True
                for name, resolved in (("v3", rv), ("region_all", rr)):
                    training._seed(20261117)
                    net = cfg_mod.build_model(name, resolved, init_seed=20261117)
                    if td != "cpu": net = net.to(td)
                    net.train(); orig = F.dropout; seq = []
                    def capture(x, p=0.5, training=True, inplace=False):
                        if training and p > 0:
                            seq.append({"shape": [int(v) for v in x.shape], "p": float(p),
                                        "cpu": preflight._rng_state_sha256(torch.get_rng_state()),
                                        "cuda": preflight._rng_state_sha256(torch.cuda.get_rng_state()) if use_cuda else None})
                        return orig(x, p, training, inplace)
                    with torch.no_grad():
                        with patch.object(F, "dropout", capture):
                            a_, b_ = net(batch_g)
                    finite = finite and bool(torch.isfinite(a_).all() and torch.isfinite(b_).all())
                    seqs[name] = seq; del net
                vv, rr2 = seqs["v3"], seqs["region_all"]
                key = "cuda" if td != "cpu" else "cpu"
                shapes_ok = len(vv) == len(rr2) and all(x["shape"] == y["shape"] for x, y in zip(vv, rr2))
                p_ok = len(vv) == len(rr2) and all(x["p"] == y["p"] for x, y in zip(vv, rr2))
                mism = sum(1 for x, y in zip(vv, rr2) if x[key] != y[key]) + abs(len(vv) - len(rr2))
                expected = int(rv["layers"]) * 3 + 4
                good_t = (len(vv) == expected and len(rr2) == expected and shapes_ok and p_ok and
                          mism == 0 and finite and all(x["p"] == 0.1 for x in vv))
                tr[td] = {"ok": bool(good_t), "calls": len(vv), "expected": expected,
                          "pre_state_mismatches": int(mism), "finite": finite}
                ok = ok and good_t
                del batch_g
            out[cid] = {"ok": bool(all(v["ok"] for v in per_seed.values()) and adv and all(x["ok"] for x in tr.values())),
                        "per_seed": per_seed, "advanced_stream_preserved": adv, "dropout_traces": tr}
            ok = ok and out[cid]["ok"]
        return {"ok": bool(ok), "configs": out}
    _check(checks, "construction_rng_isolation_and_cpu_gpu_paired_dropout", construction_rng_and_paired_dropout)

    def resume_rng_continuation():
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        training._seed(20261117)
        if use_cuda: torch.randn(17, device=device)
        st = training._capture_rng()
        exp_cpu = torch.rand(11)
        exp_cuda = torch.randn(11, device=device) if use_cuda else None
        torch.manual_seed(999)
        if use_cuda: torch.cuda.manual_seed_all(999)
        training._restore_rng(st)
        state_ok = torch.equal(torch.get_rng_state(), st["torch"]) and (
            not use_cuda or all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), st["cuda"])))
        got_cpu = torch.rand(11)
        got_cuda = torch.randn(11, device=device) if use_cuda else None
        ok = state_ok and torch.equal(exp_cpu, got_cpu) and (not use_cuda or torch.equal(exp_cuda, got_cuda))
        return {"ok": bool(ok), "state_restored_exact": bool(state_ok),
                "next_cpu_draws_equal": bool(torch.equal(exp_cpu, got_cpu)),
                "next_cuda_draws_equal": bool(not use_cuda or torch.equal(exp_cuda, got_cuda))}
    _check(checks, "resume_rng_restore_continues_saved_state", resume_rng_continuation)

    def sync_check():
        rc = verify_sync.main(["--json-out", str(SMOKE / "sync_verify.json")])
        res = paths.read_json(SMOKE / "sync_verify.json")
        man = paths.read_json(paths.MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json")
        entries = {x["path"]: x for x in man["git_code"]["files"]}
        rel = "remote_jobs/r2_round7/tasks/r7_search_v3_C1_s20261117.json"
        item = entries[rel]; tmp = Path(tempfile.mkdtemp(prefix="r7_sync_"))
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
            try:
                rej = _expect_reject(lambda: reload_check.deterministic_eval_context("cuda:0").__enter__(), "CUBLAS")
            finally:
                if old_env is not None: os.environ["CUBLAS_WORKSPACE_CONFIG"] = old_env
        else:
            rej = {"ok": True}
        return {"ok": all(v["inside"]["deterministic_algorithms"] and not v["inside"]["warn_only"]
                          and v["restored"] for v in ctx.values()) and rej["ok"],
                "contexts": ctx, "missing_cuda_env_rejected": rej}
    _check(checks, "unified_deterministic_eval_context", deterministic_ctx)
    return checks

def train_section(master, data, device):
    checks = {}; out_root = SMOKE / "training"
    if out_root.exists(): shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    runs = {}
    for model in cfg_mod.MODELS:
        rc, out, err = _run(["src.r2_round7.train_model", "--smoke", "--model", model,
            "--config-id", "C1", "--seed", "20261117", "--epochs", "2",
            "--max-train-samples", "32", "--max-train-batches", "2",
            "--max-val-samples", "2", "--device", str(device), "--out-root", str(out_root)], env=env)
        rd = out_root / "smoke" / f"{model}_C1_s20261117"
        man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
        runs[model] = {"rc": rc, "status": man.get("status"), "reload_ok": man.get("reload_ok"),
                       "eval_selection": man.get("eval_selection"),
                       "alpha_initial": man.get("alpha_initial"),
                       "alpha_best": man.get("alpha_best"),
                       "alpha_final": man.get("alpha_final"),
                       "stdout": out[-250:], "stderr": err[-250:]}
    alpha_ok = True; alpha_rec = {}
    for model in cfg_mod.MODELS:
        rd = out_root / "smoke" / f"{model}_C1_s20261117"
        man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
        if model == "v3":
            good = (man.get("alpha_initial") is None and man.get("alpha_best") is None
                    and man.get("alpha_final") is None)
        else:
            best_ck = torch.load(rd / "checkpoints/best.pt", map_location="cpu", weights_only=False) if (rd / "checkpoints/best.pt").is_file() else {}
            last_ck = torch.load(rd / "checkpoints/last.pt", map_location="cpu", weights_only=False) if (rd / "checkpoints/last.pt").is_file() else {}
            ab = float(best_ck.get("model_state", {}).get("context.alpha", torch.tensor(float("nan"))).reshape(-1)[0])
            af = float(last_ck.get("model_state", {}).get("context.alpha", torch.tensor(float("nan"))).reshape(-1)[0])
            good = (man.get("alpha_initial") == 0.0 and
                    isinstance(man.get("alpha_best"), (int, float)) and
                    isinstance(man.get("alpha_final"), (int, float)) and
                    abs(float(man.get("alpha_best")) - ab) < 1e-7 and
                    abs(float(man.get("alpha_final")) - af) < 1e-7)
        alpha_rec[model] = {"ok": bool(good), "alpha_initial": man.get("alpha_initial"),
                            "alpha_best": man.get("alpha_best"), "alpha_final": man.get("alpha_final")}
        alpha_ok = alpha_ok and good
    checks["alpha_initial_best_final_recorded"] = {"ok": bool(alpha_ok), "models": alpha_rec}
    checks["smoke_training_two_models"] = {"ok": all(v["rc"] == 0 and v["status"] == "COMPLETE" and v["reload_ok"] for v in runs.values()), "runs": runs}
    full = {}
    for model in cfg_mod.MODELS:
        try: full[model] = _full_validation(model, master, data, out_root / "smoke" / f"{model}_C1_s20261117", device, f"{model}_C1")
        except Exception as exc: full[model] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    checks["full_1177_validation_two_models"] = {"ok": all(v.get("ok") for v in full.values()), "models": full}
    reloads = {}
    for model in cfg_mod.MODELS:
        jp = SMOKE / "reload" / f"{model}_C1.json"; jp.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = _run(["src.r2_round7.reload_check", "--run-dir", str(out_root / "smoke" / f"{model}_C1_s20261117"),
                             "--device", "both", "--json-out", str(jp)], env=env)
        rec = paths.read_json(jp) if jp.is_file() else {}
        reloads[model] = {"rc": rc, "overall_passed": rec.get("overall_passed"),
                          "devices": {k: v.get("passed") for k, v in rec.get("devices", {}).items()}, "stderr": err[-250:]}
    checks["new_process_reload_two_models"] = {"ok": all(v["rc"] == 0 and v["overall_passed"] for v in reloads.values()), "models": reloads}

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
    _check(checks, "deterministic_eval_two_models_same_best", det_same_best)
    return checks

def resume_section(master, data, device):
    checks = {}; out_root = SMOKE / "resume"
    if out_root.exists(): shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    run_dir = out_root / "smoke" / "region_all_C1_s20261117"
    base = ["src.r2_round7.train_model", "--smoke", "--model", "region_all", "--config-id", "C1",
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
          and isinstance(ck.get("optimizer_state"), dict) and "rng" in ck
          and man.get("alpha_initial") == 0.0
          and isinstance(man.get("alpha_best"), (int, float))
          and isinstance(man.get("alpha_final"), (int, float))
          and math.isfinite(float(man.get("alpha_best")))
          and math.isfinite(float(man.get("alpha_final"))))
    checks["real_kill_resume_20_epochs_early_stop"] = {"ok": ok, "killed_at": killed,
        "after_kill_status": after_kill.get("status"), "rc": rc, "status": man.get("status"),
        "epochs": epochs, "best_epoch": man.get("best_epoch"), "first_lowest_epoch": first_best,
        "last_no_improve": int(rows[-1]["no_improve"]) if rows else None,
        "early_stop_or_20_ok": bool(early_ok), "continuous_log_ok": epochs == list(range(len(epochs))),
        "optimizer_state_present": isinstance(ck.get("optimizer_state"), dict), "rng_present": "rng" in ck,
        "recovery_remaining": recdirs, "resumed": man.get("resumed"),
        "alpha_initial": man.get("alpha_initial"), "alpha_best": man.get("alpha_best"),
        "alpha_final": man.get("alpha_final"), "stdout": out[-250:], "stderr": err[-250:]}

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
        rn = _expect_reject(lambda: reload_check.check_run_checkpoint(cd, master, "region_all", "C1", data, devices=("cpu",)))
        return {"ok": rr["ok"] and rn["ok"], "live_lock": rr, "nonfinite_ckpt": rn}
    _check(checks, "live_lock_and_nonfinite_checkpoint_rejected", lock_and_nonfinite)

    def missing_conflict():
        rc_m, out_m, err_m = _run(["src.r2_round7.train_model", "--smoke", "--model", "region_all", "--config-id", "C1",
            "--seed", "20261117", "--epochs", "1", "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device), "--task-file", str(SMOKE / "missing_task.json"),
            "--out-root", str(SMOKE / "m_task")], env=env)
        cd = SMOKE / "conflict"; shutil.rmtree(cd, ignore_errors=True); cd.mkdir(parents=True); (cd / "keep.txt").write_text("x")
        rc_c, _, _ = _run(["src.r2_round7.train_model", "--smoke", "--model", "region_all", "--config-id", "C1",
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
                               f"r7_search_{model}_{cid}_s20261117", scores[cid],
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
                                   "--out-dir", str(remote), "--batch", "round7_fixture_seed", "--allow-fixture"])
        bp = remote / "batch_round7_fixture_seed.json"; batch = paths.read_json(bp) if bp.is_file() else {}
        for model in cfg_mod.MODELS:
            for seed in paths.SEED_SEEDS:
                _write_fixture_run(runs, master, model, "C1", seed, "seed",
                                   f"r7_seed_{model}_C1_s{seed}", 0.62,
                                   real_state_path=real_ck[model], data=data, expected=expected)
        nofix = _expect_reject(lambda: make_seed_tasks.main(["--selection-dir", str(sel_dir),
            "--runs-root", str(runs), "--out-dir", str(FIXTURE / "remote_nofix"), "--batch", "bad"]))
        tasks = batch.get("tasks", [])
        return {"ok": rc == 0 and len(tasks) == 4 and all(t["config_id"] == "C1" for t in tasks) and nofix["ok"],
                "n_tasks": len(tasks), "nofix_rejected": nofix}
    _check(checks, "fixture_seed_tasks_6_and_formal_rejection", seed_tasks)

    def packaging():
        out = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round7.package_results", "--runs-root", str(runs), "--out", str(out),
                           "--mode", "full", "--selection-dir", str(sel_dir), "--allow-fixture"])
        exp_p = Path(str(out) + ".expected.json")
        exp = paths.read_json(exp_p) if exp_p.is_file() else None
        ver = verify_package.verify_tar(out, exp) if out.is_file() else {"status": "MISSING"}
        man = None
        if out.is_file():
            with tarfile.open(out, "r:gz") as tf:
                man = json.loads(tf.extractfile("PACKAGE_MANIFEST.json").read().decode())
        good = (rc == 0 and ver["status"] == "PASS" and exp and exp.get("fixture") is True
                and man is not None and len(man.get("runs", [])) == 12
                and man.get("n_files") == 12 * 6 + 2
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
        drop = "selection/v3.json"; files.pop(drop, None)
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
    _check(checks, "fixture_12_run_package_offline_and_tamper", packaging)

    def benchmark():
        out = {}; total_ev = 0; ok = True
        for model in cfg_mod.MODELS:
            bout = FIXTURE / f"benchmark_{model}.json"
            benv = _gpu_env() if str(device).startswith("cuda") else _env()
            rc, so, se = _run(["src.r2_round7.benchmark_eval", "--model", model,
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
            "--model", "v3", "--selection", str(sel_dir / "v3.json"),
            "--runs-root", str(runs), "--out", str(existing), "--val-rehearsal", "--allow-fixture",
            "--device", str(device)]))
        closed = _expect_reject(lambda: benchmark_eval.main(["--model", "v3", "--selection", str(sel_dir / "v3.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "closed.json")]))
        noack = _expect_reject(lambda: benchmark_eval.main(["--model", "v3", "--selection", str(sel_dir / "v3.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "noack.json"), "--execute-benchmark", "--device", str(device)]))
        cap = _expect_reject(lambda: benchmark_eval.main(["--model", "v3", "--selection", str(sel_dir / "v3.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "cap.json"), "--execute-benchmark", "--ack-no-selection", "--max-samples", "1"]))
        neg_ok = all(v.get("ok") if isinstance(v, dict) else v for v in ev_neg.values()) \
            and split_ok and existing_rej["ok"]
        return {"ok": ok and total_ev == 18 and closed["ok"] and noack["ok"] and cap["ok"] and neg_ok,
                "models": out, "total_evidence": total_ev, "closed_default": closed,
                "ack_required": noack, "formal_cap_rejected": cap,
                "evidence_negatives": {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in ev_neg.items()},
                "frozen_split_metadata_504_440_60": split_ok,
                "existing_output_refused": existing_rej}
    _check(checks, "fixture_benchmark_6x3_val_substitute", benchmark)

    def diagnostic_fixture():
        out_dir = FIXTURE / "diagnostic"
        pkg = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round7.diagnostic", "--selection-dir", str(sel_dir),
                           "--runs-root", str(runs), "--out-dir", str(out_dir), "--device", "cpu",
                           "--allow-fixture", "--max-samples", "8", "--train-package", str(pkg),
                           "--json-out", str(FIXTURE / "diagnostic_run.json")])
        res = paths.read_json(FIXTURE / "diagnostic_run.json") if (FIXTURE / "diagnostic_run.json").is_file() else {}
        inst = res.get("instances", [])
        ok = (rc == 0 and res.get("result") == "PASS" and len(inst) == 6
              and all(i.get("status") == "COMPLETE" and i.get("fixture") is True
                      and i.get("n_samples") == 8 and i.get("roles") == ["train"]
                      and i.get("state_unchanged") is True and i.get("grad_disabled") is True
                      and i["train_overall"]["recompute_abs_diff"] < 1e-9
                      and set(i["differences_train_minus_val"]) == set(paths.VAL_ROLES) | {"val_total"}
                      for i in inst))
        # Existing completed output validated without overwrite
        before = {p.name: _sha(p) for p in out_dir.glob("*.json")}
        rc2, _, _ = _run(["src.r2_round7.diagnostic", "--selection-dir", str(sel_dir),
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
        src_run = runs / "r7_search_v3_C1_s20261117"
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
                rc_t, so_t, se_t = _run(["src.r2_round7.diagnostic", "--selection-dir", str(sel_dir),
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
    rc, out, err = _run(["src.r2_round7.preflight", "--server", "--processed-root", str(paths.PROCESSED),
        "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
        "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
        "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"),
        "--json-out", str(receipt), "--replace"], env=env, timeout=1800)
    rec = paths.read_json(receipt) if receipt.is_file() else {}
    geo_probs = preflight._regional_geometry_detail_problems(
        rec.get("checks", {}).get("regional_geometry_reference", {}).get("detail"))
    rng_probs = preflight._regional_init_detail_problems(
        rec.get("checks", {}).get("regional_init_isolation", {}).get("detail"), master)
    mp_probs = preflight._model_params_detail_problems(
        rec.get("checks", {}).get("model_params", {}).get("detail"), master)
    req_mem = {}
    try:
        req_mem = preflight.required_free_memory(receipt)
    except Exception as exc:  # noqa: BLE001
        req_mem = {"error": f"{type(exc).__name__}: {exc}"}
    checks["server_mode_local_preflight"] = {"ok": rc == 0 and rec.get("result") == "PASS"
        and rec.get("local_limited_resource") is False
        and not preflight._resource_detail_problems(rec.get("checks", {}).get("effective_batch_resources_gpu", {}).get("detail"))
        and not geo_probs and not rng_probs and not mp_probs,
        "rc": rc, "local_limited_resource": rec.get("local_limited_resource"),
        "resource_cases": sorted(rec.get("checks", {}).get("effective_batch_resources_gpu", {}).get("detail", {}).get("cases", {}).keys()),
        "graph_edge_sha": rec.get("checks", {}).get("graph_relation_reference", {}).get("detail", {}).get("edge_sha256"),
        "graph_relation_hashes": rec.get("checks", {}).get("graph_relation_reference", {}).get("detail", {}).get("relation_hashes"),
        "regional_geometry_ok": rec.get("checks", {}).get("regional_geometry_reference", {}).get("detail", {}).get("ok"),
        "regional_geometry_problems": geo_probs,
        "regional_init_ok": rec.get("checks", {}).get("regional_init_isolation", {}).get("detail", {}).get("ok"),
        "regional_init_problems": rng_probs,
        "model_params_problems": mp_probs,
        "required_free_memory": req_mem,
        "failed": [k for k, v in rec.get("checks", {}).items() if not v.get("ok")],
        "stdout": out[-300:], "stderr": err[-300:]}

    def receipt_negatives():
        from types import SimpleNamespace
        from unittest.mock import patch
        bs = str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json")
        td = str(MODEL_ROOT / "remote_jobs/r2_round7/tasks")
        syncp = str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json")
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
        cases["partial_helper"] = _expect_reject(lambda: preflight._validate_tasks(master, Path(td), dump("partial2.json", pb)), "8")
        # fake single seed task/selection
        t0 = copy.deepcopy(b["tasks"][0]); sel_dir = tmp / "fake_sel"; sel_dir.mkdir(exist_ok=True)
        sp = sel_dir / f"{t0['model']}.json"; paths.write_json_atomic(sp, {"status": "FROZEN", "selected_config_id": t0["config_id"]})
        st = copy.deepcopy(t0); st.update({"stage": "seed", "seed": 20261118, "batch_id": "fake_seed",
            "task_id": f"r7_seed_{t0['model']}_{t0['config_id']}_s20261118", "depends_on_selection_sha256": _sha(sp)})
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
        dres["cases"].pop("region_all_C4_train_effective_batch8", None)
        cases["resource_missing_case"] = val(rres)
        rrw = copy.deepcopy(rec); rrw["checks"]["graph_relation_reference"]["detail"]["edge_sha256"] = "0" * 64
        cases["graph_relation_hash_mismatch"] = val(rrw)
        rgeo = copy.deepcopy(rec)
        rgeo["checks"]["regional_geometry_reference"]["detail"]["types"]["node"]["matrix_sha256"] = "0" * 64
        cases["regional_geometry_hash_mismatch"] = val(rgeo)
        for name, mut in (
            ("init_missing_configs", lambda d: d.pop("configs", None)),
            ("init_C4_false", lambda d: d["configs"]["C4"].__setitem__("ok", False)),
            ("init_wrong_C2_context_hash", lambda d: d["configs"]["C2"]["per_seed"]["20261117"].__setitem__(
                "region_all_context_local_sha256", "0" * 64)),
            ("init_wrong_C1_alpha", lambda d: d["configs"]["C1"]["per_seed"]["20261117"].__setitem__(
                "region_all_alpha", 0.1)),
            ("init_missing_C3", lambda d: d["configs"].pop("C3", None)),
            ("model_params_wrong_count", lambda d: d["models"]["v3/C1"].__setitem__(
                "parameter_elements", 1)),
        ):
            robj = copy.deepcopy(rec)
            if name.startswith("model_params"):
                mut(robj["checks"]["model_params"]["detail"])
            else:
                mut(robj["checks"]["regional_init_isolation"]["detail"])
            cases[name] = val(robj)
        # RNG / regional init check negatives.
        cases["rng_missing_check"] = val({**copy.deepcopy(rec), "checks": {
            k: v for k, v in copy.deepcopy(rec)["checks"].items()
            if k != "regional_init_isolation"}})
        for name, mut in (
            ("rng_false", lambda c: c["detail"].__setitem__("ok", False)),
            ("rng_missing_config", lambda c: c["detail"]["configs"].pop("C4", None)),
            ("rng_missing_trace", lambda c: c["detail"]["configs"]["C1"].pop("dropout_trace", None)),
            ("rng_missing_seed", lambda c: c["detail"]["configs"]["C2"]["per_seed"].pop("20261118", None)),
            ("rng_mismatch", lambda c: c["detail"]["configs"]["C3"]["dropout_trace"].__setitem__(
                "cuda_pre_state_mismatches", 1)),
            ("rng_wrong_shapes", lambda c: c["detail"]["configs"]["C1"]["dropout_trace"].__setitem__(
                "call_shapes", [[1, 1]])),
            ("rng_wrong_full_hash", lambda c: c["detail"]["configs"]["C4"]["per_seed"]["20261117"].__setitem__(
                "v3_full_sha256", "0" * 64)),
            ("rng_advanced_false", lambda c: c["detail"]["configs"]["C1"]["advanced_stream"].__setitem__(
                "cpu_preserved", False)),
            ("rng_cuda_seed_call", lambda c: c["detail"]["configs"]["C1"]["per_seed"]["20261117"].__setitem__(
                "cuda_manual_seed_calls_during_construction", [20261117])),
        ):
            robj = copy.deepcopy(rec)
            mut(robj["checks"]["regional_init_isolation"])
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
        p = subprocess.run([sys.executable, "server_ops/r2_round7/launch_wave.py",
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            "--runs-root", str(SMOKE / "launcher_dry"), "--preflight-receipt", str(receipt), "--dry-run"],
            cwd=str(MODEL_ROOT), env=env2, capture_output=True, text=True, encoding="utf-8", errors="replace")
        txt = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        obj = json.loads(txt) if txt.startswith("{") else {}
        ni = sum(len(v) for v in obj.get("initial_wave", {}).values()); nq = sum(len(v) for v in obj.get("queued_after_first", {}).values())
        return {"ok": p.returncode == 0 and ni == 7 and nq == 1, "rc": p.returncode, "initial": ni, "queued": nq, "stderr": p.stderr[-250:]}
    _check(checks, "launcher_first_wave_7_queued_1_dry", launcher_dry)

    def launcher_visibility_env_mock():
        b = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json")
        base_cmd = [sys.executable, "-B", "server_ops/r2_round7/launch_wave.py", "--dry-run",
                    "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
                    "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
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
        gpu0_task = next(t["task_id"] for t in b["tasks"] if int(t["physical_gpu"]) == 0)
        p = subprocess.run(base_cmd + ["--only", gpu0_task],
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
        spec = importlib.util.spec_from_file_location("r6_launch", str(MODEL_ROOT / "server_ops/r2_round7/launch_wave.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        b = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json")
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
        task_id = "r7_search_v3_C4_s20261117"
        task_obj = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round7/tasks" / f"{task_id}.json")
        if int(task_obj.get("physical_gpu", -1)) != 0:
            return {"ok": False, "error": "expected task on physical GPU0"}
        (out_root / "runs" / task_id).mkdir(parents=True)
        req = int((req_mem or {}).get("required_free_mib") or 0)
        if req <= 0:
            return {"ok": False, "error": f"required free memory unavailable: {req_mem}"}
        receipt_p = pstr(Path(receipt).resolve())
        sync_p = pstr((MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json").resolve())
        batch_p = pstr((MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json").resolve())
        task_dir_p = pstr((MODEL_ROOT / "remote_jobs/r2_round7/tasks").resolve())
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
        cmd = ('source server_ops/r2_round7/server_config.example.sh && '
               'printf "%s\\n" "$R2_PYTHON" "$R2_OUT_ROOT" "$CUBLAS_WORKSPACE_CONFIG" '
               '"$R2_HEADROOM_MIB" "$PYTHONPATH" '
               '"${CUDA_VISIBLE_DEVICES-__UNSET__}"')
        p = subprocess.run([bash, "-c", cmd], cwd=str(MODEL_ROOT), env=fresh_env,
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=120)
        lines = p.stdout.strip().splitlines()
        fresh_ok = (p.returncode == 0 and len(lines) == 6 and
                    lines[0].endswith("miniconda3/envs/pi_hgnn/bin/python") and
                    lines[1] == f"{root}/outputs/r2_round7" and
                    lines[2] == ":4096:8" and lines[3] == "1024" and
                    lines[4].startswith(f"{root}/local_backups/r2_round2_pydeps") and
                    lines[5] == "__UNSET__")
        res["fresh_terminal_source_config"] = {
            "ok": bool(fresh_ok), "rc": p.returncode, "lines": lines, "stderr": p.stderr[-300:]}

        run_task = "server_ops/r2_round7/run_task.sh"
        resume = "server_ops/r2_round7/resume.sh"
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
        bad_rec["checks"]["regional_geometry_reference"]["detail"]["types"]["node"]["matrix_sha256"] = "0" * 64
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
        scripts = sorted((paths.MODEL_ROOT / "server_ops/r2_round7").glob("*.sh"))
        outs = []
        if bash:
            for sc in scripts:
                p = subprocess.run([bash, "-n", str(sc)], capture_output=True, text=True)
                outs.append({"script": sc.name, "rc": p.returncode})
        else:
            outs = [{"script": sc.name, "rc": 0, "note": "bash unavailable"} for sc in scripts]
        check_env = paths.MODEL_ROOT / "server_ops/r2_round7/check_env.sh"
        no_env_dir = not (paths.MODEL_ROOT / "server_ops/r2_round7/env").exists()
        ok = bool(scripts) and all(x["rc"] == 0 for x in outs) and check_env.is_file() and no_env_dir
        return {"ok": ok, "n_scripts": len(scripts), "scripts": outs,
                "check_env_sh_present": check_env.is_file(),
                "no_env_directory_avoids_ENV_ignore": no_env_dir}
    _check(checks, "server_shell_scripts_syntax_and_check_env_path", server_scripts_syntax)
    return checks

def fix_section(master, data, device):
    """Round-7 preflight-fix regression: independent init reference, strict
    detail/consumer contract, synthetic platform/negative cases, real local
    CPU+GPU0 preflight + receipt validation, 8-task dry-run, affected seed
    entry, sync/LF and old-identity preservation."""
    from unittest.mock import patch
    from types import SimpleNamespace
    checks = {}
    old_delivery = MODEL_ROOT.parent / "docs/research_reset_20261209/baseline_round7_r2_20261227"
    old_receipt = old_delivery / "acceptance/preflight_server_local.json"
    old_manifest = old_delivery / "sync_manifest.json"
    old_sidecar = old_delivery / "sync_manifest.sha256"
    old_receipt_sha_before = _sha(old_receipt) if old_receipt.is_file() else None

    def independent_reference_vs_historical_and_frozen():
        from src.models.baselines.hgt_regional import (
            RegionalContext, derive_context_init_seed as hist_ctx_seed,
            derive_load_init_seed as hist_load_seed)
        init_reference.clear_cache()
        cuda_before = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        cpu_before = torch.get_rng_state().clone()
        with patch.object(torch.cuda, "manual_seed_all",
                          wraps=torch.cuda.manual_seed_all) as hook:
            rows = init_reference.independent_profile(master)
        ref_cuda_calls = [call.args[0] if call.args else None for call in hook.call_args_list]
        cpu_after = torch.get_rng_state().clone()
        cuda_after = torch.cuda.get_rng_state().clone() if torch.cuda.is_available() else None
        profile = init_reference.profile_sha256(rows)
        detail = {}
        ok = True
        first_mismatch = None
        for cid in paths.CONFIG_IDS:
            rv = cfg_mod.resolve(master, "v3", cid)
            rr = cfg_mod.resolve(master, "region_all", cid)
            width = int(rv["width"])
            for seed in paths.SEEDS:
                ref = init_reference.reference_case(master, cid, seed)
                pv = cfg_mod.build_model("v3", rv, init_seed=seed)
                pr = cfg_mod.build_model("region_all", rr, init_seed=seed)
                v_state = {k: v.detach().cpu().clone() for k, v in pv.state_dict().items()}
                r_state = {k: v.detach().cpu().clone() for k, v in pr.state_dict().items()}
                checks_row = {}
                # R6 backbone + head keys/shapes/dtype/values/hash and per-tensor hash.
                checks_row["production_backbone_vs_r6"] = (
                    preflight._compare_states(
                        preflight._backbone_state(v_state), ref["backbone_state"],
                        "production_v3_backbone_vs_r6") is None and
                    preflight._compare_states(
                        preflight._backbone_state(r_state), ref["backbone_state"],
                        "production_region_backbone_vs_r6") is None)
                checks_row["production_hashes_vs_reference"] = (
                    model_mod.backbone_state_sha256(pv) == ref["backbone_sha256"] and
                    model_mod.backbone_state_sha256(pr) == ref["backbone_sha256"] and
                    model_mod.legacy_context_state_sha256(pv.context) == ref["v3_context_local_sha256"] and
                    model_mod.legacy_context_state_sha256(pr.context) == ref["region_all_context_local_sha256"] and
                    model_mod.parameter_state_sha256(pv) == ref["v3_full_sha256"] and
                    model_mod.parameter_state_sha256(pr) == ref["region_all_full_sha256"])
                checks_row["production_context_vs_independent_per_tensor"] = (
                    preflight._compare_states(
                        preflight._local_context_state(v_state), ref["v3_context_state"],
                        "production_v3_context_vs_independent") is None and
                    preflight._compare_states(
                        preflight._local_context_state(r_state), ref["region_all_context_state"],
                        "production_region_context_vs_independent") is None)
                frozen = paths.INITIAL_STATE_HASHES[f"{cid}_{seed}"]
                checks_row["frozen_windows_hashes"] = (
                    ref["backbone_sha256"] == frozen["hgt"] and
                    ref["v3_context_local_sha256"] == frozen["context"] and
                    ref["region_all_context_local_sha256"] == frozen["context_with_load"])
                # Cross-verify per tensor against the local original historical RegionalContext.
                hist_ok = True
                for load, tag in ((False, "v3"), (True, "region_all")):
                    with torch.random.fork_rng(devices=[]):
                        torch.random.default_generator.manual_seed(hist_ctx_seed(seed))
                        with patch.object(torch.cuda, "manual_seed_all", lambda *a, **k: None):
                            hist = RegionalContext(
                                width, 15, 18, 9, variant="region_entity", num_regions=8,
                                q_mode="normal", membership_mode="fps",
                                load_mode="region" if load else "off",
                                load_init_seed=hist_load_seed(seed) if load else None,
                                load_injection_target="all")
                    hs = hist.state_dict()
                    exp = ref["region_all_context_state" if load else "v3_context_state"]
                    if set(hs) != set(exp):
                        hist_ok = False; break
                    for k in hs:
                        if hs[k].dtype != exp[k].dtype or hs[k].shape != exp[k].shape or \
                                not torch.equal(hs[k], exp[k]):
                            hist_ok = False; break
                    if not hist_ok:
                        break
                checks_row["historical_regional_context_per_tensor"] = bool(hist_ok)
                checks_row["gate_and_alpha"] = (
                    ref["gate_bias_minus_two"] and ref["v3_alpha"] is None and
                    ref["region_all_alpha"] == 0.0 and
                    float(preflight._local_context_state(v_state)["gate.bias"].abs().min()) == 2.0 and
                    float(pr.context.alpha.detach().cpu().item()) == 0.0)
                checks_row["branch_and_shared_keys"] = (
                    ref["v3_only_context_keys"] == [] and
                    ref["common_context_keys"] == ref["v3_context_keys"] and
                    all(torch.equal(preflight._local_context_state(v_state)[k],
                                    preflight._local_context_state(r_state)[k])
                        for k in ref["common_context_keys"]))
                row_ok = all(checks_row.values())
                detail[f"{cid}_{seed}"] = checks_row
                ok = ok and row_ok
                if not row_ok and first_mismatch is None:
                    first_mismatch = {"cid": cid, "seed": int(seed), **checks_row}
        rng_ok = (not ref_cuda_calls and torch.equal(cpu_before, cpu_after) and
                  (cuda_before is None or torch.equal(cuda_before, cuda_after)))
        return {
            "ok": bool(ok and rng_ok and profile == paths.WINDOWS_REFERENCE_PROFILE_SHA256 and
                       profile == "13277a56c2ef1f3008e64b537d9f0e4916c598d696edfc476f50cd0c875808d5"),
            "n_seeds": 12, "profile_sha256": profile,
            "frozen_windows_profile": paths.WINDOWS_REFERENCE_PROFILE_SHA256,
            "independent_reference_rng_preserved": bool(rng_ok),
            "independent_reference_cuda_seed_calls": ref_cuda_calls,
            "first_mismatch": first_mismatch, "details": detail,
        }
    _check(checks, "independent_init_reference_vs_historical_and_frozen_12", independent_reference_vs_historical_and_frozen)

    fix_dir = MODEL_ROOT / "outputs/r2_round7/fix_preflight"
    fix_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = fix_dir / "preflight_local_fix.json"

    def local_preflight_cli_and_receipt_validation():
        env = _gpu_env()
        rc, out, err = _run([
            "src.r2_round7.preflight", "--server", "--processed-root", str(paths.PROCESSED),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"),
            "--json-out", str(receipt_path), "--replace"], env=env, timeout=1800)
        rec = paths.read_json(receipt_path) if receipt_path.is_file() else {}
        rgn = rec.get("checks", {}).get("regional_init_isolation", {}).get("detail", {})
        rgn_probs = preflight._regional_init_detail_problems(rgn, master) if rgn else ["missing detail"]
        rc2, out2, err2 = _run([
            "src.r2_round7.preflight", "--validate-receipt", str(receipt_path),
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json")],
            env=env, timeout=600)
        valid = json.loads(out2) if out2.startswith("{") else {}
        ok = bool(
            rc == 0 and rc2 == 0 and rec.get("schema") == paths.PREFLIGHT_RECEIPT_SCHEMA and
            rec.get("result") == "PASS" and rec.get("server_mode") is True and
            rec.get("local_limited_resource") is False and
            (rec.get("self_validation") or {}).get("result") == "PASS" and
            rec.get("self_validation", {}).get("problems") == [] and
            not rec.get("failed_checks") and not rgn_probs and
            rgn.get("schema") == paths.REGIONAL_INIT_SCHEMA and rgn.get("ok") is True and
            rgn.get("profile_classification") == "LOCAL_REFERENCE" and
            rgn.get("observed_profile_sha256") == paths.WINDOWS_REFERENCE_PROFILE_SHA256 and
            rgn.get("windows_frozen_reference", {}).get("all_match") is True and
            rgn.get("windows_frozen_reference", {}).get("n_matched_seeds") == 12 and
            rgn.get("independent_reference", {}).get("all_match") is True and
            rgn.get("independent_reference", {}).get("n_matched_seeds") == 12 and
            valid.get("schema") == paths.PREFLIGHT_VALIDATION_SCHEMA and
            valid.get("result") == "PASS" and valid.get("problems") == [] and
            paths.code_identity_sha() != paths.PREVIOUS_ROUND7_CODE_IDENTITY_SHA256)
        return {
            "ok": ok, "rc_preflight": rc, "rc_validate": rc2,
            "receipt": str(receipt_path), "receipt_sha256": _sha(receipt_path) if receipt_path.is_file() else None,
            "schema": rec.get("schema"), "result": rec.get("result"),
            "self_validation": rec.get("self_validation"),
            "regional_init_problems": rgn_probs[:5],
            "profile_classification": rgn.get("profile_classification"),
            "observed_profile_sha256": rgn.get("observed_profile_sha256"),
            "windows_frozen_reference": rgn.get("windows_frozen_reference"),
            "independent_reference": rgn.get("independent_reference"),
            "required_free_memory": preflight.required_free_memory(receipt_path)
            if receipt_path.is_file() else None,
            "stdout": out[-300:], "stderr": err[-300:], "validate_stdout": out2[-300:],
            "validate_stderr": err2[-300:],
        }
    _check(checks, "local_preflight_cli_gpu0_and_receipt_validation", local_preflight_cli_and_receipt_validation)

    def regional_init_negative_matrix():
        if not receipt_path.is_file():
            return {"ok": False, "error": "local receipt missing"}
        rec = paths.read_json(receipt_path)
        rgn = copy.deepcopy(rec["checks"]["regional_init_isolation"]["detail"])

        def probs(d):
            return preflight._regional_init_detail_problems(d, master)

        cases = {}
        cases["control"] = {"ok": len(probs(rgn)) == 0}

        def mutate_case(name, fn):
            d = copy.deepcopy(rgn)
            try:
                fn(d)
                p = probs(d)
                cases[name] = {"ok": len(p) > 0, "problem_count": len(p),
                               "first_problem": p[0][:300] if p else None}
            except Exception as exc:  # noqa: BLE001
                cases[name] = {"ok": False, "error": f"mutation error: {exc}"}

        def seed_entry(d, cid="C1", seed="20261117"):
            return d["configs"][cid]["per_seed"][seed]

        def both_same_wrong(d):
            se = seed_entry(d)
            for part in ("v3_context", "region_all_context"):
                se["observed_tensor_sha256"][part]["film_gamma.weight"] = "0" * 64
        mutate_case("both_models_same_wrong_shared", both_same_wrong)

        def only_v3_wrong(d):
            seed_entry(d)["observed_tensor_sha256"]["v3_context"]["query_proj.weight"] = "0" * 64
        mutate_case("only_v3_wrong", only_v3_wrong)

        def only_region_wrong(d):
            seed_entry(d)["observed_tensor_sha256"]["region_all_context"]["load_proj.weight"] = "0" * 64
        mutate_case("only_region_all_wrong", only_region_wrong)

        def wrong_seed_copy(d):
            ps = d["configs"]["C1"]["per_seed"]
            ps["20261117"] = copy.deepcopy(ps["20261118"])
        mutate_case("wrong_seed_copy_other_seed_entry", wrong_seed_copy)

        def wrong_seed_hashes(d):
            se = seed_entry(d)
            other = d["configs"]["C1"]["per_seed"]["20261118"]
            for k in ("backbone_sha256", "v3_context_local_sha256",
                      "region_all_context_local_sha256", "v3_full_sha256",
                      "region_all_full_sha256"):
                se[k] = other[k]
        mutate_case("wrong_seed_hashes_only", wrong_seed_hashes)

        def common_key_removed_both(d):
            se = seed_entry(d)
            for part in ("v3_context", "region_all_context"):
                se["observed_tensor_sha256"][part].pop("film_gamma.weight", None)
        mutate_case("common_key_removed_both", common_key_removed_both)

        def branch_added_to_v3(d):
            se = seed_entry(d)
            se["observed_tensor_sha256"]["v3_context"]["load_mlp.0.weight"] = \
                se["observed_tensor_sha256"]["region_all_context"]["load_mlp.0.weight"]
        mutate_case("changed_branch_load_key_added_to_v3", branch_added_to_v3)

        def branch_missing_region(d):
            seed_entry(d)["observed_tensor_sha256"]["region_all_context"].pop("load_proj.bias", None)
        mutate_case("changed_branch_region_key_missing", branch_missing_region)

        def alpha_wrong(d):
            seed_entry(d)["region_all_alpha"] = 0.01
        mutate_case("alpha_wrong", alpha_wrong)

        def gate_wrong(d):
            seed_entry(d)["gate_bias_minus_two"] = False
        mutate_case("gate_bias_flag_wrong", gate_wrong)

        def profile_digest_tamper(d):
            d["observed_profile_sha256"] = "0" * 64
        mutate_case("tampered_observed_profile_digest", profile_digest_tamper)

        def reference_digest_tamper(d):
            d["independent_reference_profile_sha256"] = "0" * 64
        mutate_case("tampered_reference_profile_digest", reference_digest_tamper)

        def self_report_false(d):
            seed_entry(d)["independent_reference"]["ok"] = False
        mutate_case("modified_receipt_self_report_false", self_report_false)

        def match_bool_false(d):
            seed_entry(d)["reference_backbone_match"] = False
        mutate_case("modified_receipt_match_bool_false", match_bool_false)

        def windows_tamper(d):
            d["windows_frozen_reference"]["n_matched_seeds"] = 12 if \
                d["windows_frozen_reference"]["n_matched_seeds"] != 12 else 11
        mutate_case("tampered_windows_summary", windows_tamper)

        def incomplete_ref(d):
            seed_entry(d).pop("independent_reference", None)
        mutate_case("incomplete_reference_missing_block", incomplete_ref)

        def incomplete_maps(d):
            seed_entry(d).pop("observed_tensor_sha256", None)
        mutate_case("incomplete_reference_missing_tensor_maps", incomplete_maps)

        def incomplete_seed(d):
            d["configs"]["C2"]["per_seed"].pop("20261118", None)
        mutate_case("incomplete_reference_missing_seed", incomplete_seed)

        def checks_false(d):
            seed_entry(d)["independent_reference"]["checks"]["cpu_model_vs_gpu_readback_equal"] = False
        mutate_case("independent_reference_check_false", checks_false)

        # old receipt detail must be rejected (v1 schema).
        old_rec = paths.read_json(old_receipt) if old_receipt.is_file() else {}
        old_detail = old_rec.get("checks", {}).get("regional_init_isolation", {}).get("detail")
        cases["old_receipt_detail_rejected"] = {
            "ok": bool(preflight._regional_init_detail_problems(old_detail, master)), "problem_count":
            len(preflight._regional_init_detail_problems(old_detail, master))}

        # CLI validate-receipt on a tampered copy returns nonzero and prints FAIL.
        bad = copy.deepcopy(rec)
        bad["checks"]["regional_init_isolation"]["detail"]["configs"]["C1"]["per_seed"][
            "20261117"]["observed_tensor_sha256"]["v3_context"]["query_proj.weight"] = "0" * 64
        badp = fix_dir / "preflight_local_fix_tampered_copy.json"
        paths.write_json_atomic(badp, bad)
        rc_bad, so_bad, se_bad = _run([
            "src.r2_round7.preflight", "--validate-receipt", str(badp),
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json")],
            env=_gpu_env(), timeout=600)
        cases["cli_tampered_receipt_nonzero"] = {
            "ok": bool(rc_bad != 0 and '"result": "FAIL"' in so_bad),
            "rc": rc_bad, "stdout": so_bad[-300:], "stderr": se_bad[-200:]}
        # A non-server expected skip embedded in a server receipt must be rejected.
        skip_rec = copy.deepcopy(rec)
        skip_rec["checks"]["forward_backward_gpu"] = {
            "ok": True, "skipped": True, "skip_reason": "non-server preflight",
            "detail": {"skipped": "non-server preflight"}}
        vargs = SimpleNamespace(batch=str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
                                task_dir=str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
                                sync_manifest=str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"),
                                task_file=None, physical_gpu=None, origin_batch=None,
                                selection_dir=None, runs_root=None)
        vskip = preflight._validate_receipt_record(skip_rec, vargs, master)
        cases["server_receipt_skipped_check_rejected"] = {
            "ok": bool(vskip.get("result") == "FAIL" and
                       any("skipped" in p for p in vskip.get("problems", []))),
            "problems": vskip.get("problems", [])[:3]}
        ok = all(v.get("ok") for v in cases.values())
        return {"ok": ok, "cases": cases}
    _check(checks, "regional_init_negative_matrix_consumer", regional_init_negative_matrix)

    def receipt_integrity_guard_35_negatives_and_generation():
        """Review.py negative copies (23 missing details + 5 detail variants +
        7 receipt-field cases = 35) against the new real receipt, CLI missing
        detail nonzero, and producer/read paths."""
        if not receipt_path.is_file():
            return {"ok": False, "error": "local receipt missing"}
        rec = paths.read_json(receipt_path)
        a = SimpleNamespace(
            batch=str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            task_dir=str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            sync_manifest=str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"),
            task_file=None, physical_gpu=None, origin_batch=None,
            selection_dir=None, runs_root=None)

        def validate(obj, producing=False):
            return preflight._validate_receipt_record(obj, a, master, _producing=producing)

        cases = {}
        control = validate(rec)
        cases["control"] = {"ok": control.get("result") == "PASS",
                            "result": control.get("result"),
                            "problems": control.get("problems", [])[:3]}

        def negative(name, mutate):
            obj = copy.deepcopy(rec)
            mutate(obj)
            res = validate(obj)
            cases[name] = {"ok": res.get("result") == "FAIL",
                           "result": res.get("result"),
                           "problems": res.get("problems", [])[:3]}

        for name in preflight.REQUIRED_CHECKS:
            negative("drop_" + name, lambda x, n=name: x["checks"][n].pop("detail"))
        for label, value in (("null", None), ("list", []), ("text", "ok"),
                             ("empty", {}), ("inner_false", {"ok": False})):
            negative(label, lambda x, v=value: x["checks"]["regional_init_isolation"].update(detail=v))
        negative("fixture", lambda x: x.update(fixture=True))
        negative("missing_self", lambda x: x.pop("self_validation"))
        negative("self_null", lambda x: x.update(self_validation=None))
        negative("wrong_self_schema", lambda x: x["self_validation"].update(schema="v1"))
        negative("failed", lambda x: x.update(failed_checks=[{"name": "regional_init_isolation"}]))
        negative("skipped", lambda x: x.update(skipped_checks=["forward_backward_gpu"]))
        negative("all_detail_missing", lambda x: x.update(
            checks={n: {"ok": True} for n in preflight.REQUIRED_CHECKS}))
        negative_names = [k for k in cases if k != "control"]

        # CLI: missing regional_init_isolation.detail must return nonzero FAIL;
        # complete receipt remains PASS.
        bad = copy.deepcopy(rec)
        bad["checks"]["regional_init_isolation"].pop("detail")
        badp = fix_dir / "preflight_local_fix_missing_init_detail.json"
        paths.write_json_atomic(badp, bad)
        cmd_tail = [
            "--batch", a.batch, "--task-dir", a.task_dir, "--sync-manifest", a.sync_manifest]
        rc_bad, so_bad, se_bad = _run(
            ["src.r2_round7.preflight", "--validate-receipt", str(badp)] + cmd_tail,
            env=_gpu_env(), timeout=600)
        rc_full, so_full, se_full = _run(
            ["src.r2_round7.preflight", "--validate-receipt", str(receipt_path)] + cmd_tail,
            env=_gpu_env(), timeout=600)
        cli_bad_ok = bool(rc_bad != 0 and '"result": "FAIL"' in so_bad and
                          "detail missing" in so_bad)
        cli_full_ok = bool(rc_full == 0 and '"result": "PASS"' in so_full)

        # Producer only: missing self_validation is allowed during production;
        # missing required detail is still rejected.
        tmp = copy.deepcopy(rec)
        tmp.pop("self_validation", None)
        producer_ok = validate(tmp, producing=True)
        tmp_bad = copy.deepcopy(tmp)
        tmp_bad["checks"]["regional_init_isolation"].pop("detail")
        producer_missing = validate(tmp_bad, producing=True)

        # Actual generator write path: normal full checks write PASS that reads
        # back PASS; missing regional_init detail writes FAIL, never PASS.
        fargs = SimpleNamespace(
            server=True, _task_ids=rec.get("task_ids", []), batch=a.batch,
            sync_manifest=a.sync_manifest, task_dir=a.task_dir, task_file=None,
            physical_gpu=None, origin_batch=None, selection_dir=None, runs_root=None)
        out_ok = fix_dir / "gen_ok_receipt.json"
        out_bad = fix_dir / "gen_missing_detail_receipt.json"
        checks_full = copy.deepcopy(rec["checks"])
        gen_env = {"R2_PHYSICAL_GPU": "0", "CUDA_VISIBLE_DEVICES": "0"}
        try:
            with patch.dict(os.environ, gen_env):
                rec_gen_ok = preflight._finalize_preflight_receipt(
                    fargs, copy.deepcopy(checks_full), master, out_ok, replace=True)
            written_ok = paths.read_json(out_ok) if out_ok.is_file() else {}
            read_ok = validate(written_ok)
            gen_ok = bool(
                rec_gen_ok.get("result") == "PASS" and
                rec_gen_ok.get("self_validation", {}).get("result") == "PASS" and
                written_ok.get("result") == "PASS" and read_ok.get("result") == "PASS")
            gen_ok_detail = {"generated": rec_gen_ok.get("result"),
                             "self_validation": rec_gen_ok.get("self_validation"),
                             "written": written_ok.get("result"), "read_back": read_ok}
        except Exception as exc:  # noqa: BLE001
            gen_ok = False
            gen_ok_detail = {"error": f"{type(exc).__name__}: {exc}"}
        checks_bad = copy.deepcopy(checks_full)
        checks_bad["regional_init_isolation"].pop("detail")
        try:
            with patch.dict(os.environ, gen_env):
                rec_gen_bad = preflight._finalize_preflight_receipt(
                    fargs, checks_bad, master, out_bad, replace=True)
            written_bad = paths.read_json(out_bad) if out_bad.is_file() else {}
            raw_bad = out_bad.read_text(encoding="utf-8") if out_bad.is_file() else ""
            sv_bad = rec_gen_bad.get("self_validation") or {}
            gen_bad_ok = bool(
                rec_gen_bad.get("result") == "FAIL" and sv_bad.get("result") == "FAIL" and
                written_bad.get("result") == "FAIL" and '"result": "PASS"' not in raw_bad and
                any("detail missing" in p or "regional_init_isolation" in p
                    for p in sv_bad.get("problems", [])))
            gen_bad_detail = {"generated": rec_gen_bad.get("result"),
                              "self_validation": sv_bad,
                              "written": written_bad.get("result"),
                              "pass_string_absent": '"result": "PASS"' not in raw_bad}
        except Exception as exc:  # noqa: BLE001
            gen_bad_ok = False
            gen_bad_detail = {"error": f"{type(exc).__name__}: {exc}"}

        ok = bool(
            control.get("result") == "PASS" and len(negative_names) == 35 and
            all(v.get("ok") is True for v in cases.values()) and
            cli_bad_ok and cli_full_ok and
            producer_ok.get("result") == "PASS" and producer_missing.get("result") == "FAIL" and
            gen_ok and gen_bad_ok)
        return {
            "ok": ok, "n_tests_including_control": len(cases),
            "n_negatives": len(negative_names),
            "negative_results": {k: cases[k].get("result") for k in negative_names},
            "negative_first_problems": {k: cases[k].get("problems", [])[:1] for k in negative_names},
            "control": cases["control"],
            "cli_missing_regional_init_detail": {"ok": cli_bad_ok, "rc": rc_bad,
                                                 "stdout": so_bad[-400:], "stderr": se_bad[-200:]},
            "cli_complete_receipt": {"ok": cli_full_ok, "rc": rc_full,
                                     "stdout": so_full[-300:], "stderr": se_full[-200:]},
            "producer_missing_self_allowed": producer_ok.get("result"),
            "producer_missing_detail_rejected": producer_missing.get("result"),
            "producer_missing_detail_problems": producer_missing.get("problems", [])[:3],
            "generator_full_write_and_read": gen_ok_detail,
            "generator_missing_detail_no_pass": gen_bad_detail,
        }
    _check(checks, "receipt_integrity_guard_35_negatives_and_generation",
           receipt_integrity_guard_35_negatives_and_generation)

    def regional_init_platform_rounding_independent_accepts():
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            return {"ok": False, "error": "local GPU0 single-visible synthetic requires exactly one GPU"}
        original = torch.Tensor.uniform_

        def single_round(t, lower=0., upper=1., *, generator=None):
            if not (lower == -upper and t.dtype == torch.float32 and t.device.type == "cpu"):
                return original(t, lower, upper, generator=generator)
            b = float(torch.tensor(upper, dtype=t.dtype))
            with torch.no_grad():
                original(t, 0., 1., generator=generator)
                t.copy_((2 * t.double() - 1) * b)
            return t

        init_reference.clear_cache()
        try:
            with patch.object(torch.Tensor, "uniform_", single_round):
                detail = preflight._regional_init_isolation_preflight_check(master, "cuda:0")
                probs_under = preflight._regional_init_detail_problems(detail, master)
            init_reference.clear_cache()
            probs_normal = preflight._regional_init_detail_problems(detail, master)
            profile_ok = detail.get("observed_profile_sha256") == \
                paths.SINGLE_ROUND_SIMULATION_PROFILE_SHA256 == \
                "5f1e996d28a71378132daa4d616ac6c59bfe179e31b50a106d845a42bad355f6"
            windows = detail.get("windows_frozen_reference", {})
            per_seed = [se for cid in paths.CONFIG_IDS
                        for se in detail["configs"][cid]["per_seed"].values()]
            ok = bool(
                detail.get("ok") is True and profile_ok and
                detail.get("profile_classification") == "SINGLE_ROUND_SIMULATION" and
                windows.get("all_match") is False and windows.get("n_matched_seeds") == 0 and
                windows.get("n_backbone_match") == 0 and
                detail.get("independent_reference", {}).get("all_match") is True and
                detail.get("independent_reference", {}).get("n_matched_seeds") == 12 and
                all(se.get("windows_frozen_reference_all_match") is False and
                    se.get("independent_backbone_match") is True and
                    se.get("independent_v3_context_match") is True and
                    se.get("independent_region_all_context_with_load_match") is True
                    for se in per_seed) and
                probs_under == [] and len(probs_normal) > 0)
            return {
                "ok": ok, "scope": "hypothetical single-round uniform_ synthetic only; no server tensors",
                "detail_ok": detail.get("ok"), "profile_classification": detail.get("profile_classification"),
                "observed_profile_sha256": detail.get("observed_profile_sha256"),
                "windows_frozen_reference": windows,
                "independent_reference": detail.get("independent_reference"),
                "consumer_under_same_platform_rounding_problems": None if probs_under == [] else probs_under[:3],
                "consumer_under_normal_platform_rejected_count": len(probs_normal),
                "first_normal_problem": probs_normal[0][:250] if probs_normal else None,
            }
        finally:
            torch.Tensor.uniform_ = original
            init_reference.clear_cache()
    _check(checks, "regional_init_platform_rounding_independent_accepts", regional_init_platform_rounding_independent_accepts)

    def inner_failure_nonzero_no_pass_receipt():
        synthetic = {"schema": paths.REGIONAL_INIT_SCHEMA, "ok": False,
                     "problems": [{"synthetic": "inner detail failure"}], "first_mismatch": {"tensor": "x"}}
        checks_local = {}
        r1 = preflight._check(checks_local, "regional_init_isolation", lambda: synthetic)
        rec = preflight._preflight_record(SimpleNamespace(
            server=True, _task_ids=[], batch=str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            sync_manifest=str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json")), checks_local)
        out = fix_dir / "synthetic_inner_failure_receipt.json"
        args = SimpleNamespace(server=True, batch=str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
                               sync_manifest=str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"),
                               _task_ids=[], task_dir=str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
                               task_file=None, physical_gpu=None, origin_batch=None,
                               selection_dir=None, runs_root=None, receipt=None)
        try:
            fin = preflight._finalize_preflight_receipt(args, checks_local, master, out, replace=True)
            written = paths.read_json(out) if out.is_file() else {}
            rc = 0 if fin.get("result") == "PASS" else 2
        except Exception as exc:  # noqa: BLE001
            fin = {"error": str(exc)}; written = {}; rc = 99
        ok = bool(
            r1 is False and checks_local["regional_init_isolation"]["ok"] is False and
            "detail ok is not true" in checks_local["regional_init_isolation"].get("error", "") and
            rec["result"] == "FAIL" and rec["failed_checks"] and
            rc != 0 and fin.get("result") == "FAIL" and written.get("result") == "FAIL" and
            (written.get("self_validation") or {}).get("result") == "FAIL" and
            '"result": "PASS"' not in out.read_text(encoding="utf-8"))
        # Explicit local non-server skip distinction.
        checks_skip = {}
        preflight._skip_check(checks_skip, "forward_backward_gpu")
        a_local = SimpleNamespace(server=False, _task_ids=[],
                                  batch=str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
                                  sync_manifest=str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"))
        a_server = SimpleNamespace(server=True, _task_ids=[],
                                   batch=a_local.batch, sync_manifest=a_local.sync_manifest)
        rec_local = preflight._preflight_record(a_local, checks_skip)
        rec_server = preflight._preflight_record(a_server, checks_skip)
        skip_ok = bool(
            checks_skip["forward_backward_gpu"].get("ok") is True and
            checks_skip["forward_backward_gpu"].get("skipped") is True and
            rec_local["result"] == "PASS" and rec_local["skipped_checks"] == ["forward_backward_gpu"] and
            rec_server["result"] == "FAIL" and
            any(x.get("name") == "forward_backward_gpu" and "skipped" in x.get("error", "")
                for x in rec_server["failed_checks"]))
        return {"ok": bool(ok and skip_ok), "check_return": r1,
                "check_error": checks_local["regional_init_isolation"].get("error"),
                "record_result": rec["result"], "failed_checks": rec["failed_checks"],
                "finalize_rc": rc, "written_result": written.get("result"),
                "self_validation": written.get("self_validation"),
                "non_server_skip_distinction": {
                    "local_result": rec_local["result"], "local_skipped": rec_local["skipped_checks"],
                    "server_result": rec_server["result"],
                    "server_skipped_failed": [x for x in rec_server["failed_checks"]
                                              if x.get("name") == "forward_backward_gpu"]}}
    _check(checks, "preflight_detail_inner_failure_nonzero_no_pass_receipt", inner_failure_nonzero_no_pass_receipt)

    def dry_run_8_and_seed_entry_contract():
        if not receipt_path.is_file():
            return {"ok": False, "error": "local receipt missing"}
        env = _env()
        env.pop("CUDA_VISIBLE_DEVICES", None); env.pop("R2_PHYSICAL_GPU", None)
        p = subprocess.run([
            sys.executable, "-B", "server_ops/r2_round7/launch_wave.py", "--dry-run",
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            "--runs-root", str(MODEL_ROOT / "outputs/r2_round7/fix_preflight/dry_runs"),
            "--preflight-receipt", str(receipt_path)],
            cwd=str(MODEL_ROOT), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=600)
        txt = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        dry = json.loads(txt) if txt.startswith("{") else {}
        expected = {str(i): [f"r7_search_{model}_C{4 - i // 2}_s20261117"]
                    for i, model in enumerate(["v3", "region_all"] * 3 + ["v3"])}
        dry_ok = bool(p.returncode == 0 and dry.get("initial_wave") == expected and
                      dry.get("queued_after_first") == {"6": ["r7_search_region_all_C1_s20261117"]})
        # Affected seed entry: positive validation of real make_seed_tasks output
        # (must use r7_seed_* ids) with mocked selection validation, plus negatives.
        tmp = Path(tempfile.mkdtemp(prefix="r7_seed_entry_"))
        runs = tmp / "runs"; sel_dir = tmp / "selection"; task_dir = tmp / "tasks"
        sel_dir.mkdir(parents=True); task_dir.mkdir(parents=True)
        winners = {"v3": "C2", "region_all": "C3"}
        selections = {}; sel_shas = {}
        for model, cid in winners.items():
            run_dir = runs / model / cid; (run_dir / "checkpoints").mkdir(parents=True)
            man = run_dir / "run_manifest.json"; ck = run_dir / "checkpoints/best.pt"
            man.write_text('{"fake":"manifest"}\n', encoding="utf-8")
            ck.write_bytes(b"fake-checkpoint")
            sel = {"status": "FROZEN", "model": model, "fixture": False,
                   "selected_config_id": cid,
                   "selected_config_sha256": cfg_mod.config_hash(cfg_mod.resolve(master, model, cid)),
                   "selected_run_dir": str(run_dir),
                   "selected_run_manifest_sha256": _sha(man),
                   "selected_checkpoint_sha256": _sha(ck)}
            sp = sel_dir / f"{model}.json"
            paths.write_json_atomic(sp, sel)
            selections[model] = sel; sel_shas[model] = _sha(sp)
        tasks = make_seed_tasks.seed_tasks(master, selections, "round7_fix_seed_test",
                                           sel_shas, allow_fixture=False)
        for t in tasks:
            paths.write_json_atomic(task_dir / f"{t['task_id']}.json", t)
        bobj = {"schema": "r2-round7-batch-manifest-v1", "batch_id": "round7_fix_seed_test",
                "stage": "seed", "tasks": tasks, "n_tasks": 4}
        search_batch = str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json")
        sargs = SimpleNamespace(origin_batch=search_batch, selection_dir=str(sel_dir),
                                runs_root=str(runs), task_dir=str(task_dir),
                                task_file=None, physical_gpu=None)
        rec = paths.read_json(receipt_path)

        def fake_validate_selection(sp, master_arg, model, runs_root, allow_fixture=False):
            return {"selected_config_id": winners[model]}

        with patch.object(preflight.select_mod, "validate_selection", side_effect=fake_validate_selection):
            pos_probs = preflight._validate_seed_batch(sargs, master, bobj, rec)
            negatives = {}
            def neg(name, mut):
                b = copy.deepcopy(bobj)
                mut(b)
                negatives[name] = {"ok": len(preflight._validate_seed_batch(sargs, master, b, rec)) > 0}
            def r6_id(b):
                b["tasks"][0]["task_id"] = b["tasks"][0]["task_id"].replace("r7_seed_", "r6_seed_")
            neg("r6_prefix_id", r6_id)
            neg("gpu7", lambda b: b["tasks"][0].__setitem__("physical_gpu", 7))
            neg("wrong_queue_order", lambda b: b["tasks"][0].__setitem__("queue_order", 1))
            neg("wrong_seed", lambda b: b["tasks"][0].__setitem__("seed", 20261117))
            neg("wrong_config_sha", lambda b: b["tasks"][0].__setitem__("config_sha256", "0" * 64))
            neg("wrong_selection_dep", lambda b: b["tasks"][0].__setitem__(
                "depends_on_selection_sha256", "0" * 64))
            neg("missing_task", lambda b: b.__setitem__("tasks", b["tasks"][:3]))
        seed_ids = [t["task_id"] for t in tasks]
        seed_ok = bool(
            len(tasks) == 4 and all(x.startswith("r7_seed_") for x in seed_ids) and
            sorted(seed_ids) == sorted([
                "r7_seed_v3_C2_s20261118", "r7_seed_v3_C2_s20261119",
                "r7_seed_region_all_C3_s20261118", "r7_seed_region_all_C3_s20261119"]) and
            [int(t["physical_gpu"]) for t in tasks] == [0, 1, 2, 3] and
            pos_probs == [] and all(v.get("ok") for v in negatives.values()))
        shutil.rmtree(tmp, ignore_errors=True)
        return {"ok": bool(dry_ok and seed_ok), "dry_rc": p.returncode,
                "dry_initial": {k: v for k, v in dry.get("initial_wave", {}).items()},
                "dry_queued": dry.get("queued_after_first"),
                "seed_task_ids": seed_ids, "seed_positive_problems": pos_probs,
                "seed_negatives": negatives,
                "note": "r7_seed_* expected id fixed in _validate_seed_batch; mocked selection validation only"}
    _check(checks, "dry_run_full_8_and_seed_entry_contract", dry_run_8_and_seed_entry_contract)

    def sync_lf_and_old_identity_protection():
        manifest = MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json"
        sidecar = MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.sha256"
        man = paths.read_json(manifest)
        raw = manifest.read_bytes()
        side = sidecar.read_text(encoding="utf-8").strip().split()
        lf_bad = []
        for item in man.get("git_code", {}).get("files", []) + man.get("runtime_dependencies", []):
            p = MODEL_ROOT / item["path"]
            if not p.is_file():
                lf_bad.append([item["path"], "missing"]); continue
            b = p.read_bytes().replace(b"\r\n", b"\n")
            if hashlib.sha256(b).hexdigest() != item.get("sha256_lf") or len(b) != item.get("bytes"):
                lf_bad.append([item["path"], "lf_sha_or_bytes"])
        sidecar_ok = bool(len(side) == 2 and side[0] == hashlib.sha256(raw).hexdigest() and
                          side[1] == "sync_manifest.json")
        tmp_json = MODEL_ROOT / "outputs/r2_round7/fix_preflight/sync_verify_fix.json"
        rc, out, err = _run(["src.r2_round7.verify_sync", "--manifest", str(manifest),
                             "--json-out", str(tmp_json)], env=_env(), timeout=900)
        vs = paths.read_json(tmp_json) if tmp_json.is_file() else {}
        # Regression: LF-normalized tamper rejection / CRLF acceptance on a real entry copy.
        probe_item = next(i for i in man["git_code"]["files"] if i["path"].endswith("init_reference.py"))
        probe = MODEL_ROOT / "_tmp_lf_probe.sh"
        try:
            src = (MODEL_ROOT / probe_item["path"]).read_bytes()
            probe.write_bytes(src.replace(b"\n", b"\r\n"))
            ok_crlf, _ = verify_sync.file_entry_ok(probe, probe_item)
            probe.write_bytes(src.replace(b"\n", b"\n", 1) + b"\n# tamper\n")
            ok_tamper, _ = verify_sync.file_entry_ok(probe, probe_item)
        finally:
            if probe.exists():
                probe.unlink()
        old_manifest_sha = _sha(old_manifest) if old_manifest.is_file() else None
        old_sidecar_sha = _sha(old_sidecar) if old_sidecar.is_file() else None
        old_sums_ok = False
        if (old_delivery / "SHA256SUMS.txt").is_file():
            old_sums_ok = True
            for line in (old_delivery / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                digest, rel = line.split(None, 1)
                rel = rel.strip().lstrip("*")
                p = old_delivery / rel
                if not p.is_file() or _sha(p) != digest:
                    old_sums_ok = False; break
        old_identity_present = False
        old_acc = old_delivery / "acceptance/acceptance.json"
        if old_acc.is_file():
            old_identity_present = paths.read_json(old_acc).get("code_identity_sha256") == \
                paths.PREVIOUS_ROUND7_CODE_IDENTITY_SHA256
        rc_old, so_old, se_old = _run([
            "src.r2_round7.preflight", "--validate-receipt", str(old_receipt),
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round7/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round7/tasks"),
            "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round7/sync_manifest.json")],
            env=_env(), timeout=600)
        old_receipt_unchanged = (old_receipt_sha_before is None or
                                 _sha(old_receipt) == old_receipt_sha_before)
        code_now = paths.code_identity_sha()
        ok = bool(
            man.get("round7_code_identity_sha256") == code_now and
            code_now != paths.PREVIOUS_ROUND7_CODE_IDENTITY_SHA256 and
            sidecar_ok and not lf_bad and rc == 0 and vs.get("result") == "PASS" and
            vs.get("n_git") == len(man["git_code"]["files"]) and
            vs.get("n_runtime") == len(man["runtime_dependencies"]) and
            ok_crlf is True and ok_tamper is False and
            old_manifest_sha == "08b38c83eb4adfe2bf5421bd77790b06a7fae7460172f6e84e9ceb705e737670" and
            old_sidecar_sha == "07ade4d35b98ed2e2454ea9350a8ff11ba536b443f91e9791ec5ad6e76d26a74" and
            old_sums_ok and old_identity_present and old_receipt_unchanged and
            rc_old != 0 and '"result": "FAIL"' in so_old)
        return {
            "ok": ok, "code_identity_sha256": code_now,
            "previous_code_identity_sha256": paths.PREVIOUS_ROUND7_CODE_IDENTITY_SHA256,
            "manifest_files": len(man["git_code"]["files"]),
            "runtime_dependencies": len(man["runtime_dependencies"]),
            "manifest_sha256_raw": hashlib.sha256(raw).hexdigest(),
            "sidecar_sha256": _sha(sidecar), "sidecar_ok": sidecar_ok,
            "lf_mismatches": lf_bad, "verify_sync_result": vs.get("result"),
            "verify_sync_problems": vs.get("problems", [])[:3],
            "crlf_copy_accepted": ok_crlf, "tamper_rejected": ok_tamper is False,
            "old_manifest_sha256": old_manifest_sha, "old_sidecar_sha256": old_sidecar_sha,
            "old_delivery_sha256sums_ok": old_sums_ok,
            "old_accepted_code_identity_preserved": old_identity_present,
            "old_receipt_unchanged": old_receipt_unchanged,
            "old_receipt_cli_rc": rc_old, "old_receipt_cli_stdout": so_old[-300:],
        }
    _check(checks, "sync_manifest_lf_and_old_identity_protection", sync_lf_and_old_identity_protection)
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--section", default="all", choices=("all","core","train","resume","fixture","preflight","fix"))
    ap.add_argument("--out", default=None); ap.add_argument("--device", default=None); args = ap.parse_args(argv)
    SMOKE.mkdir(parents=True, exist_ok=True); master = cfg_mod.load_master(); data = data_mod.R2Data()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    secs = ["core","train","resume","fixture","preflight"] if args.section == "all" else [args.section]
    allc = {}; sections = {}; res = []; t0 = time.time()
    for sec in secs:
        fn = {"core":core_section,"train":train_section,"resume":resume_section,"fixture":fixture_section,"preflight":preflight_section,"fix":fix_section}[sec]
        ch = fn(master, data, device)
        sections[sec] = {"n_checks": len(ch), "failed": [k for k, v in ch.items() if not v.get("ok")], "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"{sec}:{k}": v for k, v in ch.items()})
        d = {"schema": "r2-round7-local-acceptance-v1", "section": sec, "result": "PASS" if sections[sec]["ok"] else "FAIL",
             "device": device, "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "code_identity_sha256": paths.code_identity_sha(), "frozen": paths.check_frozen_identities(),
             "checks": ch, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if sec != "all":
            out = Path(args.out) if args.out else (paths.ROUND7_OUT / "acceptance" / f"{args.section}.json")
            if args.section == "all":
                continue
            paths.write_json_atomic(out, d); res.append(d)
    if args.section == "all":
        ok = all(v["ok"] for v in allc.values())
        d = {"schema": "r2-round7-local-acceptance-v1", "section": "all", "result": "PASS" if ok else "FAIL",
             "device": device, "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "code_identity_sha256": paths.code_identity_sha(), "frozen": paths.check_frozen_identities(),
             "sections": sections, "checks": allc, "elapsed_sec": round(time.time()-t0,2),
             "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        out = Path(args.out) if args.out else (paths.ROUND7_OUT / "acceptance" / "acceptance.json")
        paths.write_json_atomic(out, d)
        print(json.dumps({"result": d["result"], "n_checks": len(allc), "failed": [k for k, v in allc.items() if not v.get("ok")], "out": str(out)}, ensure_ascii=False))
        return 0 if ok else 2
    ok = all(v.get("ok") for v in allc.values())
    print(json.dumps({"result": "PASS" if ok else "FAIL", "section": args.section, "n_checks": len(allc), "failed": [k for k, v in allc.items() if not v.get("ok")], "out": str(out)}, ensure_ascii=False))
    return 0 if ok else 2
if __name__ == "__main__": raise SystemExit(main())
