"""Round-4 local acceptance suite (six homogeneous GNN baselines)."""
from __future__ import annotations
import argparse, copy, csv, io, json, math, os, shutil, socket, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import HeteroData
from . import benchmark_eval, config as cfg_mod, diagnostic, graph as graph_mod, models as model_mod
from . import package_results, paths, preflight, reload_check, select, make_seed_tasks, verify_package, verify_sync
from . import training
from src.r2_baseline import data as data_mod
from src.r2_round3 import reload_check as r3_reload
MODEL_ROOT = paths.MODEL_ROOT
SMOKE = MODEL_ROOT / "outputs/r2_round4_smoke_fix"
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
    net = cfg_mod.build_model(model, resolved)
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
    ok = diff < 1e-9 and math.isfinite(sel) and all(
        counts[r]["n_samples"] == paths.VAL_COUNTS[r] == counts[r]["disp_graphs"] == counts[r]["force_graphs"]
        for r in paths.VAL_ROLES)
    meta = {"schema": "r2-round4-fullval-check-v1", "model": model, "config_id": cid,
            "run_dir": str(run_dir), "selection_metric": sel, "recomputed_selection": rec["selection"],
            "recompute_abs_diff": diff, "counts": counts, "last_batches": last_batches,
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
    ident = {"schema": "r2-round4-run-identity-v1", "mode": "formal", "task_id": task_id,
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
    vm = {"schema": "r2-round4-val-metrics-v1", "model": model, "config_id": cid, "seed": int(seed),
          "selection_metric": score, "slice_selection": ssel, "slices": slices,
          "recomputed_from_sums": rec, "recompute_abs_diff": 0.0,
          "component_meta": data.component_meta(), "reload_ok": True,
          "reload_details": {"overall_passed": True, "devices": {}}, "reload_error": None,
          "best_epoch": 0, "n_params": 1, "device": "cpu", "deterministic_eval": {"deterministic_algorithms": True, "warn_only": False}}
    vmp = run_dir / "val_metrics.json"; paths.write_json_atomic(vmp, vm)
    man = {"schema": "r2-round4-run-manifest-v1", "status": "COMPLETE", "identity": ident,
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
    _check(checks, "param_counts", lambda: {f"{m}/{c}": cfg_mod.parameter_stats(cfg_mod.build_model(m, cfg_mod.resolve(master, m, c)))
        for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS})

    def operators():
        from torch_geometric.nn import GCNConv, SAGEConv, GATConv, GATv2Conv, GINConv, NNConv
        out = {}; ok = True
        for model, cls in [("gcn", GCNConv), ("graphsage", SAGEConv), ("gat", GATConv),
                           ("gatv2", GATv2Conv), ("gin", GINConv), ("ecc_mpnn", NNConv)]:
            for cid in ("C1", "C3"):
                r = cfg_mod.resolve(master, model, cid); m = cfg_mod.build_model(model, r)
                b0 = m.blocks[0]; conv = b0.conv
                is_cls = isinstance(conv, cls)
                extra = {"cls": type(conv).__name__, "is_real_pyg": is_cls}
                if model == "gcn":
                    extra.update({"cached": bool(conv.cached), "add_self_loops": bool(conv.add_self_loops),
                                  "normalize": bool(conv.normalize), "improved": bool(conv.improved)})
                    good = is_cls and not conv.cached and conv.add_self_loops and conv.normalize and not conv.improved
                elif model == "graphsage":
                    extra.update({"aggr": str(conv.aggr), "root_weight": bool(conv.root_weight),
                                  "normalize": bool(conv.normalize), "project": bool(conv.project)})
                    good = is_cls and str(conv.aggr) == "mean" and conv.root_weight and not conv.normalize and not conv.project
                elif model in ("gat", "gatv2"):
                    extra.update({"heads": conv.heads, "head_dim": conv.out_channels,
                                  "concat": bool(conv.concat), "add_self_loops": bool(conv.add_self_loops),
                                  "negative_slope": float(conv.negative_slope),
                                  "dropout": float(conv.dropout), "residual": bool(getattr(conv, "residual", False))})
                    if model == "gatv2":
                        extra["share_weights"] = bool(conv.share_weights)
                    good = (is_cls and conv.heads == int(r["heads"]) and conv.out_channels == 16
                            and conv.concat and conv.add_self_loops and abs(conv.negative_slope - 0.2) < 1e-8
                            and abs(conv.dropout - 0.1) < 1e-8 and not getattr(conv, "residual", False))
                    if model == "gatv2":
                        good = good and not conv.share_weights
                elif model == "gin":
                    eps_param = isinstance(conv.eps, torch.nn.Parameter) and conv.eps.requires_grad
                    extra.update({"aggr": str(conv.aggr), "eps_learnable": bool(eps_param),
                                  "nn_layers": len([x for x in conv.nn if isinstance(x, torch.nn.Linear)])})
                    good = is_cls and str(conv.aggr) == "sum" and eps_param and extra["nn_layers"] == 2
                else:
                    et = b0.edge_net
                    extra.update({"aggr": str(conv.aggr), "root_weight": bool(conv.root_weight),
                                  "inner": int(r["ecc_inner"]),
                                  "edge_net_out": int(et[-1].out_features),
                                  "full_matrix": int(et[-1].out_features) == int(r["ecc_inner"]) ** 2,
                                  "gradient_checkpointing": bool(m.gradient_checkpointing),
                                  "micro_batch_size": int(m.micro_batch_size)})
                    good = (is_cls and str(conv.aggr) == "mean" and conv.root_weight
                            and extra["full_matrix"] and int(r["ecc_inner"]) in (24, 32)
                            and m.gradient_checkpointing and m.micro_batch_size == 1)
                out[f"{model}/{cid}"] = {"ok": bool(good), **extra}; ok = ok and good
        # GAT and GATv2 same width/heads/input/dropout but distinct operators/parameter counts
        g1 = cfg_mod.build_model("gat", cfg_mod.resolve(master, "gat", "C1"))
        g2 = cfg_mod.build_model("gatv2", cfg_mod.resolve(master, "gatv2", "C1"))
        diff_op = type(g1.blocks[0].conv) is not type(g2.blocks[0].conv)
        diff_params = cfg_mod.parameter_count(g1) != cfg_mod.parameter_count(g2)
        return {"ok": ok and diff_op and diff_params, "models": out,
                "gat_vs_gatv2_operator_diff": diff_op,
                "gat_params": cfg_mod.parameter_count(g1), "gatv2_params": cfg_mod.parameter_count(g2)}
    _check(checks, "six_real_pyg_operators_and_mechanisms", operators)

    def graph_checks():
        ds = data.train().dataset
        b1, _ = data_mod.R2Data.batch(ds, [0], device="cpu")
        b2, _ = data_mod.R2Data.batch(ds, [0, 1], device="cpu")
        blast, _ = data_mod.R2Data.batch(ds, list(range(len(ds)-5, len(ds))), device="cpu")
        info1 = graph_mod.convert_batch(b1, True)
        info2 = graph_mod.convert_batch(b2, True)
        infol = graph_mod.convert_batch(blast, True)
        sha1 = graph_mod.single_graph_edge_sha256(b1)
        ok_counts = info1["role_counts"] == dict(zip(graph_mod.ROLE_NAMES, graph_mod.EXPECTED_PER_GRAPH_COUNTS))
        ok_sha = sha1 == graph_mod.EXPECTED_SINGLE_EDGE_SHA256
        ok_batch = (info2["edge_index"].shape[1] == 2 * 32294 and infol["edge_index"].shape[1] == 5 * 32294
                    and graph_mod.validate_homogeneous_batch(info2)["ok"]
                    and graph_mod.validate_homogeneous_batch(infol)["ok"])
        # beam I/J endpoint mapping exact vs geometry (real node ID mapping, I/J order)
        with np.load(paths.PROCESSED / "T3/shared/T3_geometry.npz", allow_pickle=False) as z:
            nid2i = {int(n): i for i, n in enumerate(z["node_ids"])}
            bi = np.array([[nid2i[int(n)] for n in row] for row in z["beam_node_ids"]])
        ok_be = bool(torch.equal(info1["beam_i"], torch.tensor(bi[:, 0], dtype=torch.long))
                     and torch.equal(info1["beam_j"], torch.tensor(bi[:, 1], dtype=torch.long)))
        # reverse structural link edge feature is opposite direction, same length
        ea1 = info1["edge_attr"]; ei1 = info1["edge_index"]
        n_link = 2025; start_link = 6954 + 6954 + 7168 + 7168; start_rev = start_link + n_link
        fwd_e = ei1[:, start_link:start_link + n_link]; rev_e = ei1[:, start_rev:start_rev + n_link]
        ok_rev_edges = bool(torch.equal(rev_e[0], fwd_e[1]) and torch.equal(rev_e[1], fwd_e[0]))
        fwd_a = ea1[start_link:start_link + n_link]; rev_a = ea1[start_rev:start_rev + n_link]
        ok_rev_attr = bool(torch.allclose(rev_a[:, :3], -fwd_a[:, :3], atol=1e-6)
                           and torch.allclose(rev_a[:, 3], fwd_a[:, 3], atol=1e-6))
        return {"ok": ok_counts and ok_sha and ok_batch and ok_be and ok_rev_edges and ok_rev_attr,
                "role_counts": info1["role_counts"], "single_edge_sha256": sha1,
                "expected_edge_sha256": graph_mod.EXPECTED_SINGLE_EDGE_SHA256,
                "batch2_edges": int(info2["edge_index"].shape[1]),
                "last5_edges": int(infol["edge_index"].shape[1]),
                "beam_endpoints_match_geometry_IJ": ok_be,
                "reverse_link_edge_direction": ok_rev_edges,
                "reverse_link_feature_direction": ok_rev_attr,
                "ecc_edge_feature_info": info1["edge_feature_info"]}
    _check(checks, "homogeneous_graph_reference_offsets_IJ_ECC_features", graph_checks)

    def graph_isolation():
        ds = data.train().dataset; out = {}; ok = True
        b0, _ = data_mod.R2Data.batch(ds, [0], device=device)
        b1, _ = data_mod.R2Data.batch(ds, [1], device=device)
        b01, _ = data_mod.R2Data.batch(ds, [0, 1], device=device)
        b10, _ = data_mod.R2Data.batch(ds, [1, 0], device=device)
        balt = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
        balt["mesh_node"].x[balt["mesh_node"].batch == 1, 3:9] += 0.25
        n_m, n_b = ds.n_nodes, ds.n_beams
        for model in cfg_mod.MODELS:
            torch.manual_seed(123)
            m = cfg_mod.build_model(model, cfg_mod.resolve(master, model, "C1")).to(device); m.eval()
            with torch.no_grad():
                o0 = m(b0); o01 = m(b01); o10 = m(b10); oalt = m(balt)
            d0 = max(float((o0[0] - o01[0][:n_m]).abs().max()), float((o0[1] - o01[1][:n_b]).abs().max()))
            ds_ = max(float((o0[0] - o10[0][n_m:2*n_m]).abs().max()), float((o0[1] - o10[1][n_b:2*n_b]).abs().max()))
            da = max(float((o01[0][:n_m] - oalt[0][:n_m]).abs().max()), float((o01[1][:n_b] - oalt[1][:n_b]).abs().max()))
            d1 = max(float((o01[0][n_m:] - oalt[0][n_m:]).abs().max()), float((o01[1][n_b:] - oalt[1][n_b:]).abs().max()))
            good = max(d0, ds_, da) < 1e-5 and d1 > 1e-7
            out[model] = {"ok": good, "single_pair": d0, "swapped": ds_, "other_load_first": da, "other_changed": d1}
            ok = ok and good; del m
            if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": ok, "models": out}
    _check(checks, "six_model_cross_graph_isolation", graph_isolation)

    def mechanism_small():
        g = _synthetic_batch()
        out = {}
        # ECC edge perturbation response & full matrix direction
        r = cfg_mod.resolve(master, "ecc_mpnn", "C1"); m = cfg_mod.build_model("ecc_mpnn", r); m.eval()
        info = graph_mod.convert_batch(g, True)
        h = m.tokenizer(info)
        blk = m.blocks[0]
        ea = info["edge_attr"].clone(); ei = info["edge_index"]
        with torch.no_grad():
            y1 = blk(h, ei, ea)
            ea2 = ea.clone(); ea2[0, :3] = -ea2[0, :3]
            y2 = blk(h, ei, ea2)
            mats = blk.edge_net(ea)
        response = float((y1 - y2).abs().max())
        mat_ok = tuple(mats.shape) == (ea.shape[0], r["ecc_inner"] ** 2)
        # checkpointed vs non-checkpointed gradients on small synthetic batch
        torch.manual_seed(9)
        mc = cfg_mod.build_model("ecc_mpnn", r); mc.train()
        x = mc(g); loss = sum(t.pow(2).mean() for t in x); loss.backward()
        grads_cp = {n: p.grad.detach().clone() for n, p in mc.named_parameters() if p.grad is not None}
        torch.manual_seed(9)
        mn = cfg_mod.build_model("ecc_mpnn", r); mn.train(); mn.gradient_checkpointing = False
        x2 = mn(g); loss2 = sum(t.pow(2).mean() for t in x2); loss2.backward()
        gdiff = 0.0
        for n, p in mn.named_parameters():
            if p.grad is not None and n in grads_cp:
                gdiff = max(gdiff, float((p.grad - grads_cp[n]).abs().max()))
        # GAT vs GATv2 different outputs on same asymmetric small graph
        torch.manual_seed(4)
        mg1 = cfg_mod.build_model("gat", cfg_mod.resolve(master, "gat", "C1")).eval()
        mg2 = cfg_mod.build_model("gatv2", cfg_mod.resolve(master, "gatv2", "C1")).eval()
        with torch.no_grad():
            o1 = mg1(g); o2 = mg2(g)
        out = {"response": response, "matrix_shape": list(mats.shape), "matrix_ok": mat_ok,
               "checkpoint_grad_diff": gdiff,
               "gat_gatv2_diff": float((o1[0] - o2[0]).abs().max())}
        ok = response > 1e-7 and mat_ok and gdiff < 1e-5 and out["gat_gatv2_diff"] > 1e-7
        return {"ok": ok, **out}
    _check(checks, "small_asymmetric_graph_core_mechanisms", mechanism_small)

    def train_steps():
        res = {}; ok = True
        for model in cfg_mod.MODELS:
            for cid in cfg_mod.CONFIG_IDS:
                r = cfg_mod.resolve(master, model, cid)
                torch.manual_seed(1)
                if device.startswith("cuda"):
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                m = cfg_mod.build_model(model, r).to(device); m.train()
                opt = torch.optim.Adam(m.parameters(), lr=float(r["lr"]), weight_decay=1e-5)
                batch = data_mod.R2Data.batch(data.train().dataset, [0], device=device)[0]
                t0 = time.time()
                pd, pf = m(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                gfin = bool(grads) and all(torch.isfinite(g).all() for g in grads)
                gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0))
                opt.step()
                if device.startswith("cuda"): torch.cuda.synchronize()
                dt = time.time() - t0
                peak = torch.cuda.max_memory_allocated() / 1024 ** 2 if device.startswith("cuda") else None
                finite = bool(torch.isfinite(pd).all() and torch.isfinite(pf).all()
                              and torch.isfinite(loss).all() and math.isfinite(gn))
                res[f"{model}/{cid}"] = {"params": cfg_mod.parameter_count(m),
                    "params_stats": cfg_mod.parameter_stats(m),
                    "loss": float(loss.detach()), "grad_finite": gfin, "finite": finite,
                    "grad_norm": gn, "forward_backward_sec": round(dt, 4),
                    "peak_memory_mb": round(peak, 1) if peak else None,
                    "micro_batch_size": r["micro_batch_size"], "device": str(device)}
                ok = ok and finite and gfin
                del m, batch, opt
                if device.startswith("cuda"): torch.cuda.empty_cache()
        return {"ok": ok, "configs": res}
    _check(checks, "all_24_config_small_training_steps", train_steps)

    def sync_check():
        rc = verify_sync.main(["--json-out", str(SMOKE / "sync_verify.json")])
        res = paths.read_json(SMOKE / "sync_verify.json")
        man = paths.read_json(paths.MODEL_ROOT / "remote_jobs/r2_round4/sync_manifest.json")
        entries = {x["path"]: x for x in man["git_code"]["files"]}
        rel = "remote_jobs/r2_round4/tasks/r2_search_gcn_C1_s20261117.json"
        item = entries[rel]; tmp = Path(tempfile.mkdtemp(prefix="r4_sync_"))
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
    return checks

def train_section(master, data, device):
    checks = {}; out_root = SMOKE / "training"
    if out_root.exists(): shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    runs = {}
    for model in cfg_mod.MODELS:
        rc, out, err = _run(["src.r2_round4.train_model", "--smoke", "--model", model,
            "--config-id", "C1", "--seed", "20261117", "--epochs", "2",
            "--max-train-samples", "32", "--max-train-batches", "2",
            "--max-val-samples", "2", "--device", str(device), "--out-root", str(out_root)], env=env)
        rd = out_root / "smoke" / f"{model}_C1_s20261117"
        man = paths.read_json(rd / "run_manifest.json") if (rd / "run_manifest.json").is_file() else {}
        runs[model] = {"rc": rc, "status": man.get("status"), "reload_ok": man.get("reload_ok"),
                       "eval_selection": man.get("eval_selection"), "stdout": out[-250:], "stderr": err[-250:]}
    checks["smoke_training_six_models"] = {"ok": all(v["rc"] == 0 and v["status"] == "COMPLETE" and v["reload_ok"] for v in runs.values()), "runs": runs}
    full = {}
    for model in cfg_mod.MODELS:
        try: full[model] = _full_validation(model, master, data, out_root / "smoke" / f"{model}_C1_s20261117", device, f"{model}_C1")
        except Exception as exc: full[model] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    checks["full_1177_validation_six_models"] = {"ok": all(v.get("ok") for v in full.values()), "models": full}
    reloads = {}
    for model in cfg_mod.MODELS:
        jp = SMOKE / "reload" / f"{model}_C1.json"; jp.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = _run(["src.r2_round4.reload_check", "--run-dir", str(out_root / "smoke" / f"{model}_C1_s20261117"),
                             "--device", "both", "--json-out", str(jp)], env=env)
        rec = paths.read_json(jp) if jp.is_file() else {}
        reloads[model] = {"rc": rc, "overall_passed": rec.get("overall_passed"),
                          "devices": {k: v.get("passed") for k, v in rec.get("devices", {}).items()}, "stderr": err[-250:]}
    checks["new_process_reload_six_models"] = {"ok": all(v["rc"] == 0 and v["overall_passed"] for v in reloads.values()), "models": reloads}

    def det_same_best():
        out = {}; ok = True
        for model in cfg_mod.MODELS:
            rd = out_root / "smoke" / f"{model}_C1_s20261117"
            resolved = cfg_mod.resolve(master, model, "C1"); vd = data.val_slices()["val_design"].dataset
            batch_cpu = data_mod.R2Data.batch(vd, [0], device="cpu")[0]
            m1 = cfg_mod.build_model(model, resolved); m2 = cfg_mod.build_model(model, resolved)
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
    _check(checks, "deterministic_eval_six_models_same_best", det_same_best)
    return checks

def resume_section(master, data, device):
    checks = {}; out_root = SMOKE / "resume"
    if out_root.exists(): shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    run_dir = out_root / "smoke" / "gcn_C1_s20261117"
    base = ["src.r2_round4.train_model", "--smoke", "--model", "gcn", "--config-id", "C1",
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
    ok = (rc == 0 and man.get("status") == "COMPLETE" and epochs == list(range(20))
          and after_kill.get("status") != "COMPLETE" and len(recdirs) <= 2
          and isinstance(ck.get("optimizer_state"), dict) and "rng" in ck)
    checks["real_kill_resume_20_epochs"] = {"ok": ok, "killed_at": killed, "after_kill_status": after_kill.get("status"),
        "rc": rc, "status": man.get("status"), "epochs": epochs, "best_epoch": man.get("best_epoch"),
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
        rn = _expect_reject(lambda: reload_check.check_run_checkpoint(cd, master, "gcn", "C1", data, devices=("cpu",)))
        return {"ok": rr["ok"] and rn["ok"], "live_lock": rr, "nonfinite_ckpt": rn}
    _check(checks, "live_lock_and_nonfinite_checkpoint_rejected", lock_and_nonfinite)

    def missing_conflict():
        rc_m, out_m, err_m = _run(["src.r2_round4.train_model", "--smoke", "--model", "gcn", "--config-id", "C1",
            "--seed", "20261117", "--epochs", "1", "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device), "--task-file", str(SMOKE / "missing_task.json"),
            "--out-root", str(SMOKE / "m_task")], env=env)
        cd = SMOKE / "conflict"; shutil.rmtree(cd, ignore_errors=True); cd.mkdir(parents=True); (cd / "keep.txt").write_text("x")
        rc_c, _, _ = _run(["src.r2_round4.train_model", "--smoke", "--model", "gcn", "--config-id", "C1",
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
                               f"r2_search_{model}_{cid}_s20261117", scores[cid],
                               real_state_path=real_ck[model] if cid == "C1" else None,
                               data=data, expected=expected)

    def selection():
        out = {}
        for model in cfg_mod.MODELS:
            rec = select.select_model(master, model, runs, allow_fixture=True)
            paths.write_json_atomic(sel_dir / f"{model}.json", rec)
            bad = select.select_model(master, model, runs, allow_fixture=False)
            out[model] = {"ok": rec["status"] == "FROZEN" and rec["selected_config_id"] == "C1"
                          and rec["fixture"] and bad["status"] == "INCOMPLETE",
                          "selected": rec.get("selected_config_id"), "status": rec["status"],
                          "formal_reject": bad["status"] == "INCOMPLETE"}
        return {"ok": all(v["ok"] for v in out.values()), "models": out}
    _check(checks, "fixture_six_selection_and_formal_rejection", selection)

    def seed_tasks():
        rc = make_seed_tasks.main(["--selection-dir", str(sel_dir), "--runs-root", str(runs),
                                   "--out-dir", str(remote), "--batch", "round4_fixture_seed", "--allow-fixture"])
        bp = remote / "batch_round4_fixture_seed.json"; batch = paths.read_json(bp) if bp.is_file() else {}
        for model in cfg_mod.MODELS:
            for seed in paths.SEED_SEEDS:
                _write_fixture_run(runs, master, model, "C1", seed, "seed",
                                   f"r2_seed_{model}_C1_s{seed}", 0.62,
                                   real_state_path=real_ck[model], data=data, expected=expected)
        nofix = _expect_reject(lambda: make_seed_tasks.main(["--selection-dir", str(sel_dir),
            "--runs-root", str(runs), "--out-dir", str(FIXTURE / "remote_nofix"), "--batch", "bad"]))
        tasks = batch.get("tasks", [])
        return {"ok": rc == 0 and len(tasks) == 12 and all(t["config_id"] == "C1" for t in tasks) and nofix["ok"],
                "n_tasks": len(tasks), "nofix_rejected": nofix}
    _check(checks, "fixture_seed_tasks_12_and_formal_rejection", seed_tasks)

    def packaging():
        out = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round4.package_results", "--runs-root", str(runs), "--out", str(out),
                           "--mode", "full", "--selection-dir", str(sel_dir), "--allow-fixture"])
        exp_p = Path(str(out) + ".expected.json")
        exp = paths.read_json(exp_p) if exp_p.is_file() else None
        ver = verify_package.verify_tar(out, exp) if out.is_file() else {"status": "MISSING"}
        man = None
        if out.is_file():
            with tarfile.open(out, "r:gz") as tf:
                man = json.loads(tf.extractfile("PACKAGE_MANIFEST.json").read().decode())
        good = (rc == 0 and ver["status"] == "PASS" and exp and exp.get("fixture") is True
                and man is not None and len(man.get("runs", [])) == 36
                and paths.sha256_file(out) == paths.sha256_file(out))
        formal_rej = _expect_reject(lambda: package_results.build(runs, "full", sel_dir, allow_fixture=False))
        bad_exp = dict(exp or {}); bad_exp["fixture"] = False
        wrong_fix = verify_package.verify_tar(out, bad_exp)["status"] if out.is_file() else "MISSING"
        tmp = FIXTURE / "missing_selection.tar.gz"
        with tarfile.open(out, "r:gz") as tf:
            files = {m.name: tf.extractfile(m).read() for m in tf if m.isfile()}
        pm = json.loads(files.pop("PACKAGE_MANIFEST.json").decode())
        drop = "selection/gcn.json"; files.pop(drop, None)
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
        return {"ok": good and formal_rej["ok"] and wrong_fix == "FAIL" and missing_rej == "FAIL" and hash_rej == "FAIL",
                "rc": rc, "stdout": so[-250:], "stderr": se[-250:], "verify": ver.get("status"),
                "n_runs": len(man.get("runs", [])) if man else 0, "formal_build_rejected": formal_rej,
                "wrong_fixture_expected": wrong_fix, "missing_selection": missing_rej, "bad_hash": hash_rej}
    _check(checks, "fixture_36_run_package_offline_and_tamper", packaging)

    def benchmark():
        out = {}; total_ev = 0; ok = True
        for model in cfg_mod.MODELS:
            bout = FIXTURE / f"benchmark_{model}.json"
            benv = _gpu_env() if str(device).startswith("cuda") else _env()
            rc, so, se = _run(["src.r2_round4.benchmark_eval", "--model", model,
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
        closed = _expect_reject(lambda: benchmark_eval.main(["--model", "gcn", "--selection", str(sel_dir / "gcn.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "closed.json")]))
        noack = _expect_reject(lambda: benchmark_eval.main(["--model", "gcn", "--selection", str(sel_dir / "gcn.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "noack.json"), "--execute-benchmark", "--device", str(device)]))
        return {"ok": ok and total_ev == 54 and closed["ok"] and noack["ok"], "models": out,
                "total_evidence": total_ev, "closed_default": closed, "ack_required": noack}
    _check(checks, "fixture_benchmark_18x3_val_substitute", benchmark)

    def diagnostic_fixture():
        out_dir = FIXTURE / "diagnostic"
        pkg = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round4.diagnostic", "--selection-dir", str(sel_dir),
                           "--runs-root", str(runs), "--out-dir", str(out_dir), "--device", "cpu",
                           "--allow-fixture", "--max-samples", "8", "--train-package", str(pkg),
                           "--json-out", str(FIXTURE / "diagnostic_run.json")])
        res = paths.read_json(FIXTURE / "diagnostic_run.json") if (FIXTURE / "diagnostic_run.json").is_file() else {}
        inst = res.get("instances", [])
        ok = (rc == 0 and res.get("result") == "PASS" and len(inst) == 18
              and all(i.get("status") == "COMPLETE" and i.get("fixture") is True
                      and i.get("n_samples") == 8 and i.get("roles") == ["train"]
                      and i.get("state_unchanged") is True and i.get("grad_disabled") is True
                      and i["train_overall"]["recompute_abs_diff"] < 1e-9
                      and set(i["differences_train_minus_val"]) == set(paths.VAL_ROLES) | {"val_total"}
                      for i in inst))
        # Existing completed output validated without overwrite
        before = {p.name: _sha(p) for p in out_dir.glob("*.json")}
        rc2, _, _ = _run(["src.r2_round4.diagnostic", "--selection-dir", str(sel_dir),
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
        src_run = runs / "r2_search_gcn_C1_s20261117"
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
                rc_t, so_t, se_t = _run(["src.r2_round4.diagnostic", "--selection-dir", str(sel_dir),
                    "--runs-root", str(runs), "--out-dir", str(out_dir), "--device", "cpu",
                    "--allow-fixture", "--max-samples", "8", "--train-package", str(pkg)], timeout=180)
                tamper_ok = rc_t != 0
            finally:
                ev.write_bytes(evb); paths.write_json_atomic(jp, jold)
        neg["tamper_evidence"] = {"ok": tamper_ok}
        return {"ok": ok and unchanged and all((v.get("ok") if isinstance(v, dict) else v) for v in neg.values()) and rc2 == 0,
                "rc": rc, "stdout": so[-250:], "stderr": se[-250:], "n_instances": len(inst),
                "existing_unchanged": unchanged, "negatives": {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in neg.items()}}
    _check(checks, "fixture_diagnostic_18_instances_and_negatives", diagnostic_fixture)
    return checks

def preflight_section(master, data, device):
    checks = {}
    out_root = SMOKE / "preflight"; out_root.mkdir(parents=True, exist_ok=True)
    receipt = out_root / "preflight_server_local.json"
    if not torch.cuda.is_available(): return {"preflight": {"ok": False, "error": "no local CUDA GPU"}}
    env = _gpu_env()
    env["R2_LOCAL_LIMITED_RESOURCE"] = "1"
    rc, out, err = _run(["src.r2_round4.preflight", "--server", "--processed-root", str(paths.PROCESSED),
        "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round4/tasks"),
        "--batch", str(MODEL_ROOT / "remote_jobs/r2_round4/batch_search.json"),
        "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round4/sync_manifest.json"),
        "--json-out", str(receipt), "--replace"], env=env, timeout=1800)
    rec = paths.read_json(receipt) if receipt.is_file() else {}
    checks["server_mode_local_preflight"] = {"ok": rc == 0 and rec.get("result") == "PASS", "rc": rc,
        "failed": [k for k, v in rec.get("checks", {}).items() if not v.get("ok")],
        "stdout": out[-300:], "stderr": err[-300:]}

    def receipt_negatives():
        from types import SimpleNamespace
        from unittest.mock import patch
        bs = str(MODEL_ROOT / "remote_jobs/r2_round4/batch_search.json")
        td = str(MODEL_ROOT / "remote_jobs/r2_round4/tasks")
        syncp = str(MODEL_ROOT / "remote_jobs/r2_round4/sync_manifest.json")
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
        cases["partial_helper"] = _expect_reject(lambda: preflight._validate_tasks(master, Path(td), dump("partial2.json", pb)), "24")
        # fake single seed task/selection
        t0 = copy.deepcopy(b["tasks"][0]); sel_dir = tmp / "fake_sel"; sel_dir.mkdir(exist_ok=True)
        sp = sel_dir / f"{t0['model']}.json"; paths.write_json_atomic(sp, {"status": "FROZEN", "selected_config_id": t0["config_id"]})
        st = copy.deepcopy(t0); st.update({"stage": "seed", "seed": 20261118, "batch_id": "fake_seed",
            "task_id": f"r2_seed_{t0['model']}_{t0['config_id']}_s20261118", "depends_on_selection_sha256": _sha(sp)})
        sb = dump("fake_seed.json", {"stage": "seed", "batch_id": "fake_seed", "tasks": [st]})
        stp = dump("fake_task.json", st)
        cases["seed_search_both"] = val(rec, batch=bs, task_file=stp, selection_dir=str(sel_dir), runs_root=str(FIXTURE / "runs"))
        cases["seed_seed_both"] = val(rec, batch=sb, origin=sb, task_file=stp, selection_dir=str(sel_dir), runs_root=str(FIXTURE / "runs"))
        cases["single_seed_fake_sel"] = val(rec, batch=sb, origin=bs, task_file=stp, selection_dir=str(sel_dir), runs_root=str(FIXTURE / "runs"))
        bad_task = copy.deepcopy(b["tasks"][0]); bad_task.pop("task_id", None)
        cases["missing_identity"] = val(rec, task_file=dump("bad_task.json", bad_task))
        ok = (cases["control"]["result"] == "PASS" and cases["partial_helper"]["ok"]
              and all(cases[k]["result"] == "FAIL" for k in cases if k not in ("control", "partial_helper")))
        return {"ok": ok, "cases": {k: (v.get("result") if isinstance(v, dict) and "result" in v else v.get("ok") if isinstance(v, dict) else v) for k, v in cases.items()}}
    _check(checks, "receipt_detail_role_selection_identity_negatives", receipt_negatives)

    def launcher_dry():
        env2 = dict(env)
        p = subprocess.run([sys.executable, "server_ops/r2_round4/launch_wave.py",
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round4/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round4/tasks"),
            "--runs-root", str(SMOKE / "launcher_dry"), "--preflight-receipt", str(receipt), "--dry-run"],
            cwd=str(MODEL_ROOT), env=env2, capture_output=True, text=True, encoding="utf-8", errors="replace")
        txt = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        obj = json.loads(txt) if txt.startswith("{") else {}
        ni = sum(len(v) for v in obj.get("initial_wave", {}).values()); nq = sum(len(v) for v in obj.get("queued_after_first", {}).values())
        return {"ok": p.returncode == 0 and ni == 7 and nq == 17, "rc": p.returncode, "initial": ni, "queued": nq, "stderr": p.stderr[-250:]}
    _check(checks, "launcher_first_wave_7_queued_17_dry", launcher_dry)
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
        d = {"schema": "r2-round4-local-acceptance-v1", "section": sec, "result": "PASS" if sections[sec]["ok"] else "FAIL",
             "device": device, "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "code_identity_sha256": paths.code_identity_sha(), "frozen": paths.check_frozen_identities(),
             "checks": ch, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if sec != "all":
            out = Path(args.out) if args.out else (paths.ROUND4_OUT / "acceptance" / f"{args.section}.json")
            if args.section == "all":
                continue
            paths.write_json_atomic(out, d); res.append(d)
    if args.section == "all":
        ok = all(v["ok"] for v in allc.values())
        d = {"schema": "r2-round4-local-acceptance-v1", "section": "all", "result": "PASS" if ok else "FAIL",
             "device": device, "python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
             "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
             "code_identity_sha256": paths.code_identity_sha(), "frozen": paths.check_frozen_identities(),
             "sections": sections, "checks": allc, "elapsed_sec": round(time.time()-t0,2),
             "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        out = Path(args.out) if args.out else (paths.ROUND4_OUT / "acceptance" / "acceptance.json")
        paths.write_json_atomic(out, d)
        print(json.dumps({"result": d["result"], "n_checks": len(allc), "failed": [k for k, v in allc.items() if not v.get("ok")], "out": str(out)}, ensure_ascii=False))
        return 0 if ok else 2
    ok = all(v.get("ok") for v in allc.values())
    print(json.dumps({"result": "PASS" if ok else "FAIL", "section": args.section, "n_checks": len(allc), "failed": [k for k, v in allc.items() if not v.get("ok")], "out": str(out)}, ensure_ascii=False))
    return 0 if ok else 2
if __name__ == "__main__": raise SystemExit(main())
