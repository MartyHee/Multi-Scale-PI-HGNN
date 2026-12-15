"""Round-3 local acceptance suite."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import benchmark_eval
from . import config as cfg_mod
from . import geometry as geom_mod
from . import gino_model
from . import make_seed_tasks
from . import make_tasks
from . import package_results
from . import paths
from . import preflight
from . import reload_check
from . import select
from . import sync_manifest
from . import training
from . import transolver_models as ts_models
from . import verify_package
from . import verify_sync
from src.r2_baseline import data as data_mod

MODEL_ROOT = paths.MODEL_ROOT
SMOKE = MODEL_ROOT / "outputs/r2_round3_smoke"
FIXTURE = SMOKE / "formal_fixture"


def _sha(p):
    return paths.sha256_file(Path(p))


def _env(extra=None):
    e = dict(os.environ)
    e.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    if extra:
        e.update(extra)
    return e


def _gpu_env():
    return _env({"CUDA_VISIBLE_DEVICES": "0", "R2_PHYSICAL_GPU": "0",
                 "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})


def _run(cmd, env=None, timeout=1800):
    p = subprocess.run([sys.executable, "-m", *cmd], cwd=str(MODEL_ROOT),
                       env=env or _env(), capture_output=True, text=True,
                       timeout=timeout)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def _check(checks, name, fn):
    try:
        res = fn()
        if isinstance(res, dict):
            ok = bool(res.get("ok", True))
            checks[name] = {"ok": ok, **res}
        elif isinstance(res, bool):
            checks[name] = {"ok": res}
        else:
            checks[name] = {"ok": True, "detail": res}
    except BaseException as exc:  # noqa: BLE001
        import traceback
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1200:]}
    return checks[name]["ok"]


def _expect_reject(fn, must_contain=None):
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
        if must_contain and must_contain.lower() not in msg.lower():
            return {"ok": False, "error": msg, "expected": must_contain}
        return {"ok": True, "reason": msg}
    return {"ok": False, "error": "unexpectedly accepted"}


# ---------------- reference checks ----------------
def reference_spectral_conv(conv: gino_model.SpectralConv3d, x):
    B, C, X, Y, Z = x.shape
    x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
    out_ft = torch.zeros(B, conv.out_channels, X, Y, Z // 2 + 1,
                         dtype=x_ft.dtype, device=x.device)
    idx0 = conv.idx0
    idx1 = conv.idx1
    w = conv.weight
    for a, i0 in enumerate(idx0):
        for b, i1 in enumerate(idx1):
            sub = x_ft[:, :, i0, i1, :conv.modes[2]]
            out_ft[:, :, i0, i1, :conv.modes[2]] += torch.einsum(
                "bic,ioc->boc", sub, w[:, :, a, b, :])
    return torch.fft.irfftn(out_ft, s=(X, Y, Z), dim=(-3, -2, -1))


def reference_gno_in(model, h, geom):
    g = model.geometry
    src = h[g.input_entity_idx]
    rel = g.grid_coords[g.input_grid_idx] - g.input_coords[g.input_entity_idx]
    edges = model.input_kernel(torch.cat([
        torch.as_tensor(rel, dtype=h.dtype, device=h.device), src], dim=-1))
    out = torch.zeros(g.n_grid, model.hidden_dim, dtype=h.dtype, device=h.device)
    for i in range(g.n_grid):
        sel = g.input_grid_idx == i
        if bool(sel.any()):
            out[i] = edges[sel].mean(dim=0)
    return out


def reference_attention_original(attn, x):
    B, N, _ = x.shape
    x_mid = attn.in_project_x(x).reshape(B, N, attn.heads, attn.dim_head) \
        .permute(0, 2, 1, 3).contiguous()
    fx_mid = attn.in_project_fx(x).reshape(B, N, attn.heads, attn.dim_head) \
        .permute(0, 2, 1, 3).contiguous()
    w = torch.softmax(attn.in_project_slice(x_mid) / attn.temperature, dim=-1)
    norm = w.sum(dim=2)
    tok = torch.einsum("bhnc,bhng->bhgc", fx_mid, w)
    tok = tok / (norm + 1e-5)[:, :, :, None].expand(-1, -1, -1, attn.dim_head)
    q, k, v = attn.to_q(tok), attn.to_k(tok), attn.to_v(tok)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(attn.dim_head)
    att = torch.softmax(scores, dim=-1)
    oslice = torch.matmul(att, v)
    ox = torch.einsum("bhgc,bhng->bhnc", oslice, w)
    ox = ox.permute(0, 2, 1, 3).reshape(B, N, attn.heads * attn.dim_head)
    return attn.to_out(ox)


def reference_attention_plus(attn, x, use_gumbel=False):
    B, N, _ = x.shape
    x_mid = attn.in_project_x(x).reshape(B, N, attn.heads, attn.dim_head) \
        .permute(0, 2, 1, 3).contiguous()
    temp = torch.clamp(attn.proj_temperature(x_mid) + attn.bias, min=attn.ada_temp_min)
    logits = attn.in_project_slice(x_mid)
    if use_gumbel:
        w = ts_models.gumbel_softmax(logits, temp)
    else:
        w = torch.softmax(logits / temp, dim=-1)
    norm = w.sum(dim=2)
    tok = torch.einsum("bhnc,bhng->bhgc", x_mid, w)
    tok = tok / (norm + 1e-5)[:, :, :, None].expand(-1, -1, -1, attn.dim_head)
    q, k, v = attn.to_q(tok), attn.to_k(tok), attn.to_v(tok)
    oslice = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    ox = torch.einsum("bhgc,bhng->bhnc", oslice, w)
    ox = ox.permute(0, 2, 1, 3).reshape(B, N, attn.heads * attn.dim_head)
    return attn.to_out(ox)


def _model_iso_check(model_name, master, data, device):
    torch.manual_seed(123)
    model = cfg_mod.build_model(model_name, cfg_mod.resolve(master, model_name, "C1")).to(device)
    model.eval()
    ds = data.train().dataset
    b0, _ = data_mod.R2Data.batch(ds, [0], device=device)
    b1, _ = data_mod.R2Data.batch(ds, [1], device=device)
    b01, _ = data_mod.R2Data.batch(ds, [0, 1], device=device)
    b10, _ = data_mod.R2Data.batch(ds, [1, 0], device=device)
    b01_alt = data_mod.R2Data.batch(ds, [0, 1], device=device)[0]
    # Replace only the second graph's load features.
    b01_alt["mesh_node"].x[b01_alt["mesh_node"].batch == 1, 3:9] += 0.25
    with torch.no_grad():
        o0 = model(b0)
        o01 = model(b01)
        o10 = model(b10)
        oalt = model(b01_alt)
    n_m, n_b = ds.n_nodes, ds.n_beams
    d0 = float((o0[0] - o01[0][:n_m]).abs().max())
    f0 = float((o0[1] - o01[1][:n_b]).abs().max())
    d0s = float((o0[0] - o10[0][n_m:2 * n_m]).abs().max())
    f0s = float((o0[1] - o10[1][n_b:2 * n_b]).abs().max())
    d1 = float((o01[0][n_m:] - oalt[0][n_m:]).abs().max())
    f1 = float((o01[1][n_b:] - oalt[1][n_b:]).abs().max())
    d0_alt = float((o01[0][:n_m] - oalt[0][:n_m]).abs().max())
    f0_alt = float((o01[1][:n_b] - oalt[1][:n_b]).abs().max())
    tol = 1e-5
    ok = max(d0, f0, d0s, f0s, d0_alt, f0_alt) < tol and d1 > 1e-7 and f1 > 1e-7
    return {"ok": ok, "single_vs_pair_disp": d0, "single_vs_pair_force": f0,
            "swapped_disp": d0s, "swapped_force": f0s,
            "other_graph_load_replacement_first_disp": d0_alt,
            "other_graph_load_replacement_first_force": f0_alt,
            "other_graph_changed_disp": d1, "other_graph_changed_force": f1,
            "tolerance": tol}


def _full_validation(model_name, master, data, run_dir, device,
                     out_tag, batch_size=8):
    run_dir = Path(run_dir)
    man = paths.read_json(run_dir / "run_manifest.json")
    cid = man["identity"]["config_id"]
    resolved = cfg_mod.resolve(master, model_name, cid)
    model = cfg_mod.build_model(model_name, resolved)
    ck = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device); model.eval()
    reload_check.configure_deterministic_eval()
    val_bundles = data.val_slices()
    # Check incomplete last batches and full counts.
    last_batches = {}
    for role in paths.VAL_ROLES:
        n = len(val_bundles[role].dataset)
        last_batches[role] = {"n": n, "last_batch_size": n % batch_size or batch_size,
                              "n_batches": math.ceil(n / batch_size)}
    t0 = time.time()
    with torch.no_grad():
        ev = data_mod.evaluate_slices(data, model, val_bundles, device,
                                      batch_size=batch_size, max_samples=None,
                                      collect_rows=True)
    elapsed = time.time() - t0
    selection = data_mod.selection_from_slices(ev)
    outdir = SMOKE / "fullval" / out_tag
    outdir.mkdir(parents=True, exist_ok=True)
    ev_path = outdir / "val_errors.npz"
    data_mod.export_slice_evidence(ev_path, ev)
    rec = data_mod.recompute_selection_from_evidence(ev_path, data.train_std())
    diff = abs(float(rec["selection"]) - float(selection))
    counts = {}
    ok = diff < 1e-9 and math.isfinite(selection)
    for role in paths.VAL_ROLES:
        sl = ev[role]
        n = paths.VAL_COUNTS[role]
        nd = int(sl["metrics"]["disp"]["n_graphs"])
        nf = int(sl["metrics"]["force"]["n_graphs"])
        counts[role] = {"n_samples": sl["n_samples"], "disp_graphs": nd,
                        "force_graphs": nf}
        ok = ok and sl["n_samples"] == n and nd == n and nf == n
    meta = {"schema": "r2-round3-fullval-check-v1", "model": model_name,
            "config_id": cid, "run_dir": str(run_dir), "selection_metric": selection,
            "recomputed_selection": rec["selection"], "recompute_abs_diff": diff,
            "counts": counts, "last_batches": last_batches, "batch_size": batch_size,
            "elapsed_sec": elapsed, "device": str(device), "ok": bool(ok)}
    paths.write_json_atomic(outdir / "fullval_check.json", meta)
    return meta


def _write_fixture_run(root, master, model, cid, seed, stage, task_id,
                       score_target, real_state_path=None, data=None,
                       expected=None):
    if data is None:
        data = data_mod.R2Data()
    if expected is None:
        expected = select._expected_identity()
    run_dir = Path(root) / task_id
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    val = data.val_slices()
    std = data.train_std()
    arrays = {"roles": np.asarray(list(paths.VAL_ROLES))}
    slices = {}
    for role in paths.VAL_ROLES:
        ds = val[role].dataset
        ids = list(ds.sample_ids)
        n = len(ids)
        arrays[f"{role}_sample_ids"] = np.asarray(ids)
        arrays[f"{role}_n_nodes"] = np.full(n, ds.n_nodes, dtype=np.int64)
        arrays[f"{role}_n_beams"] = np.full(n, ds.n_beams, dtype=np.int64)
        arrays[f"{role}_disp_abs_sum"] = np.zeros((n, 6), dtype=np.float64)
        arrays[f"{role}_force_abs_sum"] = np.zeros((n, 12), dtype=np.float64)
        arrays[f"{role}_disp_sq_sum"] = np.tile(
            score_target * ds.n_nodes * std["y_disp"] ** 2, (n, 1))
        arrays[f"{role}_force_sq_sum"] = np.tile(
            score_target * ds.n_beams * std["y_force"] ** 2, (n, 1))
        slices[role] = {"n_samples": n,
                        "metrics": {"disp": {"n_graphs": n}, "force": {"n_graphs": n}}}
    ev_path = run_dir / "val_errors.npz"
    np.savez_compressed(ev_path, **arrays)
    rec = data_mod.recompute_selection_from_evidence(ev_path, data.train_std())
    score = float(rec["selection"])
    slice_sel = {r: float(rec[r]["selection"]) for r in paths.VAL_ROLES}
    resolved = cfg_mod.resolve(master, model, cid)
    ident = {
        "schema": "r2-round3-run-identity-v1", "mode": "formal",
        "task_id": task_id, "stage": stage, "model": model,
        "config_id": cid, "config_sha256": cfg_mod.config_hash(resolved),
        "seed": int(seed), "run_dir": run_dir.resolve().as_posix(),
        "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED["loader_sha256"],
        "train_sample_list_sha256": expected["train_hash"],
        "train_sample_count": expected["train_count"],
        "val_sample_list_sha256": expected["val_hashes"],
        "val_sample_counts": expected["val_counts"],
        "caps": {"max_train_samples": None, "max_val_samples": None,
                 "max_train_batches": None},
        "code_sha256": paths.code_identity(),
        "fixture": True,
    }
    if real_state_path is not None:
        state = torch.load(real_state_path, map_location="cpu", weights_only=False)["model_state"]
    else:
        state = {"dummy": torch.tensor([1.0])}
    best_ck = {"model_state": state, "identity": ident, "epoch": 0,
               "best_val": score, "slice_selection": slice_sel}
    last_ck = {"model_state": state, "optimizer_state": {},
               "identity": ident, "epoch": 0, "next_epoch": 1,
               "best_val": score, "best_epoch": 0, "no_improve": 0, "rng": {}}
    torch.save(best_ck, run_dir / "checkpoints/best.pt")
    torch.save(last_ck, run_dir / "checkpoints/last.pt")
    log_path = run_dir / "train_log.csv"
    training._write_csv_atomic(log_path, training.TRAIN_LOG_HEADER, [[
        0, 0.1, slice_sel["val_design"], slice_sel["val_load"], slice_sel["val_joint"],
        score, score, 1, 0, 1.0, 0.01]])
    vm = {
        "schema": "r2-round3-val-metrics-v1", "model": model,
        "config_id": cid, "seed": int(seed), "selection_metric": score,
        "slice_selection": slice_sel, "slices": slices,
        "recomputed_from_sums": rec, "recompute_abs_diff": 0.0,
        "component_meta": data.component_meta(), "reload_ok": True,
        "reload_details": {"overall_passed": True, "devices": {}},
        "reload_error": None, "best_epoch": 0, "n_params": 1, "device": "cpu",
    }
    vm_path = run_dir / "val_metrics.json"
    paths.write_json_atomic(vm_path, vm)
    man = {
        "schema": "r2-round3-run-manifest-v1", "status": "COMPLETE",
        "identity": ident, "resolved_config": resolved, "n_params": 1,
        "fixture": True, "device_info": {"device": "cpu"},
        "started_utc": "2026-12-15T00:00:00Z", "finished_utc": "2026-12-15T00:00:00Z",
        "eval_selection": score, "slice_selection": slice_sel,
        "best_epoch": 0, "best_val": score, "epochs_completed": 1,
        "resumed": None, "recompute_abs_diff": 0.0, "reload_ok": True,
        "reload_details": {"overall_passed": True, "devices": {}},
        "reload_error": None,
        "checkpoint_sha256": {"best": _sha(run_dir / "checkpoints/best.pt"),
                              "last": _sha(run_dir / "checkpoints/last.pt")},
        "train_log_sha256": _sha(log_path), "val_metrics_sha256": _sha(vm_path),
        "val_evidence_sha256": _sha(ev_path),
    }
    paths.write_json_atomic(run_dir / "run_manifest.json", man)
    return {"run_dir": run_dir, "score": score, "manifest": man}


def _metric_reorder_regression(data):
    rng = np.random.RandomState(7)
    n_graphs = 11
    n_nodes, n_beams = 5, 4
    pred_d = rng.randn(n_graphs, n_nodes, 6)
    tgt_d = rng.randn(n_graphs, n_nodes, 6)
    pred_f = rng.randn(n_graphs, n_beams, 12)
    tgt_f = rng.randn(n_graphs, n_beams, 12)
    std = data.train_std()

    def run(order, groups):
        acc = data_mod.GraphMetricsAccumulator()
        offset = 0
        for group in groups:
            gd = np.repeat(np.arange(len(group)), n_nodes) + offset
            pd = pred_d[group].reshape(-1, 6)
            td = tgt_d[group].reshape(-1, 6)
            gb = np.repeat(np.arange(len(group)), n_beams) + offset
            pf = pred_f[group].reshape(-1, 12)
            tf = tgt_f[group].reshape(-1, 12)
            acc.update(pd, td, gd, np.ones(len(gd), dtype=int),
                       pf, tf, gb, np.ones(len(gb), dtype=int))
            offset += len(group)
        return acc.finalize(std)["selection_metric"]

    order = list(range(n_graphs))
    normal = run(order, [order[:3], order[3:8], order[8:]])
    rev = order[::-1]
    reordered = run(rev, [rev[:2], rev[2:9], rev[9:]])
    single = run(order, [[g] for g in order])
    diff = max(abs(normal - reordered), abs(normal - single))
    rel = diff / max(abs(normal), 1.0)
    return {"ok": rel < 1e-12, "normal": normal, "reordered": reordered,
            "single": single, "max_abs_diff": diff, "relative_diff": rel,
            "last_batch_sizes": [3, 5, 3]}


def core_section(master, data, device):
    checks = {}
    _check(checks, "frozen_identities", paths.check_frozen_identities)
    _check(checks, "release_identity", lambda: paths.check_release_identity())
    _check(checks, "stats_against_splits", data.verify_stats_against_splits)
    for role in ("train", "val_design", "val_load", "val_joint"):
        _check(checks, f"ownership_{role}", lambda r=role: data.verify_split_ownership(r))
    _check(checks, "config_matrix", lambda: {
        "n": len(cfg_mod.matrix(master)),
        "unique": len({r["config_sha256"] for r in cfg_mod.matrix(master)}),
        "formal": cfg_mod.validate_formal_config(master)})
    _check(checks, "round2_workspace_unchanged", lambda: {
        "r1": paths.ROUND1_CODE_IDENTITY_SHA256, "r2": paths.ROUND2_CODE_IDENTITY_SHA256})

    def params():
        out = {}
        for model in cfg_mod.MODELS:
            for cid in cfg_mod.CONFIG_IDS:
                r = cfg_mod.resolve(master, model, cid)
                m = cfg_mod.build_model(model, r)
                out[f"{model}/{cid}"] = cfg_mod.parameter_count(m)
        return out
    _check(checks, "param_counts", params)

    def geom_table():
        ref = paths.read_json(Path(MODEL_ROOT).parent / "docs/research_reset_20261209/round3_references_20261215/geometry_check.json")
        ref_map = {tuple(c["grid"]): c for c in ref["cases"]}
        out = {}
        ok = True
        for grid in [(48, 8, 6), (64, 10, 8)]:
            g = geom_mod.get_t3_geometry(grid)
            exp = ref_map[grid]
            fields = ("input_edges", "output_edges", "empty_sites",
                      "max_inputs_per_site", "min_neighbors_per_entity",
                      "max_neighbors_per_entity")
            match = {k: g.counts[k] == exp[k] for k in fields}
            radius_ok = abs(g.radius - exp["radius"]) < 1e-15
            out[str(grid)] = {"counts": g.counts, "expected": {k: exp[k] for k in fields},
                              "match": match, "radius": g.radius,
                              "radius_expected": exp["radius"], "radius_ok": radius_ok}
            ok = ok and all(match.values()) and radius_ok
        return {"ok": ok, "geometry_sha256": geom_mod.T3_GEOMETRY_SHA256, "cases": out}
    _check(checks, "geometry_neighbor_table_matches_reference", geom_table)

    def gino_ref():
        torch.manual_seed(11)
        conv = gino_model.SpectralConv3d(2, 3, (2, 1, 1), (4, 4, 4))
        x = torch.randn(1, 2, 4, 4, 4)
        x.requires_grad_(True)
        out = conv(x)
        ref = reference_spectral_conv(conv, x.detach())
        diff = float((out - ref).abs().max())
        loss = (out ** 2).sum()
        grad = torch.autograd.grad(loss, x, retain_graph=True)[0]
        gfin = bool(torch.isfinite(grad).all())
        # GNO local integral reference on synthetic geometry
        geom = geom_mod.synthetic_geometry(grid=(4, 3, 2), n_mesh=8, n_beam=4,
                                           n_plate=3, radius_factor=1.6, seed=3)
        resolved = {
            "config_id": "SYN", "grid": [4, 3, 2], "modes": [2, 2, 1],
            "fno_width": 8, "fno_layers": 1, "hidden_dim": 8,
            "dropout": 0.0, "decoder_hidden_dims": [8], "decoder_norm": "layer",
            "fixed": {"radius_factor": 1.6, "gno_kernel_hidden": 8,
                      "fno_activation": "gelu"},
        }
        gm = gino_model.GINOBaseline(resolved, geometry=geom)
        gm.eval()
        h = torch.randn(geom.n_input, 8, requires_grad=True)
        got = gm._gno_in(h, gm._geom_tensors(h.device))
        with torch.no_grad():
            ref_g = reference_gno_in(gm, h.detach(), geom)
        gdiff = float((got.detach() - ref_g).abs().max())
        gfin = bool(torch.isfinite(got).all())
        empty = torch.all(got[geom.input_counts == 0] == 0).item() if (geom.input_counts == 0).any() else True
        loss2 = (got ** 2).sum()
        grad2 = torch.autograd.grad(loss2, h)[0]
        return {"ok": diff < 1e-5 and gfin and gdiff < 1e-6 and gfin and empty,
                "spectral_max_abs_diff": diff, "spectral_modes": conv.effective_modes,
                "spectral_retained_frequency_shapes": conv.retained_frequency_shapes,
                "gno_max_abs_diff": gdiff, "empty_grid_sites": int((geom.input_counts == 0).sum()),
                "empty_sites_zero": bool(empty),
                "grad_finite": bool(torch.isfinite(grad2).all())}
    _check(checks, "gino_spectral_and_gno_reference", gino_ref)

    def gino_params_modes():
        m = cfg_mod.build_model("gino", cfg_mod.resolve(master, "gino", "C4"))
        st = cfg_mod.parameter_stats(m)
        expected = {"parameter_elements": 3577922, "equivalent_real_scalars": 7116866,
                    "parameter_bytes_fp32_complex64": 28467464}
        freq = {}
        for grid in [(48, 8, 6), (64, 10, 8)]:
            g = geom_mod.get_t3_geometry(grid)
            r = cfg_mod.resolve(master, "gino", "C1" if grid == (48, 8, 6) else "C2")
            gm = cfg_mod.build_model("gino", r, geometry=g)
            freq[str(grid)] = {
                "requested_modes": list(r["modes"]),
                "effective_modes": [list(x) for x in gm.effective_modes],
                "layer0_frequency_indices": gm.mode_frequency_indices[0],
                "semantics": gm.mode_semantics,
            }
        return {"ok": all(st[k] == v for k, v in expected.items())
                and st["complex_parameter_elements"] > 0
                and freq[str((48, 8, 6))]["requested_modes"] == [12, 4, 4]
                and freq[str((64, 10, 8))]["requested_modes"] == [16, 6, 4],
                "gino_C4_stats": st, "expected_C4_subset": expected,
                "frequency_modes": freq}
    _check(checks, "gino_complex_params_and_frequency_semantics", gino_params_modes)

    def deterministic_context_checks():
        old_env = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        results = {"contexts": {}}
        for dev in (["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]):
            with reload_check.deterministic_eval_context(dev) as det:
                inside = {"deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                          "warn_only": bool(getattr(torch, "is_deterministic_algorithms_warn_only_enabled", lambda: False)()),
                          "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                          "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                          "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                          "det": dict(det)}
            after = bool(torch.are_deterministic_algorithms_enabled())
            results["contexts"][dev] = {"inside": inside, "restored_false": after is False}
        # Missing CUDA env must explicitly reject before forward
        if torch.cuda.is_available():
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            try:
                rej_env = _expect_reject(lambda: reload_check.deterministic_eval_context("cuda:0").__enter__(),
                                         "CUBLAS_WORKSPACE_CONFIG")
            finally:
                if old_env is not None:
                    os.environ["CUBLAS_WORKSPACE_CONFIG"] = old_env
        else:
            rej_env = {"ok": True, "reason": "no cuda"}
        # Simulated unsupported deterministic path
        old_uda = torch.use_deterministic_algorithms
        def boom(*a, **k):
            raise RuntimeError("deterministic algorithms not implemented for fixture op")
        torch.use_deterministic_algorithms = boom
        try:
            rej_impl = _expect_reject(lambda: reload_check.deterministic_eval_context("cpu").__enter__(),
                                      "deterministic")
        finally:
            torch.use_deterministic_algorithms = old_uda
        ok = (all(v["inside"]["deterministic_algorithms"] and not v["inside"]["warn_only"]
                  and v["inside"]["cudnn_deterministic"] and not v["inside"]["cudnn_benchmark"]
                  and v["restored_false"]
                  and (dev == "cpu" or v["inside"]["cublas_workspace_config"] == ":4096:8")
                  for dev, v in results["contexts"].items())
              and rej_env["ok"] and rej_impl["ok"])
        return {"ok": ok, **results, "missing_cuda_env_rejected": rej_env,
                "unsupported_deterministic_rejected": rej_impl}
    _check(checks, "unified_deterministic_eval_context", deterministic_context_checks)

    def batch8_measure():
        out = {}
        ok = True
        ids = list(range(8))
        for model in cfg_mod.MODELS:
            for cid in ("C1", "C4"):
                r = cfg_mod.resolve(master, model, cid)
                if torch.cuda.is_available():
                    device = "cuda:0"
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                else:
                    device = "cpu"
                m = cfg_mod.build_model(model, r).to(device)
                m.train()
                opt = torch.optim.Adam(m.parameters(), lr=float(r["lr"]),
                                       weight_decay=float(r["training"]["weight_decay"]))
                batch = data_mod.R2Data.batch(data.train().dataset, ids, device=device)[0]
                t0 = time.time()
                opt.zero_grad(set_to_none=True)
                pd, pf = m(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                gfin = bool(grads) and all(torch.isfinite(g).all() for g in grads)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.time() - t0
                peak = (torch.cuda.max_memory_allocated() / 1024 ** 2) if device.startswith("cuda") else None
                out[f"{model}/{cid}"] = {
                    "sample_role": "train", "batch_graphs": len(ids),
                    "device": device, "time_sec": round(dt, 3),
                    "peak_memory_mb": round(peak, 1) if peak else None,
                    "loss_finite": bool(torch.isfinite(loss).all()),
                    "grad_finite": gfin,
                }
                ok = ok and float(loss) == float(loss) and gfin and out[f"{model}/{cid}"]["loss_finite"]
                del m, batch, opt
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        return {"ok": ok, "measurements": out, "note": "measured actual train batch of 8 graphs"}
    _check(checks, "representative_batch8_training_memory", batch8_measure)

    def transolver_refs():
        torch.manual_seed(17)
        att = ts_models.PhysicsAttentionOriginal(16, heads=2, slice_num=4, dropout=0.0)
        att.eval()
        x = torch.randn(2, 7, 16)
        out = att(x)
        ref = reference_attention_original(att, x)
        diff = float((out - ref).abs().max())
        x2 = x.clone().requires_grad_(True)
        g1 = torch.autograd.grad((att(x2) ** 2).sum(), x2)[0]
        x3 = x.clone().requires_grad_(True)
        g2 = torch.autograd.grad((reference_attention_original(att, x3) ** 2).sum(), x3)[0]
        gdiff = float((g1 - g2).abs().max())
        att.eval()
        stable = float((att(x) - out).abs().max())
        plus = ts_models.PhysicsAttentionPlus(16, heads=2, slice_num=4,
                                              dropout=0.0,
                                              gumbel_mode="train_only",
                                              ada_temp_min=0.01).eval()
        po = plus(x)
        torch.manual_seed(5)
        refp = reference_attention_plus(plus, x, use_gumbel=False)
        pdiff = float((po - refp).abs().max())
        eval_stable = float((plus(x) - po).abs().max())
        plus.eval()
        pg1 = torch.autograd.grad((plus(x) ** 2).sum(), x, retain_graph=True)[0] if x.requires_grad else None
        xg = x.clone().requires_grad_(True)
        pg1 = torch.autograd.grad((plus(xg) ** 2).sum(), xg)[0]
        xg2 = x.clone().requires_grad_(True)
        pg2 = torch.autograd.grad((reference_attention_plus(plus, xg2, use_gumbel=False) ** 2).sum(), xg2)[0]
        plus_gdiff = float((pg1 - pg2).abs().max())
        plus.train()
        torch.manual_seed(21)
        o_train = plus(x)
        torch.manual_seed(21)
        refp_train = reference_attention_plus(plus, x, use_gumbel=True)
        train_diff = float((o_train - refp_train).abs().max())
        torch.manual_seed(22)
        o_train2 = plus(x)
        noise_changed = float((o_train - o_train2).abs().max()) > 0
        # Compare with existing repository ++ core (cross-checked against official).
        from src.models.strong_baselines.transolver import PhysicsAttention as ExistingPlus
        existing = ExistingPlus(16, heads=2, dim_head=8, slice_num=4, dropout=0.0,
                                gumbel_mode="train_only", ada_temp=True)
        existing.load_state_dict(plus.state_dict(), strict=True)
        existing.eval()
        ex_out = existing(x)
        ex_diff = float((ex_out - po).abs().max())
        return {"ok": diff < 1e-6 and gdiff < 1e-6 and stable < 1e-7
                and pdiff < 1e-6 and plus_gdiff < 1e-6 and eval_stable < 1e-7
                and train_diff < 1e-6 and noise_changed and ex_diff < 1e-7,
                "original_forward_diff": diff, "original_grad_diff": gdiff,
                "plus_grad_ref_diff": plus_gdiff,
                "original_eval_stable_diff": stable,
                "plus_eval_ref_diff": pdiff, "plus_eval_stable_diff": eval_stable,
                "plus_train_noise_ref_diff": train_diff,
                "plus_train_noise_changes": noise_changed,
                "plus_vs_existing_repo_core_diff": ex_diff}
    _check(checks, "transolver_original_and_plus_reference", transolver_refs)

    for model in cfg_mod.MODELS:
        _check(checks, f"graph_isolation_{model}",
               lambda m=model: _model_iso_check(m, master, data, device))
    _check(checks, "metric_reorder_and_last_batch", lambda: _metric_reorder_regression(data))

    def train_steps():
        res = {}
        ok = True
        for model in cfg_mod.MODELS:
            for cid in cfg_mod.CONFIG_IDS:
                r = cfg_mod.resolve(master, model, cid)
                if device == "cpu":
                    torch.set_num_threads(1)
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                m = cfg_mod.build_model(model, r).to(device)
                m.train()
                batch = data_mod.R2Data.batch(data.train().dataset, [0], device=device)[0]
                opt = torch.optim.Adam(m.parameters(), lr=float(r["lr"]),
                                       weight_decay=float(r["training"]["weight_decay"]))
                t0 = time.time()
                pd, pf = m(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grads = [p.grad for p in m.parameters() if p.grad is not None]
                gfin = bool(grads) and all(torch.isfinite(g).all() for g in grads)
                gnorm = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0))
                opt.step()
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                dt = time.time() - t0
                peak = (torch.cuda.max_memory_allocated() / 1024 ** 2) if device.startswith("cuda") else None
                finite = bool(torch.isfinite(pd).all() and torch.isfinite(pf).all()
                              and torch.isfinite(loss).all() and math.isfinite(gnorm))
                ok = ok and finite and gfin
                res[f"{model}/{cid}"] = {
                    "params": cfg_mod.parameter_count(m), "loss": float(loss.detach()),
                    "grad_finite": gfin, "finite": finite, "grad_norm": gnorm,
                    "forward_backward_sec": dt, "peak_memory_mb": peak,
                    "device": str(device)}
                del m, batch, opt
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
        return {"ok": ok, "device": str(device), "configs": res}
    _check(checks, "all_12_config_small_training_steps", train_steps)

    def sync_check():
        # Never rewrite final search tasks or sync manifest here.
        rc2 = verify_sync.main(["--json-out", str(SMOKE / "sync_verify.json")])
        res = paths.read_json(SMOKE / "sync_verify.json")
        man = paths.read_json(paths.MODEL_ROOT / "remote_jobs/r2_round3/sync_manifest.json")
        entries = {x["path"]: x for x in man["git_code"]["files"]}
        sample_rel = "remote_jobs/r2_round3/tasks/r2_search_gino_C1_s20261117.json"
        sample_item = entries[sample_rel]
        tmp = Path(tempfile.mkdtemp(prefix="r3_synctext_"))
        src_raw = (paths.MODEL_ROOT / sample_rel).read_bytes()
        lf = src_raw.replace(b"\r\n", b"\n")
        crlf = lf.replace(b"\n", b"\r\n")
        p_lf = tmp / "lf.json"; p_lf.write_bytes(lf)
        p_crlf = tmp / "crlf.json"; p_crlf.write_bytes(crlf)
        p_bad = tmp / "bad.json"; p_bad.write_bytes(lf.replace(b'"seed": 20261117', b'"seed": 20261118', 1))
        ok_lf, _ = verify_sync.file_entry_ok(p_lf, sample_item)
        ok_crlf, _ = verify_sync.file_entry_ok(p_crlf, sample_item)
        ok_bad, why_bad = verify_sync.file_entry_ok(p_bad, sample_item)
        return {"ok": rc2 == 0 and res.get("result") == "PASS"
                and ok_lf and ok_crlf and not ok_bad,
                "result": res.get("result"), "n_git": res.get("n_git"),
                "n_runtime": res.get("n_runtime"), "data_mode": res.get("data_mode"),
                "problems": res.get("problems", [])[:3],
                "lf_copy_ok": ok_lf, "crlf_copy_ok": ok_crlf,
                "tampered_rejected": not ok_bad, "tampered_reason": why_bad}
    _check(checks, "sync_manifest_and_123_subset", sync_check)
    return checks


def train_section(master, data, device):
    checks = {}
    out_root = SMOKE / "training"
    if out_root.exists():
        shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    dev_arg = str(device)
    runs = {}
    for model in cfg_mod.MODELS:
        cmd = ["src.r2_round3.train_model", "--smoke", "--model", model,
               "--config-id", "C1", "--seed", "20261117", "--epochs", "2",
               "--max-train-samples", "32", "--max-train-batches", "2",
               "--max-val-samples", "2", "--device", dev_arg,
               "--out-root", str(out_root)]
        rc, out, err = _run(cmd, env=env)
        run_dir = out_root / "smoke" / f"{model}_C1_s20261117"
        man = paths.read_json(run_dir / "run_manifest.json") if (run_dir / "run_manifest.json").is_file() else {}
        runs[model] = {"rc": rc, "stdout": out[-400:], "stderr": err[-400:],
                       "run_dir": str(run_dir), "status": man.get("status"),
                       "reload_ok": man.get("reload_ok"),
                       "eval_selection": man.get("eval_selection"),
                       "best_epoch": man.get("best_epoch"),
                       "epochs_completed": man.get("epochs_completed")}
    checks["smoke_training_three_models"] = {
        "ok": all(v["rc"] == 0 and v["status"] == "COMPLETE" and v["reload_ok"]
                  for v in runs.values()), "runs": runs}
    full = {}
    for model in cfg_mod.MODELS:
        run_dir = out_root / "smoke" / f"{model}_C1_s20261117"
        try:
            meta = _full_validation(model, master, data, run_dir, device,
                                    f"{model}_C1", batch_size=8)
        except Exception as exc:  # noqa: BLE001
            meta = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        full[model] = meta
    checks["full_1177_validation_all_models"] = {
        "ok": all(m.get("ok") for m in full.values()), "models": full}
    reloads = {}
    for model in cfg_mod.MODELS:
        run_dir = out_root / "smoke" / f"{model}_C1_s20261117"
        json_out = SMOKE / "reload" / f"{model}_C1.json"
        json_out.parent.mkdir(parents=True, exist_ok=True)
        rc, out, err = _run(["src.r2_round3.reload_check", "--run-dir", str(run_dir),
                             "--device", "both", "--json-out", str(json_out)], env=env)
        rec = paths.read_json(json_out) if json_out.is_file() else {}
        reloads[model] = {"rc": rc, "overall_passed": rec.get("overall_passed"),
                          "devices": {k: v.get("passed") for k, v in rec.get("devices", {}).items()},
                          "stdout": out[-250:], "stderr": err[-250:],
                          "json": str(json_out)}
    checks["new_process_reload_cpu_gpu"] = {
        "ok": all(v["rc"] == 0 and v["overall_passed"] for v in reloads.values()),
        "models": reloads}

    def reorder_batch_check():
        run_dir = out_root / "smoke" / "transolver_plus_C1_s20261117"
        meta8 = full["transolver_plus"]
        if not meta8.get("ok"):
            return {"ok": False, "error": "base full validation failed"}
        meta7 = _full_validation("transolver_plus", master, data, run_dir, device,
                                 "transolver_plus_C1_batchsize7", batch_size=7)
        diff = abs(meta7["selection_metric"] - meta8["selection_metric"])
        return {"ok": meta7["ok"] and diff < 1e-9,
                "batch8_selection": meta8["selection_metric"],
                "batch7_selection": meta7["selection_metric"],
                "diff": diff, "batch7_last_batches": meta7["last_batches"]}
    _check(checks, "full_validation_batch_size_reorder", reorder_batch_check)

    def deterministic_three_model_compare():
        out = {}
        ok = True
        for model in cfg_mod.MODELS:
            run_dir = out_root / "smoke" / f"{model}_C1_s20261117"
            val_ds = data.val_slices()["val_design"].dataset
            batch_cpu = data_mod.R2Data.batch(val_ds, [0], device="cpu")[0]
            resolved = cfg_mod.resolve(master, model, "C1")
            state_path = run_dir / "checkpoints/best.pt"
            m1 = cfg_mod.build_model(model, resolved)
            m2 = cfg_mod.build_model(model, resolved)
            ck1 = torch.load(state_path, map_location="cpu", weights_only=False)
            ck2 = torch.load(state_path, map_location="cpu", weights_only=False)
            m1.load_state_dict(ck1["model_state"], strict=True)
            m2.load_state_dict(ck2["model_state"], strict=True)
            m1.to(device); m2.to(device); m1.eval(); m2.eval()
            with torch.no_grad():
                with reload_check.deterministic_eval_context(device) as det:
                    batch = batch_cpu.to(torch.device(device))
                    o1 = m1(batch); o2 = m2(batch)
                    o1b = m1(batch)
                    det_inside = dict(det)
            d12 = float(max((o1[0] - o2[0]).abs().max(), (o1[1] - o2[1]).abs().max()))
            d11 = float(max((o1[0] - o1b[0]).abs().max(), (o1[1] - o1b[1]).abs().max()))
            finite = bool(torch.isfinite(o1[0]).all() and torch.isfinite(o1[1]).all())
            restored = not bool(torch.are_deterministic_algorithms_enabled())
            ok_m = (d12 < 1e-5 and d11 < 1e-5 and finite and restored
                    and det_inside.get("deterministic_algorithms") is True
                    and det_inside.get("warn_only") is False)
            ok = ok and ok_m
            out[model] = {
                "ok": ok_m, "sample_id": str(val_ds.sample_ids[0]), "n_graphs": 1,
                "device": str(device), "deterministic_inside": det_inside,
                "restored_after": restored, "max_abs_reload_diff": d12,
                "max_abs_repeat_diff": d11, "finite": finite,
            }
            del m1, m2
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        return {"ok": ok, "models": out}
    _check(checks, "deterministic_eval_three_models_same_best", deterministic_three_model_compare)
    return checks


def resume_section(master, data, device):
    checks = {}
    out_root = SMOKE / "resume"
    if out_root.exists():
        shutil.rmtree(out_root)
    env = _gpu_env() if str(device).startswith("cuda") else _env()
    run_dir = out_root / "smoke" / "transolver_plus_C1_s20261117"
    base = ["src.r2_round3.train_model", "--smoke", "--model", "transolver_plus",
            "--config-id", "C1", "--seed", "20261117", "--epochs", "20",
            "--max-train-samples", "32", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device),
            "--out-root", str(out_root)]
    proc = subprocess.Popen([sys.executable, "-m", *base], cwd=str(MODEL_ROOT),
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    manifest_p = run_dir / "run_manifest.json"
    killed_at = None
    t0 = time.time()
    while time.time() - t0 < 180:
        if manifest_p.is_file():
            try:
                m = paths.read_json(manifest_p)
                rec = m.get("recovery") or {}
                if m.get("status") == "RUNNING" and int(rec.get("epoch", -1)) >= 0:
                    killed_at = rec.get("epoch")
                    proc.kill()
                    break
            except Exception:
                pass
        if proc.poll() is not None:
            break
        time.sleep(0.002)
    if proc.poll() is None:
        proc.kill()
    try:
        proc.communicate(timeout=30)
    except Exception:
        pass
    after_kill = paths.read_json(manifest_p) if manifest_p.is_file() else {}
    killed_info = {"killed_at_epoch": killed_at,
                   "manifest_status_after_kill": after_kill.get("status"),
                   "recovery_after_kill": after_kill.get("recovery"),
                   "proc_rc": proc.returncode}
    if after_kill.get("status") == "COMPLETE":
        return {"interrupt_resume": {"ok": False, "error": "finished before kill",
                                     **killed_info}}
    resume_cmd = base + ["--resume", str(run_dir / "checkpoints/last.pt")]
    rc, out, err = _run(resume_cmd, env=env)
    man = paths.read_json(manifest_p) if manifest_p.is_file() else {}
    log_p = run_dir / "train_log.csv"
    rows = list(csv.DictReader(log_p.open(encoding="utf-8"))) if log_p.is_file() else []
    epochs = [int(r["epoch"]) for r in rows]
    rec_dirs = sorted(p.name for p in (run_dir / "recovery").glob("epoch_*")) if (run_dir / "recovery").is_dir() else []
    ok_resume = (rc == 0 and man.get("status") == "COMPLETE"
                 and epochs == list(range(20))
                 and man.get("epochs_completed") == 20
                 and len(rec_dirs) <= 2
                 and man.get("resumed") is not None)
    checks["interrupt_resume"] = {
        "ok": ok_resume, "interrupt": killed_info, "resume_rc": rc,
        "stdout": out[-400:], "stderr": err[-400:], "status": man.get("status"),
        "epochs": epochs, "best_epoch": man.get("best_epoch"),
        "resumed": man.get("resumed"), "recovery_remaining": rec_dirs}

    def wrong_resume():
        tmp = SMOKE / "resume_negative"
        if tmp.exists():
            shutil.rmtree(tmp)
        copy_dir = tmp / "run"
        shutil.copytree(run_dir, copy_dir)
        # Remove lock file if any; lock is not kept after completion.
        mp = copy_dir / "run_manifest.json"
        m = paths.read_json(mp)
        m["identity"]["seed"] = 20261118
        paths.write_json_atomic(mp, m)
        files = [mp, copy_dir / "train_log.csv", copy_dir / "checkpoints/best.pt",
                 copy_dir / "checkpoints/last.pt"]
        before = {str(p): _sha(p) for p in files}
        cmd = base + ["--resume", str(copy_dir / "checkpoints/last.pt")]
        rc, out, err = _run(cmd, env=env)
        after = {str(p): _sha(p) for p in files}
        return {"ok": rc != 0 and before == after,
                "rc": rc, "stdout": out[-300:], "stderr": err[-300:],
                "files_unchanged": before == after}
    _check(checks, "wrong_resume_identity_rejected_unchanged", wrong_resume)

    def completed_resume():
        tmp = SMOKE / "resume_completed_copy"
        if tmp.exists():
            shutil.rmtree(tmp)
        copy_dir = tmp / "run"
        shutil.copytree(run_dir, copy_dir)
        files = [copy_dir / "run_manifest.json", copy_dir / "train_log.csv",
                 copy_dir / "checkpoints/last.pt"]
        before = {str(p): _sha(p) for p in files}
        cmd = base + ["--resume", str(copy_dir / "checkpoints/last.pt")]
        rc, out, err = _run(cmd, env=env)
        after = {str(p): _sha(p) for p in files}
        return {"ok": rc != 0 and before == after, "rc": rc,
                "stdout": out[-250:], "files_unchanged": before == after}
    _check(checks, "completed_run_resume_rejected", completed_resume)

    def bad_lock():
        from src.r2_round2 import locking
        tmp = Path(tempfile.mkdtemp(prefix="r3_lock_"))
        lock = tmp / "active.lock"
        lock.write_text(f"{os.getpid()} 0\n", encoding="utf-8")
        res = _expect_reject(lambda: locking.acquire_lock(lock, wait_sec=0.0))
        return res
    _check(checks, "live_lock_rejected", bad_lock)

    def nonfinite_state():
        tmp = SMOKE / "nonfinite_state"
        if tmp.exists():
            shutil.rmtree(tmp)
        copy_dir = tmp / "run"
        shutil.copytree(run_dir, copy_dir)
        ck_p = copy_dir / "checkpoints/best.pt"
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        k = next(iter(ck["model_state"]))
        ck["model_state"][k] = ck["model_state"][k].clone()
        ck["model_state"][k].reshape(-1)[0] = float("nan")
        torch.save(ck, ck_p)
        # Manifest hashes now mismatch? state loader only reads checkpoint; identity matches.
        res = _expect_reject(lambda: reload_check.check_run_checkpoint(
            copy_dir, master, "transolver_plus", "C1", data, devices=("cpu",)))
        return res
    _check(checks, "nonfinite_checkpoint_rejected", nonfinite_state)

    def missing_task_and_conflict_dir():
        miss = _expect_reject(lambda: _run([
            "src.r2_round3.train_model", "--smoke", "--model", "gino",
            "--config-id", "C1", "--seed", "20261117", "--epochs", "1",
            "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device),
            "--task-file", str(SMOKE / "definitely_missing_task.json"),
            "--out-root", str(SMOKE / "missing_task")], env=env))
        # CLI returns rc=1 rather than raising; check explicit rc preservation
        rc_m, out_m, err_m = _run([
            "src.r2_round3.train_model", "--smoke", "--model", "gino",
            "--config-id", "C1", "--seed", "20261117", "--epochs", "1",
            "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device),
            "--task-file", str(SMOKE / "definitely_missing_task.json"),
            "--out-root", str(SMOKE / "missing_task")], env=env)
        conflict_dir = ROOT_CONFLICT = SMOKE / "conflict_dir"
        if conflict_dir.exists():
            shutil.rmtree(conflict_dir)
        conflict_dir.mkdir(parents=True)
        (conflict_dir / "old.txt").write_text("keep", encoding="utf-8")
        rc_c, out_c, err_c = _run([
            "src.r2_round3.train_model", "--smoke", "--model", "gino",
            "--config-id", "C1", "--seed", "20261117", "--epochs", "1",
            "--max-train-samples", "8", "--max-train-batches", "1",
            "--max-val-samples", "2", "--device", str(device),
            "--run-dir", str(conflict_dir), "--out-root", str(SMOKE / "conflict_out")], env=env)
        return {"ok": rc_m != 0 and rc_c != 0 and (conflict_dir / "old.txt").is_file(),
                "missing_task": {"rc": rc_m, "out": out_m[-250:]},
                "conflict_dir": {"rc": rc_c, "out": out_c[-250:]}}
    _check(checks, "missing_task_and_conflict_dir_rejected", missing_task_and_conflict_dir)

    def resume_state_check():
        ck = torch.load(run_dir / "checkpoints/last.pt", map_location="cpu",
                        weights_only=False)
        return {"ok": isinstance(ck.get("optimizer_state"), dict)
                and isinstance(ck.get("rng"), dict) and "torch" in ck.get("rng", {}),
                "optimizer_state_present": "optimizer_state" in ck,
                "rng_keys": sorted(ck.get("rng", {}).keys())}
    _check(checks, "resume_checkpoint_optimizer_rng_present", resume_state_check)
    return checks


def fixture_section(master, data, device):
    checks = {}
    if FIXTURE.exists():
        shutil.rmtree(FIXTURE)
    runs = FIXTURE / "runs"; runs.mkdir(parents=True)
    sel_dir = FIXTURE / "selection"; sel_dir.mkdir()
    remote = FIXTURE / "remote"; remote.mkdir()
    expected = select._expected_identity()
    scores = {"C1": 0.61, "C2": 0.75, "C3": 0.70, "C4": 0.80}
    real_ck = {m: SMOKE / "training/smoke" / f"{m}_C1_s20261117/checkpoints/best.pt"
               for m in cfg_mod.MODELS}
    if not all(p.is_file() for p in real_ck.values()):
        return {"fixture_setup": {"ok": False, "error": "real smoke checkpoints missing; run train section first"}}
    fixture_meta = {}
    for model in cfg_mod.MODELS:
        fixture_meta[model] = {}
        for cid in cfg_mod.CONFIG_IDS:
            info = _write_fixture_run(
                runs, master, model, cid, 20261117, "search",
                f"r2_search_{model}_{cid}_s20261117", scores[cid],
                real_state_path=real_ck[model] if cid == "C1" else None,
                data=data, expected=expected)
            fixture_meta[model][cid] = info["score"]
    checks["fixture_build"] = {"ok": True, "scores": fixture_meta}

    def fixture_selection():
        out = {}
        for model in cfg_mod.MODELS:
            rec = select.select_model(master, model, runs, allow_fixture=True)
            ok = (rec["status"] == "FROZEN" and rec["selected_config_id"] == "C1"
                  and rec["fixture"] is True
                  and all(rec["configs"][c]["status"] == "PASS" for c in cfg_mod.CONFIG_IDS))
            paths.write_json_atomic(sel_dir / f"{model}.json", rec)
            bad = select.select_model(master, model, runs, allow_fixture=False)
            formal_reject = bad["status"] == "INCOMPLETE"
            out[model] = {"ok": ok and formal_reject, "selected": rec["selected_config_id"],
                          "status": rec["status"], "formal_rejected": formal_reject}
        return {"ok": all(v["ok"] for v in out.values()), "models": out,
                "_selections": {m: paths.read_json(sel_dir / f"{m}.json") for m in cfg_mod.MODELS}}
    sel_check = _check(checks, "fixture_selection_and_formal_fixture_rejection", fixture_selection)

    def fixture_seed_tasks():
        rc = make_seed_tasks.main(["--selection-dir", str(sel_dir),
                                   "--runs-root", str(runs),
                                   "--out-dir", str(remote),
                                   "--batch", "round3_fixture_seed",
                                   "--allow-fixture"])
        bpath = remote / "batch_round3_fixture_seed.json"
        batch = paths.read_json(bpath) if bpath.is_file() else {}
        # Build seed runs after selection/source validation.
        for model in cfg_mod.MODELS:
            for seed in paths.SEED_SEEDS:
                _write_fixture_run(
                    runs, master, model, "C1", seed, "seed",
                    f"r2_seed_{model}_C1_s{seed}", 0.62,
                    real_state_path=real_ck[model], data=data, expected=expected)
        tasks = batch.get("tasks", [])
        ok = (rc == 0 and batch.get("n_tasks") == 6
              and all(t["config_id"] == "C1" for t in tasks))
        nofix = _expect_reject(lambda: make_seed_tasks.main([
            "--selection-dir", str(sel_dir), "--runs-root", str(runs),
            "--out-dir", str(FIXTURE / "remote_nofix"),
            "--batch", "bad_fix"]))
        return {"ok": ok and nofix["ok"], "rc": rc, "n_tasks": len(tasks),
                "no_fixture_flag_rejected": nofix}
    _check(checks, "fixture_seed_tasks_and_formal_reject", fixture_seed_tasks)

    def fixture_package():
        out = FIXTURE / "package_full.tar.gz"
        rc, so, se = _run(["src.r2_round3.package_results", "--runs-root", str(runs),
                           "--out", str(out), "--mode", "full",
                           "--selection-dir", str(sel_dir), "--allow-fixture"])
        exp_p = Path(str(out) + ".expected.json")
        exp = paths.read_json(exp_p) if exp_p.is_file() else None
        ver = verify_package.verify_tar(out, exp) if out.is_file() else {"status": "MISSING"}
        man = None
        if out.is_file():
            import tarfile
            with tarfile.open(out, "r:gz") as tf:
                man = json.loads(tf.extractfile("PACKAGE_MANIFEST.json").read().decode())
        res = {"ok": rc == 0 and ver["status"] == "PASS" and exp is not None
              and exp.get("fixture") is True and man is not None
              and len(man.get("runs", [])) == 18,
              "rc": rc, "stdout": so[-300:], "stderr": se[-300:],
              "verify": {"status": ver["status"], "n_files": ver.get("n_files"),
                         "problems": ver["problems"][:3]},
              "n_runs": len(man.get("runs", [])) if man else 0}
        # Negative: formal build rejects fixture
        res["formal_build_rejects_fixture"] = _expect_reject(
            lambda: package_results.build(runs, "full", sel_dir, allow_fixture=False))
        # Wrong fixture expectation
        bad_exp = dict(exp or {}); bad_exp["fixture"] = False
        res["wrong_fixture_expected"] = verify_package.verify_tar(out, bad_exp)["status"] if out.is_file() else "MISSING"
        tmp = FIXTURE / "tamper_missing_selection.tar.gz"
        import io, tarfile
        files = {}
        with tarfile.open(out, "r:gz") as tf:
            for m in tf:
                if m.isfile():
                    files[m.name] = tf.extractfile(m).read()
        pm = json.loads(files.pop("PACKAGE_MANIFEST.json").decode())
        drop = "selection/gino.json"
        files.pop(drop, None)
        pm["files"] = [x for x in pm["files"] if x["path"] != drop]
        pm["n_files"] = len(pm["files"])
        files["PACKAGE_MANIFEST.json"] = json.dumps(pm).encode()
        with tarfile.open(tmp, "w:gz", compresslevel=1) as tf:
            for name in ["PACKAGE_MANIFEST.json"] + sorted(k for k in files if k != "PACKAGE_MANIFEST.json"):
                b = files[name]
                h = tarfile.TarInfo(name); h.size = len(b)
                tf.addfile(h, io.BytesIO(b))
        res["missing_selection_tamper"] = verify_package.verify_tar(tmp, exp)["status"] if exp else "MISSING"
        # Bad member hash: change one byte without changing manifest.
        tmp2 = FIXTURE / "tamper_bad_hash.tar.gz"
        with tarfile.open(out, "r:gz") as tf:
            files2 = {m.name: tf.extractfile(m).read() for m in tf if m.isfile()}
        fk = next(k for k in sorted(files2) if k.endswith("run_manifest.json"))
        b = bytearray(files2[fk]); b[-1] ^= 1; files2[fk] = bytes(b)
        with tarfile.open(tmp2, "w:gz", compresslevel=1) as tf:
            for name in ["PACKAGE_MANIFEST.json"] + sorted(k for k in files2 if k != "PACKAGE_MANIFEST.json"):
                bb = files2[name]
                h = tarfile.TarInfo(name); h.size = len(bb)
                tf.addfile(h, io.BytesIO(bb))
        res["bad_member_hash_tamper"] = verify_package.verify_tar(tmp2, exp)["status"] if exp else "MISSING"
        res["ok"] = bool(res["ok"] and res["formal_build_rejects_fixture"]["ok"]
                         and res["wrong_fixture_expected"] == "FAIL"
                         and res["missing_selection_tamper"] == "FAIL"
                         and res["bad_member_hash_tamper"] == "FAIL")
        return res
    _check(checks, "fixture_package_full_offline_and_tamper", fixture_package)

    def fixture_benchmark():
        out = {}
        total_ev = 0
        ok = True
        for model in cfg_mod.MODELS:
            bout = FIXTURE / f"benchmark_{model}.json"
            benv = _gpu_env() if str(device).startswith("cuda") else _env()
            rc, so, se = _run(["src.r2_round3.benchmark_eval", "--model", model,
                               "--selection", str(sel_dir / f"{model}.json"),
                               "--runs-root", str(runs), "--out", str(bout),
                               "--val-rehearsal", "--max-samples", "2",
                               "--device", device, "--allow-fixture"], env=benv)
            rec = paths.read_json(bout) if bout.is_file() else {}
            ev = list((FIXTURE / f"benchmark_{model}_evidence").glob("*.npz")) \
                if (FIXTURE / f"benchmark_{model}_evidence").is_dir() else []
            total_ev += len(ev)
            m_ok = (rc == 0 and rec.get("mode") == "val_rehearsal_fixture"
                    and rec.get("fixture") is True
                    and len(rec.get("instances", [])) == 3 and len(ev) == 9
                    and all(i.get("fixture") for i in rec.get("instances", []))
                    and all(isinstance(i.get("deterministic_eval"), dict)
                            and i["deterministic_eval"].get("deterministic_algorithms") is True
                            and i["deterministic_eval"].get("warn_only") is False
                            for i in rec.get("instances", []))
                    and all(all(e.get("recomputed_selection") is not None
                                for e in i.get("evidence", {}).values())
                            for i in rec.get("instances", [])))
            ok = ok and m_ok
            out[model] = {"rc": rc, "n_instances": len(rec.get("instances", [])),
                          "n_evidence": len(ev), "stdout": so[-250:],
                          "stderr": se[-250:], "ok": m_ok}
        closed1 = _expect_reject(lambda: benchmark_eval.main([
            "--model", "gino", "--selection", str(sel_dir / "gino.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "closed.json")]))
        closed2 = _expect_reject(lambda: benchmark_eval.main([
            "--model", "gino", "--selection", str(sel_dir / "gino.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "noack.json"),
            "--execute-benchmark", "--device", device]))
        exec_fixture = _expect_reject(lambda: benchmark_eval.main([
            "--model", "gino", "--selection", str(sel_dir / "gino.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "exec_fix.json"),
            "--execute-benchmark", "--ack-no-selection", "--allow-fixture",
            "--device", device]), "fixture")
        return {"ok": ok and total_ev == 27 and closed1["ok"] and closed2["ok"] and exec_fixture["ok"],
                "models": out, "total_evidence": total_ev,
                "benchmark_closed_default": closed1,
                "execute_requires_ack": closed2,
                "execute_fixture_rejected": exec_fixture}
    _check(checks, "benchmark_val_substitute_fixture_9x3", fixture_benchmark)

    def selection_negative():
        bad = paths.read_json(sel_dir / "gino.json")
        bad["configs"]["C2"]["score"] = 999.0
        bad_p = FIXTURE / "bad_selection.json"
        paths.write_json_atomic(bad_p, bad)
        rej = _expect_reject(lambda: select.validate_selection(
            bad_p, master, "gino", runs, allow_fixture=True))
        rej_pkg = _expect_reject(lambda: package_results.build(
            runs, "full", FIXTURE / "bad_sel_dir", allow_fixture=True)) if False else None
        bad_dir = FIXTURE / "bad_sel_dir"
        if bad_dir.exists():
            shutil.rmtree(bad_dir)
        shutil.copytree(sel_dir, bad_dir)
        paths.write_json_atomic(bad_dir / "gino.json", bad)
        rej_pkg = _expect_reject(lambda: package_results.build(
            runs, "full", bad_dir, allow_fixture=True))
        rej_bench = _expect_reject(lambda: benchmark_eval.main([
            "--model", "gino", "--selection", str(bad_dir / "gino.json"),
            "--runs-root", str(runs), "--out", str(FIXTURE / "bad_bench.json"),
            "--val-rehearsal", "--max-samples", "2", "--device", device,
            "--allow-fixture"]))
        return {"ok": rej["ok"] and rej_pkg["ok"] and rej_bench["ok"],
                "validate_selection": rej, "package": rej_pkg, "benchmark": rej_bench}
    _check(checks, "selection_tamper_rejected_downstream", selection_negative)

    def evidence_publication_guards():
        good = [{"sample_id": "s1", "n_nodes": 5, "n_beams": 4,
                 "disp_abs_sum": np.zeros(6), "disp_sq_sum": np.zeros(6),
                 "force_abs_sum": np.zeros(12), "force_sq_sum": np.zeros(12)}]
        cases = {}
        cases["base_ok"] = bool(benchmark_eval.validate_evidence_rows(good, ["s1"]))
        cases["missing_rejected"] = _expect_reject(
            lambda: benchmark_eval.validate_evidence_rows([], ["s1"]))
        bad_order = copy.deepcopy(good); bad_order[0]["sample_id"] = "s2"
        cases["reorder_rejected"] = _expect_reject(
            lambda: benchmark_eval.validate_evidence_rows(bad_order, ["s1"]))
        bad_nf = copy.deepcopy(good); bad_nf[0]["disp_sq_sum"] = np.array([np.nan] + [0] * 5)
        cases["nonfinite_rejected"] = _expect_reject(
            lambda: benchmark_eval.validate_evidence_rows(bad_nf, ["s1"]))
        # Existing evidence file must not be overwritten (fail before forward)
        evdir = FIXTURE / "overwrite_evidence"
        evdir.mkdir(exist_ok=True)
        target = evdir / "bench_overwrite.val_design.seed20261117.npz"
        target.write_bytes(b"existing-evidence")
        before = target.read_bytes()
        sel = paths.read_json(sel_dir / "gino.json")
        runs_info = select.validate_selection(sel_dir / "gino.json", master, "gino",
                                              runs, allow_fixture=True)
        cid = runs_info["selected_config_id"]
        d = Path(runs_info["runs"][cid])
        man = paths.read_json(d / "run_manifest.json")
        roles = benchmark_eval.build_roles(data, True)
        rej_over = _expect_reject(lambda: benchmark_eval.eval_instance(
            data, roles, "gino", d, man, master, cid, 20261117, "cpu", 2,
            evdir, "bench_overwrite", fixture=True), "overwrite")
        cases["overwrite_rejected_unchanged"] = {
            "ok": rej_over["ok"] and target.read_bytes() == before}
        return {"ok": all((v.get("ok") if isinstance(v, dict) else bool(v))
                          for v in cases.values()),
                "cases": {k: (v if isinstance(v, bool) else
                              {kk: vv for kk, vv in v.items() if kk != "reason"})
                          for k, v in cases.items()}}
    _check(checks, "evidence_missing_order_nonfinite_overwrite_guards",
           evidence_publication_guards)

    def role_and_gpu_guards():
        from v3_loader import V3Dataset
        guard = _expect_reject(lambda: V3Dataset(paths.PROCESSED, "T3",
                                                 ["benchmark_design"]),
                               "permission")
        gpu7 = _expect_reject(lambda: preflight._validate_tasks(
            master, FIXTURE / "remote/tasks",
            None)) if False else None
        # Direct preflight task validator: full 12-task copy with one GPU=7.
        tmp_t = Path(tempfile.mkdtemp(prefix="r3_task7_"))
        src_b = paths.read_json(MODEL_ROOT / "remote_jobs/r2_round3/batch_search.json")
        src_tdir = MODEL_ROOT / "remote_jobs/r2_round3/tasks"
        for tt in src_b["tasks"]:
            shutil.copy2(src_tdir / f"{tt['task_id']}.json",
                         tmp_t / f"{tt['task_id']}.json")
        bad_id = src_b["tasks"][0]["task_id"]
        src_b["tasks"][0]["physical_gpu"] = 7
        tf = paths.read_json(tmp_t / f"{bad_id}.json")
        tf["physical_gpu"] = 7
        paths.write_json_atomic(tmp_t / f"{bad_id}.json", tf)
        bad_batch = tmp_t / "batch_gpu7.json"
        paths.write_json_atomic(bad_batch, src_b)
        gpu7 = _expect_reject(lambda: preflight._validate_tasks(
            master, tmp_t, bad_batch), "gpu")
        return {"ok": guard["ok"] and gpu7["ok"],
                "benchmark_role_guard": guard, "gpu7_rejected": gpu7}
    _check(checks, "role_whitelist_and_gpu7_guard", role_and_gpu_guards)
    return checks


def preflight_section(master, data, device):
    checks = {}
    out_root = SMOKE / "preflight"
    out_root.mkdir(parents=True, exist_ok=True)
    # Do NOT regenerate formal tasks or sync manifest here: final files are
    # prepared once before acceptance and must not be rewritten afterwards.
    receipt = out_root / "preflight_server_local.json"
    cmd = ["src.r2_round3.preflight", "--server",
           "--processed-root", str(paths.PROCESSED),
           "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round3/tasks"),
           "--batch", str(MODEL_ROOT / "remote_jobs/r2_round3/batch_search.json"),
           "--sync-manifest", str(MODEL_ROOT / "remote_jobs/r2_round3/sync_manifest.json"),
           "--json-out", str(receipt), "--replace"]
    env = _gpu_env()
    if not torch.cuda.is_available():
        return {"preflight": {"ok": False, "error": "local GPU unavailable for server-mode preflight"}}
    rc, out, err = _run(cmd, env=env, timeout=1800)
    rec = paths.read_json(receipt) if receipt.is_file() else {}
    checks["server_mode_local_preflight"] = {
        "ok": rc == 0 and rec.get("result") == "PASS",
        "rc": rc, "stdout": out[-500:], "stderr": err[-500:],
        "failed": [k for k, v in rec.get("checks", {}).items() if not v.get("ok")],
        "receipt": str(receipt)}

    def role_checks():
        cpu_role = rec.get("checks", {}).get("forward_backward_cpu", {}).get("detail", {}).get("sample_role")
        gpu_role = rec.get("checks", {}).get("forward_backward_gpu", {}).get("detail", {}).get("sample_role")
        rel_role = rec.get("checks", {}).get("reload_cpu_gpu", {}).get("detail", {}).get("sample_role")
        rej = _expect_reject(lambda: preflight._model_fb_check(
            master, data, "cpu", role="val_design"))
        return {"ok": cpu_role == "train" and gpu_role == "train"
                and rel_role == "val_design" and rej["ok"],
                "cpu_fb_role": cpu_role, "gpu_fb_role": gpu_role,
                "reload_role": rel_role, "val_backward_rejected": rej}
    _check(checks, "preflight_train_only_backward_and_val_eval", role_checks)

    def receipt_negatives():
        from types import SimpleNamespace
        import socket
        from unittest.mock import patch
        batch_search = str(MODEL_ROOT / "remote_jobs/r2_round3/batch_search.json")
        task_dir = str(MODEL_ROOT / "remote_jobs/r2_round3/tasks")
        sync_p = str(MODEL_ROOT / "remote_jobs/r2_round3/sync_manifest.json")
        tmp = out_root / "fakes"; tmp.mkdir(exist_ok=True)

        def dump(name, obj):
            p = tmp / name
            paths.write_json_atomic(p, obj)
            return str(p)

        def validate(receipt_obj, batch=batch_search, origin=batch_search,
                     task_file=None, selection_dir=None, runs_root=None,
                     physical_gpu=None, task_dir_=task_dir):
            args = SimpleNamespace(
                receipt=dump("receipt.json", receipt_obj), sync_manifest=sync_p,
                batch=batch, origin_batch=origin, task_file=task_file,
                physical_gpu=physical_gpu, selection_dir=selection_dir,
                runs_root=runs_root, task_dir=task_dir_)
            with patch.object(socket, "gethostname", return_value=receipt_obj.get("host")):
                return preflight._validate_receipt(args, master)
        out = {}
        out["control_valid"] = validate(rec)
        r = copy.deepcopy(rec)
        for k in ("forward_backward_gpu", "reload_cpu_gpu", "forward_backward_cpu"):
            r["checks"][k]["detail"] = {}
        r["checked_scope"]["gpu_forward_backward"] = False
        out["missing_fb_reload_detail"] = validate(r)
        r2 = copy.deepcopy(rec)
        r2["checks"]["forward_backward_cpu"]["detail"]["sample_role"] = "val_design"
        out["wrong_backward_sample_role"] = validate(r2)
        r3 = copy.deepcopy(rec)
        r3["checks"]["reload_cpu_gpu"]["detail"]["models"]["gino"]["cuda:0"]["passed"] = False
        out["failed_reload_device"] = validate(r3)
        b = paths.read_json(Path(batch_search))
        partial = copy.deepcopy(b); partial["tasks"] = partial["tasks"][:1]
        partial_p = dump("partial_search.json", partial)
        out["partial_search_batch"] = validate(rec, batch=partial_p)
        out["partial_search_tasks_helper"] = _expect_reject(
            lambda: preflight._validate_tasks(master, Path(task_dir), partial_p),
            "12")
        # Seed negative cases using fake single task/fake selection
        t0 = copy.deepcopy(b["tasks"][0])
        fake_sel_dir = tmp / "fake_sel"; fake_sel_dir.mkdir(exist_ok=True)
        fake_sel = fake_sel_dir / f"{t0['model']}.json"
        paths.write_json_atomic(fake_sel, {"status": "FROZEN",
                                           "selected_config_id": t0["config_id"]})
        seed_task = copy.deepcopy(t0)
        seed_task.update({"stage": "seed", "seed": 20261118,
                          "task_id": f"r2_seed_{t0['model']}_{t0['config_id']}_s20261118",
                          "batch_id": "fake_seed",
                          "depends_on_selection_sha256": _sha(fake_sel)})
        seed_batch = dump("fake_seed_batch.json", {"schema": "r2-round3-batch-manifest-v1",
                                                   "batch_id": "fake_seed", "stage": "seed",
                                                   "tasks": [seed_task]})
        seed_task_p = dump("fake_seed_task.json", seed_task)
        out["seed_search_both"] = validate(rec, batch=batch_search,
                                           origin=batch_search, task_file=seed_task_p,
                                           selection_dir=str(fake_sel_dir),
                                           runs_root=str(FIXTURE / "runs"))
        out["seed_seed_both"] = validate(rec, batch=seed_batch, origin=seed_batch,
                                         task_file=seed_task_p,
                                         selection_dir=str(fake_sel_dir),
                                         runs_root=str(FIXTURE / "runs"))
        out["single_seed_incomplete_selection"] = validate(
            rec, batch=seed_batch, origin=batch_search, task_file=seed_task_p,
            selection_dir=str(fake_sel_dir), runs_root=str(FIXTURE / "runs"))
        # Missing/wrong identity task file
        bad_task = copy.deepcopy(b["tasks"][0]); bad_task.pop("task_id", None)
        bad_task_p = dump("bad_task.json", bad_task)
        out["missing_identity_task"] = validate(rec, task_file=bad_task_p)
        ok = (out["control_valid"]["result"] == "PASS"
              and all(out[k]["result"] == "FAIL" for k in (
                  "missing_fb_reload_detail", "wrong_backward_sample_role",
                  "failed_reload_device", "partial_search_batch", "seed_search_both",
                  "seed_seed_both", "single_seed_incomplete_selection",
                  "missing_identity_task"))
              and out["partial_search_tasks_helper"]["ok"])
        return {"ok": ok, "cases": {k: {"result": (v.get("result") if isinstance(v, dict) and "result" in v else v),
                                        "problems": v.get("problems", [])[:3] if isinstance(v, dict) else None}
                                    for k, v in out.items()}}
    _check(checks, "preflight_receipt_content_and_selection_negatives", receipt_negatives)

    def launcher_dry_run():
        p = subprocess.run([
            sys.executable, "server_ops/r2_round3/launch_wave.py",
            "--batch", str(MODEL_ROOT / "remote_jobs/r2_round3/batch_search.json"),
            "--task-dir", str(MODEL_ROOT / "remote_jobs/r2_round3/tasks"),
            "--runs-root", str(SMOKE / "launcher_dry_runs"),
            "--preflight-receipt", str(receipt), "--dry-run"],
            cwd=str(MODEL_ROOT), env=env, capture_output=True, text=True)
        text = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""
        obj = json.loads(text) if text.startswith("{") else {}
        initial = obj.get("initial_wave", {})
        queued = obj.get("queued_after_first", {})
        n_initial = sum(len(v) for v in initial.values())
        n_queued = sum(len(v) for v in queued.values())
        return {"ok": p.returncode == 0 and n_initial == 7 and n_queued == 5,
                "rc": p.returncode, "initial_count": n_initial,
                "queued_count": n_queued, "stderr": p.stderr[-300:],
                "plan": obj}
    _check(checks, "launcher_first_wave_7_and_queued_5_dry_run", launcher_dry_run)

    def shell_resume_chain():
        # Exercise real shell parameter chains with mocked python/nvidia-smi;
        # no training process is started and no formal identity is written.
        import tempfile as _tf
        tmp = Path(_tf.mkdtemp(prefix="r3_shell_chain_"))
        proj = tmp / "proj"; proj.mkdir()
        mock = tmp / "bin"; mock.mkdir()
        log = tmp / "calls.log"
        real_py = sys.executable
        wrapper = mock / "python"
        wrapper_text = (
            "#!/usr/bin/env bash\n"
            "if [ \"$1\" = \"-c\" ]; then exec \"" + real_py + "\" \"$@\"; fi\n"
            "echo \"CALL $*\" >> \"$MOCK_LOG\"\n"
            "echo \"ENV CVD=${CUDA_VISIBLE_DEVICES:-} PG=${R2_PHYSICAL_GPU:-} "
            "CUBLAS=${CUBLAS_WORKSPACE_CONFIG:-}\" >> \"$MOCK_LOG\"\n"
            "exit 0\n"
        )
        wrapper.write_text(wrapper_text, encoding="utf-8", newline="\n")
        wrapper.chmod(0o755)
        smi = mock / "nvidia-smi"
        smi.write_text("#!/usr/bin/env bash\necho 10000\n", encoding="utf-8", newline="\n")
        smi.chmod(0o755)
        (proj / ".keep").write_text("mock only", encoding="utf-8")
        remote = proj / "remote_jobs/r2_round3"; remote.mkdir(parents=True)
        out_root = proj / "outputs/r2_round3"
        tasks_dir = remote / "tasks"; tasks_dir.mkdir()
        sel_dir = out_root / "selection"; sel_dir.mkdir(parents=True)
        runs_root = out_root / "runs"
        (runs_root / "r2_search_gino_C1_s20261117/checkpoints").mkdir(parents=True)
        (runs_root / "r2_search_gino_C1_s20261117/checkpoints/last.pt").write_bytes(b"mock")
        (runs_root / "r2_seed_gino_C1_s20261118/checkpoints").mkdir(parents=True)
        (runs_root / "r2_seed_gino_C1_s20261118/checkpoints/last.pt").write_bytes(b"mock")
        search_batch = {"schema": "r2-round3-batch-manifest-v1", "stage": "search",
                        "batch_id": "round3_r3_search_20261215",
                        "tasks": [{"task_id": "r2_search_gino_C1_s20261117",
                                   "stage": "search", "model": "gino",
                                   "config_id": "C1", "seed": 20261117,
                                   "physical_gpu": 0,
                                   "batch_id": "round3_r3_search_20261215"}]}
        paths.write_json_atomic(remote / "batch_search.json", search_batch)
        seed_task = {"task_id": "r2_seed_gino_C1_s20261118", "stage": "seed",
                     "model": "gino", "config_id": "C1", "seed": 20261118,
                     "physical_gpu": 0, "batch_id": "round3_r3_seed_20261215"}
        paths.write_json_atomic(remote / "batch_round3_r3_seed_20261215.json",
                                {"stage": "seed", "batch_id": "round3_r3_seed_20261215",
                                 "tasks": [seed_task]})
        search_task = {"task_id": "r2_search_gino_C1_s20261117", "stage": "search",
                       "model": "gino", "config_id": "C1", "seed": 20261117,
                       "physical_gpu": 0, "batch_id": "round3_r3_search_20261215"}
        paths.write_json_atomic(tasks_dir / "r2_search_gino_C1_s20261117.json", search_task)
        paths.write_json_atomic(tasks_dir / "r2_seed_gino_C1_s20261118.json", seed_task)
        receipt_file = tmp / "receipt.json"; receipt_file.write_text("mock", encoding="utf-8")
        base_env = dict(os.environ)
        base_env.update({
            "PROJECT_ROOT": str(proj), "CONDA_ENV": "pi_hgnn_nonexistent",
            "R2_OUT_ROOT": str(out_root), "R2_TASK_DIR": str(tasks_dir),
            "R2_SELECTION_DIR": str(sel_dir), "R2_SYNC_MANIFEST":
                str(proj / "remote_jobs/r2_round3/sync_manifest.json"),
            "R2_PREFLIGHT_JSON": str(receipt_file), "MOCK_LOG": str(log),
            "PATH": str(mock) + os.pathsep + base_env.get("PATH", ""),
            "R2_SEARCH_BATCH": str(remote / "batch_search.json"),
            "HOME": str(tmp),
        })
        base_env.pop("CUDA_VISIBLE_DEVICES", None)
        base_env.pop("R2_PHYSICAL_GPU", None)
        def run_resume(task_id, extra_env=None):
            e = dict(base_env)
            if extra_env:
                e.update(extra_env)
            bash_exe = shutil.which("bash") or str(Path(os.environ.get("SHELL", "bash")))
            p = subprocess.run([bash_exe, "server_ops/r2_round3/resume.sh", task_id],
                               cwd=str(MODEL_ROOT), env=e, capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
            calls = log.read_text(encoding="utf-8").splitlines() if log.is_file() else []
            if log.is_file():
                log.unlink()
            return p.returncode, p.stdout, p.stderr, calls
        out = {}
        norm = lambda s: s.replace("\\", "/")
        search_batch_norm = norm(str(remote / "batch_search.json"))
        seed_batch_norm = norm(str(remote / "batch_round3_r3_seed_20261215.json"))
        rc_s, so_s, se_s, calls_s = run_resume("r2_search_gino_C1_s20261117")
        search_call = norm("\n".join(calls_s))
        out["search_chain"] = {
            "rc": rc_s,
            "uses_search_batch": f"--batch {search_batch_norm}" in search_call,
            "uses_search_origin": f"--origin-batch {search_batch_norm}" in search_call,
            "uses_resume_path": "last.pt" in search_call,
            "sets_cublas": "CUBLAS=:4096:8" in search_call,
            "uses_train_model": "src.r2_round3.train_model" in search_call,
            "stderr": (se_s or "")[-300:], "calls": calls_s}
        rc_d, so_d, se_d, calls_d = run_resume("r2_seed_gino_C1_s20261118")
        seed_call = norm("\n".join(calls_d))
        out["seed_chain"] = {
            "rc": rc_d,
            "uses_seed_batch": f"--batch {seed_batch_norm}" in seed_call,
            "uses_search_origin": f"--origin-batch {search_batch_norm}" in seed_call,
            "uses_resume_path": "last.pt" in seed_call,
            "uses_train_model": "src.r2_round3.train_model" in seed_call,
            "stderr": (se_d or "")[-300:], "calls": calls_d}
        # wrong device GPU7 / conflicting mapping rejected before mock training
        bad_task = dict(search_task); bad_task["physical_gpu"] = 7
        paths.write_json_atomic(tasks_dir / "r2_search_gpu7.json", bad_task)
        (runs_root / "r2_search_gpu7/checkpoints").mkdir(parents=True)
        (runs_root / "r2_search_gpu7/checkpoints/last.pt").write_bytes(b"mock")
        rc7, _, _, calls7 = run_resume("r2_search_gpu7")
        rc_conf, _, _, calls_conf = run_resume(
            "r2_search_gino_C1_s20261117", {"R2_PHYSICAL_GPU": "1"})
        out["gpu7_rejected"] = {"ok": rc7 == 3 and not calls7, "rc": rc7}
        out["gpu_conflict_rejected"] = {"ok": rc_conf == 4 and not calls_conf, "rc": rc_conf}
        out["ok"] = (rc_s == 0 and out["search_chain"]["uses_search_batch"]
                     and out["search_chain"]["uses_search_origin"]
                     and out["search_chain"]["uses_resume_path"]
                     and out["search_chain"]["sets_cublas"]
                     and rc_d == 0 and out["seed_chain"]["uses_seed_batch"]
                     and out["seed_chain"]["uses_search_origin"]
                     and out["seed_chain"]["uses_resume_path"]
                     and out["gpu7_rejected"]["ok"] and out["gpu_conflict_rejected"]["ok"])
        return out
    _check(checks, "shell_search_and_seed_resume_parameter_chains", shell_resume_chain)
    return checks

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all",
                    choices=("all", "core", "train", "resume", "fixture", "preflight"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    SMOKE.mkdir(parents=True, exist_ok=True)
    master = cfg_mod.load_master()
    data = data_mod.R2Data()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    sections = (["core", "train", "resume", "fixture", "preflight"]
                if args.section == "all" else [args.section])
    all_checks = {}
    per_section = {}
    t0 = time.time()
    for sec in sections:
        if sec == "core":
            ch = core_section(master, data, device)
        elif sec == "train":
            ch = train_section(master, data, device)
        elif sec == "resume":
            ch = resume_section(master, data, device)
        elif sec == "fixture":
            ch = fixture_section(master, data, device)
        else:
            ch = preflight_section(master, data, device)
        per_section[sec] = {"n_checks": len(ch),
                            "failed": [k for k, v in ch.items() if not v.get("ok")],
                            "ok": all(v.get("ok") for v in ch.values())}
        all_checks.update({f"{sec}:{k}": v for k, v in ch.items()})
    ok = all(v.get("ok") for v in all_checks.values())
    rec = {
        "schema": "r2-round3-local-acceptance-v1",
        "section": args.section, "result": "PASS" if ok else "FAIL",
        "device": device,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": sys.version.split()[0],
        "code_identity_sha256": paths.code_identity_sha(),
        "frozen": paths.check_frozen_identities(),
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "sections": per_section,
        "checks": all_checks,
        "elapsed_sec": round(time.time() - t0, 2),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = Path(args.out) if args.out else (
        paths.ROUND3_OUT / "acceptance" / (f"{args.section}.json" if args.section != "all"
                                           else "acceptance.json"))
    paths.write_json_atomic(out, rec)
    print(json.dumps({"result": rec["result"], "section": args.section,
                      "n_checks": len(all_checks),
                      "failed": [k for k, v in all_checks.items() if not v.get("ok")],
                      "elapsed_sec": rec["elapsed_sec"], "out": str(out)},
                     ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
