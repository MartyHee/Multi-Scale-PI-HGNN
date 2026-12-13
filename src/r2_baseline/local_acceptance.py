"""Local (CPU/CUDA-optional) acceptance for the round-1 preparation.

This does not claim a server preflight and does not run formal training.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from . import config as cfg_mod
from . import data as data_mod
from . import make_tasks
from . import paths
from . import rank_results
from . import select
from . import simulate_schedule
from . import verify_package


def _read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _expected_identity():
    data = data_mod.R2Data()
    train = data.train().dataset
    vals = data.val_slices()
    return {
        "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED["loader_sha256"],
        "train_sample_list_sha256": paths.sha256_ids(list(train.sample_ids)),
        "train_sample_count": len(train.sample_ids),
        "val_sample_list_sha256": {r: paths.sha256_ids(list(b.dataset.sample_ids))
                                   for r, b in vals.items()},
        "val_sample_counts": {r: len(b.dataset) for r, b in vals.items()},
        "code_sha256": paths.code_identity(),
    }


def _record(checks, name, fn):
    try:
        checks[name] = {"ok": True, "detail": fn()}
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return checks[name]["ok"]


def _batch_isolation(data, model_name):
    ds = data.val_slices()["val_design"].dataset
    resolved = cfg_mod.resolve_neural(cfg_mod.load_master(), model_name, "C1")
    model = cfg_mod.build_model(model_name, resolved["arch"])
    model.eval()
    b2, _ = data_mod.R2Data.batch(ds, [0, 1])
    b0, _ = data_mod.R2Data.batch(ds, [0])
    b1, _ = data_mod.R2Data.batch(ds, [1])
    with torch.no_grad():
        p2 = model(b2)
        p0 = model(b0)
        p1 = model(b1)
    n0 = ds.n_nodes
    m0 = ds.n_beams
    dmax = max(float((p2[0][:n0] - p0[0]).abs().max()),
               float((p2[0][n0:] - p1[0]).abs().max()))
    fmax = max(float((p2[1][:m0] - p0[1]).abs().max()),
               float((p2[1][m0:] - p1[1]).abs().max()))
    return {"disp_max_abs_diff": dmax, "force_max_abs_diff": fmax,
            "isolated": dmax < 1e-6 and fmax < 1e-6}


def _bn_eval_stable(model_name):
    ds = data_mod.R2Data().val_slices()["val_design"].dataset
    resolved = cfg_mod.resolve_neural(cfg_mod.load_master(), model_name, "C1")
    model = cfg_mod.build_model(model_name, resolved["arch"])
    model.eval()
    batch, _ = data_mod.R2Data.batch(ds, [0])
    before = {n: b.clone() for n, b in model.named_buffers()}
    with torch.no_grad():
        model(batch)
    changed = [n for n, b in model.named_buffers() if not torch.equal(before[n], b)]
    return {"buffers": len(list(model.named_buffers())), "changed": changed,
            "stable": not changed}


def _grad_nonzero(model_name):
    ds = data_mod.R2Data().train().dataset
    resolved = cfg_mod.resolve_neural(cfg_mod.load_master(), model_name, "C1")
    model = cfg_mod.build_model(model_name, resolved["arch"])
    model.train()
    batch, _ = data_mod.R2Data.batch(ds, [0])
    pd, pf = model(batch)
    loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
           ((pf - batch["beam_element"].y_force) ** 2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    gnorm = float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)))
    return {"grad_norm": gnorm, "n_grad_tensors": len(grads),
            "nonzero": gnorm > 0 and all(torch.isfinite(g).all() for g in grads)}


def _negative_roles():
    from v3_loader import V3Dataset
    out = {}
    for role in ("benchmark_design", "confirmation_design", "blocked"):
        try:
            V3Dataset(paths.PROCESSED, "T3", [role])
            out[role] = False
        except PermissionError:
            out[role] = True
    try:
        data_mod.R2Data()._role_dataset("test_design")
        out["r2data_test_role_rejected"] = False
    except data_mod.RoleAccessError:
        out["r2data_test_role_rejected"] = True
    return out


def _wrong_stats(data):
    ids = list(data.train().dataset.sample_ids)
    try:
        data_mod.validate_stats_record(data.stats, ids[:-1])
        return {"rejected": False}
    except RuntimeError as exc:
        return {"rejected": True, "error": str(exc)}


def _write_neural_mock(root: Path, master, model: str, cid: str, score: float):
    import torch
    resolved = cfg_mod.resolve_neural(master, model, cid)
    d = root / f"{model}_{cid}_s20261117"
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    ident = {"mode": "formal", "model": model, "config_id": cid, "seed": 20261117,
             "config_sha256": cfg_mod.config_hash(resolved)}
    ident.update(_expected_identity())
    ident["task_id"] = f"r2_search_{model}_{cid}_s20261117"
    data = data_mod.R2Data()
    std = data.train_std()
    arrays = {"roles": np.asarray(["val_design", "val_load", "val_joint"])}
    for role, ds in (("val_design", data.val_slices()["val_design"].dataset),
                     ("val_load", data.val_slices()["val_load"].dataset),
                     ("val_joint", data.val_slices()["val_joint"].dataset)):
        n = len(ds)
        arrays[f"{role}_n_nodes"] = np.full(n, ds.n_nodes, dtype=np.int64)
        arrays[f"{role}_n_beams"] = np.full(n, ds.n_beams, dtype=np.int64)
        arrays[f"{role}_disp_abs_sum"] = np.zeros((n, 6), dtype=np.float64)
        arrays[f"{role}_disp_sq_sum"] = np.tile(
            (score * ds.n_nodes * std["y_disp"] ** 2), (n, 1))
        arrays[f"{role}_force_abs_sum"] = np.zeros((n, 12), dtype=np.float64)
        arrays[f"{role}_force_sq_sum"] = np.tile(
            (score * ds.n_beams * std["y_force"] ** 2), (n, 1))
    np.savez_compressed(d / "val_errors.npz", **arrays)
    ck = d / "checkpoints/best.pt"
    last = d / "checkpoints/last.pt"
    payload = {"identity": {"model": model, "config_id": cid, "seed": 20261117,
                            "config_sha256": cfg_mod.config_hash(resolved)},
               "model_state": {"dummy": __import__("torch").tensor([1.0])},
               "epoch": 0, "best_val": score}
    torch.save(payload, ck)
    torch.save(payload, last)
    (d / "val_metrics.json").write_text(json.dumps({
        "selection_metric": score,
        "slice_selection": {"val_design": score, "val_load": score, "val_joint": score},
        "slices": {role: {"n_samples": len(data.val_slices()[role].dataset),
                          "metrics": {}} for role in ("val_design", "val_load", "val_joint")},
    }), encoding="utf-8")
    (d / "run_manifest.json").write_text(json.dumps({
        "status": "COMPLETE", "identity": ident, "eval_selection": score,
        "best_epoch": 0, "n_params": 1,
        "checkpoint_sha256": {"best": paths.sha256_file(ck),
                              "last": paths.sha256_file(last)},
    }), encoding="utf-8")


def _mock_select(master, tmp: Path):
    model = "mlp"
    root = tmp / "bare_runs"
    scores = {"C1": 0.9, "C2": 0.7, "C3": 0.8, "C4": 0.6}
    # Bare COMPLETE manifests without checkpoints/evidence must never freeze.
    for cid, score in scores.items():
        resolved = cfg_mod.resolve_neural(master, model, cid)
        d = root / f"{model}_{cid}_s20261117"
        d.mkdir(parents=True)
        ident = {"mode": "formal", "model": model, "config_id": cid, "seed": 20261117,
                 "config_sha256": cfg_mod.config_hash(resolved)}
        ident.update(_expected_identity())
        (d / "run_manifest.json").write_text(json.dumps({
            "status": "COMPLETE", "identity": ident, "eval_selection": score,
            "checkpoint_sha256": {"best": "x", "last": "y"},
        }), encoding="utf-8")
    bare = select.select_neural(master, model, root)
    bare_refused = (bare["status"] == "INCOMPLETE" and
                    bare["selected_config_id"] is None)

    valid = tmp / "valid_runs"
    for cid, score in scores.items():
        _write_neural_mock(valid, master, model, cid, score)
    rec = select.select_neural(master, model, valid)
    ok = rec["status"] == "FROZEN" and rec["selected_config_id"] == "C4"
    # missing config -> incomplete, no selection
    shutil.rmtree(valid / f"{model}_C1_s20261117")
    rec2 = select.select_neural(master, model, valid)
    incomplete = rec2["status"] == "INCOMPLETE" and rec2["selected_config_id"] is None
    seed_tasks = make_tasks.build_seed_tasks(master, rec, "mock_seed") if ok else []
    seed_ok = (len(seed_tasks) == 2 and
               all(t["config_id"] == "C4" for t in seed_tasks) and
               {t["seed"] for t in seed_tasks} == {20261118, 20261119})
    try:
        make_tasks.build_seed_tasks(master, rec2, "mock_seed")
        incomplete_refused = False
    except RuntimeError:
        incomplete_refused = True
    ranking = rank_results.scan(valid)
    return {"bare_refused": bare_refused, "winner": rec.get("selected_config_id"),
            "select_ok": ok, "incomplete_status": rec2["status"],
            "incomplete_no_selection": incomplete,
            "seed_tasks_use_winner": seed_ok,
            "incomplete_seed_refused": incomplete_refused,
            "ranking_rows": len(ranking)}


def _mock_ridge_select(master, tmp: Path):
    root = tmp / "ridge_runs"
    ident_base = _expected_identity()
    for cid in cfg_mod.CONFIG_IDS:
        resolved = cfg_mod.resolve_ridge(master, cid)
        d = root / f"ridge_pod_{cid}"
        (d / "checkpoints").mkdir(parents=True)
        bundle = d / "checkpoints/ridge_pod.npz"
        np.savez_compressed(bundle, disp_coef=np.zeros((1, 60)),
                            force_coef=np.zeros((1, 60)),
                            disp_vt=np.zeros((1, 10)), force_vt=np.zeros((1, 10)))
        arrays = {"roles": np.asarray(["val_design", "val_load", "val_joint"])}
        data = data_mod.R2Data()
        for role, ds in ((r, data.val_slices()[r].dataset) for r in
                         ("val_design", "val_load", "val_joint")):
            n = len(ds)
            arrays[f"{role}_n_nodes"] = np.full(n, ds.n_nodes, dtype=np.int64)
            arrays[f"{role}_n_beams"] = np.full(n, ds.n_beams, dtype=np.int64)
            arrays[f"{role}_disp_abs_sum"] = np.zeros((n, 6))
            arrays[f"{role}_disp_sq_sum"] = np.zeros((n, 6))
            arrays[f"{role}_force_abs_sum"] = np.zeros((n, 12))
            arrays[f"{role}_force_sq_sum"] = np.zeros((n, 12))
        np.savez_compressed(d / "val_errors.npz", **arrays)
        (d / "val_metrics.json").write_text(json.dumps({
            "selection_metric": 0.0,
            "slice_selection": {"val_design": 0.0, "val_load": 0.0, "val_joint": 0.0},
            "slices": {r: {"n_samples": len(data.val_slices()[r].dataset)} for r in
                       ("val_design", "val_load", "val_joint")},
            "reconstruction": {"disp_actual_rank": 1, "force_actual_rank": 1},
        }), encoding="utf-8")
        ident = {"mode": "formal", "model": "ridge_pod", "config_id": cid,
                 "seed": 20261117, "config_sha256": cfg_mod.config_hash(resolved)}
        ident.update(ident_base)
        (d / "run_manifest.json").write_text(json.dumps({
            "status": "COMPLETE", "identity": ident, "selection_metric": 0.0,
            "reload_ok": True, "slice_counts_ok": True, "recompute_ok": True,
            "finite_metrics": True, "checkpoint_sha256": paths.sha256_file(bundle),
        }), encoding="utf-8")
    rec = select.select_ridge(master, root)
    ok = rec["status"] == "FROZEN"
    # A bare manifest without a bundle must not freeze.
    shutil.rmtree(root / "ridge_pod_C1" / "checkpoints")
    rec2 = select.select_ridge(master, root)
    return {"status": rec["status"], "ok": ok,
            "no_bundle_refused": rec2["status"] == "INCOMPLETE"}


def _mock_benchmark_rehearsal(master, smoke: Path, tmp: Path):
    from . import benchmark_eval
    model = "mlp"
    cid = "C1"
    resolved = cfg_mod.resolve_neural(master, model, cid)
    root = tmp / "runs"
    src_ck = smoke / "mlp_c1_smoke/checkpoints/best.pt"
    for seed in (20261117, 20261118, 20261119):
        d = root / f"r2_search_{model}_{cid}_s{seed}"
        (d / "checkpoints").mkdir(parents=True)
        shutil.copy2(src_ck, d / "checkpoints/best.pt")
        ident = {"mode": "formal", "model": model, "config_id": cid, "seed": seed,
                 "config_sha256": cfg_mod.config_hash(resolved),
                 "task_id": f"r2_search_{model}_{cid}_s{seed}"}
        ident.update(_expected_identity())
        (d / "run_manifest.json").write_text(json.dumps({
            "status": "COMPLETE", "identity": ident, "eval_selection": 0.3,
            "checkpoint_sha256": {"best": paths.sha256_file(d / "checkpoints/best.pt"),
                                  "last": "y"},
        }), encoding="utf-8")
    src = root / f"r2_search_{model}_{cid}_s20261117"
    selection = {
        "schema": "r2-config-selection-v1", "model": model, "status": "FROZEN",
        "selected_config_id": cid,
        "selected_config_sha256": cfg_mod.config_hash(resolved),
        "selection_metric": 0.3,
        "selected_run_dir": str(src),
        "selected_run_manifest_sha256": paths.sha256_file(src / "run_manifest.json"),
        "selected_checkpoint_sha256": paths.sha256_file(src / "checkpoints/best.pt"),
        "data_identity": {k: paths.EXPECTED[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "code_sha256": paths.code_identity(),
    }
    sel_path = tmp / "selection_mlp.json"
    sel_path.write_text(json.dumps(selection), encoding="utf-8")
    out = tmp / "rehearsal_mlp.json"
    try:
        benchmark_eval.main(["--model", model, "--selection", str(sel_path),
                             "--runs-root", str(root), "--val-rehearsal",
                             "--max-samples", "20", "--device",
                             "cuda:0" if torch.cuda.is_available() else "cpu",
                             "--out", str(out)])
        rehearsal_ok = out.is_file()
    except SystemExit:
        rehearsal_ok = False
    try:
        benchmark_eval.main(["--model", model, "--selection", str(sel_path),
                             "--runs-root", str(root), "--out", str(tmp / "closed.json")])
        closed_refused = False
    except SystemExit:
        closed_refused = True
    result = _read(out)["results"] if rehearsal_ok else {}
    graphs_ok = all(
        result[r]["per_seed"][0]["disp"]["n_graphs"] == 20
        and result[r]["per_seed"][0]["force"]["n_graphs"] == 20
        for r in ("val_design", "val_load", "val_joint")) if rehearsal_ok else False
    return {"rehearsal_ok": rehearsal_ok, "closed_refused": closed_refused,
            "graph_counts_20": graphs_ok,
            "roles": list(result)}


def _mock_ridge_rehearsal(master, smoke: Path, tmp: Path):
    from . import benchmark_eval
    cid = "C1"
    resolved = cfg_mod.resolve_ridge(master, cid)
    src = smoke / "ridge_smoke/smoke" / f"ridge_pod_{cid}"
    d = tmp / "runs" / f"ridge_pod_{cid}_s20261117"
    (d / "checkpoints").mkdir(parents=True)
    shutil.copy2(src / "checkpoints/ridge_pod.npz", d / "checkpoints/ridge_pod.npz")
    ident = {"mode": "formal", "model": "ridge_pod", "config_id": cid,
             "seed": 20261117, "config_sha256": cfg_mod.config_hash(resolved),
             "task_id": f"r2_search_ridge_pod_{cid}"}
    ident.update(_expected_identity())
    (d / "run_manifest.json").write_text(json.dumps({
        "status": "COMPLETE", "identity": ident, "selection_metric": 0.2,
        "checkpoint_sha256": paths.sha256_file(d / "checkpoints/ridge_pod.npz"),
    }), encoding="utf-8")
    selection = {"schema": "r2-config-selection-v1", "model": "ridge_pod",
                 "status": "FROZEN", "selected_config_id": cid,
                 "selected_config_sha256": cfg_mod.config_hash(resolved),
                 "selection_metric": 0.2,
                 "selected_run_dir": str(d),
                 "selected_run_manifest_sha256": paths.sha256_file(d / "run_manifest.json"),
                 "selected_checkpoint_sha256": paths.sha256_file(d / "checkpoints/ridge_pod.npz"),
                 "data_identity": {k: paths.EXPECTED[k] for k in
                                   ("dataset_manifest_sha256", "t3_stats_sha256",
                                    "loader_sha256", "data_spec_sha256")},
                 "code_sha256": paths.code_identity()}
    sel = tmp / "selection_ridge.json"
    sel.write_text(json.dumps(selection), encoding="utf-8")
    out = tmp / "rehearsal_ridge.json"
    try:
        benchmark_eval.main(["--model", "ridge_pod", "--selection", str(sel),
                             "--runs-root", str(tmp / "runs"), "--val-rehearsal",
                             "--max-samples", "1", "--out", str(out)])
        return {"rehearsal_ok": out.is_file(),
                "roles": list(_read(out)["results"]) if out.is_file() else []}
    except SystemExit as exc:
        return {"rehearsal_ok": False, "error": str(exc)}


def _incomplete_package(tmp: Path):
    tar = tmp / "bad.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        payload = json.dumps({"files": [{"path": "missing.txt", "bytes": 1,
                                         "sha256": "0" * 64}]}).encode()
        info = tarfile.TarInfo("PACKAGE_MANIFEST.json")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    result = verify_package.verify(tar)
    return {"status": result["status"], "refused": result["status"] == "FAIL"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-root", default="outputs/r2_baseline_local")
    ap.add_argument("--out", default="outputs/r2_baseline_local/acceptance.json")
    ap.add_argument("--skip-duplicate-test", action="store_true")
    args = ap.parse_args(argv)
    checks = {}
    master = cfg_mod.load_master()
    data = data_mod.R2Data(verify_release=True)
    _record(checks, "release_identity", paths.check_release_identity)
    _record(checks, "stats_against_splits", data.verify_stats_against_splits)
    _record(checks, "config_matrix", lambda: {
        "neural": [{"model": r["model"], "config_id": r["config_id"],
                    "config_sha256": r["config_sha256"],
                    "n_params": cfg_mod.parameter_count(
                        cfg_mod.build_model(r["model"], r["arch"]))}
                   for r in cfg_mod.neural_matrix(master)],
        "ridge": [{"config_id": r["config_id"], "config_sha256": r["config_sha256"],
                   "rank": r["rank"], "alpha": r["alpha"]}
                  for r in cfg_mod.ridge_matrix(master)],
        "unique_hashes": len({r["config_sha256"] for r in
                              cfg_mod.neural_matrix(master) + cfg_mod.ridge_matrix(master)}),
    })
    for model in cfg_mod.NEURAL_MODELS:
        _record(checks, f"batch_isolation_{model}", lambda m=model: _batch_isolation(data, m))
        _record(checks, f"bn_eval_{model}", lambda m=model: _bn_eval_stable(m))
        _record(checks, f"gradient_{model}", lambda m=model: _grad_nonzero(m))
    _record(checks, "negative_roles", _negative_roles)
    _record(checks, "wrong_stats_rejected", lambda: _wrong_stats(data))

    smoke = Path(args.smoke_root)
    def read_smoke(name):
        p = smoke / name / "run_manifest.json"
        if not p.is_file():
            raise FileNotFoundError(p)
        return _read(p)
    _record(checks, "mlp_smoke", lambda: {
        "status": read_smoke("mlp_c1_smoke")["status"],
        "slices": read_smoke("mlp_c1_smoke")["slice_selection"],
        "best_reload_ok": read_smoke("mlp_c1_smoke")["best_reload_ok"],
        "bn_eval_buffer_stable": read_smoke("mlp_c1_smoke")["bn_eval_buffer_stable"],
        "recompute_abs_diff": read_smoke("mlp_c1_smoke")["recompute_abs_diff"],
    })
    _record(checks, "metric_smoke_multi_batch", lambda: {
        "status": read_smoke("metric_smoke")["status"],
        "recompute_abs_diff": read_smoke("metric_smoke")["recompute_abs_diff"],
        "slice_selection": read_smoke("metric_smoke")["slice_selection"],
        "val_design_graphs": _read(smoke / "metric_smoke/val_metrics.json")
                              ["slices"]["val_design"]["metrics"]["disp"]["n_graphs"],
        "val_design_samples": _read(smoke / "metric_smoke/val_metrics.json")
                               ["slices"]["val_design"]["n_samples"],
    })
    def _fullval():
        m = read_smoke("metric_fullval")
        v = _read(smoke / "metric_fullval/val_metrics.json")
        return {"status": m["status"], "recompute_abs_diff": m["recompute_abs_diff"],
                "counts": {r: [v["slices"][r]["n_samples"],
                               v["slices"][r]["metrics"]["disp"]["n_graphs"],
                               v["slices"][r]["metrics"]["force"]["n_graphs"]]
                           for r in ("val_design", "val_load", "val_joint")}}
    _record(checks, "fullval_graph_counts", _fullval)
    _record(checks, "linearno_smoke", lambda: {
        "status": read_smoke("ln_smoke")["status"],
        "slices": read_smoke("ln_smoke")["slice_selection"],
        "best_reload_ok": read_smoke("ln_smoke")["best_reload_ok"],
        "bn_eval_buffer_stable": read_smoke("ln_smoke")["bn_eval_buffer_stable"],
        "recompute_abs_diff": read_smoke("ln_smoke")["recompute_abs_diff"],
    })
    def cuda_smoke():
        out = {}
        for name in ("mlp_cuda", "ln_cuda"):
            p = smoke / name / "run_manifest.json"
            if p.is_file():
                m = _read(p)
                out[name] = {"status": m["status"], "device": m["device_info"]["device"],
                             "physical_gpu_env": m["device_info"].get("physical_gpu_env"),
                             "peak_gpu_mb": m.get("peak_gpu_mb"),
                             "best_reload_ok": m.get("best_reload_ok")}
        return out
    _record(checks, "cuda_smoke", cuda_smoke)
    _record(checks, "partial_last_batch", lambda: {
        "status": read_smoke("partial_batch")["status"],
        "last_batch_sizes": read_smoke("partial_batch")["last_batch_sizes"],
        "partial": max(read_smoke("partial_batch")["last_batch_sizes"]) <
                   read_smoke("partial_batch")["identity"]["batch_size"],
    })
    _record(checks, "mlp_resume", lambda: {
        "status": read_smoke("mlp_resume")["status"],
        "epochs_completed": read_smoke("mlp_resume")["epochs_completed"],
        "resumed": read_smoke("mlp_resume")["resumed"],
    })
    ridge_runs = []
    for cid in cfg_mod.CONFIG_IDS:
        p = smoke / "ridge_smoke/smoke" / f"ridge_pod_{cid}/run_manifest.json"
        if p.is_file():
            ridge_runs.append(_read(p))
    def _ridge_rec(cid):
        p = smoke / "ridge_smoke/smoke" / f"ridge_pod_{cid}/val_metrics.json"
        return _read(p)["reconstruction"] if p.is_file() else None
    _record(checks, "ridge_smoke", lambda: {
        "n_runs": len(ridge_runs),
        "statuses": [r["status"] for r in ridge_runs],
        "reload_ok": [r["reload_ok"] for r in ridge_runs],
        "recompute_abs_diff": [r["recompute_abs_diff"] for r in ridge_runs],
        "reconstruction": {cid: _ridge_rec(cid) for cid in cfg_mod.CONFIG_IDS},
    })

    def duplicate_refusal():
        run = smoke / "mlp_c1_smoke"
        if not run.is_dir():
            raise FileNotFoundError(run)
        env = dict(os.environ)
        cmd = [sys.executable, "-m", "src.r2_baseline.train_neural",
               "--smoke", "--model", "mlp", "--config-id", "C1", "--seed", "20261117",
               "--device", "cpu", "--epochs", "1", "--max-train-samples", "4",
               "--max-val-samples", "1", "--max-train-batches", "1",
               "--out-root", str(smoke), "--run-dir", str(run)]
        proc = subprocess.run(cmd, cwd=str(paths.MODEL_ROOT), env=env,
                              capture_output=True, text=True, timeout=300)
        return {"returncode": proc.returncode, "stdout": proc.stdout.strip()[-500:],
                "refused": proc.returncode != 0}
    _record(checks, "duplicate_run_refusal", duplicate_refusal)

    def resume_identity_mismatch():
        from . import train_neural
        last = smoke / "mlp_resume/checkpoints/last.pt"
        ck = torch.load(last, map_location="cpu", weights_only=False)
        ident = dict(ck["identity"])
        ident["seed"] = int(ident["seed"]) + 1
        try:
            train_neural._check_resume(ck["identity"], ident)
            return {"rejected": False}
        except train_neural.Refused as exc:
            return {"rejected": True, "error": str(exc)}
    _record(checks, "resume_identity_mismatch", resume_identity_mismatch)

    def schedule():
        batch = _read(Path("remote_jobs/r2_baseline/batch_search.json"))
        rows, cpu = simulate_schedule.simulate(batch["tasks"], 200, 20.0, 130.0)
        return {"gpus": sorted({r["physical_gpu"] for r in rows}),
                "gpu7_used": any(r["physical_gpu"] == 7 for r in rows),
                "gpu0_order": [r["task_id"] for r in rows if r["physical_gpu"] == 0],
                "n_cpu": len(cpu)}
    _record(checks, "schedule_simulation", schedule)
    _record(checks, "mock_select_rank_seed", lambda: _mock_select(master, Path(tempfile.mkdtemp())))
    _record(checks, "benchmark_rehearsal_closed",
            lambda: _mock_benchmark_rehearsal(master, smoke, Path(tempfile.mkdtemp())))
    _record(checks, "ridge_rehearsal",
            lambda: _mock_ridge_rehearsal(master, smoke, Path(tempfile.mkdtemp())))
    _record(checks, "ridge_select", lambda: _mock_ridge_select(master, Path(tempfile.mkdtemp())))

    def package_negative():
        tmp = Path(tempfile.mkdtemp())
        return _incomplete_package(tmp)
    _record(checks, "incomplete_package_refused", package_negative)

    def sync():
        p = Path("remote_jobs/r2_baseline/sync_manifest.json")
        if not p.is_file():
            raise FileNotFoundError(p)
        m = _read(p)
        paths_ = [f["source"] for f in m["manual_data_subset"]["files"]]
        bad = [x for x in paths_ if "benchmark" in x or "confirmation" in x or "blocked" in x]
        return {"n_files": len(paths_), "gib": m["manual_data_subset"]["gib"],
                "forbidden_arrays": bad, "clean": not bad}
    _record(checks, "sync_subset", sync)

    ok = all(v["ok"] for v in checks.values())
    record = {"schema": "r2-local-acceptance-v1",
              "result": "PASS" if ok else "FAIL",
              "checks": checks,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "note": "local acceptance only; not a server preflight"}
    paths.write_json_atomic(Path(args.out), record)
    print(json.dumps({"result": record["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "out": str(args.out)}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
