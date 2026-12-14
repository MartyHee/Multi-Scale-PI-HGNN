"""Local synthetic end-to-end fixture for selection/seed/package (never formal data)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import make_tasks, package_results, paths, select
from src.r2_baseline import data as data_mod


def _write_val_evidence(run_dir: Path, data, score: float):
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
            score * ds.n_nodes * std["y_disp"] ** 2, (n, 1))
        arrays[f"{role}_force_sq_sum"] = np.tile(
            score * ds.n_beams * std["y_force"] ** 2, (n, 1))
        slices[role] = {"n_samples": n,
                        "metrics": {"disp": {"n_graphs": n}, "force": {"n_graphs": n}}}
    np.savez_compressed(run_dir / "val_errors.npz", **arrays)
    paths.write_json_atomic(run_dir / "val_metrics.json", {
        "selection_metric": score,
        "slice_selection": {r: score for r in paths.VAL_ROLES},
        "slices": slices,
    })


def _write_run(root: Path, master, model, cid, seed, task_id, score, src_dir=None):
    resolved = cfg_mod.resolve(master, model, cid)
    data = data_mod.R2Data()
    train = data.train().dataset; vals = data.val_slices()
    d = root / task_id; d.mkdir(parents=True, exist_ok=True)
    (d / "checkpoints").mkdir(exist_ok=True)
    if src_dir is not None:
        # copy actual model/transform artifacts when supplied (benchmark fixtures)
        for rel in ("checkpoints/tree_model.pkl", "checkpoints/best.pt",
                    "checkpoints/last.pt", "checkpoints/transform.npz",
                    "checkpoints/transform_meta.json", "train_log.csv"):
            s = Path(src_dir) / rel
            if s.is_file():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(s, d / rel)
    if model == "deeponet":
        best = d / "checkpoints/best.pt"; last = d / "checkpoints/last.pt"
        if not best.is_file():
            ident = {"model": model, "config_id": cid, "seed": seed,
                     "config_sha256": cfg_mod.config_hash(resolved)}
            torch.save({"model_state": {"dummy": torch.tensor([1.0])},
                        "identity": ident, "epoch": 0, "best_val": score,
                        "slice_selection": {r: score for r in paths.VAL_ROLES}}, best)
            torch.save({"model_state": {"dummy": torch.tensor([1.0])},
                        "optimizer_state": {}, "identity": ident, "epoch": 0,
                        "next_epoch": 1, "best_val": score, "best_epoch": 0,
                        "no_improve": 0}, last)
        tr = d / "checkpoints/transform.npz"
        if not tr.is_file():
            np.savez_compressed(tr, x=np.zeros(1))
            paths.write_json_atomic(d / "checkpoints/transform_meta.json",
                                    {"key": "fixture", "arrays_digest": "fixture"})
        log = d / "train_log.csv"
        if not log.is_file():
            with log.open("w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["epoch", "val_selection", "best_val", "improved"])
                w.writerow([0, score, score, 1])
        ck = {"best": paths.sha256_file(best), "last": paths.sha256_file(last),
              "transform": paths.sha256_file(tr)}
    else:
        p = d / "checkpoints/tree_model.pkl"; t = d / "checkpoints/transform.npz"
        if not p.is_file():
            p.write_bytes(pickle.dumps({"fixture": task_id}))
        if not t.is_file():
            np.savez_compressed(t, x=np.zeros(1))
            paths.write_json_atomic(d / "checkpoints/transform_meta.json",
                                    {"key": "fixture", "arrays_digest": "fixture"})
        if not (d / "checkpoints/transform_meta.json").is_file():
            paths.write_json_atomic(d / "checkpoints/transform_meta.json",
                                    {"key": "fixture", "arrays_digest": "fixture"})
        ck = {"tree_model": paths.sha256_file(p), "transform": paths.sha256_file(t)}
    _write_val_evidence(d, data, score)
    ident = {
        "schema": "r2-round2-tree-run-identity-v1" if model != "deeponet" else "r2-round2-deeponet-run-identity-v1",
        "mode": "formal", "task_id": task_id, "stage": "search" if task_id.startswith("r2_search_") else "seed",
        "model": model, "config_id": cid, "config_sha256": cfg_mod.config_hash(resolved),
        "seed": int(seed), "run_dir": str(d),
        "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED["loader_sha256"],
        "train_sample_list_sha256": paths.sha256_ids(list(train.sample_ids)),
        "train_sample_count": len(train.sample_ids),
        "val_sample_list_sha256": {r: paths.sha256_ids(list(vals[r].dataset.sample_ids)) for r in paths.VAL_ROLES},
        "val_sample_counts": {r: len(vals[r].dataset) for r in paths.VAL_ROLES},
        "caps": {}, "code_sha256": paths.code_identity(), "transform_key": "fixture",
        "deterministic": bool(resolved.get("deterministic", False)),
    }
    ident["fixture"] = True
    man = {"schema": "fixture", "status": "COMPLETE", "fixture": True, "identity": ident,
           "resolved_config": resolved, "eval_selection": score,
           "checkpoint_sha256": ck, "reload_ok": True,
           "best_epoch": 0, "epochs_completed": 1, "n_params": 1,
           "transform_meta_sha256": paths.sha256_file(d / "checkpoints/transform_meta.json"),
           "val_metrics_sha256": paths.sha256_file(d / "val_metrics.json"),
           "val_evidence_sha256": paths.sha256_file(d / "val_errors.npz")}
    if model == "deeponet":
        man["train_log_sha256"] = paths.sha256_file(d / "train_log.csv")
    paths.write_json_atomic(d / "run_manifest.json", man)
    return man


def build_fixture(root: Path):
    master = cfg_mod.load_master()
    scores = {"C1": 0.9, "C2": 0.7, "C3": 0.8, "C4": 0.6}
    for model in cfg_mod.MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            _write_run(root / "runs", master, model, cid, 20261117,
                       f"r2_search_{model}_{cid}_s20261117", scores[cid])
    sel_dir = root / "selection"; sel_dir.mkdir(exist_ok=True)
    for model in cfg_mod.MODELS:
        rec = select.select_model(master, model, root / "runs", allow_fixture=True)
        if rec["status"] != "FROZEN" or rec["selected_config_id"] != "C4":
            raise RuntimeError(f"fixture selection failed {model}: {rec}")
        paths.write_json_atomic(sel_dir / f"{model}.json", rec)
        if model in ("extratrees", "xgboost", "deeponet"):
            for seed in (20261118, 20261119):
                tid = f"r2_seed_{model}_C4_s{seed}"
                _write_run(root / "runs", master, model, "C4", seed, tid, scores["C4"])
    # task files + seed batches
    tdir = root / "tasks"; tdir.mkdir(exist_ok=True)
    for t in make_tasks.search_tasks(master):
        paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
    paths.write_json_atomic(root / "batch_search.json", {
        "schema": "r2-round2-batch-manifest-v1", "batch_id": "fixture_search",
        "tasks": make_tasks.search_tasks(master)})
    seed_tasks_all = []
    for model in ("extratrees", "xgboost", "deeponet"):
        sp = sel_dir / f"{model}.json"
        ts = make_tasks.seed_tasks(master, paths.read_json(sp), f"fixture_seed_{model}",
                                   paths.sha256_file(sp), allow_fixture=True)
        seed_tasks_all += ts
        for t in ts:
            paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
        paths.write_json_atomic(root / f"batch_fixture_seed_{model}.json", {
            "schema": "r2-round2-batch-manifest-v1", "batch_id": f"fixture_seed_{model}",
            "tasks": ts})
    return sel_dir


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/r2_round2_smoke/e2e")
    args = ap.parse_args(argv)
    root = Path(args.root)
    if root.exists():
        if any(root.iterdir()):
            raise SystemExit(f"fixture root must be new/empty: {root}")
        root.rmdir()
    root.mkdir(parents=True)
    sel = build_fixture(root)
    out = root / "package_full.tar.gz"
    rc = package_results.main(["--runs-root", str(root / "runs"), "--out", str(out),
                               "--mode", "full", "--selection-dir", str(sel),
                               "--allow-fixture"])
    from src.r2_baseline import verify_package
    v = verify_package.verify(out)
    res = {"schema": "r2-round2-e2e-fixture-v1", "root": str(root),
           "selection_models": sorted(p.stem for p in sel.glob("*.json")),
           "n_search_runs": 16, "n_seed_runs": 6,
           "package_result": rc, "package_verify": v["status"],
           "n_files": v.get("n_files")}
    paths.write_json_atomic(root / "e2e_result.json", res)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if (rc == 0 and v["status"] == "PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
