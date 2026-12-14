"""Generate round-2 search/seed task manifests."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths

SEARCH_BATCH = "round2_r2_search_20261214"
SEED_MODELS = ("extratrees", "xgboost", "deeponet")
GPU_SEARCH = {"deeponet": {"C1": 0, "C2": 1, "C3": 2, "C4": 3}}
GPU_SEED = {"deeponet": {20261118: 0, 20261119: 1}}


def search_tasks(master) -> list[dict]:
    tasks = []
    for model in cfg_mod.MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            r = cfg_mod.resolve(master, model, cid)
            gpu = GPU_SEARCH.get(model, {}).get(cid)
            tasks.append({
                "schema": "r2-round2-task-v1",
                "task_id": f"r2_search_{model}_{cid}_s20261117",
                "batch_id": SEARCH_BATCH, "stage": "search",
                "model": model, "config_id": cid,
                "config_sha256": cfg_mod.config_hash(r),
                "seed": 20261117,
                "physical_gpu": gpu,
                "worker_type": "gpu" if gpu is not None else "cpu",
                "queue_order": cfg_mod.CONFIG_IDS.index(cid),
                "deterministic": bool(r.get("deterministic", False)),
            })
    return tasks


def seed_tasks(master, selection: dict, batch: str, selection_sha256: str, allow_fixture: bool = False) -> list[dict]:
    if selection.get("status") != "FROZEN":
        raise RuntimeError("selection is not FROZEN")
    if selection.get("fixture") and not allow_fixture:
        raise RuntimeError("fixture selection cannot create production seed tasks")
    model = selection["model"]
    if model not in SEED_MODELS:
        return []
    cid = selection.get("selected_config_id")
    if cid not in cfg_mod.CONFIG_IDS:
        raise RuntimeError("invalid selected config")
    r = cfg_mod.resolve(master, model, cid)
    if selection.get("selected_config_sha256") != cfg_mod.config_hash(r):
        raise RuntimeError("selection config hash mismatch")
    run_dir = Path(selection.get("selected_run_dir", ""))
    man = run_dir / "run_manifest.json"
    if not man.is_file() or paths.sha256_file(man) != selection.get("selected_run_manifest_sha256"):
        raise RuntimeError("selection source manifest missing/SHA mismatch")
    ck = (run_dir / ("checkpoints/best.pt" if model == "deeponet"
                     else "checkpoints/tree_model.pkl"))
    if not ck.is_file() or paths.sha256_file(ck) != selection.get("selected_checkpoint_sha256"):
        raise RuntimeError("selection source checkpoint missing/SHA mismatch")
    tasks = []
    for seed in (20261118, 20261119):
        gpu = GPU_SEED.get(model, {}).get(seed)
        tasks.append({
            "schema": "r2-round2-task-v1",
            "task_id": f"r2_seed_{model}_{cid}_s{seed}",
            "batch_id": batch, "stage": "seed", "model": model,
            "config_id": cid, "config_sha256": cfg_mod.config_hash(r),
            "seed": int(seed), "physical_gpu": gpu,
            "worker_type": "gpu" if gpu is not None else "cpu",
            "queue_order": 0,
            "depends_on_selection_sha256": selection_sha256,
        })
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--out-dir", default="remote_jobs/r2_round2")
    ap.add_argument("--batch", default=SEARCH_BATCH)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    out = Path(args.out_dir); tdir = out / "tasks"; tdir.mkdir(parents=True, exist_ok=True)
    tasks = search_tasks(master)
    for t in tasks:
        paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
    manifest = {
        "schema": "r2-round2-batch-manifest-v1",
        "batch_id": args.batch, "stage": "search",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_identity": {k: paths.EXPECTED[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256")},
        "gpu_plan": {"physical_gpus_allowed": [0, 1, 2, 3, 4, 5, 6],
                     "gpu7_forbidden": True,
                     "deeponet_search": {c: c for c in range(4)},
                     "deeponet_seed": {0: 20261118, 1: 20261119}},
        "cpu_plan": {"concurrency_default": 4,
                     "models": ["extratrees", "xgboost", "histgb"],
                     "threads_per_process": 1},
        "tasks": tasks,
        "n_tasks": len(tasks),
        "n_instances_final": 10,
    }
    paths.write_json_atomic(out / "batch_search.json", manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
