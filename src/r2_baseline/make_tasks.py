"""Generate the frozen round-1 search task package (7 physical GPUs, 0-6)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from . import config as cfg_mod
from . import paths

BATCH = "round1_r2_search_20261213"
GPU_PLAN = {
    ("mlp", "C1"): {"physical_gpu": 0, "queue_order": 0},
    ("mlp", "C2"): {"physical_gpu": 0, "queue_order": 1},
    ("mlp", "C3"): {"physical_gpu": 1, "queue_order": 0},
    ("mlp", "C4"): {"physical_gpu": 2, "queue_order": 0},
    ("linearno", "C1"): {"physical_gpu": 3, "queue_order": 0},
    ("linearno", "C2"): {"physical_gpu": 4, "queue_order": 0},
    ("linearno", "C3"): {"physical_gpu": 5, "queue_order": 0},
    ("linearno", "C4"): {"physical_gpu": 6, "queue_order": 0},
}


def build_search_tasks(master) -> List[dict]:
    tasks = []
    for model in cfg_mod.NEURAL_MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            resolved = cfg_mod.resolve_neural(master, model, cid)
            plan = GPU_PLAN[(model, cid)]
            tasks.append({
                "schema": "r2-task-v1",
                "task_id": f"r2_search_{model}_{cid}_s20261117",
                "batch_id": BATCH,
                "stage": "search",
                "model": model,
                "config_id": cid,
                "config_sha256": cfg_mod.config_hash(resolved),
                "seed": 20261117,
                "physical_gpu": plan["physical_gpu"],
                "queue_order": plan["queue_order"],
                "device": "cuda:0",
                "deterministic": True,
            })
    for cid in cfg_mod.CONFIG_IDS:
        resolved = cfg_mod.resolve_ridge(master, cid)
        tasks.append({
            "schema": "r2-task-v1",
            "task_id": f"r2_search_ridge_pod_{cid}",
            "batch_id": BATCH,
            "stage": "search_cpu",
            "model": "ridge_pod",
            "config_id": cid,
            "config_sha256": cfg_mod.config_hash(resolved),
            "seed": 20261117,
            "physical_gpu": None,
            "queue_order": cfg_mod.CONFIG_IDS.index(cid),
            "device": "cpu",
            "deterministic": True,
            "deterministic_note": "one fit record; seeds declared but not repeated",
        })
    return tasks


def build_seed_tasks(master, selection: dict, batch: str, selection_sha256: str | None = None) -> List[dict]:
    if selection.get("status") != "FROZEN":
        raise RuntimeError(f"selection is not FROZEN: {selection.get('status')}")
    model = selection["model"]
    if model not in cfg_mod.NEURAL_MODELS:
        return []
    cid = selection.get("selected_config_id")
    if cid not in cfg_mod.CONFIG_IDS:
        raise RuntimeError("selection has no valid config id")
    resolved = cfg_mod.resolve_neural(master, model, cid)
    if selection.get("selected_config_sha256") != cfg_mod.config_hash(resolved):
        raise RuntimeError("selection config hash no longer matches the master config")
    # Bind the selection to the actual source run, manifest and checkpoint.
    run_dir = Path(selection.get("selected_run_dir", ""))
    man_path = run_dir / "run_manifest.json"
    ck_path = run_dir / "checkpoints/best.pt"
    if not man_path.is_file() or not ck_path.is_file():
        raise RuntimeError("selection source run or checkpoint is missing")
    if paths.sha256_file(man_path) != selection.get("selected_run_manifest_sha256"):
        raise RuntimeError("selection source run manifest SHA mismatch")
    if paths.sha256_file(ck_path) != selection.get("selected_checkpoint_sha256"):
        raise RuntimeError("selection source checkpoint SHA mismatch")
    man = paths.read_json(man_path)
    ident = man.get("identity", {})
    if (man.get("status") != "COMPLETE" or ident.get("mode") != "formal"
            or ident.get("model") != model or ident.get("config_id") != cid
            or int(ident.get("seed", -1)) != 20261117
            or ident.get("config_sha256") != cfg_mod.config_hash(resolved)):
        raise RuntimeError("selection source run identity is not the frozen seed-17 winner")
    if abs(float(man.get("eval_selection", float("nan")))
           - float(selection.get("selection_metric", float("nan")))) > 1e-9:
        raise RuntimeError("selection score no longer matches source run")
    plan = {20261118: 0, 20261119: 1} if model == "mlp" else {20261118: 2, 20261119: 3}
    tasks = []
    for seed, gpu in plan.items():
        tasks.append({
            "schema": "r2-task-v1",
            "task_id": f"r2_seed_{model}_{cid}_s{seed}",
            "batch_id": batch,
            "stage": "seed",
            "model": model,
            "config_id": cid,
            "config_sha256": cfg_mod.config_hash(resolved),
            "seed": int(seed),
            "physical_gpu": int(gpu),
            "queue_order": 0,
            "device": "cuda:0",
            "depends_on_selection_sha256": selection_sha256 or paths.sha256_json(selection),
        })
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--out-dir", default="remote_jobs/r2_baseline")
    ap.add_argument("--batch", default=BATCH)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    out = Path(args.out_dir)
    task_dir = out / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_search_tasks(master)
    for task in tasks:
        paths.write_json_atomic(task_dir / f"{task['task_id']}.json", task)
    manifest = {
        "schema": "r2-batch-manifest-v1",
        "batch_id": args.batch,
        "stage": "search",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_identity": {
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
        },
        "gpu_plan": {
            "physical_gpus_allowed": [0, 1, 2, 3, 4, 5, 6],
            "gpu7_forbidden": True,
            "single_task_per_gpu": True,
            "gpu0_order": ["r2_search_mlp_C1_s20261117", "r2_search_mlp_C2_s20261117"],
            "cpu_ridge": [f"r2_search_ridge_pod_{c}" for c in cfg_mod.CONFIG_IDS],
        },
        "tasks": tasks,
        "n_neural_tasks": 8,
        "n_cpu_tasks": 4,
    }
    paths.write_json_atomic(out / "batch_search.json", manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks),
                      "task_dir": str(task_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
