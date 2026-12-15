"""Generate round-3 search task manifests (12 = 3 models x 4 configs)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths

SEARCH_BATCH = "round3_r3_search_20261215"


def search_tasks(master) -> list[dict]:
    tasks = []
    idx = 0
    for model in cfg_mod.MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            r = cfg_mod.resolve(master, model, cid)
            slot = idx % 7
            wave = idx // 7
            tasks.append({
                "schema": "r2-round3-task-v1",
                "task_id": f"r2_search_{model}_{cid}_s20261117",
                "batch_id": SEARCH_BATCH, "stage": "search",
                "model": model, "config_id": cid,
                "config_sha256": cfg_mod.config_hash(r),
                "seed": 20261117,
                "physical_gpu": slot,
                "worker_type": "gpu",
                "queue_order": wave,
                "deterministic": False,
            })
            idx += 1
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--out-dir", default="remote_jobs/r2_round3")
    ap.add_argument("--batch", default=SEARCH_BATCH)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    out = Path(args.out_dir)
    tdir = out / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    tasks = search_tasks(master)
    for t in tasks:
        paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
    manifest = {
        "schema": "r2-round3-batch-manifest-v1",
        "batch_id": args.batch, "stage": "search",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "gpu_plan": {
            "physical_gpus_allowed": [0, 1, 2, 3, 4, 5, 6],
            "gpu7_forbidden": True,
            "one_process_per_gpu": True,
            "first_wave_size": 7,
            "search_assignment": {t["task_id"]: t["physical_gpu"] for t in tasks},
            "seed_policy": "free GPU fills remaining queued tasks; max 6 seed tasks",
        },
        "tasks": tasks, "n_tasks": len(tasks),
        "n_runs_total_planned": 18,
        "n_instances_final": 9,
    }
    paths.write_json_atomic(out / "batch_search.json", manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
