"""Generate round-7 search tasks: 2 models x 4 configs = 8 (7 first wave + 1 queued)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from . import config as cfg_mod
from . import paths
SEARCH_BATCH = paths.SEARCH_BATCH

# Both C4 configurations start in the first wave; the 8th task (region_all C1)
# is queued behind v3 C1 on GPU6 so it starts after the cheapest first-wave job.
GPU_PLAN = {
    ("v3", "C4"): (0, 0), ("region_all", "C4"): (1, 0),
    ("v3", "C3"): (2, 0), ("region_all", "C3"): (3, 0),
    ("v3", "C2"): (4, 0), ("region_all", "C2"): (5, 0),
    ("v3", "C1"): (6, 0), ("region_all", "C1"): (6, 1),
}

def search_tasks(master):
    tasks = []
    for model in cfg_mod.MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            r = cfg_mod.resolve(master, model, cid)
            gpu, queue = GPU_PLAN[(model, cid)]
            tasks.append({
                "schema": "r2-round7-task-v1",
                "task_id": f"r7_search_{model}_{cid}_s20261117",
                "batch_id": SEARCH_BATCH, "stage": "search",
                "model": model, "config_id": cid,
                "config_sha256": cfg_mod.config_hash(r), "seed": 20261117,
                "physical_gpu": int(gpu), "worker_type": "gpu",
                "queue_order": int(queue), "deterministic": False,
            })
    return tasks

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--out-dir", default="remote_jobs/r2_round7")
    ap.add_argument("--batch", default=SEARCH_BATCH)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config); out = Path(args.out_dir)
    tdir = out / "tasks"; tdir.mkdir(parents=True, exist_ok=True)
    tasks = search_tasks(master)
    for t in tasks: paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
    man = {"schema": "r2-round7-batch-manifest-v1", "batch_id": args.batch,
           "stage": "search", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "data_identity": {k: paths.EXPECTED[k] for k in (
               "dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256", "data_spec_sha256")},
           "gpu_plan": {"physical_gpus_allowed": [0,1,2,3,4,5,6], "gpu7_forbidden": True,
                        "one_process_per_gpu": True, "first_wave_size": 7,
                        "queued_size": 1,
                        "priority": "both C4 in first wave; queued region_all C1 behind v3 C1 on GPU6",
                        "search_assignment": {t["task_id"]: {"physical_gpu": t["physical_gpu"],
                                                             "queue_order": t["queue_order"]}
                                              for t in tasks}},
           "tasks": tasks, "n_tasks": len(tasks), "n_runs_total_planned": 12,
           "n_instances_final": 6}
    paths.write_json_atomic(out / "batch_search.json", man)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks)}, ensure_ascii=False))
    return 0
if __name__ == "__main__": raise SystemExit(main())
