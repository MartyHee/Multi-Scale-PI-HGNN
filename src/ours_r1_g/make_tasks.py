"""Generate the exact G initial training tasks (3 variants, seed 20261117) and reserved-seed interface."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
from . import config, paths


def make_task(variant, seed=paths.INITIAL_SEED, stage=None, queue_order=0):
    if variant not in paths.TRAIN_VARIANTS:
        raise ValueError(f"no task for variant {variant}")
    if seed == paths.INITIAL_SEED:
        stage = "search" if stage is None else stage
        if stage != "search":
            raise ValueError("initial seed tasks have stage search")
    elif seed in paths.RESERVED_SEEDS:
        stage = "seed" if stage is None else stage
        if stage != "seed":
            raise ValueError("reserved paired tasks have stage seed")
    else:
        raise ValueError(f"unsupported G seed {seed}")
    meta = paths.VARIANT_META[variant]
    tid = paths.task_identity(variant, seed)
    return {
        "schema": paths.SCHEMA_TASK,
        "batch_id": paths.BATCH_ID,
        "task_id": tid,
        "variant_id": variant,
        "variant": meta["variant"],
        "variant_name": meta["variant"],
        "source": meta["source"],
        "action": meta["action"],
        "model": "graphgps",
        "config_id": "C4",
        "seed": int(seed),
        "stage": stage,
        "config_sha256": config.config_hash(variant),
        "base_config_sha256": paths.G0_CONFIG_SHA256,
        "seed_scope": "initial_single_seed_screen" if seed == paths.INITIAL_SEED else "reserved_paired_extension",
        "mode": "formal",
        "fixture": False,
        "smoke": False,
        "scheduling": "auto_any_visible_physical_gpu_0_7",
        "queue_order": int(queue_order),
    }


def initial_tasks():
    return [make_task(v, paths.INITIAL_SEED, "search", i)
            for i, v in enumerate(paths.TRAIN_VARIANTS)]


def expected_task(variant, seed=paths.INITIAL_SEED, stage=None):
    if seed == paths.INITIAL_SEED:
        for t in initial_tasks():
            if t["variant_id"] == variant:
                return t
        raise ValueError(variant)
    return make_task(variant, seed, stage, 0)


def initial_batch():
    tasks = initial_tasks()
    return {
        "schema": "ours-study1-g-batch-v1",
        "batch_id": paths.BATCH_ID,
        "mode": "formal",
        "fixture": False,
        "smoke": False,
        "seed": paths.INITIAL_SEED,
        "initial_queue": True,
        "reserved_paired_seeds": list(paths.RESERVED_SEEDS),
        "reserved_paired_tasks_generated": False,
        "allowed_physical_gpus": list(paths.ALLOWED_PHYSICAL_GPUS),
        "n_tasks": len(tasks),
        "tasks": tasks,
        "note": "G0 is frozen R5 GraphGPS C4 reference only, not in training queue; paired seeds 20261118/19 are reserved and not generated for the first queue.",
    }


def canonical_json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def task_sha256(task):
    return paths.sha256_file_bytes(canonical_json_bytes(task))


def batch_sha256(batch):
    return paths.sha256_file_bytes(canonical_json_bytes(batch))


def expected_initial_hashes():
    tasks = initial_tasks()
    return {
        "batch_sha256": batch_sha256(initial_batch()),
        "task_sha256": {t["task_id"]: task_sha256(t) for t in tasks},
        "task_ids": [t["task_id"] for t in tasks],
    }


def write_initial(task_dir=None, batch_path=None, replace=False):
    task_dir = Path(task_dir or paths.TASK_DIR)
    batch_path = Path(batch_path or paths.BATCH_PATH)
    if task_dir.exists():
        files = list(task_dir.glob("*.json"))
        if files and not replace:
            raise FileExistsError(f"task directory already has files (use --replace): {task_dir}")
        if replace:
            for p in files:
                p.unlink()
    task_dir.mkdir(parents=True, exist_ok=True)
    batch = initial_batch()
    for t in batch["tasks"]:
        paths.write_json_atomic(task_dir / f"{t['task_id']}.json", t)
    paths.write_json_atomic(batch_path, batch)
    return {"task_dir": str(task_dir), "batch_path": str(batch_path),
            "task_ids": [t["task_id"] for t in batch["tasks"]]}


def write_reserved_extension(variant, seed, task_dir, queue_order=0):
    if seed not in paths.RESERVED_SEEDS:
        raise ValueError("reserved extension seed must be 20261118 or 20261119")
    task = make_task(variant, seed, "seed", queue_order)
    p = Path(task_dir) / f"{task['task_id']}.json"
    if p.exists():
        raise FileExistsError(p)
    paths.write_json_atomic(p, task)
    return task


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", default=str(paths.TASK_DIR))
    ap.add_argument("--batch", default=str(paths.BATCH_PATH))
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    res = write_initial(args.task_dir, args.batch, replace=args.replace)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
