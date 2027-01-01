"""Generate the exact paired-seed G follow-up tasks: G1-G3 x seeds 20261118/19 (6 tasks)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from . import config, paths


def make_task(variant, seed, stage=None, queue_order=0):
    if variant not in paths.TRAIN_VARIANTS:
        raise ValueError(f"no task for variant {variant}")
    if int(seed) not in paths.PAIRED_SEEDS:
        raise ValueError(f"paired task seed must be 20261118 or 20261119, got {seed}")
    stage = "seed" if stage is None else stage
    if stage != "seed":
        raise ValueError("paired follow-up tasks have stage seed")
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
        "stage": "seed",
        "config_sha256": config.config_hash(variant),
        "base_config_sha256": paths.G0_CONFIG_SHA256,
        "seed_scope": "paired_seed_extension",
        "mode": "formal",
        "fixture": False,
        "smoke": False,
        "scheduling": "auto_any_visible_physical_gpu_0_7",
        "queue_order": int(queue_order),
    }


def all_tasks():
    return [make_task(v, s, "seed", i)
            for i, (s, v) in enumerate((s, v) for s in paths.PAIRED_SEEDS for v in paths.TRAIN_VARIANTS)]


def expected_task(variant, seed, stage=None):
    if int(seed) not in paths.PAIRED_SEEDS:
        raise ValueError(f"paired seed unsupported: {seed}")
    if variant not in paths.TRAIN_VARIANTS:
        raise ValueError(variant)
    for t in all_tasks():
        if t["variant_id"] == variant and int(t["seed"]) == int(seed):
            return t
    raise ValueError(f"no paired task for {variant} seed {seed}")


def expected_task_map():
    return {t["task_id"]: t for t in all_tasks()}


def paired_batch():
    tasks = all_tasks()
    return {
        "schema": "ours-study1-g-paired-batch-v1",
        "batch_id": paths.BATCH_ID,
        "mode": "formal",
        "fixture": False,
        "smoke": False,
        "paired_seeds": list(paths.PAIRED_SEEDS),
        "initial_seed_reference": paths.INITIAL_SEED,
        "g0_frozen_reference_seeds": list(paths.ALL_SEEDS),
        "initial_screen_package_sha256": paths.INITIAL_SCREEN_PACKAGE_SHA256,
        "allowed_physical_gpus": list(paths.ALLOWED_PHYSICAL_GPUS),
        "n_tasks": len(tasks),
        "tasks": tasks,
        "note": "G1-G3 paired seeds 20261118/20261119 only; G0 reuses frozen R5/P same-seed references; initial seed 20261117 is not rerun.",
    }


def canonical_json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def task_sha256(task):
    return paths.sha256_file_bytes(canonical_json_bytes(task))


def batch_sha256(batch):
    return paths.sha256_file_bytes(canonical_json_bytes(batch))


def expected_batch_hashes():
    tasks = all_tasks()
    return {
        "batch_sha256": batch_sha256(paired_batch()),
        "task_sha256": {t["task_id"]: task_sha256(t) for t in tasks},
        "task_ids": [t["task_id"] for t in tasks],
    }


def write_tasks(task_dir=None, batch_path=None, replace=False):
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
    batch = paired_batch()
    for t in batch["tasks"]:
        p = task_dir / f"{t['task_id']}.json"
        p.write_bytes(canonical_json_bytes(t))
    batch_path.parent.mkdir(parents=True, exist_ok=True)
    batch_path.write_bytes(canonical_json_bytes(batch))
    return {"task_dir": str(task_dir), "batch_path": str(batch_path),
            "task_ids": [t["task_id"] for t in batch["tasks"]]}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", default=str(paths.TASK_DIR))
    ap.add_argument("--batch", default=str(paths.BATCH_PATH))
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    res = write_tasks(args.task_dir, args.batch, replace=args.replace)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
