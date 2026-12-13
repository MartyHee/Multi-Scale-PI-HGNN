"""Create seed-18/19 tasks only from a frozen validation selection record."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config as cfg_mod
from . import make_tasks
from . import paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out-dir", default="remote_jobs/r2_baseline")
    ap.add_argument("--batch", default="round1_r2_seed_20261213")
    ap.add_argument("--runs-root", default=None)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    selection = paths.read_json(args.selection)
    tasks = make_tasks.build_seed_tasks(master, selection, args.batch,
                                          paths.sha256_file(Path(args.selection)))
    out = Path(args.out_dir)
    task_dir = out / "tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    for task in tasks:
        paths.write_json_atomic(task_dir / f"{task['task_id']}.json", task)
    manifest = {
        "schema": "r2-batch-manifest-v1",
        "batch_id": args.batch,
        "stage": "seed",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_sha256": paths.sha256_file(Path(args.selection)),
        "selection": selection,
        "tasks": tasks,
        "n_tasks": len(tasks),
    }
    paths.write_json_atomic(out / f"batch_{args.batch}.json", manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks),
                      "selected_config_id": selection.get("selected_config_id"),
                      "model": selection.get("model")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
