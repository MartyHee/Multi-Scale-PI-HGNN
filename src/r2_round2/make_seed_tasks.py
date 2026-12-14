"""Create round-2 seed tasks from frozen selection records."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config as cfg_mod
from . import make_tasks, paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out-dir", default="remote_jobs/r2_round2")
    ap.add_argument("--batch", default="round2_r2_seed_20261214")
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    sel = paths.read_json(args.selection)
    tasks = make_tasks.seed_tasks(master, sel, args.batch,
                                  paths.sha256_file(Path(args.selection)))
    out = Path(args.out_dir); tdir = out / "tasks"; tdir.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
    manifest = {
        "schema": "r2-round2-batch-manifest-v1",
        "batch_id": args.batch, "stage": "seed",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_sha256": paths.sha256_file(Path(args.selection)),
        "selection": sel, "tasks": tasks, "n_tasks": len(tasks),
    }
    paths.write_json_atomic(out / f"batch_{args.batch}.json", manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks),
                      "selected_config_id": sel.get("selected_config_id"),
                      "model": sel.get("model")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
