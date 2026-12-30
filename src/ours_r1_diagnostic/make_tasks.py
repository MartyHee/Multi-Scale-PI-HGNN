"""Generate the six frozen P-batch instance task files (one-shot, no overwrite)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path

from . import paths
from .preflight import _expected_batch_tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(paths.REMOTE_JOBS))
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    batch_p = out / "batch_p.json"
    if batch_p.exists() and not args.replace:
        raise SystemExit(f"batch exists; refusing overwrite: {batch_p}")
    tasks = _expected_batch_tasks()
    tdir = out / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        p = tdir / f"{t['task_id']}.json"
        if p.exists() and not args.replace:
            raise SystemExit(f"task exists; refusing overwrite: {p}")
        paths.write_json_atomic(p, t)
    batch = {
        "schema": "ours-study1-p-batch-v1", "batch_id": paths.BATCH_ID,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "formal", "fixture": False, "smoke": False,
        "n_tasks": len(tasks), "physical_gpu_scope": "GPU0 sequential",
        "gpu7_forbidden": True,
        "tasks": tasks,
    }
    paths.write_json_atomic(batch_p, batch)
    print(json.dumps({"batch_id": paths.BATCH_ID, "n_tasks": len(tasks),
                      "batch": str(batch_p)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
