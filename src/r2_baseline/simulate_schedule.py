"""Local simulation of the 7-GPU task queue (no training, no CUDA use)."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import paths


def simulate(tasks, epochs, mlp_sec_per_epoch, ln_sec_per_epoch):
    per_gpu = {}
    for t in tasks:
        gpu = t.get("physical_gpu")
        if gpu is None:
            continue
        if int(gpu) not in range(7):
            raise RuntimeError(f"task {t['task_id']} uses forbidden physical GPU {gpu}")
        per_gpu.setdefault(int(gpu), []).append(t)
    rows = []
    for gpu, items in sorted(per_gpu.items()):
        items = sorted(items, key=lambda t: (int(t.get("queue_order", 0)), t["task_id"]))
        clock = 0.0
        for t in items:
            speed = mlp_sec_per_epoch if t["model"] == "mlp" else ln_sec_per_epoch
            dur = float(epochs) * float(speed)
            rows.append({"physical_gpu": gpu, "queue_order": t.get("queue_order"),
                         "task_id": t["task_id"], "model": t["model"],
                         "config_id": t["config_id"], "start_sec": clock,
                         "end_sec": clock + dur, "duration_sec": dur})
            clock += dur
    cpu = [t for t in tasks if t.get("physical_gpu") is None]
    return rows, cpu


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="remote_jobs/r2_baseline/batch_search.json")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--mlp-sec-per-epoch", type=float, default=20.0)
    ap.add_argument("--ln-sec-per-epoch", type=float, default=130.0)
    ap.add_argument("--out", default="outputs/r2_baseline/schedule_simulation.json")
    args = ap.parse_args(argv)
    batch = paths.read_json(Path(args.batch))
    rows, cpu = simulate(batch["tasks"], args.epochs,
                         args.mlp_sec_per_epoch, args.ln_sec_per_epoch)
    out = {"schema": "r2-schedule-simulation-v1",
           "note": "local projection only; not a server preflight",
           "physical_gpus": sorted({r["physical_gpu"] for r in rows}),
           "gpu7_used": any(r["physical_gpu"] == 7 for r in rows),
           "rows": rows,
           "cpu_tasks": [t["task_id"] for t in cpu],
           "gpu0_order": [r["task_id"] for r in rows if r["physical_gpu"] == 0]}
    paths.write_json_atomic(Path(args.out), out)
    print(json.dumps({"gpus": out["physical_gpus"], "gpu7_used": out["gpu7_used"],
                      "gpu0_order": out["gpu0_order"], "n_gpu_tasks": len(rows),
                      "n_cpu_tasks": len(cpu), "out": str(args.out)}, ensure_ascii=False))
    return 0 if not out["gpu7_used"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
