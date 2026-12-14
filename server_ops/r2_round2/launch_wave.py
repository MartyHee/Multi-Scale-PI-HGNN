#!/usr/bin/env python
"""Round-2 queue launcher: DeepONet on GPU 0-3, tree models on CPU slots."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODEL_ROOT))
from src.r2_round2 import paths  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="remote_jobs/r2_round2/batch_search.json")
    ap.add_argument("--task-dir", default="remote_jobs/r2_round2/tasks")
    ap.add_argument("--runs-root", default="outputs/r2_round2/runs")
    ap.add_argument("--cpu-concurrency", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--origin-batch", default="remote_jobs/r2_round2/batch_search.json")
    ap.add_argument("--prebuild-transform", action="store_true")
    ap.add_argument("--preflight-receipt", default=os.environ.get("R2_PREFLIGHT_JSON", ""))
    ap.add_argument("--selection-dir", default=None)
    args = ap.parse_args(argv)
    out_root_early = Path(args.runs_root).resolve().parent
    selection_dir = Path(args.selection_dir or os.environ.get(
        "R2_SELECTION_DIR", str(out_root_early / "selection")))
    batch = paths.read_json(Path(args.batch))
    tasks = list(batch.get("tasks", []))
    if not tasks:
        raise SystemExit("empty batch rejected")
    if int(args.cpu_concurrency) < 1:
        raise SystemExit("cpu-concurrency must be >= 1")
    receipt = args.preflight_receipt or os.environ.get("R2_PREFLIGHT_JSON", "")
    if not receipt or not Path(receipt).is_file():
        raise SystemExit("missing preflight receipt; refusing to launch/prebuild")
    chk = subprocess.run([sys.executable, "-m", "src.r2_round2.preflight",
                          "--validate-receipt", receipt,
                          "--batch", str(Path(args.batch).resolve()),
                          "--origin-batch", str(Path(args.origin_batch).resolve()),
                          "--sync-manifest", os.environ.get(
                              "R2_SYNC_MANIFEST",
                              "remote_jobs/r2_round2/sync_manifest.json"),
                          "--selection-dir", str(selection_dir)],
                         cwd=str(MODEL_ROOT), capture_output=True, text=True)
    if chk.returncode != 0:
        raise SystemExit(f"preflight receipt rejected before launch: {chk.stdout.strip()} {chk.stderr.strip()}")
    if args.only is not None and len(args.only) == 0:
        raise SystemExit("--only requires at least one task id")
    if args.only:
        unknown = sorted(set(args.only) - {t["task_id"] for t in tasks})
        if unknown:
            raise SystemExit(f"unknown --only: {unknown}")
        tasks = [t for t in tasks if t["task_id"] in set(args.only)]
    gpu_q = {}
    cpu_q = []
    for t in tasks:
        p = Path(args.task_dir) / f"{t['task_id']}.json"
        if not p.is_file():
            raise SystemExit(f"missing task file {p}")
        ft = paths.read_json(p)
        for k in ("task_id", "model", "config_id", "seed", "physical_gpu", "config_sha256"):
            if ft.get(k) != t.get(k):
                raise SystemExit(f"task/batch mismatch {t['task_id']} {k}")
        if t.get("physical_gpu") is None:
            cpu_q.append(t)
        else:
            if int(t["physical_gpu"]) not in range(7):
                raise SystemExit(f"bad GPU in {t['task_id']}")
            gpu_q.setdefault(int(t["physical_gpu"]), []).append(t)
    for g in gpu_q:
        gpu_q[g].sort(key=lambda t: t["task_id"])
    cpu_q.sort(key=lambda t: t["task_id"])
    if args.dry_run:
        print("GPU", {g: [t["task_id"] for t in v] for g, v in sorted(gpu_q.items())})
        print("CPU", [t["task_id"] for t in cpu_q])
        return 0
    active_gpu = {}
    active_cpu = {}
    script = str(Path(__file__).with_name("run_task.sh"))
    env = dict(os.environ)
    env["R2_BATCH"] = str(Path(args.batch).resolve())
    env["R2_ORIGIN_BATCH"] = str(Path(args.origin_batch).resolve())
    out_root = out_root_early
    env["R2_OUT_ROOT"] = str(out_root)
    env["R2_SELECTION_DIR"] = str(selection_dir)
    if args.prebuild_transform:
        import subprocess as _sp
        env["R2_PREFLIGHT_JSON"] = receipt
        r = _sp.run([sys.executable, "-m", "src.r2_round2.prebuild_transform",
                     "--out-root", str(out_root), "--preflight-receipt", receipt,
                     "--batch", str(Path(args.batch).resolve()),
                     "--origin-batch", str(Path(args.origin_batch).resolve())],
                    cwd=str(MODEL_ROOT), env=env)
        if r.returncode != 0:
            raise SystemExit("shared transform prebuild failed")
    failures = []
    while any(gpu_q.values()) or cpu_q or active_gpu or active_cpu:
        for g in sorted(gpu_q):
            if g in active_gpu or not gpu_q[g]:
                continue
            t = gpu_q[g].pop(0)
            try:
                active_gpu[g] = (subprocess.Popen(["bash", script, t["task_id"]],
                                                  cwd=str(MODEL_ROOT), env=env), t)
            except Exception as e:
                failures.append({"task_id": t["task_id"], "error": str(e)})
        while len(active_cpu) < args.cpu_concurrency and cpu_q:
            t = cpu_q.pop(0)
            try:
                active_cpu[t["task_id"]] = (subprocess.Popen(
                    ["bash", script, t["task_id"]], cwd=str(MODEL_ROOT), env=env), t)
            except Exception as e:
                failures.append({"task_id": t["task_id"], "error": str(e)})
        if not active_gpu and not active_cpu and not any(gpu_q.values()) and not cpu_q:
            break
        time.sleep(5.0)
        for g in list(active_gpu):
            proc, t = active_gpu[g]
            rc = proc.poll()
            if rc is not None:
                del active_gpu[g]
                if rc != 0:
                    failures.append({"task_id": t["task_id"], "rc": rc})
        for tid in list(active_cpu):
            proc, t = active_cpu[tid]
            rc = proc.poll()
            if rc is not None:
                del active_cpu[tid]
                if rc != 0:
                    failures.append({"task_id": t["task_id"], "rc": rc})
    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": "ALL_DONE"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
