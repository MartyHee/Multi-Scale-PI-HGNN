"""Launch the two DeepONet follow-up seed runs (20261118/19) on the original
training path using supplement-aware preflight validation.

The child command is the unmodified src.r2_round2.train_deeponet training
path.  Deterministic reload switches are never exported to training.  Every
nonzero exit code (including rc=2 FAILED_ACCEPTANCE) is preserved and
reported per task; nothing is globally ignored.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import paths
from . import supplement_common as sc

MODEL_ROOT = paths.MODEL_ROOT


def _preflight_check(args, task_file):
    cmd = [sys.executable, "-m", "src.r2_round2.preflight_reload",
           "--validate-receipt", args.preflight_receipt,
           "--batch", str(Path(args.batch).resolve()),
           "--origin-batch", str(Path(args.origin_batch).resolve()),
           "--selection-dir", str(Path(args.selection_dir).resolve()),
           "--supplement-root", str(Path(args.supplement_root).resolve()),
           "--runs-root", str(Path(args.runs_root).resolve()),
           "--sync-manifest", str(Path(args.sync_manifest).resolve()),
           "--task-file", str(Path(task_file).resolve()),
           "--physical-gpu", str(args.physical_gpu_for_task)]
    if args.allow_fixture:
        cmd.append("--allow-fixture")
    p = subprocess.run(cmd, cwd=str(MODEL_ROOT), capture_output=True, text=True)
    return p.returncode, (p.stdout.strip() or p.stderr.strip())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--task-dir", default="remote_jobs/r2_round2/tasks")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--origin-batch", required=True)
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--supplement-root", required=True)
    ap.add_argument("--sync-manifest", default=sc.RELOAD_SYNC_MANIFEST_REL)
    ap.add_argument("--preflight-receipt", required=True)
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--min-free-mib", type=int,
                    default=int(os.environ.get("R2_MIN_FREE_MIB", "2000")))
    ap.add_argument("--allow-fixture", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    batch = paths.read_json(Path(args.batch))
    tasks = list(batch.get("tasks", []))
    if len(tasks) != 2:
        raise SystemExit("seed batch must contain exactly two tasks")
    out_root = Path(args.out_root)
    log_dir = out_root / "seed_launch_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = {}
    results = []
    failures = []
    for t in tasks:
        tid = t.get("task_id")
        model = t.get("model")
        phys = t.get("physical_gpu")
        if model != "deeponet" or phys is None:
            failures.append({"task_id": tid, "error": "launcher supports deeponet GPU seed tasks only"})
            continue
        if int(phys) not in (0, 1):
            failures.append({"task_id": tid, "error": f"unexpected seed GPU {phys}"})
            continue
        tf = Path(args.task_dir) / f"{tid}.json"
        if not tf.is_file():
            failures.append({"task_id": tid, "error": f"missing task file {tf}"})
            continue
        args.physical_gpu_for_task = int(phys)
        rc_chk, out_chk = _preflight_check(args, tf)
        if rc_chk != 0:
            failures.append({"task_id": tid, "rc": 6, "stage": "preflight_reload_validation",
                             "detail": out_chk[:1000]})
            continue
        # GPU free memory check (same rule as original run_task.sh).
        try:
            smi = subprocess.run(
                ["nvidia-smi", f"--id={phys}", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
            free = int(smi.stdout.strip().splitlines()[0].strip())
        except Exception as exc:  # noqa: BLE001
            failures.append({"task_id": tid, "rc": 5, "stage": "gpu_memory_query",
                             "error": str(exc)})
            continue
        if free < int(args.min_free_mib):
            failures.append({"task_id": tid, "rc": 5, "stage": "gpu_memory_low",
                             "free_mib": free, "min_free_mib": args.min_free_mib})
            continue
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(phys)
        env["R2_PHYSICAL_GPU"] = str(phys)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        # Never extend deterministic reload switches into training.
        env.pop("CUBLAS_WORKSPACE_CONFIG", None)
        cmd = [sys.executable, "-m", "src.r2_round2.train_deeponet",
               "--task-file", str(tf.resolve()),
               "--out-root", str(out_root.resolve()),
               "--processed-root", str(Path(args.processed_root).resolve()),
               "--device", "cuda:0"]
        log_path = log_dir / f"{tid}.log"
        if args.dry_run:
            results.append({"task_id": tid, "physical_gpu": int(phys),
                            "dry_run": True, "cmd": cmd})
            continue
        fh = log_path.open("wb")
        p = subprocess.Popen(cmd, cwd=str(MODEL_ROOT), env=env,
                             stdout=fh, stderr=subprocess.STDOUT)
        procs[tid] = (p, fh, int(phys), log_path)
    for tid, (p, fh, phys, log_path) in procs.items():
        rc = p.wait()
        fh.close()
        mp = Path(args.runs_root) / tid / "run_manifest.json"
        manifest = None
        if mp.is_file():
            try:
                m = paths.read_json(mp)
                manifest = {"status": m.get("status"),
                            "reload_ok": m.get("reload_ok"),
                            "error": m.get("error")}
            except Exception as exc:  # noqa: BLE001
                manifest = {"manifest_error": str(exc)}
        item = {"task_id": tid, "physical_gpu": phys, "rc": rc,
                "manifest": manifest, "log": str(log_path)}
        if rc == 2 and manifest and manifest.get("status") == "FAILED_ACCEPTANCE":
            item["next_step"] = ("if only original reload_ok=false, run the same "
                                 "independent reload_acceptance on this run")
        results.append(item)
        if rc != 0:
            failures.append(item)
    ok = not failures
    rec = {"schema": "r2-round2-supplement-seed-launch-v1",
           "result": "PASS" if ok else "FAIL",
           "results": results, "failures": failures,
           "created_utc": sc.utc_now()}
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
