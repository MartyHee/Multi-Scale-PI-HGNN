#!/usr/bin/env python
"""Round-6 queue launcher: GPU 0-6 only, one process per GPU, 7 forbidden."""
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
from src.r2_round6 import paths  # noqa: E402


def _check_visible_gpu_env(tasks, env):
    """Respect outer CUDA_VISIBLE_DEVICES; explicitly empty set is refused."""
    if "CUDA_VISIBLE_DEVICES" not in env:
        return None
    raw = env.get("CUDA_VISIBLE_DEVICES") or ""
    if not raw.strip():
        raise SystemExit("empty CUDA_VISIBLE_DEVICES refused; no GPU visible")
    allowed = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok.isdigit():
            raise SystemExit(f"unsupported CUDA_VISIBLE_DEVICES entry: {tok!r}")
        allowed.add(int(tok))
    need = {int(t["physical_gpu"]) for t in tasks
            if t.get("physical_gpu") is not None}
    missing = sorted(need - allowed)
    if missing:
        raise SystemExit(
            f"task physical GPU(s) {missing} outside CUDA_VISIBLE_DEVICES={raw}")
    return sorted(allowed)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="remote_jobs/r2_round6/batch_search.json")
    ap.add_argument("--task-dir", default="remote_jobs/r2_round6/tasks")
    ap.add_argument("--runs-root", default="outputs/r2_round6/runs")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--origin-batch", default="remote_jobs/r2_round6/batch_search.json")
    ap.add_argument("--preflight-receipt", default=os.environ.get("R2_PREFLIGHT_JSON", ""))
    ap.add_argument("--selection-dir", default=None)
    args = ap.parse_args(argv)
    out_root = Path(args.runs_root).resolve().parent
    selection_dir = Path(args.selection_dir or os.environ.get(
        "R2_SELECTION_DIR", str(out_root / "selection")))
    batch = paths.read_json(Path(args.batch))
    tasks = list(batch.get("tasks", []))
    if not tasks:
        raise SystemExit("empty batch rejected")
    receipt = args.preflight_receipt or os.environ.get("R2_PREFLIGHT_JSON", "")
    if not receipt or not Path(receipt).is_file():
        raise SystemExit("missing preflight receipt; refusing to launch")
    chk = subprocess.run([
        sys.executable, "-m", "src.r2_round6.preflight", "--validate-receipt", receipt,
        "--batch", str(Path(args.batch).resolve()),
        "--origin-batch", str(Path(args.origin_batch).resolve()),
        "--task-dir", str(Path(args.task_dir).resolve()),
        "--runs-root", str(out_root / "runs"),
        "--sync-manifest", os.environ.get("R2_SYNC_MANIFEST",
                                          "remote_jobs/r2_round6/sync_manifest.json"),
        "--selection-dir", str(selection_dir)],
        cwd=str(MODEL_ROOT), capture_output=True, text=True)
    if chk.returncode != 0:
        raise SystemExit(f"preflight receipt rejected: {chk.stdout.strip()} {chk.stderr.strip()}")
    if args.only is not None and len(args.only) == 0:
        raise SystemExit("--only requires at least one task id")
    if args.only:
        unknown = sorted(set(args.only) - {t["task_id"] for t in tasks})
        if unknown:
            raise SystemExit(f"unknown --only: {unknown}")
        tasks = [t for t in tasks if t["task_id"] in set(args.only)]
    _check_visible_gpu_env(tasks, os.environ)
    if len(tasks) > 7 and batch.get("stage") == "search" and any(
            t.get("queue_order", 0) > 0 for t in tasks):
        # Launch at most 7 initially; queued tasks start as GPUs free.
        pass
    queues = {g: [] for g in range(7)}
    for t in tasks:
        g = t.get("physical_gpu")
        if g is None or int(g) not in range(7):
            raise SystemExit(f"bad/forbidden physical GPU in {t.get('task_id')}: {g}")
        p = Path(args.task_dir) / f"{t['task_id']}.json"
        if not p.is_file():
            raise SystemExit(f"missing task file {p}")
        ft = paths.read_json(p)
        for k in ("task_id", "model", "config_id", "seed", "physical_gpu", "config_sha256"):
            if ft.get(k) != t.get(k):
                raise SystemExit(f"task/batch mismatch {t['task_id']} {k}")
        queues[int(g)].append(dict(t))
    for g in queues:
        queues[g].sort(key=lambda t: (int(t.get("queue_order", 0)), t["task_id"]))
    if args.dry_run:
        print(json.dumps({"initial_wave": {str(g): [t["task_id"] for t in q[:1]]
                                           for g, q in sorted(queues.items()) if q},
                          "queued_after_first": {str(g): [t["task_id"] for t in q[1:]]
                                                 for g, q in sorted(queues.items()) if len(q) > 1}},
                         ensure_ascii=False))
        return 0
    script = str(Path(__file__).with_name("run_task.sh"))
    env = dict(os.environ)
    env["R2_BATCH"] = str(Path(args.batch).resolve())
    env["R2_ORIGIN_BATCH"] = str(Path(args.origin_batch).resolve())
    env["R2_TASK_DIR"] = str(Path(args.task_dir).resolve())
    env["R2_OUT_ROOT"] = str(out_root)
    env["R2_SELECTION_DIR"] = str(selection_dir)
    env["R2_PREFLIGHT_JSON"] = receipt
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    active = {}
    failures = []
    while any(queues.values()) or active:
        for g in range(7):
            if g in active or not queues[g]:
                continue
            t = queues[g].pop(0)
            try:
                active[g] = (subprocess.Popen(
                    ["bash", script, t["task_id"]], cwd=str(MODEL_ROOT), env=env), t)
            except Exception as exc:  # noqa: BLE001
                failures.append({"task_id": t["task_id"], "error": str(exc)})
        if not active and not any(queues.values()):
            break
        time.sleep(3.0)
        for g in list(active):
            proc, t = active[g]
            rc = proc.poll()
            if rc is not None:
                del active[g]
                if rc != 0:
                    # Preserve each task's exact nonzero return code.
                    failures.append({"task_id": t["task_id"], "rc": rc})
    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": "ALL_DONE"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
