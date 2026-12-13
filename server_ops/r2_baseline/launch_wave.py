#!/usr/bin/env python
"""Launch the 7-GPU search queue (one process per physical GPU at a time).

A task is skipped only when its run manifest proves a formal COMPLETE run with
matching identity and a present, SHA-matching best checkpoint.  Free-memory
query failure is fatal; insufficient memory waits for release.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODEL_ROOT))
from src.r2_baseline import config as cfg_mod  # noqa: E402
from src.r2_baseline import paths  # noqa: E402


def free_mib(gpu: int) -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True, timeout=10)
        return int(out.strip().splitlines()[0])
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"cannot query free memory on GPU {gpu}: {exc}") from exc


def _validate_task(task: dict, task_dir: Path, batch_task: dict | None = None) -> None:
    for key in ("task_id", "model", "config_id", "seed", "config_sha256"):
        if key not in task:
            raise RuntimeError(f"task missing {key}: {task}")
    p = task_dir / f"{task['task_id']}.json"
    if not p.is_file():
        raise RuntimeError(f"missing task file: {p}")
    file_task = paths.read_json(p)
    if file_task.get("task_id") != task["task_id"]:
        raise RuntimeError(f"task file identity mismatch: {p}")
    for key in ("model", "config_id", "seed", "physical_gpu", "config_sha256"):
        if file_task.get(key) != task.get(key):
            raise RuntimeError(f"task file/batch mismatch for {task['task_id']}: {key}")
    gpu = task.get("physical_gpu")
    if gpu is None or int(gpu) not in range(7):
        raise RuntimeError(f"task {task['task_id']} has invalid physical GPU {gpu}")


def _valid_complete(task: dict, runs_root: Path) -> bool:
    man_path = runs_root / task["task_id"] / "run_manifest.json"
    if not man_path.is_file():
        return False
    try:
        m = paths.read_json(man_path)
        ident = m.get("identity", {})
        if m.get("status") != "COMPLETE" or ident.get("mode") != "formal":
            return False
        for key in ("task_id", "model", "config_id", "seed"):
            if ident.get(key) != task.get(key):
                return False
        if ident.get("config_sha256") != task.get("config_sha256"):
            return False
        if ident.get("dataset_manifest_sha256") != paths.EXPECTED["dataset_manifest_sha256"]:
            return False
        if ident.get("t3_stats_sha256") != paths.EXPECTED["t3_stats_sha256"]:
            return False
        ck = runs_root / task["task_id"] / "checkpoints/best.pt"
        rec = (m.get("checkpoint_sha256") or {}).get("best")
        if not (runs_root / task["task_id"] / "val_metrics.json").is_file():
            return False
        if not (runs_root / task["task_id"] / "val_errors.npz").is_file():
            return False
        return bool(ck.is_file() and rec and paths.sha256_file(ck) == rec)
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="remote_jobs/r2_baseline/batch_search.json")
    ap.add_argument("--task-dir", default="remote_jobs/r2_baseline/tasks")
    ap.add_argument("--runs-root", default="outputs/r2_baseline/runs")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--min-free-mib", type=int, default=2000)
    ap.add_argument("--poll-sec", type=float, default=10.0)
    ap.add_argument("--origin-batch", default="remote_jobs/r2_baseline/batch_search.json")
    args = ap.parse_args(argv)
    batch = paths.read_json(Path(args.batch))
    if batch.get("schema") != "r2-batch-manifest-v1":
        raise SystemExit("invalid batch schema")
    task_dir = Path(args.task_dir)
    runs_root = Path(args.runs_root)
    all_tasks = [t for t in batch.get("tasks", []) if t.get("physical_gpu") is not None]
    if not all_tasks:
        raise SystemExit("batch has no GPU tasks")
    ids = [t["task_id"] for t in all_tasks]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate task IDs in batch")
    for t in all_tasks:
        try:
            _validate_task(t, task_dir, t)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(str(exc)) from exc
    if args.only:
        unknown = sorted(set(args.only) - set(ids))
        if unknown:
            raise SystemExit(f"unknown --only task IDs: {unknown}")
        all_tasks = [t for t in all_tasks if t["task_id"] in set(args.only)]
        if not all_tasks:
            raise SystemExit("--only selected no tasks")
    first_id = "r2_search_mlp_C1_s20261117"
    first_task = next((t for t in all_tasks if t["task_id"] == first_id), None)
    if first_task is not None and not _valid_complete(first_task, runs_root):
        raise SystemExit("first item MLP C1 is not a validated formal COMPLETE run; "
                         "run run_first.sh and inspect it before the seven-card wave")
    tasks = []
    for t in all_tasks:
        if _valid_complete(t, runs_root):
            print(f"[skip] validated complete: {t['task_id']}", flush=True)
        else:
            tasks.append(t)
    queues = {}
    for t in tasks:
        queues.setdefault(int(t["physical_gpu"]), []).append(t)
    for gpu in queues:
        queues[gpu].sort(key=lambda t: (int(t.get("queue_order", 0)), t["task_id"]))
    if args.dry_run:
        for gpu in sorted(queues):
            print(gpu, [t["task_id"] for t in queues[gpu]])
        return 0
    active = {}
    failures = []
    script = str(Path(__file__).with_name("run_task.sh"))
    while any(queues.values()) or active:
        for gpu in sorted(list(queues)):
            if gpu in active or not queues.get(gpu):
                continue
            try:
                fm = free_mib(gpu)
            except Exception as exc:  # noqa: BLE001
                failures.append({"gpu": gpu, "error": str(exc)})
                print(f"[fatal] {exc}", flush=True)
                return 2
            if fm < args.min_free_mib:
                print(f"[wait] GPU {gpu} free={fm} MiB", flush=True)
                continue
            task = queues[gpu].pop(0)
            env = dict(__import__("os").environ)
            env["R2_BATCH"] = str(Path(args.batch).resolve())
            env["R2_ORIGIN_BATCH"] = str(Path(args.origin_batch).resolve())
            env.setdefault("R2_SELECTION_DIR", str(MODEL_ROOT / "outputs/r2_baseline/selection"))
            try:
                proc = subprocess.Popen(["bash", script, task["task_id"]],
                                        cwd=str(MODEL_ROOT), env=env)
            except Exception as exc:  # noqa: BLE001
                failures.append({"task_id": task["task_id"], "gpu": gpu,
                                 "error": f"launch failed: {exc}"})
                continue
            active[gpu] = (proc, task)
            print(f"[start] gpu={gpu} {task['task_id']} pid={proc.pid}", flush=True)
        if not active and not any(queues.values()):
            break
        time.sleep(args.poll_sec)
        for gpu in list(active):
            proc, task = active[gpu]
            code = proc.poll()
            if code is None:
                continue
            del active[gpu]
            print(f"[exit] gpu={gpu} {task['task_id']} code={code}", flush=True)
            if code != 0:
                failures.append({"task_id": task["task_id"], "gpu": gpu, "code": code})
    if failures:
        print(json.dumps({"failures": failures}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": "ALL_DONE"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
