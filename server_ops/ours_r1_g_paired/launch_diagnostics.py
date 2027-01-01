#!/usr/bin/env python
"""G parallel frozen-result diagnostics scheduler (physical GPU 0-7, one task per card, dynamic refill)."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time, uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.ours_r1_g_paired import paths as gpaths, make_tasks, integrity, data as gdata, preflight as gpf
from server_ops.ours_r1_g_paired import launch_tasks as lt


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=str(gpaths.BATCH_PATH))
    ap.add_argument("--task-dir", default=str(gpaths.TASK_DIR))
    ap.add_argument("--runs-root", default=str(gpaths.G_OUT))
    ap.add_argument("--preflight-receipt", default=os.environ.get("OURS_G_PREFLIGHT_JSON", ""))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-complete", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--gpus", default=None, help="optional comma-separated physical GPU subset contained in external visible set")
    ap.add_argument("--min-free-mib", type=int, default=2000)
    args = ap.parse_args(argv)
    if os.environ.get("OURS_G_PHYSICAL_GPU") not in (None, ""):
        raise SystemExit("diagnostic launcher must not inherit OURS_G_PHYSICAL_GPU; launcher assigns cards per task")
    try:
        visible = lt.parse_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
        visible = lt.parse_gpu_subset(visible, args.gpus)
    except Exception as exc:
        raise SystemExit(str(exc))
    batch = gpaths.read_json(Path(args.batch))
    exp_batch = make_tasks.paired_batch()
    if batch != exp_batch:
        raise SystemExit("diagnostic launcher refuses batch differing from frozen paired 6-task G matrix")
    tasks_all = batch["tasks"]
    if args.only is not None:
        if not args.only:
            raise SystemExit("--only requires at least one task id")
        unknown = set(args.only) - {t["task_id"] for t in tasks_all}
        if unknown:
            raise SystemExit(f"unknown --only tasks: {sorted(unknown)}")
        tasks_all = [t for t in tasks_all if t["task_id"] in set(args.only)]
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise SystemExit("missing preflight receipt; refusing diagnostic launch")
    rv = gpf.validate_receipt(args.preflight_receipt, offline=False)
    if rv.get("result") != "PASS":
        raise SystemExit("diagnostic preflight receipt rejected: " + "; ".join(rv.get("problems", [])[:4]))
    rec = gpaths.read_json(args.preflight_receipt)
    probe_problem = gpf.require_cuda_single_card_problem(rec)
    if probe_problem:
        raise SystemExit("formal G diagnostic launcher requires a cuda_single_card probed receipt: " + probe_problem)
    for t in tasks_all:
        tf = Path(args.task_dir) / f"{t['task_id']}.json"
        if not tf.is_file() or tf.read_bytes() != make_tasks.canonical_json_bytes(t):
            raise SystemExit(f"task file missing/differs: {tf}")
        if rec.get("config_hashes", {}).get(t["variant_id"]) != t["config_sha256"]:
            raise SystemExit(f"task config hash not in receipt: {t['task_id']}")
        if rec.get("task_package", {}).get("task_sha256", {}).get(t["task_id"]) != gpaths.sha256_file(tf):
            raise SystemExit(f"task file not bound by receipt: {t['task_id']}")
    out_root = Path(args.runs_root)
    if args.dry_run or os.environ.get("OURS_G_LAUNCH_DRY_RUN") == "1":
        print(json.dumps({"status": "DRY_RUN_ONLY", "formal_launched": False,
                          "visible_physical_gpus": visible,
                          "queue": [t["task_id"] for t in tasks_all],
                          "n_tasks": len(tasks_all), "mode": "dry-run",
                          "allowed_physical_gpus": list(gpaths.ALLOWED_PHYSICAL_GPUS)}, ensure_ascii=False))
        return 0
    out_root = out_root.resolve()
    logs = out_root / "logs"; logs.mkdir(parents=True, exist_ok=True)
    summary = gdata.validate_data()
    script = str(Path(__file__).with_name("diagnose.sh"))
    original_n = len(tasks_all)
    pending = []; skipped_existing = []; initial_failures = []
    for t in tasks_all:
        tid = t["task_id"]
        tr = out_root / "runs" / tid
        di = out_root / "diagnostics" / tid
        # diagnostics only consume strict-valid COMPLETE formal training runs
        tprobs, tinfo = integrity.validate_training_run(
            tr, t, canonical_summary=summary, allow_test_fixture=False,
            require_completion=True, check_receipt=True)
        if tprobs or not tinfo or not tinfo.get("ok"):
            initial_failures.append({"task_id": tid, "error": "training run not eligible for diagnostics: " + str(tprobs[:4]),
                                     "problems": tprobs[:8]})
            continue
        if di.exists():
            dprobs, dinfo = integrity.validate_diagnostic_dir(
                di, t, tr, canonical_summary=summary, allow_test_fixture=False)
            if not dprobs and dinfo and dinfo.get("ok"):
                if args.skip_complete:
                    skipped_existing.append({"task_id": tid, "valid": True,
                                             "reason": "diagnostic strict completion validation passed"})
                    continue
                initial_failures.append({"task_id": tid, "error": "existing valid diagnostic dir; use --skip-complete to reuse"})
                continue
            initial_failures.append({"task_id": tid, "error": "existing diagnostic dir invalid; preserved",
                                     "problems": dprobs[:8]})
            continue
        pending.append(t)

    def spawn(t, gpu, resume_path):
        tid = t["task_id"]; variant = t["variant_id"]
        env = dict(os.environ)
        env.update({
            "CUDA_VISIBLE_DEVICES": str(gpu), "OURS_G_PHYSICAL_GPU": str(gpu),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OURS_G_PREFLIGHT_JSON": str(Path(args.preflight_receipt).resolve()),
            "OURS_G_OUT_ROOT": str(out_root),
            "OURS_G_TASK_DIR": str(Path(args.task_dir).resolve()),
            "OURS_G_BATCH": str(Path(args.batch).resolve()),
            "OURS_G_LAUNCH_DRY_RUN": "0",
        })
        lf = logs / f"diagnose_{tid}.{uuid.uuid4().hex[:8]}.log"
        fh = lf.open("ab")
        try:
            p = subprocess.Popen(["bash", script, variant, str(t["seed"]), str(gpu)], cwd=str(PROJECT), env=env,
                                 stdout=fh, stderr=subprocess.STDOUT)
        finally:
            fh.close()
        p.log_file = str(lf)
        return p

    def verify_completion(t, gpu, rc):
        tid = t["task_id"]; di = out_root / "diagnostics" / tid; tr = out_root / "runs" / tid
        if not di.is_dir():
            return {"ok": False, "problems": [f"child rc=0 but diagnostic output missing: {di}"]}
        probs, info = integrity.validate_diagnostic_dir(
            di, t, tr, canonical_summary=summary, allow_test_fixture=False)
        if probs or not info or not info.get("ok"):
            return {"ok": False, "problems": probs[:5] or ["diagnostic validation not ok"]}
        return {"ok": True, "problems": []}

    sched = lt.ParallelScheduler(visible, spawn,
                                 free_mem_fn=lambda: lt.query_free_memory_mib(visible),
                                 min_free_mib=args.min_free_mib,
                                 mem_query_interval=5.0, verify_fn=verify_completion)
    result = sched.run(pending)
    failures = initial_failures + list(result["failures"])
    for f in failures:
        lf = f.get("log_file")
        if not lf:
            tid = f.get("task_id", "")
            cand = sorted(logs.glob(f"diagnose_{tid}.*.log"), key=lambda p: p.stat().st_mtime)
            lf = str(cand[-1]) if cand else None
        f["log_file"] = lf
        if lf and Path(lf).is_file():
            try:
                f["log_tail"] = Path(lf).read_text(encoding="utf-8", errors="replace")[-2000:]
            except Exception:
                pass
    completed = result["completed"]; skipped = skipped_existing + result["skipped"]
    all_done = bool(not failures and len(completed) + len(skipped) == original_n and original_n > 0)
    out = {
        "status": "ALL_DONE" if all_done else "FAILED",
        "completed": completed, "skipped": skipped, "failures": failures,
        "assignments": result["assignments"], "elapsed_sec": result["elapsed_sec"],
        "waiting_for_memory_observed": result["waiting_for_memory_observed"],
        "wait_events": result["wait_events"],
        "last_gpu_unavailable_reasons": result["last_gpu_unavailable_reasons"],
        "visible_physical_gpus": visible, "batch_id": gpaths.BATCH_ID,
        "n_tasks_requested": original_n, "n_scheduled": len(pending),
    }
    gpaths.write_json_atomic(out_root / "diagnostic_assignments.json", out)
    print(json.dumps(out, ensure_ascii=False))
    return 0 if all_done else 2


if __name__ == "__main__":
    raise SystemExit(main())
