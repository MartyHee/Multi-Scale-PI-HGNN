#!/usr/bin/env python
"""G batch parallel GPU0-7 training scheduler: external visibility, memory gating, recovery and strict completion."""
from __future__ import annotations
import argparse, json, math, os, subprocess, sys, time, uuid
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.ours_r1_g_paired import paths as gpaths, make_tasks, integrity, preflight as gpf


def parse_visible_devices(env_value=None):
    """Return allowed physical GPU ids in 0-7.

    Unset (None) defaults to 0-7.  Explicit empty/whitespace, invalid,
    duplicate or out-of-range device sets are rejected (never expanded).
    """
    if env_value is None:
        return list(gpaths.ALLOWED_PHYSICAL_GPUS)
    if not isinstance(env_value, str) or not env_value.strip():
        raise ValueError("empty CUDA_VISIBLE_DEVICES refused; explicit empty set is not widened to 0-7")
    toks = [x.strip() for x in env_value.split(",")]
    if any(not x.isdigit() for x in toks):
        raise ValueError(f"invalid CUDA_VISIBLE_DEVICES: {env_value!r}")
    ids = [int(x) for x in toks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate CUDA_VISIBLE_DEVICES entries: {env_value!r}")
    if any(i not in gpaths.ALLOWED_PHYSICAL_GPUS for i in ids):
        raise ValueError(f"visible physical GPU outside allowed 0-7: {env_value!r}")
    return ids



def parse_gpu_subset(visible, spec):
    """Intersect-free explicit GPU subset for cross-launcher mutual exclusion.

    None means use the externally visible set unchanged. An explicit subset must be
    non-empty, valid 0-7 ids, and fully contained in the externally visible set;
    it can never widen or override an external restriction.
    """
    if spec is None:
        return list(visible)
    req = parse_visible_devices(spec)
    if not req:
        raise ValueError("explicit empty GPU subset refused")
    vis_set = set(int(g) for g in visible)
    out = [g for g in visible if int(g) in set(req)]
    if set(out) != set(req):
        raise ValueError(f"requested GPU subset {req} is not contained in external visible set {visible}")
    return out

def query_free_memory_mib(visible_ids):
    """Best-effort nvidia-smi query; returns {physical_id: free_mib} or None."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]
        p = subprocess.run(cmd, capture_output=True, timeout=15)
        if p.returncode != 0:
            return None
        text = (p.stdout or b"").decode("utf-8", errors="replace")
        out = {}
        for line in text.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].replace(".", "", 1).isdigit():
                idx = int(parts[0]); free = int(float(parts[1]))
                if idx in visible_ids:
                    out[idx] = free
        return out if out else None
    except Exception:
        return None


class ParallelScheduler:
    """One task per physical GPU, ready tasks dispatched concurrently, refill on completion.

    Unknown/missing memory readings never dispatch that GPU; GPUs with known
    sufficient free memory continue to be used.  Lookups can be throttled by
    mem_query_interval and waiting reasons are recorded.
    """
    def __init__(self, visible_ids, spawn_fn=None, *, free_mem_fn=None, min_free_mib=2000,
                 poll_sleep=0.02, poll_fn=None, log_fn=None, max_wall_sec=None,
                 mem_query_interval=0.0, verify_fn=None):
        self.visible_ids = list(visible_ids)
        if not self.visible_ids or any(g not in gpaths.ALLOWED_PHYSICAL_GPUS for g in self.visible_ids):
            raise ValueError("visible physical GPU set invalid")
        self.spawn_fn = spawn_fn
        self.free_mem_fn = free_mem_fn or (lambda: None)
        self.min_free_mib = int(min_free_mib)
        self.sleep = poll_fn or (lambda s: time.sleep(s))
        self.poll_sleep = float(poll_sleep)
        self.log = log_fn or (lambda *a, **k: None)
        self.max_wall_sec = max_wall_sec
        self.mem_query_interval = float(mem_query_interval)
        self.verify_fn = verify_fn
        self._last_mem_query_mono = None
        self._cached_free = None
        self._last_eligible = []
        self._last_reasons = {}
        self.wait_events = []

    def _query_free(self):
        now = time.monotonic()
        if self.mem_query_interval > 0 and self._last_mem_query_mono is not None and \
                (now - self._last_mem_query_mono) < self.mem_query_interval:
            return self._cached_free
        try:
            free = self.free_mem_fn()
        except Exception as exc:
            free = None
            self._last_reasons = {g: f"memory query exception: {exc}" for g in self.visible_ids}
        self._last_mem_query_mono = now
        self._cached_free = free
        return free

    def _eligible(self):
        free = self._query_free()
        reasons = {}
        out = []
        if not isinstance(free, dict) or not free:
            reasons = {g: "memory query unavailable (no dispatch)" for g in self.visible_ids}
            self._last_reasons = reasons
            self._last_eligible = []
            return []
        for g in self.visible_ids:
            if g not in free:
                reasons[g] = "missing memory reading (no dispatch)"
                continue
            v = free[g]
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                reasons[g] = "invalid memory reading (no dispatch)"
                continue
            if float(v) < self.min_free_mib:
                reasons[g] = f"free {float(v):.1f} MiB < {self.min_free_mib} MiB"
                continue
            out.append(g)
        self._last_reasons = reasons
        self._last_eligible = out
        return out

    def _record_wait(self, pending, running, slots_note):
        sig = (tuple(t["task_id"] for t in pending), tuple(sorted(running)),
               tuple(sorted((str(k), str(v)) for k, v in self._last_reasons.items())),
               slots_note)
        if self.wait_events and self.wait_events[-1].get("_sig") == sig:
            return
        ev = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "pending": [t["task_id"] for t in pending], "running_gpus": sorted(running),
              "eligible_gpus_after_query": list(self._last_eligible),
              "unavailable_reasons": {str(k): v for k, v in self._last_reasons.items()},
              "slots_note": slots_note, "_sig": sig}
        self.wait_events.append(ev)
        if len(self.wait_events) > 200:
            self.wait_events = self.wait_events[-200:]

    def run(self, tasks, *, resume_map=None, skip_fn=None, verify_fn=None, required_gpu_map=None):
        verify_fn = verify_fn or self.verify_fn
        pending = [dict(t) for t in tasks]
        resume_map = dict(resume_map or {})
        required_gpu_map = dict(required_gpu_map or {})
        running = {}
        completed = []; skipped = []; failures = []; assignments = []
        self.wait_events = []
        waiting_for_mem = False
        t0 = time.time()
        while pending or running:
            if self.max_wall_sec is not None and time.time() - t0 > self.max_wall_sec:
                failures.append({"error": "scheduler wall timeout",
                                 "pending": [t["task_id"] for t in pending]})
                break
            # retire finished handles; rc=0 must be backed by real completion evidence
            for gpu in list(running):
                ent = running[gpu]; h = ent["handle"]
                rc = h.poll()
                if rc is not None:
                    ent["rc"] = rc
                    verified = True; vprobs = []
                    if rc == 0 and verify_fn is not None:
                        try:
                            vr = verify_fn(ent["task"], gpu, rc)
                            verified = bool(vr.get("ok"))
                            vprobs = list(vr.get("problems", []))[:5]
                        except Exception as exc:
                            verified = False; vprobs = [f"completion verification exception: {exc}"]
                    if rc == 0 and verified:
                        completed.append(ent["task"]["task_id"])
                    else:
                        failures.append({
                            "task_id": ent["task"]["task_id"], "gpu": gpu, "rc": rc,
                            "log_file": ent.get("log_file"),
                            "error": ("child rc=0 but no valid completion evidence: " +
                                      "; ".join(vprobs)) if rc == 0 else f"child rc={rc}",
                            "problems": vprobs})
                    a = {k: ent.get(k) for k in ("task_id", "gpu", "pid", "log_file",
                                                 "assigned_at", "rc")}
                    a["completion_verified"] = bool(verified and rc == 0)
                    assignments.append(a)
                    self.log(f"DONE task={ent['task']['task_id']} gpu={gpu} rc={rc} verified={verified}")
                    del running[gpu]
            eligible = [g for g in self._eligible() if g not in running]
            if pending and not eligible:
                waiting_for_mem = True
            # dispatch skip requests first, then assign eligible free GPUs
            progress = True
            while pending and progress:
                progress = False
                # skip/block handling without consuming a GPU
                if skip_fn is not None:
                    new_pending = []
                    for t in pending:
                        sk = skip_fn(t)
                        if sk and sk.get("valid"):
                            skipped.append({"task_id": t["task_id"], **sk})
                            self.log(f"SKIP task={t['task_id']}")
                            progress = True
                        elif sk and sk.get("block"):
                            failures.append({"task_id": t["task_id"],
                                             "error": sk.get("error", "existing run blocked")})
                            self.log(f"BLOCK task={t['task_id']}")
                            progress = True
                        else:
                            new_pending.append(t)
                    pending = new_pending
                free_slots = [g for g in self._eligible() if g not in running]
                if not free_slots:
                    break
                for i, t in enumerate(pending):
                    req = required_gpu_map.get(t["task_id"])
                    if req is not None and req not in free_slots:
                        continue
                    gpu = req if req is not None else free_slots[0]
                    pending.pop(i)
                    if gpu in free_slots:
                        free_slots.remove(gpu)
                    tid = t["task_id"]
                    resume_path = resume_map.get(tid)
                    h = self.spawn_fn(t, gpu, resume_path)
                    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                    ent = {"task": t, "handle": h, "task_id": tid, "gpu": gpu,
                           "pid": getattr(h, "pid", None), "log_file": getattr(h, "log_file", None),
                           "assigned_at": now, "resumed": bool(resume_path)}
                    running[gpu] = ent
                    self.log(f"START task={tid} gpu={gpu} pid={ent['pid']} resume={bool(resume_path)}")
                    progress = True
                    break
            if pending and not running and not eligible:
                self._record_wait(pending, running, "no_eligible_gpu")
            elif pending and running and not [g for g in eligible if g not in running]:
                self._record_wait(pending, running, "all_eligible_gpus_busy")
            if not pending and not running:
                break
            self.sleep(self.poll_sleep)
        return {"status": "ALL_DONE" if not failures and len(completed) + len(skipped) == len(tasks) else "FAILED",
                "completed": completed, "skipped": skipped, "failures": failures,
                "assignments": assignments, "elapsed_sec": round(time.time() - t0, 3),
                "waiting_for_memory_observed": bool(waiting_for_mem or self.wait_events),
                "wait_events": [{k: v for k, v in ev.items() if k != "_sig"} for ev in self.wait_events],
                "last_gpu_unavailable_reasons": {str(k): v for k, v in self._last_reasons.items()}}


def _load_batch(batch_path):
    batch = gpaths.read_json(Path(batch_path))
    if batch.get("mode") != "formal" or batch.get("fixture") is not False or batch.get("smoke") is not False:
        raise SystemExit("launcher refuses non-formal/fixture/smoke batch")
    exp = make_tasks.paired_batch()
    if batch != exp:
        raise SystemExit("batch differs from frozen paired 6-task G matrix")
    tasks = batch["tasks"]
    if len(tasks) != 6 or {t["task_id"] for t in tasks} != {t["task_id"] for t in make_tasks.all_tasks()}:
        raise SystemExit("paired batch must contain exact 6 G tasks")
    return tasks


def _validate_task_file(task, task_dir):
    p = Path(task_dir) / f"{task['task_id']}.json"
    if not p.is_file():
        raise SystemExit(f"missing task file {p}")
    obj = gpaths.read_json(p)
    if obj != task or p.read_bytes() != make_tasks.canonical_json_bytes(task):
        raise SystemExit(f"task file differs from frozen batch: {p}")
    probs = integrity.validate_task_obj(obj, task["variant_id"], task["seed"])
    if probs:
        raise SystemExit("task invalid: " + "; ".join(probs[:4]))
    return p



def prepare_existing_tasks(tasks_all, out_root, *, skip_complete=False, resume=False,
                           visible=None, allow_test_fixture=False, required_gpu_map=None):
    """Unified existing-directory decision: strict skip, valid RUNNING resume, else block.

    Production main always calls with allow_test_fixture=False; explicit test-fixture
    states are only accepted by local routing tests that pass the flag directly.
    """
    out_root = Path(out_root).resolve()
    pending = []; skipped = []; failures = []; resume_map = {}
    for t in tasks_all:
        t = dict(t)
        tid = t["task_id"]; rd = out_root / "runs" / tid
        if not rd.exists():
            pending.append(t); continue
        cprobs, cinfo = integrity.validate_training_run(
            rd, t, allow_test_fixture=allow_test_fixture,
            require_completion=True, check_receipt=True)
        if not cprobs and cinfo and cinfo.get("ok"):
            if skip_complete:
                skipped.append({"task_id": tid, "valid": True,
                                "reason": "strict completion validation passed"})
                continue
            failures.append({"task_id": tid, "error": "existing valid complete run directory; use --skip-complete to reuse",
                             "problems": []})
            continue
        if resume:
            rprobs, rinfo = integrity.inspect_resume_run(
                rd, t, allow_test_fixture=allow_test_fixture)
            if rprobs:
                failures.append({"task_id": tid, "error": "resume state invalid: " + "; ".join(rprobs[:5]),
                                 "problems": rprobs[:8]})
                continue
            req = rinfo.get("required_gpu")
            if visible is not None and req not in visible:
                failures.append({"task_id": tid,
                                 "error": f"resume identity requires physical GPU {req} not in visible {visible}",
                                 "problems": []})
                continue
            if required_gpu_map is not None:
                required_gpu_map[tid] = req
            resume_map[tid] = str(Path(rinfo["last_path"]).resolve())
            pending.append(t)
            continue
        if skip_complete:
            failures.append({"task_id": tid,
                             "error": "existing dir failed strict completion validation: " + str(cprobs[:3]),
                             "problems": cprobs[:8]})
        else:
            manp = rd / "run_manifest.json"
            hint = "existing run directory present"
            try:
                if manp.is_file() and gpaths.read_json(manp).get("status") == "COMPLETE":
                    hint = ("existing manifest COMPLETE lacks valid completion evidence; preserve dir and use "
                            "run_task.py --reconcile-completed via recover.sh")
            except Exception:
                pass
            failures.append({"task_id": tid, "error": hint, "problems": cprobs[:5]})
    return pending, skipped, failures, resume_map

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=str(gpaths.BATCH_PATH))
    ap.add_argument("--task-dir", default=str(gpaths.TASK_DIR))
    ap.add_argument("--runs-root", default=str(gpaths.G_OUT))
    ap.add_argument("--preflight-receipt", default=os.environ.get("OURS_G_PREFLIGHT_JSON", ""))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-complete", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--gpus", default=None, help="optional comma-separated physical GPU subset contained in external visible set")
    ap.add_argument("--min-free-mib", type=int, default=2000)
    args = ap.parse_args(argv)
    if os.environ.get("OURS_G_PHYSICAL_GPU") not in (None, ""):
        raise SystemExit("launcher must not inherit OURS_G_PHYSICAL_GPU; launcher assigns cards per task")
    try:
        visible = parse_visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
        visible = parse_gpu_subset(visible, args.gpus)
    except Exception as exc:
        raise SystemExit(str(exc))
    tasks_all = _load_batch(args.batch)
    task_files = {t["task_id"]: _validate_task_file(t, args.task_dir) for t in tasks_all}
    if args.only is not None:
        if not args.only:
            raise SystemExit("--only requires at least one task id")
        unknown = set(args.only) - set(task_files)
        if unknown:
            raise SystemExit(f"unknown --only tasks: {sorted(unknown)}")
        tasks_all = [t for t in tasks_all if t["task_id"] in set(args.only)]
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise SystemExit("missing preflight receipt; refusing to launch")
    rv = gpf.validate_receipt(args.preflight_receipt, offline=False)
    if rv.get("result") != "PASS":
        raise SystemExit("preflight receipt rejected: " + "; ".join(rv.get("problems", [])[:4]))
    rec = gpaths.read_json(args.preflight_receipt)
    probe_problem = gpf.require_cuda_single_card_problem(rec)
    if probe_problem:
        raise SystemExit("formal G launcher requires a cuda_single_card probed preflight receipt: " + probe_problem)
    for t in tasks_all:
        if rec.get("config_hashes", {}).get(t["variant_id"]) != t["config_sha256"]:
            raise SystemExit(f"task config hash not in receipt: {t['task_id']}")
        if rec.get("task_package", {}).get("task_sha256", {}).get(t["task_id"]) != gpaths.sha256_file(task_files[t["task_id"]]):
            raise SystemExit(f"task file not bound by receipt: {t['task_id']}")
    out_root = Path(args.runs_root)
    if args.dry_run or os.environ.get("OURS_G_LAUNCH_DRY_RUN") == "1":
        print(json.dumps({"status": "DRY_RUN_ONLY", "formal_launched": False,
                          "visible_physical_gpus": visible, "queue": [t["task_id"] for t in tasks_all],
                          "n_tasks": len(tasks_all), "mode": "dry-run",
                          "allowed_physical_gpus": list(gpaths.ALLOWED_PHYSICAL_GPUS)}, ensure_ascii=False))
        return 0
    out_root = out_root.resolve()
    logs = out_root / "logs"; logs.mkdir(parents=True, exist_ok=True)
    assign_path = out_root / "launch_assignments.json"
    script = str(Path(__file__).with_name("run_task.sh"))
    original_n = len(tasks_all)
    required_gpu_map = {}
    pending, skipped_existing, initial_failures, resume_map = prepare_existing_tasks(
        tasks_all, out_root, skip_complete=args.skip_complete, resume=args.resume,
        visible=visible, allow_test_fixture=False, required_gpu_map=required_gpu_map)

    def spawn(t, gpu, resume_path):
        tid = t["task_id"]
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
        if resume_path:
            env["OURS_G_RESUME"] = str(Path(resume_path).resolve())
        else:
            env.pop("OURS_G_RESUME", None)
        lf = logs / f"{tid}.{uuid.uuid4().hex[:8]}.log"
        fh = lf.open("ab")
        try:
            p = subprocess.Popen(["bash", script, tid], cwd=str(PROJECT), env=env,
                                 stdout=fh, stderr=subprocess.STDOUT)
        finally:
            fh.close()
        p.log_file = str(lf)
        return p

    def verify_completion(t, gpu, rc):
        tid = t["task_id"]; rd = out_root / "runs" / tid
        if not rd.is_dir():
            return {"ok": False, "problems": [f"child rc=0 but output directory missing: {rd}"]}
        probs, info = integrity.validate_training_run(
            rd, t, allow_test_fixture=False, require_completion=True, check_receipt=True)
        if probs or not info or not info.get("ok"):
            return {"ok": False, "problems": probs[:5] or ["completion validation returned not ok"]}
        req_gpu = required_gpu_map.get(tid)
        if req_gpu is not None and str(req_gpu) != str(gpu):
            return {"ok": False, "problems": [f"resumed task assigned GPU mismatch: required {req_gpu} vs {gpu}"]}
        if req_gpu is not None:
            try:
                man = gpaths.read_json(rd / "run_manifest.json")
                vis = man.get("identity", {}).get("physical_gpu_visible")
                if str(vis) != str(gpu):
                    return {"ok": False, "problems": [f"resumed/assigned physical GPU mismatch: identity {vis} vs {gpu}"]}
            except Exception as exc:
                return {"ok": False, "problems": [f"completion identity read failed: {exc}"]}
        return {"ok": True, "problems": []}

    sched = ParallelScheduler(visible, spawn,
                              free_mem_fn=lambda: query_free_memory_mib(visible),
                              min_free_mib=args.min_free_mib,
                              mem_query_interval=5.0, verify_fn=verify_completion)
    result = sched.run(pending, resume_map=resume_map, required_gpu_map=required_gpu_map)
    failures = initial_failures + list(result["failures"])
    def _log_tail(path):
        try:
            p = Path(path)
            return p.read_text(encoding="utf-8", errors="replace")[-2000:] if p.is_file() else ""
        except Exception:
            return ""
    for f in failures:
        lf = f.get("log_file")
        if not lf:
            cand = sorted(logs.glob(f"{f.get('task_id','')}.*.log"), key=lambda p: p.stat().st_mtime)
            lf = str(cand[-1]) if cand else None
        f["log_file"] = lf
        if lf:
            f["log_tail"] = _log_tail(lf)
    completed = result["completed"]; skipped = skipped_existing + result["skipped"]
    all_done = bool(not failures and len(completed) + len(skipped) == original_n and original_n > 0)
    out_result = {
        "status": "ALL_DONE" if all_done else "FAILED",
        "completed": completed, "skipped": skipped, "failures": failures,
        "assignments": result["assignments"], "elapsed_sec": result["elapsed_sec"],
        "waiting_for_memory_observed": result["waiting_for_memory_observed"],
        "wait_events": result["wait_events"],
        "last_gpu_unavailable_reasons": result["last_gpu_unavailable_reasons"],
        "visible_physical_gpus": visible, "batch_id": gpaths.BATCH_ID,
        "n_tasks_requested": original_n, "n_scheduled": len(pending),
        "resume_tasks": {k: v for k, v in resume_map.items()},
        "required_gpu_map": {k: v for k, v in required_gpu_map.items()},
    }
    gpaths.write_json_atomic(assign_path, out_result)
    print(json.dumps(out_result, ensure_ascii=False))
    return 0 if all_done else 2


if __name__ == "__main__":
    raise SystemExit(main())
