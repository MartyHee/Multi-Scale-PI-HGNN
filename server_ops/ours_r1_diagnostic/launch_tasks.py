#!/usr/bin/env python
"""Sequential GPU0 P-batch launcher with strict explicit argument/evidence handling."""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from src.ours_r1_diagnostic import paths, preflight as pf, integrity, data as data_mod, task_state


def _check_visible_env():
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        raw = os.environ.get("CUDA_VISIBLE_DEVICES") or ""
        if not raw.strip():
            raise SystemExit("empty CUDA_VISIBLE_DEVICES refused; no GPU visible")
        toks = [x.strip() for x in raw.split(",")]
        if any(not x.isdigit() for x in toks):
            raise SystemExit(f"invalid CUDA_VISIBLE_DEVICES: {raw!r}")
        if "7" in toks:
            raise SystemExit("GPU7 forbidden")
        if toks != ["0"]:
            raise SystemExit("P batch launcher permits only CUDA_VISIBLE_DEVICES=0")
    if "R2_PHYSICAL_GPU" in os.environ:
        rp = os.environ.get("R2_PHYSICAL_GPU") or ""
        if rp != "":
            if not rp.isdigit():
                raise SystemExit(f"invalid R2_PHYSICAL_GPU: {rp!r}")
            if rp == "7":
                raise SystemExit("GPU7 forbidden (R2_PHYSICAL_GPU=7)")
            if rp != "0":
                raise SystemExit(f"R2_PHYSICAL_GPU conflicts with required physical GPU0: {rp}")


def _check_env_conflicts(args_resolved):
    pairs = (
        ("OURS_P_PREFLIGHT_JSON", args_resolved["receipt"]),
        ("OURS_P_OUT_ROOT", args_resolved["runs_root"]),
        ("OURS_P_TASK_DIR", args_resolved["task_dir"]),
    )
    for key, value in pairs:
        if key in os.environ and os.environ.get(key):
            envp = Path(os.environ[key]).resolve()
            if envp != Path(value).resolve():
                raise SystemExit(f"{key} conflicts with explicit launcher argument: {envp} != {Path(value).resolve()}")
        elif key in os.environ and not os.environ.get(key):
            raise SystemExit(f"{key} is set empty but explicit argument is {value}")


def _run_validation(receipt):
    p = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_diagnostic.preflight",
                        "--validate-receipt", receipt], cwd=str(PROJECT),
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"preflight receipt rejected: {p.stdout.strip()} {p.stderr.strip()}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=str(paths.BATCH_PATH))
    ap.add_argument("--task-dir", default=str(paths.TASK_DIR))
    ap.add_argument("--runs-root", default=str(paths.ROUND_ROOT))
    ap.add_argument("--preflight-receipt", default=os.environ.get("OURS_P_PREFLIGHT_JSON", ""))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-complete", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args(argv)
    args_resolved = {
        "receipt": str(Path(args.preflight_receipt).resolve()) if args.preflight_receipt else "",
        "runs_root": str(Path(args.runs_root).resolve()),
        "task_dir": str(Path(args.task_dir).resolve()),
        "batch": str(Path(args.batch).resolve()),
    }
    _check_env_conflicts(args_resolved)
    _check_visible_env()
    batch = paths.read_json(Path(args.batch))
    if batch.get("mode") != "formal" or batch.get("fixture") is not False or batch.get("smoke") is not False:
        raise SystemExit("launcher refuses non-formal/smoke/fixture batch")
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise SystemExit("missing preflight receipt; refusing to launch")
    expected = {t["task_id"]: t for t in pf._expected_batch_tasks()}
    tasks = list(batch.get("tasks", []))
    if len(tasks) != 6 or {t.get("task_id") for t in tasks} != set(expected):
        raise SystemExit("batch must be exact six formal tasks")
    for t in tasks:
        tid = t["task_id"]
        tp = pf.exact_type_value_problems(t, expected[tid], f"batch task {tid}")
        if tp:
            raise SystemExit("; ".join(tp[:5]))
        if t["physical_gpu"] != 0:
            raise SystemExit(f"task {tid} must use physical GPU0")
        fp = Path(args.task_dir) / f"{tid}.json"
        if not fp.is_file():
            raise SystemExit(f"missing task file {fp}")
        ft = paths.read_json(fp)
        fprob = pf.exact_type_value_problems(ft, expected[tid], f"task file {fp.name}")
        if fprob:
            raise SystemExit("; ".join(fprob[:5]))
    if args.only is not None:
        if not args.only:
            raise SystemExit("--only requires at least one task id")
        unknown = set(args.only) - set(expected)
        if unknown:
            raise SystemExit(f"unknown --only: {sorted(unknown)}")
        tasks = [t for t in tasks if t["task_id"] in set(args.only)]
    tasks.sort(key=lambda t: (int(t.get("physical_gpu", 0)), int(t.get("queue_order", 0)), t["task_id"]))
    queue = [t["task_id"] for t in tasks]
    if args.dry_run or os.environ.get("OURS_P_LAUNCH_DRY_RUN") == "1":
        print(json.dumps({"status": "DRY_RUN_ONLY", "formal_launched": False,
                          "physical_gpu": 0, "queue": queue, "n_tasks": len(tasks),
                          "mode": "dry-run"}, ensure_ascii=False))
        return 0
    _run_validation(args.preflight_receipt)
    canonical_summary = data_mod.validate_development_data(verify_array_files=True)
    return _run_dispatch(tasks, args_resolved, canonical_summary,
                         skip_complete=bool(args.skip_complete), allow_test_fixture=False)


def _run_dispatch(tasks, args_resolved, canonical_summary, *, skip_complete=False,
                  allow_test_fixture=False):
    """Core sequential queue dispatcher shared with explicit test-fixture skip tests."""
    inst_by_task = {paths.TASK_PREFIX + i["instance_id"]: i for i in paths.INSTANCES}
    env = dict(os.environ)
    env.update({
        "CUDA_VISIBLE_DEVICES": "0", "R2_PHYSICAL_GPU": "0",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OURS_P_PREFLIGHT_JSON": args_resolved["receipt"],
        "OURS_P_OUT_ROOT": args_resolved["runs_root"],
        "OURS_P_TASK_DIR": args_resolved["task_dir"],
        "OURS_P_BATCH": args_resolved["batch"],
        "OURS_P_LAUNCH_DRY_RUN": "0",
    })
    script = str(Path(__file__).with_name("run_task.sh"))
    failures = []
    completed = []
    for t in tasks:
        tid = t["task_id"]
        rd = Path(args_resolved["runs_root"]) / "runs" / tid
        inst = inst_by_task[tid]
        if rd.exists():
            if skip_complete and not (rd / "INCOMPLETE").exists() and \
                    not (rd / "TASK_FAILED.json").exists():
                probs, info = task_state.validate_complete_for_skip(
                    rd, inst, canonical_summary, test_fixture=allow_test_fixture)
                if not probs and info and info.get("ok"):
                    print(f"SKIP_COMPLETE_VALID {tid}")
                    completed.append(tid)
                    continue
                failures.append({"task_id": tid, "error": "existing directory failed strict completion validation",
                                 "problems": (probs or [])[:5]})
                break
            failures.append({"task_id": tid, "error": f"existing output directory preserved: {rd}"})
            break
        child_env = dict(env)
        child_env["OURS_P_TASK_FILE"] = str((Path(args_resolved["task_dir"]) / f"{tid}.json").resolve())
        child_env["OURS_P_TASK_ID"] = tid
        rc = subprocess.run(["bash", script, tid], cwd=str(PROJECT), env=child_env).returncode
        if rc != 0:
            failures.append({"task_id": tid, "rc": rc})
            break
        if not rd.is_dir():
            failures.append({"task_id": tid, "error": "child rc=0 but output directory missing"})
            break
        probs, info = integrity.validate_run_dir(rd, inst, canonical_summary=canonical_summary,
                                                 allow_test_fixture=False)
        if probs or not info or not info.get("ok"):
            failures.append({"task_id": tid, "error": "child rc=0 but no valid complete evidence",
                             "problems": (probs or [])[:5]})
            break
        completed.append(tid)
    if failures:
        print(json.dumps({"status": "FAILED", "failures": failures,
                          "completed": completed}, ensure_ascii=False))
        return 2
    if len(completed) != len(tasks):
        print(json.dumps({"status": "FAILED", "error": "not all requested tasks completed",
                          "completed": completed}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": "ALL_DONE", "n_tasks": len(tasks),
                      "completed": completed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
