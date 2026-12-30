"""Formal single-instance P-batch execution entry (no smoke/fixture options)."""
from __future__ import annotations
import argparse, hashlib, json, os, platform, sys, time, traceback
from pathlib import Path
import torch

from . import paths, data as data_mod, archives as archives_mod
from . import constraints as constraints_mod, diagnostics as diag_mod
from . import preflight as preflight_mod, integrity, task_state


def _check_gpu_env(device, task):
    """Formal production entry requires exactly physical GPU0 / cuda:0."""
    if int(task.get("physical_gpu", -1)) != 0:
        raise RuntimeError("P batch formal tasks must use physical GPU0")
    if device != "cuda:0":
        raise RuntimeError("formal P batch device must be cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA GPU0 required")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("CUDA_VISIBLE_DEVICES must equal 0")
    if os.environ.get("R2_PHYSICAL_GPU") != "0":
        raise RuntimeError("R2_PHYSICAL_GPU must equal 0")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before process start")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--out-root", default=str(paths.ROUND_ROOT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight-receipt", default=os.environ.get("R2_PREFLIGHT_JSON", ""))
    args = ap.parse_args(argv)
    task_path = Path(args.task_file)
    if not task_path.is_file():
        raise SystemExit(f"task file missing: {task_path}")
    task_bytes = task_path.read_bytes()
    task = json.loads(task_bytes)
    expected = {t["task_id"]: t for t in preflight_mod._expected_batch_tasks()}
    tid = task.get("task_id") if isinstance(task, dict) else None
    if tid not in expected:
        raise SystemExit(f"unknown task id: {tid}")
    probs = preflight_mod.exact_type_value_problems(task, expected[tid], "task")
    if probs:
        raise SystemExit("task validation failed: " + "; ".join(probs[:5]))
    if task["mode"] != "formal" or task["fixture"] is not False or task["smoke"] is not False:
        raise SystemExit("production entry rejects smoke/fixture")
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise SystemExit("missing preflight receipt")
    val = preflight_mod.validate_receipt(args.preflight_receipt)
    if val.get("result") != "PASS":
        raise SystemExit(f"preflight receipt rejected: {val.get('problems', [])[:3]}")
    _check_gpu_env(args.device, task)
    out_root = Path(args.out_root)
    final_dir = out_root / "runs" / tid
    if os.path.lexists(final_dir):
        raise SystemExit(f"refusing to overwrite existing output: {final_dir}")
    inst = paths.INSTANCE_BY_ID[task["instance_id"]]
    staging = None
    t0 = time.time()
    try:
        validation = data_mod.validate_development_data(verify_array_files=True)
        plan = data_mod.formal_plan(validation)
        data_mod.validate_pairing_plan(plan, validation)
        archive = archives_mod.FrozenArchive(task["archive"])
        inst_check = archives_mod.verify_instance(archive, inst, validation)
        csys = constraints_mod.ConstraintSystem()
        receipt_bytes = Path(args.preflight_receipt).read_bytes()
        staging = task_state.create_staging_dir(out_root, tid, test_fixture=False)
        result = diag_mod.run_instance(
            {}, validation, archive, inst, csys, device=args.device,
            plan=plan, smoke=False, out_dir=staging, allow_existing_out=True)
        result["instance_verification"] = inst_check
        result["python"] = sys.version.split()[0]
        result["platform"] = platform.platform()
        result["elapsed_total_sec"] = round(time.time() - t0, 3)
        task_state.finalize_candidate(
            staging, task, receipt_bytes, task_bytes, result, validation, test_fixture=False)
        pub = task_state.publish_candidate(
            out_root, tid, staging, inst, validation, test_fixture=False)
        print(json.dumps({"task_id": tid, "status": "COMPLETE", "out": pub["final"],
                          "elapsed_sec": result["elapsed_total_sec"],
                          "auxiliary_warnings": pub.get("auxiliary_warnings", [])},
                         ensure_ascii=False))
        return 0
    except BaseException as exc:  # noqa: BLE001
        # Preserve original failure details; cleanup must never mask the error.
        if staging is not None and Path(staging).exists():
            try:
                failure = task_state._failure_record(
                    tid, "RUN_TASK", exc,
                    problems=getattr(exc, "problems", None), staging=staging)
                task_state.archive_failed(out_root, tid, staging, failure)
            except Exception:
                pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
