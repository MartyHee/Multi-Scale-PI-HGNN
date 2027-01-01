"""Formal G training entry: preflight, physical-card mapping, task identity and strict evidence finalization."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import torch

from . import paths, config, make_tasks, integrity, training, preflight as gpf


def _check_gpu_env(args, task):
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is None:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must name one physical GPU id 0-7")
    toks = [x.strip() for x in vis.split(",")]
    if len(toks) != 1 or not toks[0].isdigit():
        raise RuntimeError(f"formal G task requires exactly one visible physical GPU: {vis!r}")
    phys = int(toks[0])
    if phys not in paths.ALLOWED_PHYSICAL_GPUS:
        raise RuntimeError(f"physical GPU outside allowed 0-7: {phys}")
    declared = os.environ.get("OURS_G_PHYSICAL_GPU")
    if declared is not None and declared != "" and declared != str(phys):
        raise RuntimeError(f"OURS_G_PHYSICAL_GPU conflicts with CUDA_VISIBLE_DEVICES: {declared} vs {phys}")
    if args.device not in ("cuda:0", "cuda"):
        raise RuntimeError("formal G task process device must be cuda:0")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("formal G task requires exactly one CUDA device visible")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before GPU training")
    return phys


def _validate_task_file(task_file, task_bytes):
    task = paths.read_json(task_file)
    if not isinstance(task, dict):
        raise SystemExit("task file not object")
    if task.get("mode") != "formal" or task.get("fixture") is not False or task.get("smoke") is not False:
        raise SystemExit("formal entry rejects fixture/smoke task")
    variant = task.get("variant_id"); seed = task.get("seed")
    exp = make_tasks.expected_task(variant, int(seed), task.get("stage")) \
        if variant in paths.TRAIN_VARIANTS and isinstance(seed, int) else None
    if exp is None:
        raise SystemExit("unknown G task variant/seed")
    probs = integrity.validate_task_obj(task, variant, seed)
    if probs:
        raise SystemExit("task validation failed: " + "; ".join(probs[:5]))
    if task != exp:
        raise SystemExit("task differs from frozen G task")
    if task.get("mode") != "formal" or task.get("fixture") is not False or task.get("smoke") is not False:
        raise SystemExit("formal entry rejects fixture/smoke task")
    return task


def finalize_training_completion(run_dir, task, task_bytes, receipt_bytes, *,
                                  allow_test_fixture=False):
    run_dir = Path(run_dir)
    expected_mode = "test_fixture" if allow_test_fixture else "formal"
    for fn, raw in (("task.json", task_bytes), ("preflight_receipt.json", receipt_bytes)):
        p = run_dir / fn
        if p.exists() and p.read_bytes() != raw:
            raise RuntimeError(f"existing {fn} differs")
        p.write_bytes(raw)
    probs, info = integrity.validate_training_run(
        run_dir, task, allow_test_fixture=bool(allow_test_fixture),
        require_completion=False, check_receipt=False)
    if probs:
        raise RuntimeError("training evidence validation failed: " + "; ".join(probs[:5]))
    arts = {}
    for fn in integrity.TRAIN_ARTIFACTS:
        p = run_dir / fn
        arts[fn] = {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}
    new_art = {
        "schema": "ours-study1-g-paired-artifacts-v1", "task_id": task["task_id"],
        "variant_id": task["variant_id"], "mode": expected_mode,
        "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
        "code_identity_sha256": paths.code_identity_sha(), "artifacts": arts}
    art_path = run_dir / "artifacts.json"
    if art_path.is_file():
        existing = paths.read_json(art_path)
        if existing != new_art:
            raise RuntimeError("existing artifacts.json differs from final evidence; refusing to overwrite")
    else:
        paths.write_json_atomic(art_path, new_art)
    man = paths.read_json(run_dir / "run_manifest.json")
    tc = {
        "schema": "ours-study1-g-paired-task-complete-v1", "status": "COMPLETE",
        "task_id": task["task_id"], "variant_id": task["variant_id"],
        "seed": task["seed"], "mode": expected_mode,
        "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
        "config_sha256": config.config_hash(task["variant_id"]),
        "best_epoch": int(man["best_epoch"]), "selection_metric": float(man["eval_selection"]),
        "n_params": int(man["n_params"]),
        "checkpoint_best_sha256": paths.sha256_file(run_dir / "checkpoints/best.pt"),
        "checkpoint_last_sha256": paths.sha256_file(run_dir / "checkpoints/last.pt"),
        "run_manifest_sha256": paths.sha256_file(run_dir / "run_manifest.json"),
        "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
        "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
        "train_log_sha256": paths.sha256_file(run_dir / "train_log.csv"),
        "task_file_sha256": paths.sha256_file(run_dir / "task.json"),
        "preflight_receipt_sha256": paths.sha256_file(run_dir / "preflight_receipt.json"),
        "code_identity_sha256": paths.code_identity_sha(),
        "artifacts": {**{fn: e for fn, e in arts.items()},
                      "artifacts.json": {"sha256": paths.sha256_file(run_dir / "artifacts.json"),
                                         "bytes": (run_dir / "artifacts.json").stat().st_size}},
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(run_dir / "TASK_COMPLETE.json", tc)
    probs2, info2 = integrity.validate_training_run(
        run_dir, task, allow_test_fixture=bool(allow_test_fixture),
        require_completion=True, check_receipt=True)
    if probs2:
        # preserve evidence, remove only completion marker so launcher cannot skip invalid output
        try:
            (run_dir / "TASK_COMPLETE.json").unlink()
        except Exception:
            pass
        raise RuntimeError("completion validation failed: " + "; ".join(probs2[:5]))
    return info2



def reconcile_completed_training(run_dir, task_file, receipt_path, *, allow_test_fixture=False):
    """Recover finalization-only failure for a COMPLETE training dir without retraining or rewriting evidence."""
    run_dir = Path(run_dir).resolve(); task_file = Path(task_file); receipt_path = Path(receipt_path)
    if not run_dir.is_dir() or not task_file.is_file() or not receipt_path.is_file():
        raise RuntimeError("reconcile requires existing run dir, task file and receipt")
    task_bytes = task_file.read_bytes()
    task = _validate_task_file(task_file, task_bytes)
    rv = gpf.validate_receipt(receipt_path, offline=False)
    if rv.get("result") != "PASS":
        raise RuntimeError("reconcile preflight receipt rejected: " + "; ".join(rv.get("problems", [])[:4]))
    rec = paths.read_json(receipt_path)
    probe_problem = gpf.require_cuda_single_card_problem(rec)
    if probe_problem:
        raise RuntimeError("reconcile preflight receipt rejected: " + probe_problem)
    if rec.get("config_hashes", {}).get(task["variant_id"]) != task["config_sha256"]:
        raise RuntimeError("reconcile task config not bound by receipt")
    if rec.get("task_package", {}).get("task_sha256", {}).get(task["task_id"]) != hashlib.sha256(task_bytes).hexdigest():
        raise RuntimeError("reconcile task file not bound by receipt")
    mp = run_dir / "run_manifest.json"
    if not mp.is_file():
        raise RuntimeError("reconcile requires training run_manifest.json")
    man = paths.read_json(mp)
    if man.get("status") != "COMPLETE":
        raise RuntimeError(f"reconcile only for training manifest status COMPLETE, got {man.get('status')!r}")
    if allow_test_fixture:
        mp = run_dir / paths.TEST_FIXTURE_MARKER
        if not mp.is_file() or paths.read_json(mp).get("fixture") is not True:
            raise RuntimeError("reconcile test fixture marker missing")
        if man.get("fixture") is not True or (man.get("identity") or {}).get("fixture") is not True:
            raise RuntimeError("reconcile test fixture flags missing")
    elif man.get("fixture") or (man.get("identity") or {}).get("fixture"):
        raise RuntimeError("reconcile refuses fixture run")
    if (run_dir / "TASK_COMPLETE.json").exists():
        probs, _ = integrity.validate_training_run(run_dir, task,
                                                   allow_test_fixture=bool(allow_test_fixture),
                                                   require_completion=True, check_receipt=True)
        if not probs:
            return {"task_id": task["task_id"], "status": "ALREADY_COMPLETE_UNCHANGED",
                    "out": str(run_dir), "rewritten": False}
        raise RuntimeError("existing TASK_COMPLETE.json invalid; preserved for audit, not overwritten")
    probs, info = integrity.validate_training_run(
        run_dir, task, allow_test_fixture=bool(allow_test_fixture),
        require_completion=False, check_receipt=False)
    if probs:
        raise RuntimeError("completed training core evidence invalid; cannot reconcile: " + "; ".join(probs[:5]))
    receipt_bytes = receipt_path.read_bytes()
    for fn, raw in (("task.json", task_bytes), ("preflight_receipt.json", receipt_bytes)):
        p = run_dir / fn
        if p.exists() and p.read_bytes() != raw:
            raise RuntimeError(f"existing {fn} differs from provided bytes; refusing to overwrite")
    finalize_training_completion(run_dir, task, task_bytes, receipt_bytes,
                                 allow_test_fixture=bool(allow_test_fixture))
    return {"task_id": task["task_id"], "status": "RECONCILED_COMPLETE", "out": str(run_dir),
            "rewritten_training_evidence": False, "training_checkpoint_unchanged": True}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-file", required=True)
    ap.add_argument("--out-root", default=str(paths.G_OUT))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--preflight-receipt", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--reconcile-completed", action="store_true")
    args = ap.parse_args(argv)
    task_file = Path(args.task_file)
    if not task_file.is_file():
        raise SystemExit(f"task file missing: {task_file}")
    task_bytes = task_file.read_bytes()
    task = _validate_task_file(task_file, task_bytes)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise SystemExit("missing preflight receipt")
    if args.reconcile_completed:
        if args.resume:
            raise SystemExit("--reconcile-completed cannot be combined with --resume")
        rp = Path(args.preflight_receipt)
        rv_r = gpf.validate_receipt(rp, offline=False)
        if rv_r.get("result") != "PASS":
            raise SystemExit("preflight receipt rejected: " + "; ".join(rv_r.get("problems", [])[:5]))
        probe_problem = gpf.require_cuda_single_card_problem(paths.read_json(rp))
        if probe_problem:
            raise SystemExit("formal G recovery requires a cuda_single_card probed preflight receipt: " + probe_problem)
        try:
            _check_gpu_env(args, task)
        except Exception as exc:
            raise SystemExit(str(exc))
        out_root = Path(args.out_root).resolve()
        try:
            res = reconcile_completed_training(out_root / "runs" / task["task_id"], task_file, rp)
            print(json.dumps(res, ensure_ascii=False))
            return 0
        except Exception as exc:
            print(json.dumps({"task_id": task["task_id"], "status": "RECONCILE_FAILED",
                              "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
            return 2
    receipt_path = Path(args.preflight_receipt)
    receipt_bytes = receipt_path.read_bytes()
    rv = gpf.validate_receipt(receipt_path, offline=False)
    if rv.get("result") != "PASS":
        raise SystemExit("preflight receipt rejected: " + "; ".join(rv.get("problems", [])[:5]))
    rec = paths.read_json(receipt_path)
    probe_problem = gpf.require_cuda_single_card_problem(rec)
    if probe_problem:
        raise SystemExit("formal G training requires a cuda_single_card probed preflight receipt: " + probe_problem)
    tp = rec.get("task_package", {})
    if tp.get("task_sha256", {}).get(task["task_id"]) != hashlib.sha256(task_bytes).hexdigest():
        raise SystemExit("task file not bound by preflight receipt")
    if rec.get("config_hashes", {}).get(task["variant_id"]) != task["config_sha256"]:
        raise SystemExit("task config hash not bound by preflight receipt")
    try:
        phys = _check_gpu_env(args, task)
    except Exception as exc:
        raise SystemExit(str(exc))
    out_root = Path(args.out_root)
    tid = task["task_id"]
    run_dir = out_root / "runs" / tid
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise SystemExit(f"refusing to overwrite existing run directory: {run_dir}")
    if args.resume:
        if Path(args.resume).resolve() != (run_dir / "checkpoints/last.pt").resolve():
            raise SystemExit("resume must point to the task's own checkpoints/last.pt")
        rprobs, rinfo = integrity.inspect_resume_run(run_dir, task, allow_test_fixture=False)
        if rprobs:
            raise SystemExit("resume state invalid: " + "; ".join(rprobs[:5]))
        if rinfo.get("required_gpu") != phys:
            raise SystemExit(f"resume physical GPU binding mismatch: identity {rinfo.get('required_gpu')} != {phys}")
    if run_dir.exists() and (run_dir / "TASK_COMPLETE.json").is_file():
        raise SystemExit("completed G task directory cannot be overwritten/resumed")
    env_phys = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env_phys != str(phys):
        raise SystemExit("visible physical mapping changed")
    training_args = argparse.Namespace(
        variant=task["variant_id"], task_file=str(task_file), out_root=str(out_root),
        run_dir=str(run_dir), device=args.device, seed=task["seed"], smoke=False,
        epochs=None, max_train_samples=None, max_val_samples=None, max_train_batches=None,
        resume=args.resume)
    try:
        man = training.run_train(training_args)
        if man.get("status") != "COMPLETE":
            raise RuntimeError(f"training status {man.get('status')} != COMPLETE")
        info = finalize_training_completion(run_dir, task, task_bytes, receipt_bytes)
        print(json.dumps({"task_id": tid, "variant_id": task["variant_id"],
                          "status": "COMPLETE", "out": str(run_dir),
                          "physical_gpu": phys, "best_epoch": man.get("best_epoch"),
                          "selection_metric": man.get("eval_selection")}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"task_id": tid, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
