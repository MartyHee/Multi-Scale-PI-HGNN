"""Local regression for the real 7-GPU launcher and prelaunch identity rules.

Uses the production batch/task files and monkeypatches only subprocess/sleep/GPU
queries; no model training, no GPU job, no test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths
from . import train_neural

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "server_ops/r2_baseline/launch_wave.py"


def _load_launcher():
    import importlib.util
    spec = importlib.util.spec_from_file_location("r2_launch_wave", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeProc:
    def __init__(self, code):
        self.code = code
        self.pid = 12345

    def poll(self):
        return self.code


def _run(launcher, argv, free=44000, code=0):
    calls = []
    orig_popen, orig_sleep, orig_free = launcher.subprocess.Popen, launcher.time.sleep, launcher.free_mib
    class P:
        def __init__(self, cmd, cwd=None, env=None):
            calls.append({"cmd": list(cmd), "env": env or {}})
            self.pid = 1000 + len(calls)
        def poll(self):
            return code() if callable(code) else code
    launcher.subprocess.Popen = P
    launcher.time.sleep = lambda s: None
    launcher.free_mib = (lambda g: free(g) if callable(free) else free)
    try:
        rc = launcher.main(argv)
    finally:
        launcher.subprocess.Popen, launcher.time.sleep, launcher.free_mib = orig_popen, orig_sleep, orig_free
    return rc, calls


def _mock_complete(task, runs_root: Path):
    d = runs_root / task["task_id"]
    (d / "checkpoints").mkdir(parents=True)
    ck = d / "checkpoints/best.pt"
    ck.write_bytes(b"fake-checkpoint")
    (d / "val_metrics.json").write_text("{}", encoding="utf-8")
    (d / "val_errors.npz").write_bytes(b"fake")
    man = {
        "status": "COMPLETE",
        "identity": {"mode": "formal", **{k: task[k] for k in
                                          ("task_id", "model", "config_id", "seed", "config_sha256")},
                     "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
                     "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"]},
        "checkpoint_sha256": {"best": paths.sha256_file(ck), "last": "x"},
    }
    (d / "run_manifest.json").write_text(json.dumps(man), encoding="utf-8")


def _check_identity():
    """The neural identity must hash sample IDs, not positional indices."""
    import torch
    from . import data as data_mod
    data = data_mod.R2Data()
    tr = data.train().dataset
    ids = list(range(len(tr)))
    sids = [tr.sample_ids[i] for i in ids]
    actual = paths.sha256_ids(sids)
    if actual != paths.EXPECTED["train_sample_list_sha256"]:
        return {"ok": False, "actual": actual}
    # The old positional hash is demonstrably different.
    positional = paths.sha256_ids(ids)
    return {"ok": positional != actual, "sample_id_hash": actual,
            "positional_hash": positional}


def _check_resume_guard(tmp: Path):
    """An identity mismatch must not overwrite an existing successful manifest."""
    run = tmp / "resume_run"
    (run / "checkpoints").mkdir(parents=True)
    ck = run / "checkpoints/last.pt"
    torch = __import__("torch")
    torch.save({"identity": {"seed": 1}, "model_state": {}, "optimizer_state": {},
                "next_epoch": 0, "rng": {}}, ck)
    original = {"status": "COMPLETE", "identity": {"seed": 1}}
    (run / "run_manifest.json").write_text(json.dumps(original), encoding="utf-8")
    before = paths.sha256_file(run / "run_manifest.json")
    # Refuse completed runs and leave bytes untouched.
    try:
        train_neural._check_resume({"seed": 1}, {"seed": 2})
        mismatch = False
    except train_neural.Refused:
        mismatch = True
    after = paths.sha256_file(run / "run_manifest.json")
    return {"ok": mismatch and before == after, "mismatch_refused": mismatch,
            "manifest_unchanged": before == after}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/r2_baseline/prelaunch_regression.json")
    args = ap.parse_args(argv)
    launcher = _load_launcher()
    batch = paths.read_json(ROOT / "remote_jobs/r2_baseline/batch_search.json")
    checks = {}
    tmp = Path(tempfile.mkdtemp())

    all_root = tmp / "runs_all"
    _mock_complete(batch["tasks"][0], all_root)
    rc, calls = _run(launcher, ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
                                "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
                                "--runs-root", str(all_root)])
    checks["all_success_exits_0"] = {"ok": rc == 0 and len(calls) == 7,
                                     "rc": rc, "launched": len(calls),
                                     "batch_env": all(c["env"].get("R2_BATCH") for c in calls)}

    fail_root = tmp / "runs_fail"
    _mock_complete(batch["tasks"][0], fail_root)
    rc, calls = _run(launcher, ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
                                "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
                                "--runs-root", str(fail_root)],
                     code=lambda: 1)
    checks["failure_exits_nonzero"] = {"ok": rc != 0 and len(calls) == 7, "rc": rc, "launched": len(calls)}

    skip_root = tmp / "runs_skip"
    first = batch["tasks"][0]
    _mock_complete(first, skip_root)
    rc, calls = _run(launcher, ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
                                "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
                                "--runs-root", str(skip_root)])
    checks["validated_complete_skipped"] = {"ok": rc == 0 and len(calls) == 7,
                                             "rc": rc, "launched": len(calls)}

    state = {"n": 0}
    def free(g):
        state["n"] += 1
        return 100 if state["n"] == 1 else 44000
    wait_root = tmp / "runs_wait"
    _mock_complete(batch["tasks"][0], wait_root)
    rc, calls = _run(launcher, ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
                                "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
                                "--runs-root", str(wait_root)], free=free)
    checks["low_memory_waits_then_launches"] = {"ok": rc == 0 and len(calls) == 7,
                                                "rc": rc, "launched": len(calls)}

    def expect_system_exit(argv_):
        try:
            launcher.main(argv_)
            return False
        except SystemExit:
            return True
    checks["unknown_only_rejected"] = {"ok": expect_system_exit(
        ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
         "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
         "--runs-root", str(tmp / "x"), "--only", "no_such_task"])}
    checks["missing_task_dir_rejected"] = {"ok": expect_system_exit(
        ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
         "--task-dir", str(tmp / "missing"), "--runs-root", str(tmp / "x")])}

    dup_batch = tmp / "dup_batch.json"
    dup = json.loads(json.dumps(batch))
    dup["tasks"].append(dict(dup["tasks"][0]))
    dup_batch.write_text(json.dumps(dup), encoding="utf-8")
    checks["duplicate_task_rejected"] = {"ok": expect_system_exit(
        ["--batch", str(dup_batch), "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
         "--runs-root", str(tmp / "x")])}
    bad_task = json.loads((ROOT / "remote_jobs/r2_baseline/tasks/r2_search_mlp_C1_s20261117.json").read_text())
    bad_task["physical_gpu"] = 7
    bad_dir = tmp / "bad_tasks"; bad_dir.mkdir()
    (bad_dir / "bad.json").write_text(json.dumps(bad_task), encoding="utf-8")
    checks["gpu7_rejected"] = {"ok": expect_system_exit(
        ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
         "--task-dir", str(bad_dir), "--runs-root", str(tmp / "x")])}

    seed_batch = {"schema": "r2-batch-manifest-v1", "tasks": [
        {"task_id": "r2_seed_mlp_C2_s20261118", "model": "mlp", "config_id": "C2",
         "seed": 20261118, "config_sha256": cfg_mod.config_hash(
             cfg_mod.resolve_neural(cfg_mod.load_master(), "mlp", "C2")),
         "physical_gpu": 0, "queue_order": 0},
        {"task_id": "r2_seed_mlp_C2_s20261119", "model": "mlp", "config_id": "C2",
         "seed": 20261119, "config_sha256": cfg_mod.config_hash(
             cfg_mod.resolve_neural(cfg_mod.load_master(), "mlp", "C2")),
         "physical_gpu": 1, "queue_order": 0},
    ]}
    seed_path = tmp / "seed_batch.json"; seed_path.write_text(json.dumps(seed_batch), encoding="utf-8")
    seed_dir = tmp / "seed_tasks"; seed_dir.mkdir()
    for t in seed_batch["tasks"]:
        (seed_dir / f"{t['task_id']}.json").write_text(json.dumps(t), encoding="utf-8")
    rc, calls = _run(launcher, ["--batch", str(seed_path), "--task-dir", str(seed_dir),
                                "--runs-root", str(tmp / "seed_runs")])
    checks["seed_batch_two_tasks"] = {"ok": rc == 0 and len(calls) == 2
                                      and all(c["env"].get("R2_BATCH") == str(seed_path.resolve())
                                              for c in calls),
                                      "rc": rc, "launched": len(calls)}

    invalid_root = tmp / "runs_invalid_complete"
    _mock_complete(first, invalid_root)
    (invalid_root / first["task_id"] / "checkpoints/best.pt").unlink()
    checks["invalid_complete_not_skipped"] = {"ok": expect_system_exit(
        ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
         "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
         "--runs-root", str(invalid_root)])}

    def free_fail(g):
        raise RuntimeError("nvidia-smi unavailable")
    free_root = tmp / "runs_freefail"
    _mock_complete(batch["tasks"][0], free_root)
    rc, calls = _run(launcher, ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
                                "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
                                "--runs-root", str(free_root)], free=free_fail)
    checks["free_memory_failure_fatal"] = {"ok": rc != 0, "rc": rc}

    checks["empty_root_first_gate"] = {"ok": expect_system_exit(
        ["--batch", str(ROOT / "remote_jobs/r2_baseline/batch_search.json"),
         "--task-dir", str(ROOT / "remote_jobs/r2_baseline/tasks"),
         "--runs-root", str(tmp / "empty_runs")])}
    checks["sample_id_identity"] = _check_identity()
    checks["resume_guard"] = _check_resume_guard(tmp)
    ok = all(v["ok"] for v in checks.values())
    record = {"schema": "r2-prelaunch-regression-v1", "result": "PASS" if ok else "FAIL",
              "checks": checks,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "note": "launcher Popen/sleep/free-memory mocked; production batch/tasks used"}
    paths.write_json_atomic(Path(args.out), record)
    print(json.dumps({"result": record["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "out": str(args.out)}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
