"""Negative guards: missing preflight checks, device conflict, launch/prebuild gate,
fixture rejection and corrupt log."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from . import benchmark_eval, config, e2e_fixture, paths, preflight, select
from . import train_deeponet


def _call_validate(receipt: dict, batch: str, sync: str):
    td = Path(tempfile.mkdtemp())
    p = td / "receipt.json"
    paths.write_json_atomic(p, receipt)
    args = SimpleNamespace(receipt=str(p), task_file=None, batch=batch,
                           origin_batch=batch, sync_manifest=sync,
                           selection_dir=None, physical_gpu=None)
    master = config.load_master()
    return preflight._validate_receipt(args, master)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", default="outputs/r2_round2_smoke/preflight_server_fix_final4.json")
    ap.add_argument("--batch", default="remote_jobs/r2_round2/batch_search.json")
    ap.add_argument("--sync-manifest", default="remote_jobs/r2_round2/sync_manifest.json")
    ap.add_argument("--out", default="outputs/r2_round2_smoke/guard_regression.json")
    args = ap.parse_args(argv)
    root = paths.MODEL_ROOT
    receipt = paths.read_json(root / args.receipt)
    checks = {}
    # 1) required check missing must fail
    bad = json.loads(json.dumps(receipt)); bad["checks"].pop("deeponet_forward", None)
    r1 = _call_validate(bad, str(root / args.batch), str(root / args.sync_manifest))
    checks["missing_forward_rejected"] = {"ok": r1["result"] == "FAIL", "result": r1}
    # 2) device conflict must fail
    bad2 = json.loads(json.dumps(receipt)); bad2["checked_scope"]["gpu_index"] = "1"
    r2 = _call_validate(bad2, str(root / args.batch), str(root / args.sync_manifest))
    checks["device_conflict_rejected"] = {"ok": r2["result"] == "FAIL", "result": r2}
    # 2b) missing whole data_identity must fail
    bad3 = json.loads(json.dumps(receipt)); bad3.pop("data_identity", None)
    r3 = _call_validate(bad3, str(root / args.batch), str(root / args.sync_manifest))
    checks["missing_data_identity_rejected"] = {"ok": r3["result"] == "FAIL", "result": r3}
    # 2c) wrong batch SHA without task_file must fail
    bad4 = json.loads(json.dumps(receipt)); bad4["batch_sha256"] = "0" * 64
    r4 = _call_validate(bad4, str(root / args.batch), str(root / args.sync_manifest))
    checks["wrong_batch_without_task_rejected"] = {"ok": r4["result"] == "FAIL", "result": r4}
    # 3) launcher missing receipt must not spawn/prebuild
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "r2_launch_wave2", root / "server_ops/r2_round2/launch_wave.py")
    lw = importlib.util.module_from_spec(spec); spec.loader.exec_module(lw)
    calls = []
    orig_run, orig_popen = lw.subprocess.run, lw.subprocess.Popen
    lw.subprocess.run = lambda *a, **k: calls.append("run")
    lw.subprocess.Popen = lambda *a, **k: calls.append("popen")
    try:
        try:
            lw.main(["--batch", str(root / args.batch), "--runs-root",
                     str(Path(tempfile.mkdtemp()) / "runs"),
                     "--preflight-receipt", str(root / "missing_receipt.json")])
            refused = False
        except SystemExit:
            refused = True
    finally:
        lw.subprocess.run, lw.subprocess.Popen = orig_run, orig_popen
    checks["launcher_missing_receipt_zero_calls"] = {
        "ok": refused and not calls, "refused": refused, "calls": calls}
    # 4) prebuild missing receipt must fail before cache
    from . import prebuild_transform
    td = Path(tempfile.mkdtemp())
    try:
        prebuild_transform.main(["--out-root", str(td),
                                 "--preflight-receipt", str(root / "missing.json")])
        pb_refused = False
    except SystemExit:
        pb_refused = True
    checks["prebuild_missing_receipt_refused"] = {
        "ok": pb_refused and not (td / "cache").exists(), "refused": pb_refused}
    # 5) smoke/fixture copies must not enter formal _find_run
    src = root / "outputs/r2_round2_smoke/configs/smoke/extratrees_C4_s20261117"
    tmp = Path(tempfile.mkdtemp())
    d = tmp / "r2_search_extratrees_C4_s20261117"
    shutil.copytree(src, d)
    man = paths.read_json(d / "run_manifest.json")
    man["identity"]["mode"] = "formal"
    man["identity"]["task_id"] = "r2_search_extratrees_C4_s20261117"
    man["status"] = "COMPLETE"
    paths.write_json_atomic(d / "run_manifest.json", man)
    try:
        benchmark_eval._find_run(tmp, "extratrees", "C4", 20261117)
        rej = False
    except Exception:
        rej = True
    checks["formal_rejects_smoke_copy"] = {"ok": rej}
    # 6) corrupt DeepONet train_log rejected by select log checker
    e2e_fixture._write_run(tmp / "runs", config.load_master(), "deeponet", "C4",
                           20261117, "r2_search_deeponet_C4_s20261117", 0.6)
    rd = tmp / "runs/r2_search_deeponet_C4_s20261117"
    (rd / "train_log.csv").write_text("epoch,val_selection,best_val,improved\n0,0.6,0.6,1\n1,0.7,0.6,0\n", encoding="utf-8")
    try:
        select._check_train_log(rd, paths.read_json(rd / "run_manifest.json"),
                                0.6, 0.6, 0)
        corrupt_rej = False
    except Exception:
        corrupt_rej = True
    checks["corrupt_log_rejected"] = {"ok": corrupt_rej}
    ok = all(v["ok"] for v in checks.values())
    rec = {"schema": "r2-round2-guard-regression-v1",
           "result": "PASS" if ok else "FAIL", "checks": checks,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), rec)
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "out": args.out}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
