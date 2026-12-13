"""Local regression for complete-batch packaging and external expectations."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from . import config as cfg_mod
from . import package_results
from . import paths
from . import verify_package


def _write_run(root: Path, task_id: str, model: str, cid: str, seed: int,
               config_sha: str, status: str = "COMPLETE",
               checkpoint: bool = True, evidence: bool = True):
    d = root / task_id
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)
    files = {}
    if model == "ridge_pod":
        ck = d / "checkpoints/ridge_pod.npz"
        ck.write_bytes(b"ridge-bundle")
        files["checkpoint_sha256"] = paths.sha256_file(ck)
    else:
        best = d / "checkpoints/best.pt"
        last = d / "checkpoints/last.pt"
        best.write_bytes(b"best")
        last.write_bytes(b"last")
        files["checkpoint_sha256"] = {"best": paths.sha256_file(best),
                                      "last": paths.sha256_file(last)}
    if not checkpoint:
        for p in (d / "checkpoints").glob("*"):
            p.unlink()
    if evidence:
        (d / "val_metrics.json").write_text("{}", encoding="utf-8")
        np.savez_compressed(d / "val_errors.npz", x=np.zeros(1))
    ident = {"mode": "formal", "task_id": task_id, "model": model,
             "config_id": cid, "seed": seed, "config_sha256": config_sha,
             "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
             "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
             "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
             "loader_sha256": paths.EXPECTED["loader_sha256"]}
    (d / "run_manifest.json").write_text(json.dumps({
        "status": status, "identity": ident, **files}), encoding="utf-8")
    return d


def _all_runs(root: Path, master):
    search = []
    for model in cfg_mod.NEURAL_MODELS:
        for cid in cfg_mod.CONFIG_IDS:
            r = cfg_mod.resolve_neural(master, model, cid)
            search.append((f"r2_search_{model}_{cid}_s20261117", model, cid, 20261117,
                           cfg_mod.config_hash(r)))
    for cid in cfg_mod.CONFIG_IDS:
        r = cfg_mod.resolve_ridge(master, cid)
        search.append((f"r2_search_ridge_pod_{cid}", "ridge_pod", cid, 20261117,
                       cfg_mod.config_hash(r)))
    for t in search:
        _write_run(root, *t)
    selected = {"mlp": "C2", "linearno": "C2"}
    sel_dir = root.parent / "selection"
    sel_dir.mkdir(exist_ok=True)
    for model, cid in selected.items():
        r = cfg_mod.resolve_neural(master, model, cid)
        (sel_dir / f"{model}.json").write_text(json.dumps({
            "schema": "r2-config-selection-v1", "model": model, "status": "FROZEN",
            "selected_config_id": cid, "selected_config_sha256": cfg_mod.config_hash(r),
            "selection_metric": 0.1}), encoding="utf-8")
        for seed in (20261118, 20261119):
            _write_run(root, f"r2_seed_{model}_{cid}_s{seed}", model, cid, seed,
                       cfg_mod.config_hash(r))
    return sel_dir


def _expect_fail(fn):
    try:
        fn()
        return False
    except (SystemExit, Exception):
        return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/r2_baseline/package_regression.json")
    args = ap.parse_args(argv)
    master = cfg_mod.load_master()
    tmp = Path(tempfile.mkdtemp())
    checks = {}
    # First item success.
    first_root = tmp / "first"
    r = cfg_mod.resolve_neural(master, "mlp", "C1")
    _write_run(first_root, "r2_search_mlp_C1_s20261117", "mlp", "C1", 20261117,
               cfg_mod.config_hash(r))
    out1 = tmp / "first.tar.gz"
    rc = package_results.main(["--runs-root", str(first_root), "--out", str(out1),
                               "--mode", "first"])
    checks["first_success"] = {"ok": rc == 0 and out1.is_file()}

    # Failed-only manifest must not package as a complete run.
    bad_root = tmp / "bad"
    _write_run(bad_root, "r2_search_mlp_C1_s20261117", "mlp", "C1", 20261117,
               cfg_mod.config_hash(r), status="FAILED")
    checks["failed_manifest_refused"] = {"ok": _expect_fail(
        lambda: package_results.main(["--runs-root", str(bad_root),
                                      "--out", str(tmp / "bad.tar.gz"),
                                      "--mode", "first"]))}
    # Missing checkpoint refused.
    nockpt = tmp / "nockpt"
    _write_run(nockpt, "r2_search_mlp_C1_s20261117", "mlp", "C1", 20261117,
               cfg_mod.config_hash(r), checkpoint=False)
    checks["missing_checkpoint_refused"] = {"ok": _expect_fail(
        lambda: package_results.main(["--runs-root", str(nockpt),
                                      "--out", str(tmp / "nockpt.tar.gz"),
                                      "--mode", "first"]))}
    # Duplicate task identity refused.
    dup = tmp / "dup"
    _write_run(dup, "r2_search_mlp_C1_s20261117", "mlp", "C1", 20261117,
               cfg_mod.config_hash(r))
    shutil.copytree(dup / "r2_search_mlp_C1_s20261117",
                    dup / "duplicate_copy")
    checks["duplicate_identity_refused"] = {"ok": _expect_fail(
        lambda: package_results.main(["--runs-root", str(dup),
                                      "--out", str(tmp / "dup.tar.gz"),
                                      "--mode", "first"]))}

    full_root = tmp / "full"
    sel = _all_runs(full_root, master)
    full_out = tmp / "full.tar.gz"
    rc = package_results.main(["--runs-root", str(full_root), "--out", str(full_out),
                               "--mode", "full", "--selection-dir", str(sel)])
    checks["full_16_success"] = {"ok": rc == 0 and full_out.is_file()}
    expected = {"mode": "full", "expected_tasks": [
        f"r2_search_{m}_{c}_s20261117" for m in cfg_mod.NEURAL_MODELS
        for c in cfg_mod.CONFIG_IDS] + [f"r2_search_ridge_pod_{c}" for c in cfg_mod.CONFIG_IDS]
        + [f"r2_seed_{m}_C2_s{s}" for m in cfg_mod.NEURAL_MODELS
           for s in (20261118, 20261119)]}
    checks["external_expectation_pass"] = {
        "ok": verify_package.verify(full_out, expected)["status"] == "PASS"}
    wrong = dict(expected); wrong["expected_tasks"] = ["x"]
    checks["external_expectation_reject"] = {
        "ok": verify_package.verify(full_out, wrong)["status"] == "FAIL"}

    # Diagnostic mode may package a failed run but is not a complete batch.
    diag_out = tmp / "diag.tar.gz"
    rc = package_results.main(["--runs-root", str(bad_root), "--out", str(diag_out),
                               "--mode", "diagnostic"])
    checks["diagnostic_not_complete"] = {
        "ok": rc == 0 and verify_package.verify(diag_out)["manifest"].get("complete") is False}
    ok = all(v["ok"] for v in checks.values())
    record = {"schema": "r2-package-regression-v1",
              "result": "PASS" if ok else "FAIL", "checks": checks,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), record)
    print(json.dumps({"result": record["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "out": str(args.out)}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
