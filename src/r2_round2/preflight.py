"""Round-2 preflight: CPU tree fit checks + GPU0 DeepONet forward."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import sys
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from . import config as cfg_mod
from . import paths
from src.r2_baseline import data as data_mod


def _check(checks, name, fn):
    try:
        checks[name] = {"ok": True, "detail": fn()}
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return checks[name]["ok"]


def _task_ids(batch, task_dir):
    if batch and Path(batch).is_file():
        return [str(t["task_id"]) for t in paths.read_json(Path(batch)).get("tasks", [])]
    if Path(task_dir).is_dir():
        return sorted(p.stem for p in Path(task_dir).glob("*.json"))
    return []


def _validate_tasks(master, task_dir, batch):
    task_dir = Path(task_dir)
    if not task_dir.is_dir():
        raise RuntimeError(f"task dir missing: {task_dir}")
    if batch and not Path(batch).is_file():
        raise RuntimeError(f"batch missing: {batch}")
    ids = _task_ids(batch, task_dir)
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError("empty/duplicate task IDs")
    for tid in ids:
        p = task_dir / f"{tid}.json"
        if not p.is_file():
            raise RuntimeError(f"missing task file {p}")
        t = paths.read_json(p)
        if t.get("task_id") != tid:
            raise RuntimeError(f"task id mismatch {tid}")
        r = cfg_mod.resolve(master, t["model"], t["config_id"])
        if t.get("config_sha256") != cfg_mod.config_hash(r):
            raise RuntimeError(f"task config hash mismatch {tid}")
        if t.get("physical_gpu") is not None and int(t["physical_gpu"]) not in range(7):
            raise RuntimeError(f"GPU outside 0..6: {tid}")
    return {"n_tasks": len(ids), "task_ids": sorted(ids)}


def _preflight_record(args, checks):
    ok = all(v["ok"] for v in checks.values())
    return {
        "schema": "r2-round2-preflight-receipt-v1",
        "result": "PASS" if ok else "FAIL", "server_mode": bool(args.server),
        "preflight_id": uuid.uuid4().hex, "host": socket.gethostname(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checks": checks, "task_ids": args._task_ids,
        "batch_sha256": paths.sha256_file(Path(args.batch)) if args.batch and Path(args.batch).is_file() else None,
        "sync_manifest_sha256": paths.sha256_file(Path(args.sync_manifest)) if args.sync_manifest and Path(args.sync_manifest).is_file() else None,
        "code_sha256": paths.code_identity(), "data_identity": {
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"]},
        "physical_gpu": os.environ.get("R2_PHYSICAL_GPU"),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checked_scope": {"gpu_deeponet": bool(args.server and __import__("torch").cuda.is_available()),
                          "gpu_index": os.environ.get("R2_PHYSICAL_GPU"),
                          "cpu_trees": True},
    }


REQUIRED_CHECKS = (
    "round1_identity", "release_identity", "stats_against_splits",
    "ownership_train", "ownership_val_design", "ownership_val_load",
    "ownership_val_joint", "config_matrix", "formal_config_probe",
    "deeponet_params", "cpu_trees", "task_package", "deeponet_forward",
    "environment_versions", "server_gpu_mapping", "disk",
)


def _validate_receipt(args, master):
    rec = paths.read_json(Path(args.receipt))
    problems = []
    if rec.get("result") != "PASS" or not rec.get("server_mode"):
        problems.append("not server PASS")
    if rec.get("host") != socket.gethostname():
        problems.append("host mismatch")
    if rec.get("code_sha256") != paths.code_identity():
        problems.append("code changed since preflight")
    if str(rec.get("checked_scope", {}).get("gpu_index")) != "0":
        problems.append("receipt not produced on GPU 0")
    expected_data = {k: paths.EXPECTED[k] for k in
                     ("dataset_manifest_sha256", "t3_stats_sha256",
                      "loader_sha256", "data_spec_sha256")}
    if rec.get("data_identity") != expected_data:
        problems.append("receipt data_identity missing/incomplete/mismatch")
    checks = rec.get("checks", {})
    missing = sorted(set(REQUIRED_CHECKS) - set(checks))
    if missing:
        problems.append(f"receipt missing required checks: {missing}")
    if not all(checks.get(k, {}).get("ok") for k in REQUIRED_CHECKS):
        problems.append("receipt has missing/failed required checks")
    scope = rec.get("checked_scope", {})
    if not (scope.get("gpu_deeponet") is True and scope.get("cpu_trees") is True):
        problems.append("receipt scope does not cover GPU/CPU checks")
    vis = str(rec.get("visible_devices", ""))
    if {x for x in vis.split(",") if x} != {"0"}:
        problems.append("server receipt was not produced with only visible GPU 0")
    if checks.get("deeponet_forward", {}).get("detail", {}).get("device") != "cuda:0":
        problems.append("receipt lacks actual cuda:0 DeepONet forward")
    if not (args.sync_manifest and Path(args.sync_manifest).is_file()):
        problems.append("sync manifest missing for receipt validation")
    elif paths.sha256_file(Path(args.sync_manifest)) != rec.get("sync_manifest_sha256"):
        problems.append("sync manifest changed since preflight")
    if args.task_file:
        t = paths.read_json(Path(args.task_file)); tid = t.get("task_id")
        if tid not in rec.get("task_ids", []) and not str(tid).startswith("r2_seed_"):
            problems.append(f"task {tid} not covered")
        if str(tid).startswith("r2_seed_"):
            if not args.selection_dir:
                problems.append("seed requires selection dir")
            else:
                sp = Path(args.selection_dir) / f"{t['model']}.json"
                if not sp.is_file() or paths.sha256_file(sp) != t.get("depends_on_selection_sha256"):
                    problems.append("seed selection binding mismatch")
        r = cfg_mod.resolve(master, t["model"], t["config_id"])
        if t.get("config_sha256") != cfg_mod.config_hash(r):
            problems.append("task config hash mismatch")
        if args.batch and Path(args.batch).is_file():
            btasks = {x.get("task_id") for x in paths.read_json(Path(args.batch)).get("tasks", [])}
            if tid not in btasks:
                problems.append("task not present in batch")
        if str(tid).startswith("r2_seed_") and t.get("seed") not in (20261118, 20261119):
            problems.append("seed task seed invalid")
        if t.get("physical_gpu") is not None:
            if int(args.physical_gpu if args.physical_gpu is not None else t["physical_gpu"]) not in range(7):
                problems.append("target GPU outside 0..6")
        if args.batch and Path(args.batch).is_file() and not str(tid).startswith("r2_seed_"):
            if paths.sha256_file(Path(args.batch)) != rec.get("batch_sha256"):
                problems.append("batch changed since preflight")
    if args.task_file and args.origin_batch and Path(args.origin_batch).is_file() and str(
            paths.read_json(Path(args.task_file)).get("task_id", "")).startswith("r2_seed_"):
        if paths.sha256_file(Path(args.origin_batch)) != rec.get("batch_sha256"):
            problems.append("origin batch changed")
    # Batch-level validation (works without task_file: launcher/prebuild).
    if args.batch:
        if not Path(args.batch).is_file():
            problems.append("batch file missing")
        else:
            bobj = paths.read_json(Path(args.batch))
            stage = bobj.get("stage")
            btasks = bobj.get("tasks", [])
            if not btasks:
                problems.append("empty batch")
            if stage == "seed":
                if not (args.origin_batch and Path(args.origin_batch).is_file()):
                    problems.append("seed batch requires origin search batch")
                elif paths.sha256_file(Path(args.origin_batch)) != rec.get("batch_sha256"):
                    problems.append("origin search batch SHA mismatch")
                if not args.selection_dir:
                    problems.append("seed batch requires selection dir")
                else:
                    seen = set()
                    for bt in btasks:
                        tid = bt.get("task_id"); model = bt.get("model"); cid = bt.get("config_id")
                        if tid in seen or not str(tid).startswith("r2_seed_"):
                            problems.append("invalid/duplicate seed task")
                        seen.add(tid)
                        sp = Path(args.selection_dir) / f"{model}.json"
                        if not sp.is_file():
                            problems.append(f"missing selection for {model}")
                            continue
                        sel = paths.read_json(sp)
                        if sel.get("status") != "FROZEN" or sel.get("selected_config_id") != cid:
                            problems.append(f"seed task not matching frozen selection {tid}")
                        if bt.get("depends_on_selection_sha256") != paths.sha256_file(sp):
                            problems.append(f"seed task selection SHA mismatch {tid}")
                        if bt.get("config_sha256") != cfg_mod.config_hash(cfg_mod.resolve(master, model, cid)):
                            problems.append(f"seed task config mismatch {tid}")
                        if int(bt.get("seed", -1)) not in (20261118, 20261119):
                            problems.append(f"seed task seed invalid {tid}")
                    if len(btasks) != 2 or len({bt.get("seed") for bt in btasks}) != 2:
                        problems.append("seed batch must contain two registered seeds")
            elif stage == "search":
                if paths.sha256_file(Path(args.batch)) != rec.get("batch_sha256"):
                    problems.append("search batch SHA mismatch")
                if {bt.get("task_id") for bt in btasks} != set(rec.get("task_ids", [])):
                    problems.append("search batch task mapping mismatch")
            else:
                problems.append("unknown batch stage")
    return {"schema": "r2-round2-preflight-validation-v1",
            "result": "PASS" if not problems else "FAIL", "problems": problems}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--task-dir", default="remote_jobs/r2_round2/tasks")
    ap.add_argument("--batch", default="remote_jobs/r2_round2/batch_search.json")
    ap.add_argument("--sync-manifest", default="remote_jobs/r2_round2/sync_manifest.json")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--validate-receipt", default=None)
    ap.add_argument("--receipt", default=None)
    ap.add_argument("--task-file", default=None)
    ap.add_argument("--physical-gpu", default=None)
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--origin-batch", default=None)
    args = ap.parse_args(argv)
    args._task_ids = []
    master = cfg_mod.load_master(args.config)
    if args.validate_receipt or args.receipt:
        args.receipt = args.validate_receipt or args.receipt
        res = _validate_receipt(args, master)
        print(json.dumps(res, ensure_ascii=False)); return 0 if res["result"] == "PASS" else 2
    checks = {}
    _check(checks, "round1_identity", paths.check_round1_identity)
    _check(checks, "release_identity", lambda: paths.check_release_identity(args.processed_root))
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    _check(checks, "stats_against_splits", data.verify_stats_against_splits)
    for role in ("train", "val_design", "val_load", "val_joint"):
        _check(checks, f"ownership_{role}", lambda r=role: data.verify_split_ownership(r))
    _check(checks, "config_matrix", lambda: {
        "n": len(cfg_mod.matrix(master)),
        "unique": len({r["config_sha256"] for r in cfg_mod.matrix(master)})})
    _check(checks, "formal_config_probe", lambda: cfg_mod.validate_formal_deeponet(master))
    _check(checks, "deeponet_params", lambda: {
        cid: cfg_mod.parameter_count(cfg_mod.build_model("deeponet", cfg_mod.resolve(master, "deeponet", cid)))
        for cid in cfg_mod.CONFIG_IDS})

    def cpu_trees():
        from . import trees
        out = {}
        X = np.random.RandomState(0).randn(16, 4)
        Y = {"disp": np.random.RandomState(1).randn(16, 2),
             "force": np.random.RandomState(2).randn(16, 2)}
        for model in cfg_mod.TREE_MODELS:
            r = cfg_mod.resolve(master, model, "C1")
            r["_smoke_n_estimators"] = 1
            fit = trees.fit_models(model, r, X, Y, 20261117, smoke=True)
            pred = trees.predict_coeff(fit, "disp", X)
            if pred.shape != (16, 2) or not np.isfinite(pred).all():
                raise RuntimeError(f"{model} prediction shape/finite")
            out[model] = {"ok": True, "fit_stats": fit["fit_stats"]}
        return out
    _check(checks, "cpu_trees", cpu_trees)

    def task_package():
        info = _validate_tasks(master, Path(args.task_dir), args.batch)
        args._task_ids = info["task_ids"]
        return info
    _check(checks, "task_package", task_package)

    def deeponet_forward():
        import torch
        from . import pod as pod_mod
        from .deeponet_model import DeepONetDataset
        device = torch.device("cuda:0" if (args.server and torch.cuda.is_available()) else "cpu")
        r = cfg_mod.resolve(master, "deeponet", "C1")
        m = cfg_mod.build_model("deeponet", r).to(device); m.eval()
        train_ds = data.train().dataset
        ids = paths.distributed_smoke_ids(train_ds)
        cache = Path(tempfile.gettempdir()) / "r2_round2_preflight_pod"
        tr = pod_mod.PodTransform.fit(data, ids, cache, max_rank=64, load_rank=48,
                                      design_rank=12, svd_cfg=master["pod"]["randomized_svd"],
                                      smoke=True)
        ds = DeepONetDataset(data.val_slices()["val_design"].dataset, tr)
        g = ds[0]
        if float(g.design_code.abs().sum()) == 0 or float(g["mesh_node"].plate_mean.abs().sum()) == 0:
            raise RuntimeError("preflight design/plate inputs are zero")
        b = data_mod.R2Data.batch(ds, [0], device=device)[0]
        with torch.no_grad():
            pd, pf = m(b)
        if tuple(pd.shape) != (g["mesh_node"].x.shape[0], 6) or \
                tuple(pf.shape) != (g["beam_element"].x.shape[0], 12) or \
                not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
            raise RuntimeError("deeponet shape/finite")
        return {"device": str(device), "disp_shape": list(pd.shape), "force_shape": list(pf.shape),
                "design_code_norm": float(g.design_code.abs().sum()),
                "plate_mean_norm": float(g["mesh_node"].plate_mean.abs().sum())}
    _check(checks, "deeponet_forward", deeponet_forward)

    def versions():
        import sklearn, numpy, torch
        out = {"python": sys.version.split()[0], "numpy": numpy.__version__,
               "sklearn": sklearn.__version__, "torch": torch.__version__,
               "cuda": torch.version.cuda}
        try:
            import xgboost; out["xgboost"] = xgboost.__version__
        except Exception as exc:
            raise RuntimeError(f"xgboost unavailable: {exc}")
        return out
    _check(checks, "environment_versions", versions)
    if args.server:
        def server_gpu():
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError("need exactly one visible CUDA GPU")
            phys = os.environ.get("R2_PHYSICAL_GPU")
            if phys is None or int(phys) not in range(7):
                raise RuntimeError("R2_PHYSICAL_GPU must be 0..6")
            free = torch.cuda.mem_get_info(0)[0] / 1024 ** 3
            if free < 2.0:
                raise RuntimeError(f"GPU free low: {free:.2f}")
            return {"physical_gpu": int(phys), "free_gib": round(float(free), 2)}
        _check(checks, "server_gpu_mapping", server_gpu)

    def disk():
        u = shutil.disk_usage(paths.MODEL_ROOT)
        return {"free_gib": round(u.free / 1024 ** 3, 2)}
    _check(checks, "disk", disk)
    rec = _preflight_record(args, checks)
    out = Path(args.json_out) if args.json_out else (
        Path("outputs/r2_round2/preflight") /
        f"preflight_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}.json")
    if out.exists() and not args.replace:
        raise SystemExit(f"receipt exists: {out}")
    paths.write_json_atomic(out, rec)
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "json": str(out)}, ensure_ascii=False))
    return 0 if rec["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
