"""Read-only preflight and signed task-start receipt.

Two modes:
  * full preflight: release/data/config/task checks; in ``--server`` mode the
    model forward runs on the actually visible CUDA device and the manual data
    subset is hash-verified.
  * ``--validate-receipt``: bind a task/resume start to an existing PASS receipt.
    It never reruns the forward pass and never overwrites another receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import tempfile
import sys
import time
import uuid
from pathlib import Path

import torch
from torch_geometric.data import Batch

from . import config as cfg_mod
from . import data as data_mod
from . import paths


def _check(checks, name, fn):
    try:
        checks[name] = {"ok": True, "detail": fn()}
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return checks[name]["ok"]


def _task_ids(batch: Path | None, task_dir: Path) -> list[str]:
    if batch and batch.is_file():
        payload = paths.read_json(batch)
        return [str(t["task_id"]) for t in payload.get("tasks", [])]
    if task_dir.is_dir():
        return sorted(p.stem for p in task_dir.glob("*.json"))
    return []


def _validate_task_files(master, task_dir: Path, batch: Path | None) -> dict:
    if not task_dir.is_dir():
        raise RuntimeError(f"task directory missing: {task_dir}")
    ids = _task_ids(batch, task_dir)
    if not ids:
        raise RuntimeError("no neural tasks found")
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate task IDs in batch/task directory")
    seen_gpu = {}
    for tid in ids:
        p = task_dir / f"{tid}.json"
        if not p.is_file():
            raise RuntimeError(f"missing task file: {p}")
        t = paths.read_json(p)
        if t.get("task_id") != tid:
            raise RuntimeError(f"task id/file mismatch: {tid}")
        model = t.get("model")
        cid = t.get("config_id")
        if model in cfg_mod.NEURAL_MODELS:
            r = cfg_mod.resolve_neural(master, model, cid)
        elif model == "ridge_pod":
            r = cfg_mod.resolve_ridge(master, cid)
        else:
            raise RuntimeError(f"unknown model in task {tid}: {model}")
        if t.get("config_sha256") != cfg_mod.config_hash(r):
            raise RuntimeError(f"task config hash mismatch: {tid}")
        gpu = t.get("physical_gpu")
        if gpu is not None:
            gpu = int(gpu)
            if gpu not in range(7):
                raise RuntimeError(f"forbidden physical GPU {gpu} in {tid}")
            seen_gpu.setdefault(gpu, []).append(tid)
    batch_payload = paths.read_json(batch) if batch and batch.is_file() else None
    return {"n_tasks": len(ids), "task_ids": sorted(ids),
            "gpu_tasks": {str(k): v for k, v in sorted(seen_gpu.items())},
            "batch_sha256": paths.sha256_file(batch) if batch and batch.is_file() else None,
            "batch_payload": batch_payload}


def _preflight_record(args, checks):
    ok = all(v["ok"] for v in checks.values())
    batch_sha = None
    sync_sha = None
    if args.batch and Path(args.batch).is_file():
        batch_sha = paths.sha256_file(Path(args.batch))
    if args.sync_manifest and Path(args.sync_manifest).is_file():
        sync_sha = paths.sha256_file(Path(args.sync_manifest))
    return {
        "schema": "r2-preflight-receipt-v1",
        "result": "PASS" if ok else "FAIL",
        "server_mode": bool(args.server),
        "preflight_id": uuid.uuid4().hex,
        "host": socket.gethostname(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checks": checks,
        "task_ids": args._task_ids,
        "batch_sha256": batch_sha,
        "sync_manifest_sha256": sync_sha,
        "code_sha256": paths.code_identity(),
        "data_identity": {
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
        },
        "physical_gpu": os.environ.get("R2_PHYSICAL_GPU"),
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "checked_scope": {
            "gpu_neural": bool(args.server and torch.cuda.is_available()),
            "gpu_index": os.environ.get("R2_PHYSICAL_GPU"),
            "cpu_ridge": True,
        },
        "note": "server preflight receipt" if args.server else "local preflight",
    }


def _validate_receipt(args, master):
    rec = paths.read_json(Path(args.receipt))
    problems = []
    if rec.get("result") != "PASS" or not rec.get("server_mode"):
        problems.append("receipt is not a server PASS")
    if rec.get("host") != socket.gethostname():
        problems.append("receipt host mismatch")
    if rec.get("code_sha256") != paths.code_identity():
        problems.append("code changed since preflight")
    if rec.get("server_mode") and str(rec.get("checked_scope", {}).get("gpu_index")) != "0":
        problems.append("server receipt was not produced on GPU 0")
    if rec.get("data_identity", {}).get("dataset_manifest_sha256") != paths.EXPECTED["dataset_manifest_sha256"]:
        problems.append("receipt data identity mismatch")
    if args.task_file:
        t = paths.read_json(Path(args.task_file))
        tid = t.get("task_id")
        model = t.get("model")
        resolved = (cfg_mod.resolve_ridge(master, t["config_id"])
                    if model == "ridge_pod" else
                    cfg_mod.resolve_neural(master, model, t["config_id"]))
        if t.get("config_sha256") != cfg_mod.config_hash(resolved):
            problems.append("task config hash mismatch")
        if tid in rec.get("task_ids", []):
            if args.batch and Path(args.batch).is_file() and \
                    paths.sha256_file(Path(args.batch)) != rec.get("batch_sha256"):
                problems.append("search batch changed since preflight")
        elif str(tid).startswith("r2_seed_"):
            # Seed tasks are derived after search selection; they must bind to
            # the frozen selection file and the original search batch, while
            # inheriting this one environment receipt.
            if not args.selection_dir:
                problems.append("seed task requires --selection-dir")
            else:
                sel_path = Path(args.selection_dir) / f"{model}.json"
                if not sel_path.is_file():
                    problems.append(f"missing selection file {sel_path}")
                else:
                    sel = paths.read_json(sel_path)
                    if sel.get("status") != "FROZEN" or sel.get("model") != model:
                        problems.append("selection is not the frozen model record")
                    if sel.get("selected_config_id") != t.get("config_id"):
                        problems.append("seed task is not the selected config")
                    if sel.get("selected_config_sha256") != t.get("config_sha256"):
                        problems.append("seed task config is not the selection config")
                    if t.get("depends_on_selection_sha256") != paths.sha256_file(sel_path):
                        problems.append("seed task selection SHA mismatch")
            if t.get("seed") not in (20261118, 20261119):
                problems.append("seed task seed is not 20261118/19")
            if args.origin_batch and Path(args.origin_batch).is_file():
                if paths.sha256_file(Path(args.origin_batch)) != rec.get("batch_sha256"):
                    problems.append("origin search batch changed since preflight")
        else:
            problems.append(f"task {tid} not covered by receipt")
        if args.physical_gpu is not None:
            try:
                target = int(args.physical_gpu)
            except Exception:
                problems.append("invalid target physical GPU")
            else:
                if target not in range(7):
                    problems.append(f"target physical GPU {target} outside 0..6")
        if not rec.get("checks", {}).get("cpu_ridge", {}).get("ok"):
            problems.append("receipt lacks a PASS CPU Ridge check")
    task_is_seed = False
    if args.task_file:
        try:
            task_is_seed = str(paths.read_json(Path(args.task_file)).get("task_id", "")).startswith("r2_seed_")
        except Exception:
            pass
    if args.batch and Path(args.batch).is_file() and not task_is_seed:
        if paths.sha256_file(Path(args.batch)) != rec.get("batch_sha256"):
            problems.append("batch file changed since preflight")
    if args.sync_manifest and Path(args.sync_manifest).is_file():
        if paths.sha256_file(Path(args.sync_manifest)) != rec.get("sync_manifest_sha256"):
            problems.append("sync manifest changed since preflight")
    return {"schema": "r2-preflight-receipt-validation-v1", "result": "PASS" if not problems else "FAIL",
            "problems": problems, "receipt": str(args.receipt)}


def _verify_subset(path: Path) -> dict:
    man = paths.read_json(path)
    root = Path(man["target_root"])
    bad = []
    total = 0
    for item in man["manual_data_subset"]["files"]:
        p = root / item["target"]
        if not p.is_file():
            bad.append({"path": item["target"], "reason": "missing"})
            continue
        allowed_sizes = {item["bytes"]}
        if item["target"] == "processed/data_spec.md":
            allowed_sizes.add(item.get("bytes_lf", item["bytes"]))
        if p.stat().st_size not in allowed_sizes:
            bad.append({"path": item["target"], "reason": "size"})
            continue
        raw_ok = paths.sha256_file(p) == item["sha256"]
        if item["target"] == "processed/data_spec.md":
            lf_ok = paths.sha256_lf(p) == paths.EXPECTED["data_spec_lf_sha256"]
            frozen = paths.MODEL_ROOT / item.get("frozen_raw", "")
            frozen_ok = (frozen.is_file()
                         and paths.sha256_file(frozen) == paths.EXPECTED["data_spec_sha256"]
                         and paths.sha256_lf(frozen) == paths.EXPECTED["data_spec_lf_sha256"])
            if not (raw_ok or (lf_ok and frozen_ok)):
                bad.append({"path": item["target"], "reason": "raw/LF+frozen-equivalence"})
        elif not raw_ok:
            bad.append({"path": item["target"], "reason": "sha256"})
        total += item["bytes"]
    return {"n": len(man["manual_data_subset"]["files"]), "bytes": total,
            "problems": bad, "ok": not bad}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--task-dir", default="remote_jobs/r2_baseline/tasks")
    ap.add_argument("--batch", default="remote_jobs/r2_baseline/batch_search.json")
    ap.add_argument("--sync-manifest", default="remote_jobs/r2_baseline/sync_manifest.json")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--disk-root", default=None)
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
        rec_path = args.validate_receipt or args.receipt
        args.receipt = rec_path
        result = _validate_receipt(args, master)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["result"] == "PASS" else 2

    checks = {}
    t0 = time.time()
    _check(checks, "release_identity", lambda: paths.check_release_identity(args.processed_root))
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    _check(checks, "role_counts", lambda: {
        "train": len(data.train().dataset),
        **{r: len(b.dataset) for r, b in data.val_slices().items()}})
    _check(checks, "stats_against_splits", data.verify_stats_against_splits)
    for role in ("train", "val_design", "val_load", "val_joint"):
        _check(checks, f"split_ownership_{role}", lambda r=role: data.verify_split_ownership(r))

    model_checks = {}
    device = torch.device("cuda:0" if (args.server and torch.cuda.is_available()) else "cpu")
    for model in cfg_mod.NEURAL_MODELS:
        model_checks[model] = {}
        for cid in cfg_mod.CONFIG_IDS:
            resolved = cfg_mod.resolve_neural(master, model, cid)
            mod = cfg_mod.build_model(model, resolved["arch"]).to(device)
            ds = data.val_slices()["val_design"].dataset
            batch, _ = data_mod.R2Data.batch(ds, [0], device=device)
            mod.eval()
            with torch.no_grad():
                pd, pf = mod(batch)
            if tuple(pd.shape) != (ds.n_nodes, 6) or tuple(pf.shape) != (ds.n_beams, 12):
                raise RuntimeError(f"{model}/{cid} output shape mismatch")
            if not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
                raise RuntimeError(f"{model}/{cid} non-finite output")
            model_checks[model][cid] = {
                "config_sha256": cfg_mod.config_hash(resolved),
                "n_params": cfg_mod.parameter_count(mod),
                "device": str(device), "finite": True}
            del mod, batch, pd, pf
            if device.type == "cuda":
                torch.cuda.empty_cache()
    _check(checks, "neural_forward_shapes", lambda: model_checks)
    _check(checks, "unique_config_hashes", lambda: {
        "neural": len({cfg_mod.config_hash(cfg_mod.resolve_neural(master, m, c))
                       for m in cfg_mod.NEURAL_MODELS for c in cfg_mod.CONFIG_IDS}),
        "ridge": len({cfg_mod.config_hash(cfg_mod.resolve_ridge(master, c))
                      for c in cfg_mod.CONFIG_IDS})})

    def task_package():
        info = _validate_task_files(master, Path(args.task_dir), Path(args.batch)
                                    if args.batch else None)
        args._task_ids = info["task_ids"]
        return {k: v for k, v in info.items() if k != "batch_payload"}
    _check(checks, "task_package", task_package)

    def access_control():
        from v3_loader import V3Dataset
        for role in ("benchmark_design", "confirmation_design", "blocked"):
            try:
                V3Dataset(args.processed_root, "T3", [role])
            except PermissionError:
                continue
            raise RuntimeError(f"loader accepted {role} without a flag")
        return {"loader_rejects_controlled_roles": True}
    _check(checks, "test_access_isolation", access_control)

    def label_placeholders():
        ds = data.train().dataset
        g = ds[0]
        b = Batch.from_data_list([g])
        info = data_mod.R2Data.check_labels(b)
        yd = data.inverse_disp(g["mesh_node"].y_disp).cpu().numpy()
        yf = data.inverse_force(g["beam_element"].y_force).cpu().numpy()
        return {**info,
                "inverse_disp_finite": bool(torch.isfinite(torch.as_tensor(yd)).all()),
                "inverse_force_finite": bool(torch.isfinite(torch.as_tensor(yf)).all())}
    _check(checks, "label_and_inverse", label_placeholders)

    device_info = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                   "cuda_version": torch.version.cuda, "python": sys.version.split()[0],
                   "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "physical_gpu_env": os.environ.get("R2_PHYSICAL_GPU")}
    if torch.cuda.is_available():
        device_info["device_count_visible"] = torch.cuda.device_count()
        device_info["gpus"] = [torch.cuda.get_device_name(i)
                               for i in range(torch.cuda.device_count())]
    _check(checks, "environment", lambda: device_info)
    if args.server:
        def server_gpu():
            if not torch.cuda.is_available():
                raise RuntimeError("server preflight requires CUDA")
            phys = os.environ.get("R2_PHYSICAL_GPU")
            if phys is None or int(phys) not in range(7):
                raise RuntimeError(f"R2_PHYSICAL_GPU must be 0..6, got {phys!r}")
            if torch.cuda.device_count() != 1:
                raise RuntimeError("server task must see exactly one physical GPU")
            free = torch.cuda.mem_get_info(0)[0] / 1024 ** 3
            if free < 2.0:
                raise RuntimeError(f"less than 2 GiB free: {free:.2f}")
            return {"physical_gpu": int(phys), "free_gib": round(float(free), 2),
                    "forward_device": str(device)}
        _check(checks, "server_gpu_mapping", server_gpu)

        def subset():
            p = Path(args.sync_manifest)
            if not p.is_file():
                raise RuntimeError(f"sync manifest missing: {p}")
            info = _verify_subset(p)
            if not info["ok"]:
                raise RuntimeError(f"data subset verification failed: {info['problems'][:3]}")
            return {"manifest": str(p), "n": info["n"], "bytes": info["bytes"]}
        _check(checks, "data_subset", subset)

    if args.server:
        def cpu_ridge():
            from . import ridge_pod
            with tempfile.TemporaryDirectory() as td:
                m = ridge_pod.run_one(
                    master, cfg_mod.resolve_ridge(master, "C1"), Path(td),
                    smoke=True, max_train_samples=120, max_val_samples=1,
                    rank_override=2, load_rank_override=4, design_rank_override=2,
                    processed_root=args.processed_root)
                if m.get("status") != "COMPLETE" or not m.get("reload_ok"):
                    raise RuntimeError("CPU Ridge fit/reload/predict did not complete")
                return {"status": m["status"], "reload_ok": m["reload_ok"],
                        "device": "cpu", "rank": m.get("requested_rank")}
        _check(checks, "cpu_ridge", cpu_ridge)

    def disk():
        root = Path(args.disk_root or paths.MODEL_ROOT)
        usage = shutil.disk_usage(root)
        return {"root": str(root), "free_gib": round(usage.free / 1024 ** 3, 2),
                "total_gib": round(usage.total / 1024 ** 3, 2)}
    _check(checks, "disk", disk)

    record = _preflight_record(args, checks)
    record["elapsed_sec"] = round(time.time() - t0, 3)
    out = Path(args.json_out) if args.json_out else (
        Path("outputs/r2_baseline/preflight") /
        f"preflight_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}.json")
    if out.exists() and not args.replace:
        raise SystemExit(f"preflight receipt exists; refusing to overwrite: {out}")
    paths.write_json_atomic(out, record)
    print(json.dumps({"result": record["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "json": str(out), "preflight_id": record["preflight_id"]},
                     ensure_ascii=False))
    return 0 if record["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
