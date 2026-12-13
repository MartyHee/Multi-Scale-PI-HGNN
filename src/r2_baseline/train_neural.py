"""Train one pre-registered neural baseline configuration on T3 R2.

Formal mode is only entered through a frozen task file.  ``--smoke`` is a
local capped acceptance mode and never creates a formal identity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from . import config as cfg_mod
from . import data as data_mod
from . import paths

RESUME_ALLOWED = {"device", "epochs_requested", "max_train_samples",
                  "max_val_samples", "max_train_batches"}


class Refused(RuntimeError):
    def __init__(self, message: str, write_manifest: bool = True):
        super().__init__(message)
        self.write_manifest = write_manifest


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _atomic_json(path: Path, obj: Any) -> None:
    paths.write_json_atomic(path, obj)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _capture_rng() -> dict:
    st = {"torch": torch.get_rng_state(), "py": random.getstate(),
          "np": np.random.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng(st: dict) -> None:
    torch.set_rng_state(st["torch"])
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def _device_info(device: torch.device) -> dict:
    info = {"device": str(device), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda, "python": sys.version.split()[0]}
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(device)
        info.update({"gpu_name": p.name, "gpu_total_mb": round(p.total_memory / 1024 ** 2, 1),
                     "physical_gpu_env": os.environ.get("R2_PHYSICAL_GPU"),
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
    return info


def _buffer_hash(model) -> str:
    h = hashlib.sha256()
    for name, buf in sorted(model.named_buffers()):
        h.update(name.encode())
        h.update(buf.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _state_hash(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode())
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _memory_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024, 1)
    except Exception:
        return None


def _gpu_peak_mb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated(device) / 1024 / 1024, 1)


def _load_task(path: Path) -> dict:
    task = paths.read_json(path)
    for key in ("task_id", "model", "config_id", "seed", "config_sha256"):
        if key not in task:
            raise Refused(f"task file missing {key}")
    return task


def _run_identity(*, mode: str, task: Optional[dict], resolved: dict, seed: int,
                  data: data_mod.R2Data, run_dir: Path, device: torch.device,
                  train_ids, train_sample_ids, val_ids: dict, caps: dict,
                  config_sha256: str) -> dict:
    tr = resolved["training"]
    return {
        "schema": "r2-neural-run-identity-v1",
        "mode": mode,
        "task_id": (task or {}).get("task_id"),
        "stage": (task or {}).get("stage"),
        "physical_gpu": (task or {}).get("physical_gpu"),
        "model": resolved["model"],
        "config_id": resolved["config_id"],
        "config_sha256": config_sha256,
        "seed": int(seed),
        "run_dir": run_dir.as_posix(),
        "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED["loader_sha256"],
        "train_sample_list_sha256": paths.sha256_ids(train_sample_ids),
        "train_sample_count": len(train_sample_ids),
        "train_index_count": len(train_ids),
        "val_sample_list_sha256": {r: paths.sha256_ids(list(b.dataset.sample_ids))
                                   for r, b in val_ids.items()},
        "val_sample_counts": {r: len(b.dataset) for r, b in val_ids.items()},
        "batch_size": int(tr["batch_size"]),
        "val_batch_size": int(tr["val_batch_size"]),
        "epochs_requested": int(tr["epochs"]),
        "early_stopping_patience": int(tr["early_stopping_patience"]),
        "lr": float(tr["lr"]),
        "weight_decay": float(tr["weight_decay"]),
        "max_train_samples": caps.get("max_train_samples"),
        "max_val_samples": caps.get("max_val_samples"),
        "max_train_batches": caps.get("max_train_batches"),
        "device": str(device),
        "code_sha256": paths.code_identity(),
    }


def _check_resume(old: dict, new: dict) -> dict:
    diffs = {}
    for key, value in new.items():
        if key in RESUME_ALLOWED:
            continue
        if old.get(key) != value:
            diffs[key] = {"checkpoint": old.get(key), "requested": value}
    if diffs:
        raise Refused(f"resume identity mismatch: {json.dumps(diffs, ensure_ascii=False)}")
    return {"ok": True, "ignored": sorted(RESUME_ALLOWED)}


def _write_csv_row(fh, row) -> None:
    w = csv.writer(fh)
    w.writerow(row)
    fh.flush()
    os.fsync(fh.fileno())


def _validate(model, data: data_mod.R2Data, slices, device, batch_size,
              max_val_samples):
    return data_mod.evaluate_slices(data, model, slices, device,
                                    batch_size=batch_size,
                                    max_samples=max_val_samples,
                                    collect_rows=False)


def _train(args) -> dict:
    master = cfg_mod.load_master(args.config)
    task = _load_task(Path(args.task_file)) if args.task_file else None
    model_name = task["model"] if task else args.model
    config_id = task["config_id"] if task else args.config_id
    seed = int(task["seed"] if task else args.seed)
    resolved = cfg_mod.resolve_neural(master, model_name, config_id)
    c_hash = cfg_mod.config_hash(resolved)
    if task and task["config_sha256"] != c_hash:
        raise Refused("task config hash does not match the current master config")
    if not args.smoke and task is None:
        raise Refused("formal neural runs must be launched from a frozen task file")
    mode = "smoke" if args.smoke else "formal"

    tr = resolved["training"]
    if args.smoke:
        if args.epochs is not None:
            tr["epochs"] = int(args.epochs)
        if args.max_train_batches is not None:
            tr["max_train_batches_per_epoch"] = int(args.max_train_batches)
    elif args.epochs is not None or args.max_train_batches is not None:
        raise Refused("epoch/batch caps are smoke-only")

    out_root = Path(args.out_root)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif task:
        run_dir = out_root / "runs" / task["task_id"]
    else:
        run_dir = out_root / "smoke" / f"{model_name}_{config_id}_seed{seed}"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise Refused(f"run directory already exists; duplicate start refused: {run_dir}",
                      write_manifest=False)

    device = _resolve_device(args.device)
    if device.type == "cuda":
        phys = os.environ.get("R2_PHYSICAL_GPU")
        if phys is not None and str(phys) not in {str(x) for x in range(7)}:
            raise Refused(f"physical GPU {phys} is outside the allowed 0..6 set")
    _seed_everything(seed)

    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    for role in ("train", "val_design", "val_load", "val_joint"):
        data.verify_split_ownership(role)
    train_bundle = data.train()
    val_bundles = data.val_slices()

    # verify task role access is the development set only
    for role in (["train"] + list(val_bundles)):
        if role not in data_mod.ALLOWED_DEVELOPMENT_ROLES:
            raise Refused(f"role {role} not allowed")

    caps = {"max_train_samples": args.max_train_samples if args.smoke else None,
            "max_val_samples": args.max_val_samples if args.smoke else None,
            "max_train_batches": tr.get("max_train_batches_per_epoch") if args.smoke else None}
    train_ids = list(range(len(train_bundle.dataset)))
    if caps["max_train_samples"]:
        train_ids = train_ids[:int(caps["max_train_samples"])]
    train_sample_ids = [train_bundle.dataset.sample_ids[i] for i in train_ids]
    if mode == "formal":
        if len(train_sample_ids) != paths.ROLE_COUNTS["train"]:
            raise Refused(f"formal train count is {len(train_sample_ids)}, "
                          f"expected {paths.ROLE_COUNTS['train']}")
        if paths.sha256_ids(train_sample_ids) != paths.EXPECTED["train_sample_list_sha256"]:
            raise Refused("formal train sample-ID hash does not match the published R2 train list")
        for role, expected in (("val_design", 475), ("val_load", 637), ("val_joint", 65)):
            if len(val_bundles[role].dataset) != expected:
                raise Refused(f"formal {role} count mismatch")
    identity = _run_identity(mode=mode, task=task, resolved=resolved, seed=seed,
                             data=data, run_dir=run_dir, device=device,
                             train_ids=train_ids, train_sample_ids=train_sample_ids,
                             val_ids=val_bundles, caps=caps, config_sha256=c_hash)

    model = cfg_mod.build_model(model_name, resolved["arch"]).to(device)
    n_params = cfg_mod.parameter_count(model)
    n_trainable = cfg_mod.parameter_count_trainable(model)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=float(tr["lr"]), betas=tuple(tr["betas"]),
                           eps=float(tr["eps"]), weight_decay=float(tr["weight_decay"]))

    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".r2_lock"
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
        os.close(fd)
        args._r2_lock = str(lock_path)
    except FileExistsError as exc:
        raise Refused(f"run directory is locked by another start: {lock_path}",
                      write_manifest=False) from exc
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    log_path = run_dir / "train_log.csv"
    manifest_path = run_dir / "run_manifest.json"

    # Validate resume identity *before* touching an existing manifest.  A
    # completed run is never resumed or relabelled; a failed identity check
    # must leave the old record untouched.
    start_epoch = 0
    best_val = math.inf
    best_epoch = -1
    no_improve = 0
    resumed = None
    resume_ck = None
    if args.resume:
        resume_path = Path(args.resume).resolve()
        expected_last = (ckpt_dir / "last.pt").resolve()
        if resume_path != expected_last:
            raise Refused(f"resume checkpoint must be {expected_last}, got {resume_path}",
                          write_manifest=False)
        if manifest_path.is_file():
            prev = paths.read_json(manifest_path)
            if prev.get("status") == "COMPLETE":
                raise Refused("completed run cannot be resumed", write_manifest=False)
        if not resume_path.is_file():
            raise Refused(f"missing resume checkpoint: {resume_path}", write_manifest=False)
        resume_ck = torch.load(resume_path, map_location="cpu", weights_only=False)
        _check_resume(resume_ck.get("identity", {}), identity)
        model.load_state_dict(resume_ck["model_state"])
        model.to(device)
        opt.load_state_dict(resume_ck["optimizer_state"])
        for state in opt.state.values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)
        start_epoch = int(resume_ck.get("next_epoch", 0))
        best_val = float(resume_ck.get("best_val", math.inf))
        best_epoch = int(resume_ck.get("best_epoch", -1))
        no_improve = int(resume_ck.get("no_improve", 0))
        _restore_rng(resume_ck["rng"])
        resumed = {"from": str(args.resume), "next_epoch": start_epoch,
                   "best_val": best_val, "best_epoch": best_epoch}

    manifest = {
        "schema": "r2-neural-run-manifest-v1",
        "status": "RUNNING",
        "identity": identity,
        "resolved_config": resolved,
        "n_params": n_params,
        "n_trainable_params": n_trainable,
        "train_graphs": len(train_bundle.dataset),
        "train_graphs_used": len(train_ids),
        "val_graphs": {r: len(b.dataset) for r, b in val_bundles.items()},
        "device_info": _device_info(device),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "smoke_caps": caps,
        "resumed": resumed,
    }
    _atomic_json(manifest_path, manifest)
    args._r2_started = True

    csv_mode = "a" if log_path.exists() else "w"
    csv_fh = log_path.open(csv_mode, newline="", encoding="utf-8")
    if csv_mode == "w":
        _write_csv_row(csv_fh, ["epoch", "train_loss", "val_design", "val_load",
                                "val_joint", "val_selection", "best_val",
                                "improved", "no_improve", "lr", "grad_norm",
                                "train_sec", "val_sec", "rss_mb", "gpu_peak_mb",
                                "utc"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    epochs = int(tr["epochs"])
    patience = int(tr["early_stopping_patience"])
    min_delta = float(tr["min_delta"])
    grad_clip = tr.get("grad_clip")
    max_batches = tr.get("max_train_batches_per_epoch")
    train_bs = int(tr["batch_size"])
    val_bs = int(tr["val_batch_size"])
    last_batch_sizes = []
    first_grad_norm = None
    best_buffer_hash = None
    completed_epochs = start_epoch

    for epoch in range(start_epoch, epochs):
        t_epoch = time.time()
        model.train()
        rng = np.random.default_rng((int(seed) * 100003 + int(epoch)) % (2 ** 32))
        order = rng.permutation(len(train_ids)).tolist()
        loss_sum = 0.0
        n_batches = 0
        last_batch_sizes = []
        for start in range(0, len(order), train_bs):
            if max_batches is not None and n_batches >= int(max_batches):
                break
            chunk = [train_ids[i] for i in order[start:start + train_bs]]
            last_batch_sizes.append(len(chunk))
            batch, ids = data_mod.R2Data.batch(train_bundle.dataset, chunk, device=device)
            labels = data_mod.R2Data.check_labels(batch)
            if not labels["raw_placeholders_zero"]:
                raise RuntimeError("loader raw-label placeholder is not zero")
            pred_disp, pred_force = model(batch)
            y_disp = batch["mesh_node"].y_disp
            y_force = batch["beam_element"].y_force
            loss = ((pred_disp - y_disp) ** 2).mean() + \
                   ((pred_force - y_force) ** 2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite training loss at epoch {epoch}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not grads:
                raise RuntimeError("no gradients produced")
            if not all(torch.isfinite(g).all() for g in grads):
                raise RuntimeError("non-finite gradient")
            gnorm = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(grad_clip))) if grad_clip else \
                float(torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)))
            if first_grad_norm is None:
                first_grad_norm = gnorm
            elif not math.isfinite(gnorm) or gnorm == 0.0:
                raise RuntimeError(f"degenerate gradient norm {gnorm}")
            opt.step()
            loss_sum += float(loss.detach())
            n_batches += 1
        if n_batches == 0:
            raise RuntimeError("epoch produced no training batches")
        train_sec = time.time() - t_epoch

        t_val = time.time()
        slices = _validate(model, data, val_bundles, device, val_bs,
                           caps["max_val_samples"])
        val_sec = time.time() - t_val
        slice_metrics = {r: float(s["selection_metric"]) for r, s in slices.items()}
        selection = data_mod.selection_from_slices(slices)
        if not math.isfinite(selection):
            raise RuntimeError("non-finite validation selection")
        improved = selection < best_val - min_delta
        if improved:
            best_val = selection
            best_epoch = epoch
            no_improve = 0
            best_buffer_hash = _buffer_hash(model)
            _atomic_torch_save({
                "model_state": model.state_dict(),
                "identity": identity,
                "epoch": epoch,
                "best_val": best_val,
                "slice_selection": slice_metrics,
                "n_params": n_params,
            }, ckpt_dir / "best.pt")
        else:
            no_improve += 1
        _atomic_torch_save({
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "identity": identity,
            "epoch": epoch,
            "next_epoch": epoch + 1,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "no_improve": no_improve,
            "rng": _capture_rng(),
        }, ckpt_dir / "last.pt")
        _write_csv_row(csv_fh, [epoch, loss_sum / n_batches,
                                slice_metrics.get("val_design"),
                                slice_metrics.get("val_load"),
                                slice_metrics.get("val_joint"), selection,
                                best_val, int(improved), no_improve,
                                float(tr["lr"]), gnorm, round(train_sec, 3),
                                round(val_sec, 3), _memory_mb(),
                                _gpu_peak_mb(device),
                                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
        completed_epochs = epoch + 1
        if no_improve >= patience:
            break
    csv_fh.close()

    if best_epoch < 0 or not (ckpt_dir / "best.pt").is_file():
        raise RuntimeError("no best checkpoint was saved")

    # Full best-checkpoint evaluation and compact evidence.
    ck_best = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck_best["model_state"])
    model.to(device)
    model.eval()
    eval_slices = data_mod.evaluate_slices(
        data, model, val_bundles, device, batch_size=val_bs,
        max_samples=caps["max_val_samples"], collect_rows=True)
    eval_selection = data_mod.selection_from_slices(eval_slices)
    data_mod.export_slice_evidence(run_dir / "val_errors.npz", eval_slices)

    # best reload check on a fixed batch
    model2 = cfg_mod.build_model(model_name, resolved["arch"]).to(device)
    model2.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location="cpu",
                                      weights_only=False)["model_state"])
    model2.eval()
    check_batch, _ = data_mod.R2Data.batch(val_bundles["val_design"].dataset,
                                           [0], device=device)
    with torch.no_grad():
        p1 = model(check_batch)
        p2 = model2(check_batch)
    reload_diff = max(float((p1[0] - p2[0]).abs().max()),
                      float((p1[1] - p2[1]).abs().max()))
    reload_ok = bool(torch.allclose(p1[0], p2[0], rtol=1e-4, atol=1e-5)
                     and torch.allclose(p1[1], p2[1], rtol=1e-4, atol=1e-5))

    # BatchNorm buffer invariance in eval (no running-stat update).
    buf_before = _buffer_hash(model)
    with torch.no_grad():
        model(check_batch)
    buf_after = _buffer_hash(model)
    bn_eval_stable = buf_before == buf_after

    # Independent recomputation from compact sums.
    recomputed = data_mod.recompute_selection_from_evidence(
        run_dir / "val_errors.npz", data.train_std())
    recompute_diff = abs(float(recomputed["selection"]) - eval_selection)

    metrics_out = {
        "schema": "r2-neural-val-metrics-v1",
        "selection_metric": eval_selection,
        "slice_selection": {r: float(s["selection_metric"])
                            for r, s in eval_slices.items()},
        "slices": {r: {"n_samples": s["n_samples"], "metrics": s["metrics"]}
                   for r, s in eval_slices.items()},
        "recomputed_from_sums": recomputed,
        "recompute_abs_diff": recompute_diff,
        "best_epoch": int(ck_best["epoch"]),
        "n_params": n_params,
        "component_meta": data.component_meta(),
    }
    _atomic_json(run_dir / "val_metrics.json", metrics_out)

    manifest.update({
        "status": "COMPLETE",
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "resumed": resumed,
        "epochs_completed": int(completed_epochs),
        "best_epoch": int(ck_best["epoch"]),
        "best_val": float(best_val),
        "eval_selection": eval_selection,
        "slice_selection": metrics_out["slice_selection"],
        "recompute_abs_diff": recompute_diff,
        "best_reload_ok": reload_ok,
        "best_reload_max_abs_diff": reload_diff,
        "bn_eval_buffer_stable": bn_eval_stable,
        "first_grad_norm": first_grad_norm,
        "last_batch_sizes": last_batch_sizes,
        "peak_rss_mb": _memory_mb(),
        "peak_gpu_mb": _gpu_peak_mb(device),
        "checkpoint_sha256": {
            "best": paths.sha256_file(ckpt_dir / "best.pt"),
            "last": paths.sha256_file(ckpt_dir / "last.pt"),
        },
        "train_log_sha256": paths.sha256_file(log_path),
    })
    if not (reload_ok and bn_eval_stable and recompute_diff < 1e-9):
        manifest["status"] = "FAILED_ACCEPTANCE"
    _atomic_json(run_dir / "run_manifest.json", manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--task-file")
    ap.add_argument("--model", choices=cfg_mod.NEURAL_MODELS)
    ap.add_argument("--config-id", choices=cfg_mod.CONFIG_IDS)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--out-root", default="outputs/r2_baseline")
    ap.add_argument("--run-dir")
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-train-batches", type=int)
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    args = ap.parse_args(argv)
    if not args.task_file and (args.model is None or args.config_id is None):
        ap.error("--model and --config-id are required without --task-file")
    try:
        manifest = _train(args)
        print(json.dumps({"status": manifest["status"],
                          "run_dir": manifest["identity"]["run_dir"],
                          "eval_selection": manifest.get("eval_selection"),
                          "best_epoch": manifest.get("best_epoch")},
                         ensure_ascii=False))
        return 0 if manifest["status"] == "COMPLETE" else 2
    except Exception as exc:  # noqa: BLE001
        run_dir = Path(args.run_dir) if args.run_dir else None
        if run_dir is None and args.task_file:
            try:
                task = _load_task(Path(args.task_file))
                run_dir = Path(args.out_root) / "runs" / task["task_id"]
            except Exception:
                run_dir = None
        write_manifest = getattr(exc, "write_manifest", True)
        started = bool(getattr(args, "_r2_started", False))
        if run_dir and run_dir.is_dir() and write_manifest and started:
            try:
                current = paths.read_json(run_dir / "run_manifest.json")
            except Exception:
                current = {"schema": "r2-neural-run-manifest-v1"}
            current.update({"status": "FAILED",
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                            "failed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            paths.write_json_atomic(run_dir / "run_manifest.json", current)
        print(json.dumps({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1
    finally:
        lock = getattr(args, "_r2_lock", None)
        if lock:
            try:
                Path(lock).unlink()
            except FileNotFoundError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
