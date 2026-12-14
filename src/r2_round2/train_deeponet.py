"""Train a round-2 DeepONet configuration on T3 R2."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import paths
from . import locking
from . import pod as pod_mod
from .deeponet_model import DeepONetBaseline, DeepONetDataset
from src.r2_baseline import data as data_mod


def _atomic_torch_save(obj, path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_csv_atomic(path, header, rows):
    import csv
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(r)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _copy_atomic(src, dst):
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_bytes(Path(src).read_bytes())
    os.replace(tmp, dst)


def _seed(seed):
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _capture_rng():
    st = {"torch": torch.get_rng_state(), "py": random.getstate(),
          "np": np.random.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng(st):
    if not st:
        return
    torch.set_rng_state(st["torch"]); random.setstate(st["py"])
    np.random.set_state(st["np"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _resolve_device(s):
    d = torch.device(s)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return d


def _load_task(path):
    t = paths.read_json(path)
    for k in ("task_id", "model", "config_id", "seed", "config_sha256"):
        if k not in t:
            raise RuntimeError(f"task missing {k}")
    return t


def _train(args):
    master = cfg_mod.load_master(args.config)
    task = _load_task(Path(args.task_file)) if args.task_file else None
    model_name = task["model"] if task else args.model
    if model_name != cfg_mod.DEEPONET:
        raise RuntimeError("train_deeponet requires model deeponet")
    cid = task["config_id"] if task else args.config_id
    resolved = cfg_mod.resolve(master, model_name, cid)
    c_hash = cfg_mod.config_hash(resolved)
    if task and task["config_sha256"] != c_hash:
        raise RuntimeError("task config hash mismatch")
    if not args.smoke and task is None:
        raise RuntimeError("formal DeepONet requires --task-file")
    if not args.smoke and any(x is not None for x in
                              (args.max_train_samples, args.max_val_samples,
                               args.max_train_batches, args.epochs)):
        raise RuntimeError("caps are smoke-only")
    seed = int(task["seed"] if task else args.seed)
    mode = "smoke" if args.smoke else "formal"
    if mode == "formal":
        cfg_mod.validate_formal_deeponet(master)
    tr = dict(resolved["training"])
    if args.smoke:
        if args.epochs is not None:
            tr["epochs"] = int(args.epochs)
        if args.max_train_batches is not None:
            tr["max_train_batches_per_epoch"] = int(args.max_train_batches)
    out_root = Path(args.out_root)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif task:
        run_dir = out_root / "runs" / task["task_id"]
    else:
        run_dir = out_root / "smoke" / f"deeponet_{cid}_s{seed}"
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise RuntimeError(f"run directory already exists: {run_dir}")
    device = _resolve_device(args.device)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    lock = run_dir / ".r2_lock"
    locking.acquire_lock(lock, wait_sec=0.0)
    started = False
    try:
        data = data_mod.R2Data(args.processed_root, verify_release=True)
        data.verify_stats_against_splits()
        for role in ("train", "val_design", "val_load", "val_joint"):
            data.verify_split_ownership(role)
        train_base = data.train().dataset
        val_bases = {r: data.val_slices()[r].dataset for r in paths.VAL_ROLES}
        train_ids = list(range(len(train_base)))
        caps = {"max_train_samples": args.max_train_samples if args.smoke else None,
                "max_val_samples": args.max_val_samples if args.smoke else None,
                "max_train_batches": tr.get("max_train_batches_per_epoch") if args.smoke else None}
        if caps["max_train_samples"]:
            train_ids = train_ids[:int(caps["max_train_samples"])]
        elif args.smoke:
            train_ids = paths.distributed_smoke_ids(train_base)
        if mode == "formal":
            sids = [train_base.sample_ids[i] for i in train_ids]
            if len(train_ids) != 4655 or paths.sha256_ids(sids) != paths.EXPECTED["train_sample_list_sha256"]:
                raise RuntimeError("formal train identity mismatch")
            for r, n in (("val_design", 475), ("val_load", 637), ("val_joint", 65)):
                if len(val_bases[r]) != n:
                    raise RuntimeError(f"formal {r} count mismatch")
        cache_root = (out_root / ("smoke_cache" if args.smoke else "cache")) / "pod_transform"
        transform = pod_mod.PodTransform.fit(
            data, train_ids, cache_root, max_rank=64, load_rank=48,
            design_rank=12, svd_cfg=master["pod"]["randomized_svd"], smoke=args.smoke)
        train_ds = DeepONetDataset(train_base, transform)
        val_ds = {r: DeepONetDataset(val_bases[r], transform) for r in paths.VAL_ROLES}
        val_bundles = {r: data_mod.RoleData(r, val_ds[r]) for r in paths.VAL_ROLES}
        identity = {
            "schema": "r2-round2-deeponet-run-identity-v1", "mode": mode,
            "task_id": (task or {}).get("task_id"), "stage": (task or {}).get("stage"),
            "model": model_name, "config_id": cid, "config_sha256": c_hash,
            "seed": seed, "run_dir": run_dir.as_posix(),
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
            "train_sample_list_sha256": paths.sha256_ids(
                [train_base.sample_ids[i] for i in train_ids]),
            "train_sample_count": len(train_ids),
            "val_sample_list_sha256": {r: paths.sha256_ids(list(val_base.sample_ids))
                                       for r, val_base in val_bases.items()},
            "val_sample_counts": {r: len(val_base) for r, val_base in val_bases.items()},
            "caps": caps, "code_sha256": paths.code_identity(),
            "transform_key": transform.key,
        }
        _seed(seed)
        model = cfg_mod.build_model(model_name, resolved).to(device)
        n_params = cfg_mod.parameter_count(model)
        opt = torch.optim.Adam(model.parameters(), lr=float(resolved["lr"]),
                               weight_decay=float(tr["weight_decay"]))
        ckpt_dir = run_dir / "checkpoints"
        t_path = ckpt_dir / "transform.npz"
        meta_path = ckpt_dir / "transform_meta.json"
        log_path = run_dir / "train_log.csv"
        header = ["epoch", "train_loss", "val_design", "val_load", "val_joint",
                  "val_selection", "best_val", "improved", "no_improve", "grad_norm"]
        start_epoch = 0; best_val = math.inf; best_epoch = -1; no_improve = 0
        resumed = None
        manifest_path = run_dir / "run_manifest.json"
        gen_root = run_dir / "recovery"
        gen_root.mkdir(exist_ok=True)
        log_rows = []
        if args.resume:
            if not manifest_path.is_file():
                raise RuntimeError("resume requires existing manifest")
            resume_path = Path(args.resume).resolve()
            expected_last = (ckpt_dir / "last.pt").resolve()
            if resume_path != expected_last:
                raise RuntimeError(f"resume must be {expected_last}")
            prev = paths.read_json(manifest_path)
            if prev.get("status") == "COMPLETE":
                raise RuntimeError("completed DeepONet run cannot be resumed")
            if prev.get("identity") != identity:
                raise RuntimeError("resume manifest identity mismatch")
            rec = prev.get("recovery")
            if not rec or not rec.get("gen"):
                raise RuntimeError("resume manifest lacks committed recovery generation")
            gen_dir = (run_dir / rec["gen"]).resolve()
            if gen_root.resolve() not in gen_dir.parents:
                raise RuntimeError("resume generation outside recovery root")
            gen_last, gen_best, gen_log = (gen_dir / "last.pt", gen_dir / "best.pt",
                                          gen_dir / "train_log.csv")
            for f in (gen_last, gen_best, gen_log):
                if not f.is_file():
                    raise RuntimeError(f"resume generation missing {f.name}")
            if paths.sha256_file(gen_log) != rec.get("log_sha256") or \
                    paths.sha256_file(gen_last) != rec.get("last_sha256") or \
                    paths.sha256_file(gen_best) != rec.get("best_sha256"):
                raise RuntimeError("resume generation hash mismatch")
            if prev.get("train_log_sha256") != rec.get("log_sha256") or \
                    (prev.get("checkpoint_sha256") or {}).get("last") != rec.get("last_sha256") or \
                    (prev.get("checkpoint_sha256") or {}).get("best") != rec.get("best_sha256"):
                raise RuntimeError("resume manifest/generation binding mismatch")
            ck = torch.load(gen_last, map_location="cpu", weights_only=False)
            if ck.get("identity") != identity:
                raise RuntimeError("resume checkpoint identity mismatch")
            if not isinstance(ck.get("model_state"), dict) or not ck["model_state"]:
                raise RuntimeError("resume checkpoint model_state missing")
            if "optimizer_state" not in ck or "rng" not in ck:
                raise RuntimeError("resume checkpoint optimizer/RNG missing")
            next_epoch = int(ck.get("next_epoch", -1))
            if int(ck.get("epoch", -2)) != next_epoch - 1 or next_epoch != int(rec.get("epoch", -1)) + 1:
                raise RuntimeError("resume checkpoint/generation epoch mismatch")
            best_ck_epoch = int(ck.get("best_epoch", -1))
            if best_ck_epoch != int(rec.get("best_epoch", -2)):
                raise RuntimeError("resume best_epoch mismatch")
            if best_ck_epoch >= 0:
                best_ck = torch.load(gen_best, map_location="cpu", weights_only=False)
                if best_ck.get("identity") != identity or not isinstance(best_ck.get("model_state"), dict):
                    raise RuntimeError("resume best checkpoint identity mismatch")
                if abs(float(best_ck.get("best_val", float("nan"))) - float(ck.get("best_val", float("nan")))) > 1e-12:
                    raise RuntimeError("resume best_val mismatch")
            import csv
            with gen_log.open(encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header_row = next(reader);
                if header_row != header:
                    raise RuntimeError("resume train_log header mismatch")
                raw_rows = list(reader)
            if len(raw_rows) != next_epoch or [int(r[0]) for r in raw_rows] != list(range(next_epoch)):
                raise RuntimeError("resume train_log epoch continuity mismatch")
            log_rows = raw_rows
            if next_epoch > int(tr["epochs"]):
                raise RuntimeError("resume next_epoch exceeds configured epochs")
            # Restore committed generation into main paths only after validation.
            _copy_atomic(gen_last, ckpt_dir / "last.pt")
            _copy_atomic(gen_best, ckpt_dir / "best.pt")
            _copy_atomic(gen_log, log_path)
            model.load_state_dict(ck["model_state"]); model.to(device)
            opt.load_state_dict(ck["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(device)
            start_epoch = next_epoch
            best_val = float(ck.get("best_val", math.inf))
            best_epoch = best_ck_epoch
            no_improve = int(ck.get("no_improve", 0))
            _restore_rng(ck.get("rng"))
            resumed = {"from": str(args.resume), "next_epoch": start_epoch,
                       "best_val": best_val, "best_epoch": best_epoch,
                       "recovery_gen": rec["gen"]}
            manifest = prev
            manifest["status"] = "RUNNING"
            manifest["resumed"] = resumed
        elif manifest_path.is_file():
            raise RuntimeError("run already exists and is not resumed")
        else:
            manifest = {
                "schema": "r2-round2-deeponet-run-manifest-v1", "status": "RUNNING",
                "identity": identity, "resolved_config": resolved,
                "n_params": n_params, "transform_meta": transform.meta,
                "device_info": {"device": str(device), "torch": torch.__version__,
                                "cuda": torch.cuda.is_available()},
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "resumed": resumed,
            }
        paths.write_json_atomic(manifest_path, manifest)
        started = True
        t_save = transform.save(t_path)
        paths.write_json_atomic(meta_path, transform.meta)
        if not log_path.is_file():
            _write_csv_atomic(log_path, header, [])
        log_rows = log_rows or []
        bs = int(tr["batch_size"]); vbs = int(tr["val_batch_size"])
        max_b = tr.get("max_train_batches_per_epoch")
        completed = start_epoch
        already_stopped = bool(args.resume and no_improve >= int(tr["early_stopping_patience"]))
        for epoch in (range(start_epoch, int(tr["epochs"])) if not already_stopped else []):
            model.train()
            rng = np.random.default_rng((seed * 100003 + epoch) % (2 ** 32))
            order = rng.permutation(len(train_ids)).tolist()
            loss_sum = 0.0; nb = 0; gnorm = 0.0
            for st in range(0, len(order), bs):
                if max_b is not None and nb >= int(max_b):
                    break
                chunk = [train_ids[i] for i in order[st:st + bs]]
                batch = data_mod.R2Data.batch(train_ds, chunk, device=device)[0]
                pd, pf = model(batch)
                loss = ((pd - batch["mesh_node"].y_disp) ** 2).mean() + \
                       ((pf - batch["beam_element"].y_force) ** 2).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                opt.zero_grad(set_to_none=True); loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads):
                    raise RuntimeError("non-finite/missing gradient")
                gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                             float(tr.get("grad_clip", 5.0))))
                opt.step(); loss_sum += float(loss.detach()); nb += 1
            val_out = data_mod.evaluate_slices(data, model, val_bundles, device,
                                               batch_size=vbs,
                                               max_samples=caps["max_val_samples"],
                                               collect_rows=False)
            sel = data_mod.selection_from_slices(val_out)
            improved = sel < best_val
            if improved:
                best_val = sel; best_epoch = epoch; no_improve = 0
            else:
                no_improve += 1
            gen_dir = gen_root / f"epoch_{epoch:04d}"
            gen_dir.mkdir(parents=True, exist_ok=True)
            if improved:
                _atomic_torch_save({"model_state": model.state_dict(), "identity": identity,
                                    "epoch": epoch, "best_val": best_val,
                                    "slice_selection": {r: float(val_out[r]["selection_metric"])
                                                        for r in val_out}},
                                   gen_dir / "best.pt")
            else:
                _copy_atomic(ckpt_dir / "best.pt", gen_dir / "best.pt")
            _atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                                "identity": identity, "epoch": epoch, "next_epoch": epoch + 1,
                                "best_val": best_val, "best_epoch": best_epoch,
                                "no_improve": no_improve, "rng": _capture_rng()},
                               gen_dir / "last.pt")
            row = [epoch, loss_sum / max(nb, 1),
                   val_out["val_design"]["selection_metric"],
                   val_out["val_load"]["selection_metric"],
                   val_out["val_joint"]["selection_metric"],
                   sel, best_val, int(improved), no_improve, gnorm]
            log_rows = log_rows + [row]
            _write_csv_atomic(gen_dir / "train_log.csv", header, log_rows)
            # Main paths are convenience views; the manifest pointer commits this generation.
            _copy_atomic(gen_dir / "last.pt", ckpt_dir / "last.pt")
            _copy_atomic(gen_dir / "best.pt", ckpt_dir / "best.pt")
            _copy_atomic(gen_dir / "train_log.csv", log_path)
            rec = {"gen": gen_dir.relative_to(run_dir).as_posix(), "epoch": epoch,
                   "log_sha256": paths.sha256_file(gen_dir / "train_log.csv"),
                   "log_bytes": (gen_dir / "train_log.csv").stat().st_size,
                   "last_sha256": paths.sha256_file(gen_dir / "last.pt"),
                   "best_sha256": paths.sha256_file(gen_dir / "best.pt"),
                   "best_epoch": best_epoch, "best_val": best_val,
                   "no_improve": no_improve}
            manifest.update({
                "status": "RUNNING", "epochs_completed": epoch + 1,
                "next_epoch": epoch + 1, "best_epoch": best_epoch, "best_val": best_val,
                "no_improve": no_improve, "train_log_sha256": rec["log_sha256"],
                "checkpoint_sha256": {"best": rec["best_sha256"],
                                      "last": rec["last_sha256"],
                                      "transform": t_save["sha256"]},
                "recovery": rec,
            })
            paths.write_json_atomic(manifest_path, manifest)
            for old_gen in sorted(gen_root.glob("epoch_*")):
                try:
                    ep = int(old_gen.name.split("_")[1])
                except Exception:
                    continue
                if ep < epoch - 1:
                    import shutil as _sh
                    _sh.rmtree(old_gen, ignore_errors=True)
            completed = epoch + 1
            if no_improve >= int(tr["early_stopping_patience"]):
                break
        ck_best = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck_best["model_state"]); model.to(device); model.eval()
        ev = data_mod.evaluate_slices(data, model, val_bundles, device, batch_size=vbs,
                                      max_samples=caps["max_val_samples"], collect_rows=True)
        selection = data_mod.selection_from_slices(ev)
        data_mod.export_slice_evidence(run_dir / "val_errors.npz", ev)
        rec = data_mod.recompute_selection_from_evidence(run_dir / "val_errors.npz", data.train_std())
        recompute_diff = abs(float(rec["selection"]) - selection)
        m2 = cfg_mod.build_model(model_name, resolved).to(device)
        m2.load_state_dict(torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=False)["model_state"])
        m2.eval()
        cb = data_mod.R2Data.batch(val_ds["val_design"], [0], device=device)[0]
        with torch.no_grad():
            p1 = model(cb); p2 = m2(cb)
        reload_ok = bool(torch.allclose(p1[0], p2[0], rtol=1e-6, atol=1e-8)
                         and torch.allclose(p1[1], p2[1], rtol=1e-6, atol=1e-8))
        metrics = {
            "schema": "r2-round2-deeponet-val-metrics-v1",
            "selection_metric": selection,
            "slice_selection": {r: float(s["selection_metric"]) for r, s in ev.items()},
            "slices": {r: {"n_samples": s["n_samples"], "metrics": s["metrics"]}
                       for r, s in ev.items()},
            "recomputed_from_sums": rec, "recompute_abs_diff": recompute_diff,
            "component_meta": data.component_meta(), "reload_ok": reload_ok,
            "best_epoch": int(ck_best["epoch"]), "n_params": n_params,
            "transform": {"key": transform.key, "sha256": t_save["sha256"]},
        }
        paths.write_json_atomic(run_dir / "val_metrics.json", metrics)
        status = "COMPLETE" if (reload_ok and recompute_diff < 1e-9 and math.isfinite(selection)) else "FAILED_ACCEPTANCE"
        manifest.update({
            "status": status, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_selection": selection, "slice_selection": metrics["slice_selection"],
            "best_epoch": int(ck_best["epoch"]), "epochs_completed": int(completed),
            "resumed": resumed, "recompute_abs_diff": recompute_diff,
            "reload_ok": reload_ok,
            "checkpoint_sha256": {"best": paths.sha256_file(ckpt_dir / "best.pt"),
                                  "last": paths.sha256_file(ckpt_dir / "last.pt"),
                                  "transform": t_save["sha256"]},
            "transform_meta_sha256": paths.sha256_file(ckpt_dir / "transform_meta.json"),
            "train_log_sha256": paths.sha256_file(log_path),
            "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
            "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
        })
        paths.write_json_atomic(run_dir / "run_manifest.json", manifest)
        return manifest
    except Exception as exc:  # noqa: BLE001
        if started:
            try:
                cur = paths.read_json(run_dir / "run_manifest.json")
            except Exception:
                cur = {"schema": "r2-round2-deeponet-run-manifest-v1"}
            cur.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()})
            paths.write_json_atomic(run_dir / "run_manifest.json", cur)
        raise
    finally:
        locking.release_lock(lock)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--task-file")
    ap.add_argument("--model", default="deeponet")
    ap.add_argument("--config-id", choices=cfg_mod.CONFIG_IDS)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--out-root", default="outputs/r2_round2")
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
    if not args.task_file and args.config_id is None:
        ap.error("--config-id required without --task-file")
    try:
        m = _train(args)
        print(json.dumps({"status": m["status"], "run_dir": m["identity"]["run_dir"],
                          "eval_selection": m.get("eval_selection"),
                          "best_epoch": m.get("best_epoch")}, ensure_ascii=False))
        return 0 if m["status"] == "COMPLETE" else 2
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
