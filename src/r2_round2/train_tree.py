"""Train one round-2 tree+POD task (ExtraTrees / XGBoost / HistGB)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np

from . import config as cfg_mod
from . import evaluate as eval_mod
from . import paths
from . import pod as pod_mod
from . import trees
from src.r2_baseline import data as data_mod


def _atomic_pickle(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def _load_task(path: Path) -> dict:
    t = paths.read_json(path)
    for k in ("task_id", "model", "config_id", "seed", "config_sha256"):
        if k not in t:
            raise RuntimeError(f"task missing {k}")
    return t


def _identity(*, mode, task, resolved, seed, train_ds, train_ids, val_bundles,
              caps, transform, run_dir):
    return {
        "schema": "r2-round2-tree-run-identity-v1",
        "mode": mode,
        "task_id": (task or {}).get("task_id"),
        "stage": (task or {}).get("stage"),
        "model": resolved["model"],
        "config_id": resolved["config_id"],
        "config_sha256": cfg_mod.config_hash(resolved),
        "seed": int(seed),
        "run_dir": run_dir.as_posix(),
        "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
        "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        "loader_sha256": paths.EXPECTED["loader_sha256"],
        "train_sample_list_sha256": paths.sha256_ids(
            [train_ds.sample_ids[i] for i in train_ids]),
        "train_sample_count": len(train_ids),
        "val_sample_list_sha256": {r: paths.sha256_ids(list(b.dataset.sample_ids))
                                   for r, b in val_bundles.items()},
        "val_sample_counts": {r: len(b.dataset) for r, b in val_bundles.items()},
        "caps": caps,
        "code_sha256": paths.code_identity(),
        "transform_key": transform.key,
        "deterministic": bool(resolved.get("deterministic", False)),
    }


def _train(args) -> dict:
    master = cfg_mod.load_master(args.config)
    task = _load_task(Path(args.task_file)) if args.task_file else None
    model_name = task["model"] if task else args.model
    cid = task["config_id"] if task else args.config_id
    if model_name not in cfg_mod.TREE_MODELS:
        raise RuntimeError(f"train_tree does not accept {model_name}")
    resolved = cfg_mod.resolve(master, model_name, cid)
    c_hash = cfg_mod.config_hash(resolved)
    if task and task["config_sha256"] != c_hash:
        raise RuntimeError("task config hash mismatch")
    if not args.smoke and task is None:
        raise RuntimeError("formal tree run requires --task-file")
    seed = int(task["seed"] if task else args.seed)
    if resolved.get("deterministic") and int(seed) != 20261117:
        raise RuntimeError("HistGB is deterministic; only seed 20261117 is registered")
    if not resolved.get("deterministic") and int(seed) not in (20261117, 20261118, 20261119):
        raise RuntimeError("invalid seed")
    mode = "smoke" if args.smoke else "formal"
    if not args.smoke and any(x is not None for x in
                              (args.max_train_samples, args.max_val_samples,
                               args.smoke_n_estimators, args.epochs)):
        raise RuntimeError("caps/overrides are smoke-only")

    out_root = Path(args.out_root)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    elif task:
        run_dir = out_root / "runs" / task["task_id"]
    else:
        run_dir = out_root / "smoke" / f"{model_name}_{cid}_s{seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    lock = run_dir / ".r2_lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.time()}\n".encode()); os.close(fd)
    except FileExistsError as exc:
        raise RuntimeError(f"run directory is locked: {lock}") from exc
    started = False
    try:
        data = data_mod.R2Data(args.processed_root, verify_release=True)
        data.verify_stats_against_splits()
        for role in ("train", "val_design", "val_load", "val_joint"):
            data.verify_split_ownership(role)
        train_bundle = data.train()
        val_bundles = data.val_slices()
        train_ds = train_bundle.dataset
        train_ids = list(range(len(train_ds)))
        caps = {"max_train_samples": args.max_train_samples if args.smoke else None,
                "max_val_samples": args.max_val_samples if args.smoke else None,
                "smoke_n_estimators": args.smoke_n_estimators if args.smoke else None}
        if caps["max_train_samples"]:
            train_ids = train_ids[:int(caps["max_train_samples"])]
        elif args.smoke:
            train_ids = paths.distributed_smoke_ids(train_ds)
        if mode == "formal":
            if len(train_ids) != 4655 or paths.sha256_ids(
                    [train_ds.sample_ids[i] for i in train_ids]) != paths.EXPECTED["train_sample_list_sha256"]:
                raise RuntimeError("formal train identity mismatch")
            for r, n in (("val_design", 475), ("val_load", 637), ("val_joint", 65)):
                if len(val_bundles[r].dataset) != n:
                    raise RuntimeError(f"formal {r} count mismatch")
        cache_root = (out_root / ("smoke_cache" if args.smoke else "cache")) / "pod_transform"
        transform = pod_mod.PodTransform.fit(
            data, train_ids, cache_root, max_rank=64, load_rank=48,
            design_rank=12, svd_cfg=master["pod"]["randomized_svd"], smoke=args.smoke)
        requested_rank = int(resolved["rank"])
        eff_rank = int(min(requested_rank, transform.disp_vt.shape[0],
                           transform.force_vt.shape[0]))
        if mode == "formal":
            for task_name in ("disp", "force"):
                ar = transform.actual_rank(task_name)
                if ar < requested_rank:
                    raise RuntimeError(f"formal {task_name} actual rank insufficient: {ar} < {requested_rank}")
            if eff_rank != requested_rank:
                raise RuntimeError(f"formal transform rank insufficient: {eff_rank} < {requested_rank}")
        identity = _identity(mode=mode, task=task, resolved=resolved, seed=seed,
                             train_ds=train_ds, train_ids=train_ids,
                             val_bundles=val_bundles, caps=caps,
                             transform=transform, run_dir=run_dir)
        manifest = {
            "schema": "r2-round2-tree-run-manifest-v1", "status": "RUNNING",
            "identity": identity, "resolved_config": resolved,
            "requested_rank": requested_rank, "effective_rank": eff_rank,
            "transform_meta": transform.meta,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        paths.write_json_atomic(run_dir / "run_manifest.json", manifest)
        started = True
        # Persist the frozen transform with this run; reload-only inference.
        t_path = run_dir / "checkpoints/transform.npz"
        t_save = transform.save(t_path)
        paths.write_json_atomic(run_dir / "checkpoints/transform_meta.json", transform.meta)

        X_train = transform.features_for(train_ds, train_ids)
        targets = {task_name: transform.coeff_targets(train_ds, train_ids, task_name, eff_rank)
                   for task_name in ("disp", "force")}
        fit_resolved = dict(resolved)
        if args.smoke and args.smoke_n_estimators is not None:
            fit_resolved["_smoke_n_estimators"] = int(args.smoke_n_estimators)
        fit = trees.fit_models(model_name, fit_resolved, X_train, targets, seed,
                               smoke=args.smoke)
        model_path = run_dir / "checkpoints/tree_model.pkl"
        _atomic_pickle({"fit": fit, "resolved": resolved, "seed": seed,
                        "requested_rank": requested_rank,
                        "effective_rank": eff_rank,
                        "transform_key": transform.key}, model_path)
        model_sha = paths.sha256_file(model_path)

        # Reload transform/model from disk and compare a fixed sample.
        loaded = pickle.loads(model_path.read_bytes())
        reloaded_transform = pod_mod.PodTransform.load(t_path, data, transform.meta)
        check_ids = list(range(min(3, len(val_bundles["val_design"].dataset))))
        Xv = reloaded_transform.features_for(val_bundles["val_design"].dataset, check_ids)
        pred_check = {t: trees.predict_coeff(loaded["fit"], t, Xv) for t in ("disp", "force")}
        ref_check = {t: trees.predict_coeff(fit, t, Xv) for t in ("disp", "force")}
        reload_ok = bool(all(np.allclose(pred_check[t], ref_check[t], rtol=1e-12, atol=1e-12)
                             for t in ("disp", "force")))

        def predictor(ds, indices):
            X = reloaded_transform.features_for(ds, indices)
            cd = trees.predict_coeff(loaded["fit"], "disp", X)
            cf = trees.predict_coeff(loaded["fit"], "force", X)
            return (reloaded_transform.physical_prediction(data, cd, "disp", eff_rank),
                    reloaded_transform.physical_prediction(data, cf, "force", eff_rank))

        slices = eval_mod.evaluate_predictor(
            data, val_bundles, predictor, batch_size=8,
            max_samples=caps["max_val_samples"], collect_rows=True)
        selection = eval_mod.selection_from_slices(slices)
        data_mod.export_slice_evidence(run_dir / "val_errors.npz", slices)
        rec = data_mod.recompute_selection_from_evidence(
            run_dir / "val_errors.npz", data.train_std())
        recompute_diff = abs(float(rec["selection"]) - selection)
        metrics = {
            "schema": "r2-round2-tree-val-metrics-v1",
            "selection_metric": selection,
            "slice_selection": {r: float(s["selection_metric"]) for r, s in slices.items()},
            "slices": {r: {"n_samples": s["n_samples"], "metrics": s["metrics"]}
                       for r, s in slices.items()},
            "recomputed_from_sums": rec,
            "recompute_abs_diff": recompute_diff,
            "component_meta": data.component_meta(),
            "rank": {"requested": requested_rank, "effective": eff_rank},
            "fit_stats": fit["fit_stats"],
            "fit_sec": fit["fit_sec"],
            "reload_ok": reload_ok,
            "transform": {"key": transform.key, "sha256": t_save["sha256"],
                          "meta": transform.meta},
        }
        paths.write_json_atomic(run_dir / "val_metrics.json", metrics)
        status = "COMPLETE" if (reload_ok and recompute_diff < 1e-9
                                and math.isfinite(selection)) else "FAILED_ACCEPTANCE"
        manifest.update({
            "status": status,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_selection": selection,
            "slice_selection": metrics["slice_selection"],
            "recompute_abs_diff": recompute_diff,
            "reload_ok": reload_ok,
            "n_fits": sum(int(fit["fit_stats"][t].get("n_models", 1)) for t in ("disp", "force")),
            "fit_stats": fit["fit_stats"],
            "fit_sec": fit["fit_sec"],
            "requested_rank": requested_rank, "effective_rank": eff_rank,
            "transform_sha256": t_save["sha256"],
            "checkpoint_sha256": {"tree_model": model_sha,
                                  "transform": t_save["sha256"]},
            "transform_meta_sha256": paths.sha256_file(run_dir / "checkpoints/transform_meta.json"),
            "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
            "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
            "model_bytes": model_path.stat().st_size,
            "transform_bytes": t_path.stat().st_size,
        })
        paths.write_json_atomic(run_dir / "run_manifest.json", manifest)
        return manifest
    except Exception as exc:  # noqa: BLE001
        if started:
            try:
                cur = paths.read_json(run_dir / "run_manifest.json")
            except Exception:
                cur = {"schema": "r2-round2-tree-run-manifest-v1"}
            cur.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()})
            paths.write_json_atomic(run_dir / "run_manifest.json", cur)
        raise
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--task-file")
    ap.add_argument("--model", choices=cfg_mod.TREE_MODELS)
    ap.add_argument("--config-id", choices=cfg_mod.CONFIG_IDS)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--out-root", default="outputs/r2_round2")
    ap.add_argument("--run-dir")
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    ap.add_argument("--smoke-n-estimators", type=int)
    ap.add_argument("--epochs", type=int, help="rejected; tree budget is fixed")
    args = ap.parse_args(argv)
    if not args.task_file and (args.model is None or args.config_id is None):
        ap.error("--model and --config-id required without --task-file")
    try:
        m = _train(args)
        print(json.dumps({"status": m["status"],
                          "run_dir": m["identity"]["run_dir"],
                          "eval_selection": m.get("eval_selection"),
                          "effective_rank": m.get("effective_rank")}, ensure_ascii=False))
        return 0 if m["status"] == "COMPLETE" else 2
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
