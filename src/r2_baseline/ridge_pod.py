"""Deterministic Ridge+POD baseline on T3 R2 (CPU, train-only bases).

Inputs
  * full-field nodal load vector (4770 x 6) projected on a train-fitted POD;
  * fixed-template design descriptor (beam_raw + plate_raw) projected on a
    train-fitted design POD;
  * feature standardization fitted on train.

Outputs
  * separate displacement (4770 x 6) and force (3477 x 12) POD bases fitted on
    normalized train labels, then ridge regression to the POD coefficients.

No D x D matrix is formed: only economy/randomized SVD and small ridge systems.
"""
from __future__ import annotations

import os

# Keep BLAS/OpenMP single-threaded for a reproducible CPU run.  Must be set
# before numpy/scipy import.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import pickle
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import config as cfg_mod
from . import data as data_mod
from . import paths

EPS = 1e-12


def _peak_rss_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024, 1)
    except Exception:
        return None


def _randomized_svd(matrix: np.ndarray, rank: int, seed: int, n_iter: int,
                    n_oversamples: int):
    from sklearn.utils.extmath import randomized_svd
    matrix = np.asarray(matrix, dtype=np.float32)
    rank = int(min(rank, min(matrix.shape) - 1))
    if rank <= 0:
        raise ValueError("rank must be positive and matrix must have >1 row/column")
    u, s, vt = randomized_svd(matrix, n_components=rank, n_iter=int(n_iter),
                              n_oversamples=int(n_oversamples),
                              random_state=int(seed))
    return u.astype(np.float64), s.astype(np.float64), vt.astype(np.float64)


def _design_vector(design_arrays: dict, i: int) -> np.ndarray:
    return np.concatenate([
        np.asarray(design_arrays["beam_raw"][i], dtype=np.float64).reshape(-1),
        np.asarray(design_arrays["plate_raw"][i], dtype=np.float64).reshape(-1),
    ])


def _load_transform(stats: dict) -> tuple[np.ndarray, np.ndarray, list]:
    cols = stats["columns"]["node_x"][3:9]
    means = np.asarray([float(c["mean"]) for c in cols], dtype=np.float64)
    scales = np.asarray([float(c["scale"]) for c in cols], dtype=np.float64)
    kinds = [str(c["kind"]) for c in cols]
    return means, scales, kinds


def _apply_load_transform(loads: np.ndarray, means, scales, kinds) -> np.ndarray:
    out = np.asarray(loads, dtype=np.float64).copy()
    for j, kind in enumerate(kinds):
        if kind == "zscore":
            out[:, j] = (out[:, j] - means[j]) / scales[j]
        elif kind == "zero_preserve_rms":
            out[:, j] = out[:, j] / scales[j]
    return out


class PodFeatures:
    """Train-only design/load POD feature map, reusable across configs."""

    def __init__(self, data: data_mod.R2Data, train_ids: List[int],
                 load_rank: int, design_rank: int, svd_cfg: dict):
        self.data = data
        self.train_ids = list(train_ids)
        self.load_rank = int(load_rank)
        self.design_rank = int(design_rank)
        self.svd_cfg = dict(svd_cfg)
        ds = data.train().dataset
        self.ds = ds
        self.design_ids = sorted({str(ds.rows[i]["design_id"]) for i in train_ids})
        self._load_code_cache = {}
        self._load_transform = _load_transform(data.stats)
        self._build()

    def _build(self) -> None:
        t0 = time.time()
        d = self.data.train().dataset.design_arrays
        Xd = np.stack([_design_vector(d, self.data.train().dataset.design_index[did])
                       for did in self.design_ids], axis=0).astype(np.float32)
        self.design_mean = Xd.mean(axis=0, dtype=np.float64)
        _, _, self.design_vt = _randomized_svd(
            Xd - self.design_mean.astype(np.float32), self.design_rank,
            self.svd_cfg["random_state"], self.svd_cfg["n_iter"],
            self.svd_cfg["n_oversamples"])
        self.design_code_mean = np.zeros(self.design_vt.shape[0], dtype=np.float64)
        self.design_code_scale = np.ones(self.design_vt.shape[0], dtype=np.float64)
        del Xd
        # Project each fixed-template design once; this is only 68 x 69,861.
        self._design_code_cache = {}
        for did in self.ds.design_ids:
            self._design_code_cache[str(did)] = (
                _design_vector(d, self.ds.design_index[str(did)]) - self.design_mean
            ) @ self.design_vt.T
        design_codes = np.stack([
            self._design_code_cache[str(self.ds.rows[int(i)]["design_id"])]
            for i in self.train_ids], axis=0)

        means, scales, kinds = self._load_transform
        n = len(self.train_ids)
        D = int(self.ds.n_nodes * 6)
        Xl = np.empty((n, D), dtype=np.float32)
        for k, i in enumerate(self.train_ids):
            row = self.ds.rows[int(i)]
            fid = row["field_id"]
            fi = self.ds.field_index[fid]
            loads = _apply_load_transform(self.ds.field_loads[fi], means, scales, kinds)
            Xl[k] = loads.reshape(-1).astype(np.float32)
        self.load_mean = Xl.mean(axis=0, dtype=np.float64)
        _, _, self.load_vt = _randomized_svd(
            Xl - self.load_mean.astype(np.float32), self.load_rank,
            self.svd_cfg["random_state"], self.svd_cfg["n_iter"],
            self.svd_cfg["n_oversamples"])
        load_codes = (Xl.astype(np.float64) - self.load_mean) @ self.load_vt.T
        del Xl
        self.feature_mean = np.concatenate([design_codes.mean(axis=0),
                                             load_codes.mean(axis=0)])
        raw_scale = np.concatenate([design_codes.std(axis=0, ddof=0),
                                    load_codes.std(axis=0, ddof=0)])
        self.feature_scale = np.where(raw_scale > EPS, raw_scale, 1.0)
        self.build_sec = time.time() - t0
        self.peak_rss_mb = _peak_rss_mb()

    def design_code(self, design_id: str) -> np.ndarray:
        if design_id not in self._design_code_cache:
            d = self.data.train().dataset.design_arrays
            i = self.ds.design_index[design_id]
            self._design_code_cache[design_id] = (
                _design_vector(d, i) - self.design_mean) @ self.design_vt.T
        return self._design_code_cache[design_id]

    def load_code(self, field_id: str) -> np.ndarray:
        if field_id not in self._load_code_cache:
            fi = self.ds.field_index[field_id]
            means, scales, kinds = self._load_transform
            x = _apply_load_transform(self.ds.field_loads[fi], means, scales, kinds).reshape(-1)
            self._load_code_cache[field_id] = (x - self.load_mean) @ self.load_vt.T
        return self._load_code_cache[field_id]

    def features_for(self, ds, indices: List[int]) -> np.ndarray:
        rows = []
        for i in indices:
            row = ds.rows[int(i)]
            rows.append(np.concatenate([self.design_code(row["design_id"]),
                                        self.load_code(row["field_id"])]))
        x = np.stack(rows, axis=0).astype(np.float64)
        return (x - self.feature_mean) / self.feature_scale


def _collect_label_matrix(ds, indices: List[int], task: str) -> np.ndarray:
    dim = ds.n_nodes * 6 if task == "disp" else ds.n_beams * 12
    out = np.empty((len(indices), dim), dtype=np.float32)
    for k, i in enumerate(indices):
        g = ds[int(i)]
        y = g["mesh_node"].y_disp if task == "disp" else g["beam_element"].y_force
        out[k] = y.numpy().reshape(-1).astype(np.float32)
    return out


def _task_shape(data: data_mod.R2Data, task: str) -> tuple[int, int]:
    if task == "disp":
        return data.train().dataset.n_nodes, 6
    return data.train().dataset.n_beams, 12


class PodBasis:
    def __init__(self, task: str, Y: np.ndarray, max_rank: int, svd_cfg: dict):
        self.task = task
        self.mean = Y.mean(axis=0, dtype=np.float64).astype(np.float32)
        _, s, vt = _randomized_svd(Y - self.mean, max_rank,
                                   svd_cfg["random_state"], svd_cfg["n_iter"],
                                   svd_cfg["n_oversamples"])
        self.singular = s
        self.vt = vt
        self.max_rank = int(vt.shape[0])
        self.actual_rank = int(np.sum(s > 1e-10 * max(float(s[0]), EPS)))
        self.Y_mean_norm = float(np.linalg.norm(Y.astype(np.float64) - self.mean))

    def coefficients(self, Y: np.ndarray, rank: int) -> np.ndarray:
        return (Y.astype(np.float64) - self.mean) @ self.vt[:rank].T

    def reconstruct(self, coeff: np.ndarray, rank: int) -> np.ndarray:
        return self.mean + coeff @ self.vt[:rank]

    def reconstruction_error(self, Y: np.ndarray, rank: int) -> dict:
        coeff = self.coefficients(Y, rank)
        rec = self.reconstruct(coeff, rank)
        resid = Y.astype(np.float64) - rec
        rel = float(np.linalg.norm(resid) / max(self.Y_mean_norm, EPS))
        return {"relative_frobenius": rel,
                "rmse": float(np.sqrt(np.mean(resid ** 2))),
                "n_rows": int(Y.shape[0])}


class RidgeBundlePredictor:
    """Reload a saved Ridge+POD bundle and predict physical fields."""

    def __init__(self, path: Path, data: data_mod.R2Data):
        z = np.load(path, allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.data = data
        self.load_transform = _load_transform(data.stats)
        self.disp_rank = int(self.z["disp_rank"][0])
        self.force_rank = int(self.z["force_rank"][0])

    def _features(self, ds, indices):
        means, scales, kinds = self.load_transform
        rows = []
        for i in indices:
            row = ds.rows[int(i)]
            di = ds.design_index[row["design_id"]]
            xd = _design_vector(ds.design_arrays, di)
            dc = (xd - self.z["design_mean"]) @ self.z["design_vt"].T
            fi = ds.field_index[row["field_id"]]
            xl = _apply_load_transform(ds.field_loads[fi], means, scales, kinds).reshape(-1)
            lc = (xl - self.z["load_mean"]) @ self.z["load_vt"].T
            rows.append(np.concatenate([dc, lc]))
        x = np.stack(rows, axis=0).astype(np.float64)
        return (x - self.z["feature_mean"]) / self.z["feature_scale"]

    def predict(self, ds, indices):
        x = self._features(ds, indices)
        cd = x @ self.z["disp_coef"].T + self.z["disp_intercept"]
        cf = x @ self.z["force_coef"].T + self.z["force_intercept"]
        yd = self.z["disp_mean"] + cd @ self.z["disp_vt"][:self.disp_rank]
        yf = self.z["force_mean"] + cf @ self.z["force_vt"][:self.force_rank]
        return (self.data.inverse_disp_np(yd.reshape(len(indices), ds.n_nodes, 6)),
                self.data.inverse_force_np(yf.reshape(len(indices), ds.n_beams, 12)))


def _fit_task(data: data_mod.R2Data, ds, train_ids: List[int], features: np.ndarray,
              task: str, max_rank: int, alpha: float, svd_cfg: dict,
              rank: int) -> dict:
    Y = _collect_label_matrix(ds, train_ids, task)
    basis = PodBasis(task, Y, max_rank, svd_cfg)
    rank = int(min(rank, basis.max_rank))
    coeff = basis.coefficients(Y, rank)
    recon = basis.reconstruction_error(Y, rank)
    from sklearn.linear_model import Ridge
    ridge = Ridge(alpha=float(alpha), fit_intercept=True, solver="cholesky",
                  tol=1e-8)
    ridge.fit(features, coeff)
    train_pred = ridge.predict(features)
    pred_rec = basis.reconstruct(train_pred, rank)
    pred_resid = Y.astype(np.float64) - pred_rec
    fit_rel = float(np.linalg.norm(pred_resid) / max(np.linalg.norm(Y.astype(np.float64)), EPS))
    return {"basis": basis, "ridge": ridge, "rank": rank,
            "train_reconstruction": recon,
            "train_fit_relative_frobenius": fit_rel,
            "coeff_shape": list(coeff.shape),
            "Y_shape": list(Y.shape)}


def _predict_task(data: data_mod.R2Data, ds, indices: List[int],
                  features: np.ndarray, fit: dict) -> tuple[np.ndarray, np.ndarray]:
    basis, ridge, rank = fit["basis"], fit["ridge"], fit["rank"]
    coeff = ridge.predict(features)
    y_norm = basis.reconstruct(coeff, rank).reshape(len(indices), *_task_shape(data, fit["basis"].task))
    if fit["basis"].task == "disp":
        y_phys = data.inverse_disp_np(y_norm)
    else:
        y_phys = data.inverse_force_np(y_norm)
    return y_phys, y_norm


def _evaluate_slice(data: data_mod.R2Data, ds, indices: List[int],
                    features: np.ndarray, fits: dict, max_samples: Optional[int]):
    from src.train.three_topology_v2.metrics import MetricsAccumulator
    if max_samples is not None:
        indices = indices[:int(max_samples)]
        features = features[:int(max_samples)]
    pred_disp, _ = _predict_task(data, ds, indices, features, fits["disp"])
    pred_force, _ = _predict_task(data, ds, indices, features, fits["force"])
    tgt_disp_list, tgt_force_list = [], []
    for i in indices:
        g = ds[int(i)]
        tgt_disp_list.append(data.inverse_disp(g["mesh_node"].y_disp).numpy().astype(np.float64))
        tgt_force_list.append(data.inverse_force(g["beam_element"].y_force).numpy().astype(np.float64))
    tgt_disp = np.concatenate(tgt_disp_list, axis=0)
    tgt_force = np.concatenate(tgt_force_list, axis=0)
    pred_disp_flat = pred_disp.reshape(-1, pred_disp.shape[-1])
    pred_force_flat = pred_force.reshape(-1, pred_force.shape[-1])
    acc = MetricsAccumulator()
    n_node = ds.n_nodes
    n_beam = ds.n_beams
    gd = np.repeat(np.arange(len(indices)), n_node)
    gb = np.repeat(np.arange(len(indices)), n_beam)
    acc.update(pred_disp_flat, tgt_disp, gd, np.full(len(gd), 3),
               pred_force_flat, tgt_force, gb, np.full(len(gb), 3))
    std = data.train_std()
    metrics = acc.finalize(std)
    sample_rows = []
    for k, i in enumerate(indices):
        dd = pred_disp[k] - tgt_disp_list[k]
        ff = pred_force[k] - tgt_force_list[k]
        sample_rows.append({
            "sample_id": ds.sample_ids[int(i)],
            "n_nodes": int(n_node), "n_beams": int(n_beam),
            "disp_abs_sum": np.abs(dd).sum(axis=0),
            "disp_sq_sum": (dd ** 2).sum(axis=0),
            "force_abs_sum": np.abs(ff).sum(axis=0),
            "force_sq_sum": (ff ** 2).sum(axis=0),
        })
    return {"selection_metric": metrics["selection_metric"], "metrics": metrics,
            "sample_rows": sample_rows, "n_samples": len(indices)}


def run_one(master, resolved, out_root: Path, *, run_dir: Optional[Path] = None,
            smoke: bool = False, max_train_samples: int = None,
            max_val_samples: int = None, rank_override: int = None,
            load_rank_override: int = None, design_rank_override: int = None,
            processed_root=paths.PROCESSED):
    data = data_mod.R2Data(processed_root, verify_release=True)
    data.verify_stats_against_splits()
    for role in ("train", "val_design", "val_load", "val_joint"):
        data.verify_split_ownership(role)
    train_ds = data.train().dataset
    val_bundles = data.val_slices()
    train_ids = list(range(len(train_ds)))
    if max_train_samples:
        train_ids = train_ids[:int(max_train_samples)]
    if not smoke:
        if any(x is not None for x in (max_train_samples, max_val_samples,
                                       rank_override, load_rank_override,
                                       design_rank_override)):
            raise RuntimeError("formal Ridge+POD refuses sample caps and rank overrides")
        train_sample_ids = [train_ds.sample_ids[i] for i in train_ids]
        if len(train_sample_ids) != paths.ROLE_COUNTS["train"]:
            raise RuntimeError("formal Ridge+POD train count is not 4655")
        if paths.sha256_ids(train_sample_ids) != paths.EXPECTED["train_sample_list_sha256"]:
            raise RuntimeError("formal Ridge+POD train sample-ID hash mismatch")
        for role, expected in (("val_design", 475), ("val_load", 637), ("val_joint", 65)):
            if len(val_bundles[role].dataset) != expected:
                raise RuntimeError(f"formal Ridge+POD {role} count mismatch")
    if run_dir is None:
        tag = (f"ridge_pod_{resolved['config_id']}" if smoke
               else f"r2_search_ridge_pod_{resolved['config_id']}")
        run_dir = out_root / ("smoke" if smoke else "runs") / tag
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"run directory already exists: {run_dir}")
    load_rank = int(load_rank_override or resolved["input"]["load_pod_rank"])
    design_rank = int(design_rank_override or resolved["input"]["design_pod_rank"])
    max_rank = int(rank_override or resolved["rank"])
    features_builder = PodFeatures(data, train_ids, load_rank, design_rank,
                                   resolved["randomized_svd"])
    Xtr = features_builder.features_for(train_ds, train_ids)
    fits = {
        "disp": _fit_task(data, train_ds, train_ids, Xtr, "disp", max_rank,
                          resolved["alpha"], resolved["randomized_svd"],
                          rank_override or resolved["rank"]),
        "force": _fit_task(data, train_ds, train_ids, Xtr, "force", max_rank,
                           resolved["alpha"], resolved["randomized_svd"],
                           rank_override or resolved["rank"]),
    }
    slices = {}
    for role, bundle in val_bundles.items():
        ds = bundle.dataset
        idx = list(range(len(ds)))
        Xv = features_builder.features_for(ds, idx)
        slices[role] = _evaluate_slice(data, ds, idx, Xv, fits, max_val_samples)
    selection = float(np.mean([s["selection_metric"] for s in slices.values()]))

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    bundle_path = run_dir / "checkpoints/ridge_pod.npz"
    np.savez_compressed(
        bundle_path,
        load_mean=features_builder.load_mean,
        load_vt=features_builder.load_vt,
        design_mean=features_builder.design_mean,
        design_vt=features_builder.design_vt,
        feature_mean=features_builder.feature_mean,
        feature_scale=features_builder.feature_scale,
        disp_mean=fits["disp"]["basis"].mean,
        disp_vt=fits["disp"]["basis"].vt,
        force_mean=fits["force"]["basis"].mean,
        force_vt=fits["force"]["basis"].vt,
        disp_coef=fits["disp"]["ridge"].coef_,
        disp_intercept=fits["disp"]["ridge"].intercept_,
        force_coef=fits["force"]["ridge"].coef_,
        force_intercept=fits["force"]["ridge"].intercept_,
        disp_rank=np.asarray([fits["disp"]["rank"]]),
        force_rank=np.asarray([fits["force"]["rank"]]),
    )
    # Reload and compare on a small fixed batch.
    reload_ok = False
    try:
        z = np.load(bundle_path, allow_pickle=False)
        check = features_builder.features_for(val_bundles["val_design"].dataset, [0])
        c_disp = check @ z["disp_coef"].T + z["disp_intercept"]
        c_force = check @ z["force_coef"].T + z["force_intercept"]
        y_disp = z["disp_mean"] + c_disp @ z["disp_vt"][:int(z["disp_rank"][0])]
        y_force = z["force_mean"] + c_force @ z["force_vt"][:int(z["force_rank"][0])]
        # in-memory prediction for the same sample
        ref_disp = fits["disp"]["basis"].reconstruct(
            fits["disp"]["ridge"].predict(check), fits["disp"]["rank"])
        ref_force = fits["force"]["basis"].reconstruct(
            fits["force"]["ridge"].predict(check), fits["force"]["rank"])
        reload_ok = bool(np.allclose(y_disp, ref_disp, rtol=1e-8, atol=1e-10)
                         and np.allclose(y_force, ref_force, rtol=1e-8, atol=1e-10))
    except Exception as exc:
        reload_ok = False
        reload_error = f"{type(exc).__name__}: {exc}"

    data_mod.export_slice_evidence(run_dir / "val_errors.npz", slices)
    recomputed = data_mod.recompute_selection_from_evidence(run_dir / "val_errors.npz",
                                                            data.train_std())
    expected_counts = {"val_design": 475, "val_load": 637, "val_joint": 65}
    slice_counts_ok = (not smoke and
                       all(slices[r]["n_samples"] == expected_counts[r] for r in expected_counts))
    finite_metrics = all(np.isfinite(float(s["selection_metric"])) for s in slices.values())
    recompute_ok = abs(float(recomputed["selection"]) - selection) < 1e-9
    reload_error = None
    metrics = {
        "schema": "r2-ridge-pod-val-metrics-v1",
        "selection_metric": selection,
        "slice_selection": {r: float(s["selection_metric"]) for r, s in slices.items()},
        "slices": {r: {"n_samples": s["n_samples"], "metrics": s["metrics"]}
                   for r, s in slices.items()},
        "recomputed_from_sums": recomputed,
        "recompute_abs_diff": abs(float(recomputed["selection"]) - selection),
        "component_meta": data.component_meta(),
        "reconstruction": {
            "disp": fits["disp"]["train_reconstruction"],
            "force": fits["force"]["train_reconstruction"],
            "disp_train_fit_relative_frobenius": fits["disp"]["train_fit_relative_frobenius"],
            "force_train_fit_relative_frobenius": fits["force"]["train_fit_relative_frobenius"],
            "disp_rank": fits["disp"]["rank"], "force_rank": fits["force"]["rank"],
            "disp_actual_rank": fits["disp"]["basis"].actual_rank,
            "force_actual_rank": fits["force"]["basis"].actual_rank,
            "disp_singular_first": float(fits["disp"]["basis"].singular[0]),
            "force_singular_first": float(fits["force"]["basis"].singular[0]),
            "requested_rank": int(rank_override or resolved["rank"]),
            "requested_load_rank": int(load_rank),
            "requested_design_rank": int(design_rank),
        },
    }
    manifest = {
        "schema": "r2-ridge-pod-run-manifest-v1",
        "status": ("COMPLETE" if (reload_ok and finite_metrics and recompute_ok
                                  and (smoke or slice_counts_ok))
                   else "FAILED_ACCEPTANCE"),
        "identity": {
            "mode": "smoke" if smoke else "formal",
            "task_id": (f"ridge_pod_{resolved['config_id']}" if smoke
                        else f"r2_search_ridge_pod_{resolved['config_id']}"),
            "model": "ridge_pod",
            "config_id": resolved["config_id"],
            "config_sha256": cfg_mod.config_hash(resolved),
            "deterministic": True,
            "seed": 20261117,
            "seed_record": 20261117,
            "seeds_declared": [20261117, 20261118, 20261119],
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "train_sample_list_sha256": paths.sha256_ids(
                [train_ds.sample_ids[i] for i in train_ids]),
            "train_sample_count": len(train_ids),
            "val_sample_list_sha256": {r: paths.sha256_ids([b.dataset.sample_ids[i]
                                       for i in range(len(b.dataset))])
                                       for r, b in val_bundles.items()},
            "val_sample_counts": {r: len(b.dataset) for r, b in val_bundles.items()},
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
            "load_rank": load_rank, "design_rank": design_rank,
            "rank": int(rank_override or resolved["rank"]),
            "alpha": float(resolved["alpha"]),
            "max_train_samples": max_train_samples,
            "max_val_samples": max_val_samples,
            "run_dir": run_dir.as_posix(),
            "code_sha256": paths.code_identity(),
        },
        "resolved_config": resolved,
        "n_train_graphs": len(train_ids),
        "n_val_graphs": {r: len(b.dataset) for r, b in val_bundles.items()},
        "feature_dim": int(Xtr.shape[1]),
        "n_features": {
            "load_pod": int(features_builder.load_vt.shape[0]),
            "design_pod": int(features_builder.design_vt.shape[0]),
            "total": int(Xtr.shape[1]),
        },
        "timing": {"feature_build_sec": features_builder.build_sec},
        "peak_rss_mb": _peak_rss_mb(),
        "reload_ok": reload_ok,
        "reload_error": reload_error,
        "slice_counts_ok": slice_counts_ok,
        "finite_metrics": finite_metrics,
        "recompute_ok": recompute_ok,
        "requested_rank": int(rank_override or resolved["rank"]),
        "selection_metric": selection,
        "slice_selection": metrics["slice_selection"],
        "recompute_abs_diff": metrics["recompute_abs_diff"],
        "checkpoint_sha256": paths.sha256_file(bundle_path),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(run_dir / "val_metrics.json", metrics)
    paths.write_json_atomic(run_dir / "run_manifest.json", manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--config-id", choices=cfg_mod.CONFIG_IDS)
    ap.add_argument("--all-configs", action="store_true")
    ap.add_argument("--out-root", default="outputs/r2_baseline")
    ap.add_argument("--run-dir")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    ap.add_argument("--rank-override", type=int)
    ap.add_argument("--load-rank-override", type=int)
    ap.add_argument("--design-rank-override", type=int)
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    args = ap.parse_args(argv)
    if not args.all_configs and not args.config_id:
        ap.error("--config-id or --all-configs is required")
    if args.run_dir and args.all_configs:
        ap.error("--run-dir is only valid with one config")
    if not args.smoke and any(x is not None for x in
                              (args.max_train_samples, args.max_val_samples,
                               args.rank_override, args.load_rank_override,
                               args.design_rank_override)):
        ap.error("formal Ridge+POD refuses --max-*-samples and rank overrides; use --smoke")
    master = cfg_mod.load_master(args.config)
    ids = cfg_mod.CONFIG_IDS if args.all_configs else (args.config_id,)
    results = []
    for cid in ids:
        resolved = cfg_mod.resolve_ridge(master, cid)
        try:
            manifest = run_one(
                master, resolved, Path(args.out_root),
                run_dir=Path(args.run_dir) if args.run_dir else None,
                smoke=args.smoke, max_train_samples=args.max_train_samples,
                max_val_samples=args.max_val_samples,
                rank_override=args.rank_override,
                load_rank_override=args.load_rank_override,
                design_rank_override=args.design_rank_override,
                processed_root=args.processed_root)
            results.append({"config_id": cid, "status": manifest["status"],
                            "run_dir": manifest["identity"].get("run_dir", ""),
                            "selection_metric": manifest.get("selection_metric")})
            print(json.dumps(results[-1], ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            results.append({"config_id": cid, "status": "FAILED",
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc()})
            print(json.dumps(results[-1], ensure_ascii=False))
    return 0 if all(r["status"] == "COMPLETE" for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
