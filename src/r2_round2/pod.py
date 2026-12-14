"""Shared train-only POD transform and atomic cache for round 2."""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import paths, locking
from src.r2_baseline import data as data_mod
from src.r2_baseline import ridge_pod as r1


def _arrays_digest(arrays):
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.asarray(arrays[k])
        h.update(k.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def _metadata_key(data, train_ids, max_rank, load_rank, design_rank, svd_cfg, smoke=False):
    ds = data.train().dataset
    ids = [ds.sample_ids[int(i)] for i in train_ids]
    return {
        "schema": "r2-round2-pod-transform-key-v1",
        "train_sample_list_sha256": paths.sha256_ids(ids),
        "n_train": len(ids),
        "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
        "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
        "loader_sha256": paths.EXPECTED["loader_sha256"],
        "schema_sha256": paths.sha256_file(paths.PROCESSED / "T3/schema.json"),
        "geometry_sha256": paths.sha256_file(paths.PROCESSED / "T3/shared/T3_geometry.npz"),
        "design_members_sha256": paths.sha256_file(
            paths.PROCESSED / "T3/shared/T3_design_members.npz"),
        "algorithm": "randomized_svd",
        "random_state": int(svd_cfg["random_state"]),
        "n_iter": int(svd_cfg["n_iter"]),
        "n_oversamples": int(svd_cfg["n_oversamples"]),
        "design_rank": int(design_rank),
        "load_rank": int(load_rank),
        "max_output_rank": int(max_rank),
        "implementation_sha256": paths.code_identity_sha(),
        "smoke": bool(smoke),
    }


class PodTransform:
    """Frozen input/output POD transform; only transform after fitting."""

    def __init__(self, data, arrays: Dict[str, np.ndarray], meta: dict):
        self.data = data
        self.ds = data.train().dataset
        self.meta = meta
        self.key = meta["key"]
        self._arrays = arrays
        self.design_mean = arrays["design_mean"]
        self.design_vt = arrays["design_vt"]
        self.load_mean = arrays["load_mean"]
        self.load_vt = arrays["load_vt"]
        self.feature_mean = arrays["feature_mean"]
        self.feature_scale = arrays["feature_scale"]
        self.disp_mean = arrays["disp_mean"]
        self.disp_vt = arrays["disp_vt"]
        self.disp_singular = arrays.get("disp_singular")
        self.force_mean = arrays["force_mean"]
        self.force_vt = arrays["force_vt"]
        self.force_singular = arrays.get("force_singular")
        self.max_output_rank = self.disp_vt.shape[0]
        self._design_cache = {}
        self._load_cache = {}
        self._load_transform = r1._load_transform(data.stats)

    def _verify_arrays(self):
        need = ("design_mean", "design_vt", "load_mean", "load_vt",
                "feature_mean", "feature_scale", "disp_mean", "disp_vt",
                "force_mean", "force_vt")
        for k in need:
            if k not in self._arrays or not np.isfinite(self._arrays[k]).all():
                raise RuntimeError(f"transform array missing/non-finite: {k}")
        if self.design_vt.shape[0] != 12 or self.load_vt.shape[0] != 48:
            raise RuntimeError(f"transform input ranks invalid: {self.design_vt.shape[0]}/{self.load_vt.shape[0]}")
        if self.feature_mean.shape[0] != 60 or self.feature_scale.shape[0] != 60:
            raise RuntimeError("transform feature width invalid")
        if self.design_vt.shape[0] + self.load_vt.shape[0] != 60:
            raise RuntimeError("transform feature composition invalid")
        if self.disp_vt.shape[0] > 64 or self.force_vt.shape[0] > 64:
            raise RuntimeError("transform max rank >64")

    def actual_rank(self, task: str) -> int:
        s = self.disp_singular if task == "disp" else self.force_singular
        if s is None or len(s) == 0:
            return 0
        return int(np.sum(s > 1e-10 * max(float(s[0]), 1e-12)))

    # ------------------------------------------------------------------
    @classmethod
    def fit(cls, data, train_ids: List[int], cache_root: Path,
            max_rank: int, load_rank: int = 48, design_rank: int = 12,
            svd_cfg: dict | None = None, smoke: bool = False):
        svd_cfg = svd_cfg or {"random_state": 20261213, "n_iter": 7,
                              "n_oversamples": 10}
        key_obj = _metadata_key(data, train_ids, max_rank, load_rank,
                                design_rank, svd_cfg, smoke=smoke)
        key = paths.sha256_json(key_obj)
        cache_root = Path(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)
        npz = cache_root / f"pod_{key[:24]}.npz"
        meta_path = cache_root / f"pod_{key[:24]}.json"
        def load_cache():
            meta = paths.read_json(meta_path)
            if meta.get("key") != key or bool(meta.get("smoke")) != bool(smoke):
                raise RuntimeError("transform cache key/smoke mismatch")
            if meta.get("cache_npz_sha256") != paths.sha256_file(npz):
                raise RuntimeError("transform cache NPZ SHA mismatch")
            z = np.load(npz, allow_pickle=False)
            arrays = {k: z[k] for k in z.files}
            if meta.get("arrays_digest") != _arrays_digest(arrays):
                raise RuntimeError("transform arrays digest mismatch")
            obj = cls(data, arrays, meta)
            obj._verify_arrays()
            return obj
        if npz.is_file() and meta_path.is_file():
            return load_cache()
        wait_sec = float(os.environ.get("POD_CACHE_WAIT_SEC", "1800"))
        lock = cache_root / f"pod_{key[:24]}.lock"
        locking.acquire_lock(lock, wait_sec=wait_sec)
        try:
            if npz.is_file() and meta_path.is_file():
                return load_cache()
            pf = r1.PodFeatures(data, train_ids, load_rank, design_rank, svd_cfg)
            train_ds = data.train().dataset
            bases = {}
            recon = {}
            for task in ("disp", "force"):
                Y = r1._collect_label_matrix(train_ds, train_ids, task)
                basis = r1.PodBasis(task, Y, max_rank, svd_cfg)
                bases[task] = basis
                s_vals = basis.singular
                tot = float(np.sqrt(np.sum(s_vals ** 2))) if len(s_vals) else 0.0
                by_rank = {}
                for rr in (32, 64):
                    if rr <= len(s_vals):
                        rem = float(np.sqrt(np.sum(s_vals[rr:] ** 2))) / max(tot, 1e-15)
                        by_rank[str(rr)] = rem
                recon[task] = {
                    "requested_rank": int(max_rank),
                    "actual_rank": int(basis.actual_rank),
                    "relative_frobenius_at_max": basis.reconstruction_error(
                        Y, min(max_rank, basis.max_rank))["relative_frobenius"],
                    "truncation_relative_by_rank": by_rank,
                    "singular_count": int(len(s_vals)),
                }
            arrays = {
                "design_mean": pf.design_mean.astype(np.float64),
                "design_vt": pf.design_vt.astype(np.float64),
                "load_mean": pf.load_mean.astype(np.float64),
                "load_vt": pf.load_vt.astype(np.float64),
                "feature_mean": pf.feature_mean.astype(np.float64),
                "feature_scale": pf.feature_scale.astype(np.float64),
                "disp_mean": bases["disp"].mean.astype(np.float64),
                "disp_vt": bases["disp"].vt.astype(np.float64),
                "disp_singular": bases["disp"].singular.astype(np.float64),
                "force_mean": bases["force"].mean.astype(np.float64),
                "force_vt": bases["force"].vt.astype(np.float64),
                "force_singular": bases["force"].singular.astype(np.float64),
            }
            meta = {
                "schema": "r2-round2-pod-transform-v1",
                "key": key,
                "key_fields": key_obj,
                "smoke": bool(smoke),
                "load_rank": int(load_rank),
                "design_rank": int(design_rank),
                "max_output_rank": int(max_rank),
                "actual_rows": {
                    "design_vt": int(arrays["design_vt"].shape[0]),
                    "load_vt": int(arrays["load_vt"].shape[0]),
                    "disp_vt": int(arrays["disp_vt"].shape[0]),
                    "force_vt": int(arrays["force_vt"].shape[0]),
                },
                "reconstruction": recon,
                "arrays_digest": _arrays_digest(arrays),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            tmp = npz.with_name(npz.stem + ".tmp.npz")
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, npz)
            meta["cache_npz_sha256"] = paths.sha256_file(npz)
            paths.write_json_atomic(meta_path, meta)
            obj = cls(data, arrays, meta)
            obj._verify_arrays()
            return obj
        finally:
            locking.release_lock(lock)

    # ------------------------------------------------------------------
    def save(self, path: Path) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **self._arrays)
        os.replace(tmp, path)
        return {"path": str(path), "sha256": paths.sha256_file(path),
                "key": self.key}

    @classmethod
    def load(cls, path: Path, data, meta: dict):
        if not meta or not meta.get("key"):
            raise RuntimeError("transform metadata missing key")
        z = np.load(Path(path), allow_pickle=False)
        arrays = {k: z[k] for k in z.files}
        if meta.get("arrays_digest") != _arrays_digest(arrays):
            raise RuntimeError("transform load arrays digest mismatch")
        obj = cls(data, arrays, meta)
        obj._verify_arrays()
        return obj

    # ------------------------------------------------------------------
    def design_code(self, design_id: str) -> np.ndarray:
        if design_id not in self._design_cache:
            d = self.data.train().dataset.design_arrays
            i = self.ds.design_index[design_id]
            self._design_cache[design_id] = (
                r1._design_vector(d, i) - self.design_mean) @ self.design_vt.T
        return self._design_cache[design_id]

    def load_code(self, field_id: str) -> np.ndarray:
        if field_id not in self._load_cache:
            fi = self.ds.field_index[field_id]
            means, scales, kinds = self._load_transform
            x = r1._apply_load_transform(self.ds.field_loads[fi], means, scales, kinds).reshape(-1)
            self._load_cache[field_id] = (x - self.load_mean) @ self.load_vt.T
        return self._load_cache[field_id]

    def features_for(self, ds, indices: List[int]) -> np.ndarray:
        rows = []
        for i in indices:
            row = ds.rows[int(i)]
            rows.append(np.concatenate([self.design_code(row["design_id"]),
                                        self.load_code(row["field_id"])]))
        x = np.stack(rows, axis=0).astype(np.float64)
        return (x - self.feature_mean) / self.feature_scale

    def design_feature(self, design_id: str, dim: int = 12) -> np.ndarray:
        dc = self.design_code(design_id)
        d = dc.shape[0]
        out = np.zeros(int(dim), dtype=np.float64)
        n = min(int(dim), d)
        out[:n] = (dc[:n] - self.feature_mean[:n]) / self.feature_scale[:n]
        return out

    def coeff_targets(self, ds, indices: List[int], task: str, rank: int) -> np.ndarray:
        mean = self.disp_mean if task == "disp" else self.force_mean
        vt = (self.disp_vt if task == "disp" else self.force_vt)[:int(rank)]
        out = np.empty((len(indices), int(rank)), dtype=np.float64)
        for k, i in enumerate(indices):
            g = ds[int(i)]
            y = g["mesh_node"].y_disp if task == "disp" else g["beam_element"].y_force
            flat = y.numpy().reshape(-1).astype(np.float64)
            out[k] = (flat - mean) @ vt.T
        return out

    def reconstruct_normalized(self, coeff: np.ndarray, task: str, rank: int) -> np.ndarray:
        mean = self.disp_mean if task == "disp" else self.force_mean
        vt = (self.disp_vt if task == "disp" else self.force_vt)[:int(rank)]
        return mean + np.asarray(coeff, dtype=np.float64) @ vt

    def physical_prediction(self, data, coeff: np.ndarray, task: str, rank: int):
        y = self.reconstruct_normalized(coeff, task, rank)
        if task == "disp":
            return data.inverse_disp_np(y.reshape(len(coeff), data.train().dataset.n_nodes, 6))
        return data.inverse_force_np(y.reshape(len(coeff), data.train().dataset.n_beams, 12))
