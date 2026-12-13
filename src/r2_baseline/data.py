"""Strict T3 R2 data access, batching and physical-unit helpers.

Only the four development roles (train + three validation slices) are exposed.
The loader's raw-label placeholders are never used as targets.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

import numpy as np
import torch
from torch_geometric.data import Batch

from . import paths

if str(paths.PROCESSED) not in sys.path:
    sys.path.insert(0, str(paths.PROCESSED))
from v3_loader import V3Dataset  # noqa: E402

from src.train.three_topology_v2.metrics import MetricsAccumulator  # noqa: E402

ALLOWED_DEVELOPMENT_ROLES = ("train", "val_design", "val_load", "val_joint")


class RoleAccessError(PermissionError):
    pass


def validate_stats_record(stats: dict, split_ids: List[str],
                          stats_path: Path | None = None) -> dict:
    """Validate a stats record against the published train IDs."""
    stats_ids = [str(x) for x in stats["train_sample_ids"]]
    if len(stats_ids) != len(set(stats_ids)):
        raise RuntimeError("duplicate sample IDs in stats train list")
    if sorted(stats_ids) != sorted(str(x) for x in split_ids):
        missing = sorted(set(str(x) for x in split_ids) - set(stats_ids))[:5]
        extra = sorted(set(stats_ids) - set(str(x) for x in split_ids))[:5]
        raise RuntimeError(f"stats/split train IDs differ; missing={missing} extra={extra}")
    actual_hash = paths.sha256_ids(split_ids)
    if actual_hash != stats.get("train_sample_list_sha256"):
        raise RuntimeError("train sample list hash mismatch with stats")
    if stats_path is not None:
        if paths.sha256_file(stats_path) != paths.EXPECTED["t3_stats_sha256"]:
            raise RuntimeError("T3 stats bytes changed")
    return {"n_train": len(split_ids), "train_sample_list_sha256": actual_hash,
            "stats_sha256": paths.EXPECTED["t3_stats_sha256"]}


@dataclass
class RoleData:
    role: str
    dataset: V3Dataset


class R2Data:
    """One verified T3 R2 development view."""

    def __init__(self, root: Path | str = paths.PROCESSED, topology: str = "T3",
                 verify_release: bool = True):
        self.root = Path(root)
        self.topology = topology
        if topology != "T3":
            raise RoleAccessError("round-1 baseline uses T3 only")
        if verify_release:
            self.release_checks = paths.check_release_identity(self.root)
        else:
            self.release_checks = {}
        self.manifest = paths.read_json(self.root / "dataset_manifest.json")
        self.receipt = paths.read_json(self.root / "processed_receipt.json")
        self.stats_path = self.root / "T3/stats/train_stats.json"
        self.stats = paths.read_json(self.stats_path)
        self._validate_manifest()
        self._cache: Dict[str, V3Dataset] = {}

    # ------------------------------------------------------------------
    def _validate_manifest(self) -> None:
        if self.manifest.get("status") != "RELEASED":
            raise RuntimeError(f"dataset manifest status is {self.manifest.get('status')!r}")
        t3 = self.manifest.get("topologies", {}).get("T3", {})
        counts = t3.get("counts", {})
        for role, expected in paths.ROLE_COUNTS.items():
            actual = int(counts.get(role, -1))
            if actual != expected:
                raise RuntimeError(f"T3 role count mismatch {role}: {actual} != {expected}")
        if t3.get("stats_sha256") != paths.EXPECTED["t3_stats_sha256"]:
            raise RuntimeError("T3 manifest stats hash mismatch")
        if t3.get("manifest_sha256") != paths.EXPECTED["t3_manifest_sha256"]:
            raise RuntimeError("T3 topology manifest hash mismatch")
        if self.receipt.get("dataset_manifest_sha256") != paths.EXPECTED["dataset_manifest_sha256"]:
            raise RuntimeError("processed receipt does not bind the expected dataset manifest")
        if self.stats.get("topology_token") != "topology3":
            raise RuntimeError("T3 stats topology token mismatch")
        if self.stats.get("fit_scope") != "experiment_train_only":
            raise RuntimeError("T3 stats are not fit on experiment train only")
        if int(self.stats.get("counts", {}).get("samples", -1)) != paths.ROLE_COUNTS["train"]:
            raise RuntimeError("T3 stats sample count is not the 4655 R2 train set")

    # ------------------------------------------------------------------
    def _role_dataset(self, role: str, **kwargs) -> RoleData:
        if role not in ALLOWED_DEVELOPMENT_ROLES:
            raise RoleAccessError(
                f"role {role!r} is outside the round-1 development set; "
                f"allowed={ALLOWED_DEVELOPMENT_ROLES}")
        if role not in self._cache:
            self._cache[role] = V3Dataset(self.root, self.topology, [role])
        ds = self._cache[role]
        expected = paths.ROLE_COUNTS[role]
        if len(ds) != expected:
            raise RuntimeError(f"role {role} row count {len(ds)} != {expected}")
        return RoleData(role=role, dataset=ds)

    def train(self) -> RoleData:
        return self._role_dataset("train")

    def val_slices(self) -> Dict[str, RoleData]:
        return {r: self._role_dataset(r) for r in paths.VAL_ROLES}

    # ------------------------------------------------------------------
    def verify_split_ownership(self, role: str) -> dict:
        """Every row must belong to this role's physical shard directory."""
        ds = self._role_dataset(role).dataset
        seen = set()
        for row in ds.rows:
            sid = str(row["sample_id"])
            if sid in seen:
                raise RuntimeError(f"duplicate sample_id in {role}: {sid}")
            seen.add(sid)
            if str(row.get("experiment_role")) != role:
                raise RuntimeError(f"row role mismatch in {role}: {sid}")
            path = str(row.get("array_path", ""))
            if not path.startswith(f"arrays/{role}/"):
                raise RuntimeError(f"row shard is outside arrays/{role}/: {sid} -> {path}")
            if int(row.get("array_index", -1)) < 0:
                raise RuntimeError(f"negative array_index in {role}: {sid}")
            expected = f"{row['design_id']}|{row['field_id']}"
            if sid != expected:
                raise RuntimeError(f"sample_id/design/field mismatch in {role}: {sid} != {expected}")
        return {"role": role, "n": len(seen),
                "shard_prefix": f"arrays/{role}/",
                "unique_sample_ids": len(seen)}

    def verify_stats_against_splits(self) -> dict:
        """The stats must have been fit on exactly the published train IDs."""
        train = self.train().dataset
        return validate_stats_record(self.stats, list(train.sample_ids),
                                     stats_path=self.stats_path)

    # ------------------------------------------------------------------
    def inverse_disp(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = self.stats["arrays"]["y_disp"]
        mean = torch.as_tensor(arr["mean"], dtype=tensor.dtype, device=tensor.device)
        scale = torch.as_tensor(arr["scale"], dtype=tensor.dtype, device=tensor.device)
        return tensor * scale + mean

    def inverse_force(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = self.stats["arrays"]["y_force"]
        mean = torch.as_tensor(arr["mean"], dtype=tensor.dtype, device=tensor.device)
        scale = torch.as_tensor(arr["scale"], dtype=tensor.dtype, device=tensor.device)
        return tensor * scale + mean

    def inverse_disp_np(self, array: np.ndarray) -> np.ndarray:
        arr = self.stats["arrays"]["y_disp"]
        return np.asarray(array, dtype=np.float64) * np.asarray(arr["scale"], dtype=np.float64) \
            + np.asarray(arr["mean"], dtype=np.float64)

    def inverse_force_np(self, array: np.ndarray) -> np.ndarray:
        arr = self.stats["arrays"]["y_force"]
        return np.asarray(array, dtype=np.float64) * np.asarray(arr["scale"], dtype=np.float64) \
            + np.asarray(arr["mean"], dtype=np.float64)

    def train_std(self) -> Dict[str, np.ndarray]:
        return {
            "y_disp": np.asarray([float(c["effective_std"]) for c in self.stats["columns"]["y_disp"]]),
            "y_force": np.asarray([float(c["effective_std"]) for c in self.stats["columns"]["y_force"]]),
        }

    def component_meta(self) -> dict:
        return {
            "disp": [{"name": c["name"], "unit": c["unit"]} for c in self.stats["columns"]["y_disp"]],
            "force": [{"name": c["name"], "unit": c["unit"]} for c in self.stats["columns"]["y_force"]],
        }

    # ------------------------------------------------------------------
    @staticmethod
    def batch(dataset: V3Dataset, indices: Sequence[int], device: torch.device | str = "cpu"):
        samples = [dataset[int(i)] for i in indices]
        ids = [dataset.sample_ids[int(i)] for i in indices]
        batch = Batch.from_data_list(samples)
        if str(device) != "cpu":
            batch = batch.to(torch.device(device))
        return batch, ids

    @staticmethod
    def check_labels(batch) -> dict:
        """Check normalized labels and the loader's zero raw placeholders."""
        y_disp = batch["mesh_node"].y_disp
        y_force = batch["beam_element"].y_force
        raw_disp = batch["mesh_node"].y_disp_raw
        raw_force = batch["beam_element"].y_force_raw
        out = {
            "n_nodes": int(y_disp.shape[0]), "n_beams": int(y_force.shape[0]),
            "y_disp_finite": bool(torch.isfinite(y_disp).all()),
            "y_force_finite": bool(torch.isfinite(y_force).all()),
            "raw_disp_abs_sum": float(raw_disp.abs().sum()),
            "raw_force_abs_sum": float(raw_force.abs().sum()),
            "raw_placeholders_zero": bool(float(raw_disp.abs().sum()) == 0.0
                                          and float(raw_force.abs().sum()) == 0.0),
        }
        if not (out["y_disp_finite"] and out["y_force_finite"]):
            raise RuntimeError("non-finite normalized labels")
        return out


def iter_batches(dataset: V3Dataset, indices: Sequence[int], batch_size: int,
                 device: torch.device | str = "cpu") -> Iterator[Tuple[object, List[str], List[int]]]:
    for start in range(0, len(indices), batch_size):
        chunk = list(indices[start:start + batch_size])
        batch, ids = R2Data.batch(dataset, chunk, device=device)
        yield batch, ids, chunk


def evaluate_slices(data: R2Data, model, slices: Dict[str, RoleData],
                    device: torch.device, batch_size: int = 8,
                    max_samples: int | None = None,
                    collect_rows: bool = True) -> dict:
    """Evaluate the three development validation slices with one interface."""
    model.eval()
    out = {}
    std = data.train_std()
    meta = data.component_meta()
    with torch.no_grad():
        for role, bundle in slices.items():
            ds = bundle.dataset
            idx = list(range(len(ds)))
            if max_samples is not None:
                idx = idx[:int(max_samples)]
            acc = MetricsAccumulator()
            sample_rows = []
            for batch, ids, chunk in iter_batches(ds, idx, batch_size, device):
                pred_disp_n, pred_force_n = model(batch)
                if not (torch.isfinite(pred_disp_n).all() and torch.isfinite(pred_force_n).all()):
                    raise RuntimeError(f"non-finite prediction in {role}")
                pred_disp = data.inverse_disp(pred_disp_n).cpu().numpy().astype(np.float64)
                pred_force = data.inverse_force(pred_force_n).cpu().numpy().astype(np.float64)
                tgt_disp = data.inverse_disp(batch["mesh_node"].y_disp).cpu().numpy().astype(np.float64)
                tgt_force = data.inverse_force(batch["beam_element"].y_force).cpu().numpy().astype(np.float64)
                gd = batch["mesh_node"].batch.cpu().numpy()
                gb = batch["beam_element"].batch.cpu().numpy()
                topo = batch.topology_code.view(-1).cpu().numpy()
                acc.update(pred_disp, tgt_disp, gd, topo[gd], pred_force, tgt_force, gb, topo[gb])
                # compact per-sample sufficient statistics (physical units)
                if collect_rows:
                    mp = batch["mesh_node"].ptr.tolist()
                    bp = batch["beam_element"].ptr.tolist()
                    for k, sid in enumerate(ids):
                        d0, d1 = mp[k], mp[k + 1]
                        b0, b1 = bp[k], bp[k + 1]
                        dd = pred_disp[d0:d1] - tgt_disp[d0:d1]
                        ff = pred_force[b0:b1] - tgt_force[b0:b1]
                        sample_rows.append({
                            "sample_id": sid,
                            "n_nodes": int(d1 - d0), "n_beams": int(b1 - b0),
                            "disp_abs_sum": np.abs(dd).sum(axis=0),
                            "disp_sq_sum": (dd ** 2).sum(axis=0),
                            "force_abs_sum": np.abs(ff).sum(axis=0),
                            "force_sq_sum": (ff ** 2).sum(axis=0),
                        })
            metrics = acc.finalize(std)
            out[role] = {
                "role": role, "n_samples": len(idx),
                "selection_metric": metrics["selection_metric"],
                "metrics": metrics,
                "sample_rows": sample_rows,
                "component_meta": meta,
            }
    return out


def selection_from_slices(slices: dict) -> float:
    vals = [float(s["selection_metric"]) for s in slices.values()]
    if not all(np.isfinite(vals)):
        raise RuntimeError("non-finite validation slice selection")
    return float(np.mean(vals))


def export_slice_evidence(path: Path, slices: dict) -> None:
    """Write compact per-sample/per-component sums (not full predictions)."""
    arrays = {"roles": np.asarray(list(slices))}
    for role, s in slices.items():
        rows = s["sample_rows"]
        arrays[f"{role}_sample_ids"] = np.asarray([r["sample_id"] for r in rows])
        arrays[f"{role}_n_nodes"] = np.asarray([r["n_nodes"] for r in rows], dtype=np.int64)
        arrays[f"{role}_n_beams"] = np.asarray([r["n_beams"] for r in rows], dtype=np.int64)
        arrays[f"{role}_disp_abs_sum"] = np.asarray([r["disp_abs_sum"] for r in rows], dtype=np.float64)
        arrays[f"{role}_disp_sq_sum"] = np.asarray([r["disp_sq_sum"] for r in rows], dtype=np.float64)
        arrays[f"{role}_force_abs_sum"] = np.asarray([r["force_abs_sum"] for r in rows], dtype=np.float64)
        arrays[f"{role}_force_sq_sum"] = np.asarray([r["force_sq_sum"] for r in rows], dtype=np.float64)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def recompute_selection_from_evidence(path: Path, train_std: Dict[str, np.ndarray]) -> dict:
    """Independent recomputation of the slice/selection metric from sums."""
    z = np.load(path, allow_pickle=False)
    out = {}
    for role in [str(x) for x in z["roles"]]:
        n_nodes = z[f"{role}_n_nodes"].astype(np.float64)
        n_beams = z[f"{role}_n_beams"].astype(np.float64)
        disp_mse = z[f"{role}_disp_sq_sum"] / n_nodes[:, None]
        force_mse = z[f"{role}_force_sq_sum"] / n_beams[:, None]
        disp = float(np.mean(disp_mse / (train_std["y_disp"] ** 2)))
        force = float(np.mean(force_mse / (train_std["y_force"] ** 2)))
        out[role] = {"disp": disp, "force": force, "selection": 0.5 * (disp + force)}
    out["selection"] = float(np.mean([out[r]["selection"] for r in out]))
    return out
