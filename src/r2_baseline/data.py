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

from src.train.three_topology_v2.metrics import (  # noqa: E402
    DISP_NAMES, DISP_UNITS, FORCE_NAMES, FORCE_UNITS, MetricsAccumulator)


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


class GraphMetricsAccumulator:
    """Accumulate graph-reduced statistics with globally unique graph IDs.

    MetricsAccumulator concatenates entity rows and then scans all rows per
    graph.  PyG restarts graph ids at 0 for every batch, so that path merges
    different samples.  This accumulator takes already-offset global graph ids
    and stores per-graph component sums, preserving graph-equal, task-equal and
    component-equal selection without a full entity scan per graph.
    """

    def __init__(self):
        self._disp = {}
        self._force = {}
        self._target_abs = {"disp": 0.0, "force": 0.0}

    def update(self, pred_disp, target_disp, graph_disp, topo_disp,
               pred_force, target_force, graph_force, topo_force):
        self._add("disp", pred_disp, target_disp, graph_disp, topo_disp)
        self._add("force", pred_force, target_force, graph_force, topo_force)

    def _add(self, kind, pred, target, graph, topo):
        pred = np.asarray(pred, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        graph = np.asarray(graph)
        err = pred - target
        self._target_abs[kind] += np.abs(target).sum(axis=0)
        store = self._disp if kind == "disp" else self._force
        topo = None if topo is None else np.asarray(topo)
        for g in np.unique(graph):
            m = graph == g
            key = int(g)
            rec = store.get(key)
            if rec is None:
                rec = {"abs": np.zeros(err.shape[1], dtype=np.float64),
                       "sq": np.zeros(err.shape[1], dtype=np.float64),
                       "n": 0, "topo": None}
                store[key] = rec
            rec["abs"] += np.abs(err[m]).sum(axis=0)
            rec["sq"] += (err[m] ** 2).sum(axis=0)
            rec["n"] += int(m.sum())
            if topo is not None and rec["topo"] is None:
                idx = np.where(m)[0]
                rec["topo"] = int(np.asarray(topo)[idx[0]]) if len(idx) else None

    def finalize(self, train_std: Dict[str, np.ndarray], near_zero_tol: float = 1e-9) -> Dict:
        out = {}
        for kind, names, units, key in (
                ("disp", DISP_NAMES, DISP_UNITS, "y_disp"),
                ("force", FORCE_NAMES, FORCE_UNITS, "y_force")):
            store = self._disp if kind == "disp" else self._force
            if not store:
                out[kind] = {"components": [], "n": 0, "n_graphs": 0,
                             "selection_component": None}
                continue
            graphs = sorted(store)
            dim = len(next(iter(store.values()))["abs"])
            total_abs = np.zeros(dim); total_sq = np.zeros(dim); total_n = 0
            g_abs = []; g_sq = []; topo_by_graph = {}
            for g in graphs:
                r = store[g]
                total_abs += r["abs"]; total_sq += r["sq"]; total_n += r["n"]
                g_abs.append(r["abs"] / max(r["n"], 1))
                g_sq.append(r["sq"] / max(r["n"], 1))
                if r["topo"] is not None:
                    topo_by_graph[g] = r["topo"]
            g_abs = np.asarray(g_abs); g_sq = np.asarray(g_sq)
            mae = total_abs / max(total_n, 1)
            rmse = np.sqrt(total_sq / max(total_n, 1))
            mean_abs_target = self._target_abs[kind] / total_n
            std = np.asarray(train_std.get(key, np.ones(dim)), dtype=np.float64)
            std2 = np.where(std > 0, std ** 2, 1.0)
            selection_component = float(np.mean(g_sq / std2[None, :]))
            graph_equal_mae = {names[c]: {
                "mean": float(g_abs[:, c].mean()),
                "std": float(g_abs[:, c].std()),
                "n_graphs": len(graphs)} for c in range(dim)}
            per_topo = {}
            for g, t in topo_by_graph.items():
                per_topo.setdefault(str(t), []).append(g)
            per_topo_out = {}
            for t, gs in per_topo.items():
                # Physical per-topology errors pool entities before taking the
                # square root. Graph-equal model selection remains separate.
                n_rows = sum(store[g]["n"] for g in gs)
                topo_abs = np.sum([store[g]["abs"] for g in gs], axis=0)
                topo_sq = np.sum([store[g]["sq"] for g in gs], axis=0)
                per_topo_out[t] = {
                    "n": int(n_rows),
                    "mae": (topo_abs / n_rows).tolist(),
                    "rmse": np.sqrt(topo_sq / n_rows).tolist(),
                }
            comps = []
            for c in range(dim):
                comps.append({
                    "component": names[c], "unit": units[c],
                    "mae": float(mae[c]), "rmse": float(rmse[c]),
                    "graph_equal_mse": float(g_sq[:, c].mean()),
                    "graph_equal_rmse": float(np.sqrt(g_sq[:, c].mean())),
                    "graph_equal_norm_mse": float((g_sq[:, c] / std2[c]).mean()),
                    "norm_mae_by_train_std": float(mae[c] / std[c]) if std[c] > 0 else None,
                    "mean_abs_target": float(mean_abs_target[c]),
                    "rel_undefined_near_zero": bool(mean_abs_target[c] <= near_zero_tol),
                })
            out[kind] = {
                "components": comps, "n": int(total_n), "n_graphs": len(graphs),
                "entity_weighted_mae": [float(x) for x in mae],
                "entity_weighted_rmse": [float(x) for x in rmse],
                "entity_weighted_norm_mse": float(np.mean((total_sq / max(total_n, 1)) / std2)),
                "graph_equal_mae": graph_equal_mae,
                "selection_component": selection_component,
                "per_topology": per_topo_out,
            }
        if out.get("disp", {}).get("selection_component") is not None and \
                out.get("force", {}).get("selection_component") is not None:
            out["selection_metric"] = 0.5 * (out["disp"]["selection_component"]
                                             + out["force"]["selection_component"])
        else:
            out["selection_metric"] = None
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
            acc = GraphMetricsAccumulator()
            sample_rows = []
            graph_offset = 0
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
                local_gd = gd.copy(); local_gb = gb.copy()
                gd = gd + graph_offset
                gb = gb + graph_offset
                acc.update(pred_disp, tgt_disp, gd, topo[local_gd],
                           pred_force, tgt_force, gb, topo[local_gb])
                graph_offset += len(ids)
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
