"""Shared graph-equal evaluation for round-2 predictors with cross-batch offsets."""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from . import paths
from src.r2_baseline import data as data_mod


def evaluate_predictor(data, slices: Dict[str, data_mod.RoleData],
                       predict_fn: Callable, batch_size: int = 8,
                       max_samples: int | None = None,
                       collect_rows: bool = True) -> dict:
    """``predict_fn(ds, indices)`` returns physical (disp, force) arrays."""
    out = {}
    std = data.train_std()
    meta = data.component_meta()
    for role, bundle in slices.items():
        ds = bundle.dataset
        idx = list(range(len(ds)))
        if max_samples is not None:
            idx = idx[:int(max_samples)]
        acc = data_mod.GraphMetricsAccumulator()
        rows = []
        offset = 0
        for batch, ids, chunk in data_mod.iter_batches(ds, idx, batch_size, "cpu"):
            pred_disp, pred_force = predict_fn(ds, chunk)
            pred_disp = np.asarray(pred_disp, dtype=np.float64)
            pred_force = np.asarray(pred_force, dtype=np.float64)
            tgt_disp = data.inverse_disp(batch["mesh_node"].y_disp).cpu().numpy().astype(np.float64)
            tgt_force = data.inverse_force(batch["beam_element"].y_force).cpu().numpy().astype(np.float64)
            gd = batch["mesh_node"].batch.cpu().numpy() + offset
            gb = batch["beam_element"].batch.cpu().numpy() + offset
            topo = batch.topology_code.view(-1).cpu().numpy()
            local_gd = batch["mesh_node"].batch.cpu().numpy()
            local_gb = batch["beam_element"].batch.cpu().numpy()
            acc.update(pred_disp.reshape(-1, 6), tgt_disp, gd, topo[local_gd],
                       pred_force.reshape(-1, 12), tgt_force, gb, topo[local_gb])
            offset += len(ids)
            if collect_rows:
                for k, sid in enumerate(ids):
                    dd = pred_disp[k] - tgt_disp[k * pred_disp.shape[1]:(k + 1) * pred_disp.shape[1]]
                    ff = pred_force[k] - tgt_force[k * pred_force.shape[1]:(k + 1) * pred_force.shape[1]]
                    rows.append({
                        "sample_id": sid,
                        "n_nodes": int(pred_disp.shape[1]),
                        "n_beams": int(pred_force.shape[1]),
                        "disp_sq_sum": (dd ** 2).sum(axis=0),
                        "disp_abs_sum": np.abs(dd).sum(axis=0),
                        "force_sq_sum": (ff ** 2).sum(axis=0),
                        "force_abs_sum": np.abs(ff).sum(axis=0),
                    })
        metrics = acc.finalize(std)
        out[role] = {"role": role, "n_samples": len(idx),
                     "selection_metric": metrics["selection_metric"],
                     "metrics": metrics, "sample_rows": rows,
                     "component_meta": meta}
    return out


def selection_from_slices(slices: dict) -> float:
    vals = [float(s["selection_metric"]) for s in slices.values()]
    if not all(np.isfinite(vals)):
        raise RuntimeError("non-finite validation selection")
    return float(np.mean(vals))
