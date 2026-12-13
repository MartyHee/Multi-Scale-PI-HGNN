"""Synthetic cross-batch metric regression for the R2 evaluation paths.

One or a few nodes/beams per graph; only the final sample has unit error on all
18 components.  Graph-equal selection is therefore 1/n, independent of batch
size and of whether the final batch is partial.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData

from . import data as data_mod
from . import paths


class FakeDS:
    def __init__(self, n, varying=False):
        self.sample_ids = [f"S{i:04d}" for i in range(n)]
        self.rows = [{"sample_id": s, "experiment_role": "val_design"} for s in self.sample_ids]
        self.n_nodes = 1
        self.n_beams = 1
        self.varying = varying

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, i):
        i = int(i)
        original = int(self.sample_ids[i][1:])
        n = 1 + (original % 3 if self.varying else 0)
        b = 1 + (original % 2 if self.varying else 0)
        d = HeteroData()
        d["mesh_node"].x = torch.zeros(n, 15)
        d["mesh_node"].y_disp = torch.zeros(n, 6)
        last = torch.zeros(n, 1)
        last[-1] = 1.0 if original == len(self.sample_ids) - 1 else 0.0
        d["mesh_node"].last = last
        d["beam_element"].x = torch.zeros(b, 18)
        d["beam_element"].y_force = torch.zeros(b, 12)
        d["beam_element"].last = torch.zeros(b, 1)
        d["beam_element"].last[-1] = last[-1]
        d.topology_code = torch.tensor([3], dtype=torch.long)
        d.sample_id = self.sample_ids[i]
        return d


class FakeData:
    def train_std(self):
        return {"y_disp": np.ones(6), "y_force": np.ones(12)}

    def inverse_disp(self, x):
        return x

    def inverse_force(self, x):
        return x

    def component_meta(self):
        return {"disp": [{"name": f"d{i}", "unit": "m"} for i in range(6)],
                "force": [{"name": f"f{i}", "unit": "N"} for i in range(12)]}


class FakeModel:
    def eval(self):
        return self

    def __call__(self, batch):
        return (batch["mesh_node"].y_disp + batch["mesh_node"].last,
                batch["beam_element"].y_force + batch["beam_element"].last)


def _legacy_result(n, batch_size):
    """Reproduce the old per-batch local graph-ID collision."""
    from src.train.three_topology_v2.metrics import MetricsAccumulator
    acc = MetricsAccumulator()
    std = {"y_disp": np.ones(6), "y_force": np.ones(12)}
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        m = end - start
        pd = np.zeros((m, 6)); pf = np.zeros((m, 12))
        td = np.zeros((m, 6)); tf = np.zeros((m, 12))
        if end == n:
            pd[-1] = 1; pf[-1] = 1
        g = np.arange(m)  # PyG restarts at zero every batch
        acc.update(pd, td, g, np.full(m, 3), pf, tf, g, np.full(m, 3))
    out = acc.finalize(std)
    return out["selection_metric"], out["disp"]["n_graphs"]


def _run_case(n, batch_size, varying=False, reorder=False):
    ds = FakeDS(n, varying=varying)
    if reorder:
        ds.sample_ids = list(reversed(ds.sample_ids))
        ds.rows = list(reversed(ds.rows))
    data = FakeData()
    roles = {"val_design": data_mod.RoleData("val_design", ds)}
    out = data_mod.evaluate_slices(data, FakeModel(), roles, torch.device("cpu"),
                                   batch_size=batch_size, collect_rows=True)
    s = out["val_design"]
    std = data.train_std()
    ev = Path(tempfile.gettempdir()) / f"r2_metric_{n}_{batch_size}.npz"
    data_mod.export_slice_evidence(ev, out)
    rec = data_mod.recompute_selection_from_evidence(ev, std)
    last_n = 1 + ((n - 1) % 3 if varying else 0)
    last_b = 1 + ((n - 1) % 2 if varying else 0)
    expected = (0.5 * ((1.0 / last_n) / n + (1.0 / last_b) / n)
                if varying else 1.0 / n)
    # Exactly one erroneous entity per component, even after reordering.
    physical_ok = True
    for kind, cycle in (("disp", 3), ("force", 2)):
        count = sum(1 + (i % cycle if varying else 0) for i in range(n))
        topo = s["metrics"][kind]["per_topology"]["3"]
        physical_ok = bool(physical_ok and topo["n"] == count
                           and np.allclose(topo["mae"], 1 / count, atol=1e-12, rtol=0)
                           and np.allclose(topo["rmse"], np.sqrt(1 / count), atol=1e-12, rtol=0))
    return {
        "n": n, "batch_size": batch_size,
        "graphs_disp": s["metrics"]["disp"]["n_graphs"],
        "graphs_force": s["metrics"]["force"]["n_graphs"],
        "reported": s["selection_metric"],
        "recomputed": rec["selection"],
        "expected": expected,
        "physical_ok": physical_ok,
        "correct": (physical_ok and s["metrics"]["disp"]["n_graphs"] == n
                    and s["metrics"]["force"]["n_graphs"] == n
                    and abs(float(s["selection_metric"]) - expected) < 1e-12
                    and abs(float(rec["selection"]) - expected) < 1e-12),
    }


def _benchmark_case(n, batch_size):
    from . import benchmark_eval
    ds = FakeDS(n, varying=False)
    data = FakeData()
    roles = {"val_design": data_mod.RoleData("val_design", ds)}
    out = benchmark_eval._eval_roles(data, roles, FakeModel(), batch_size)
    s = out["val_design"]
    return {"n": n, "batch_size": batch_size,
            "graphs_disp": s["metrics"]["disp"]["n_graphs"],
            "graphs_force": s["metrics"]["force"]["n_graphs"],
            "reported": s["selection_metric"], "expected": 1.0 / n,
            "correct": (s["metrics"]["disp"]["n_graphs"] == n
                        and s["metrics"]["force"]["n_graphs"] == n
                        and abs(float(s["selection_metric"]) - 1.0 / n) < 1e-12)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/r2_baseline/metric_regression.json")
    args = ap.parse_args(argv)
    rows = []
    for n in (9, 475, 637, 65, 504, 440, 60):
        for bs in (1, 4, 8, 9, 16):
            if n == 9 or bs == 8:
                rows.append(_run_case(n, bs, varying=(n == 9), reorder=False))
    rows.append(_run_case(9, 8, varying=True, reorder=True))
    rows.append(_benchmark_case(475, 8))
    rows.append(_benchmark_case(64, 8))
    legacy = {"n": 9, "batch_size": 8, "selection": _legacy_result(9, 8)[0],
              "graphs": _legacy_result(9, 8)[1],
              "expected": 1 / 9, "reproduces_failure": True}
    ok = all(r["correct"] for r in rows)
    record = {"schema": "r2-metric-regression-v1",
              "result": "PASS" if ok else "FAIL",
              "cases": rows,
              "legacy_repro": legacy,
              "note": "synthetic one/few entity graphs; no T3 response data",
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), record)
    print(json.dumps({"result": record["result"], "cases": len(rows),
                      "failed": [r for r in rows if not r["correct"]][:3],
                      "out": str(args.out)}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
