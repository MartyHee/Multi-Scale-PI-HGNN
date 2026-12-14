"""Synthetic cross-batch metric regression for round-2 evaluate_predictor."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import HeteroData

from . import evaluate as eval_mod
from . import paths
from src.r2_baseline import data as data_mod


class FakeDS:
    def __init__(self, n, varying=False):
        self.sample_ids = [f"S{i:04d}" for i in range(n)]
        self.rows = [{"sample_id": s} for s in self.sample_ids]
        self.n_nodes = 1; self.n_beams = 1; self.varying = varying

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, i):
        i = int(i); n = 1 + (i % 3 if self.varying else 0)
        b = 1 + (i % 2 if self.varying else 0)
        d = HeteroData()
        d["mesh_node"].y_disp = torch.zeros(n, 6)
        d["beam_element"].y_force = torch.zeros(b, 12)
        d["mesh_node"].x = torch.zeros(n, 15)
        d["beam_element"].x = torch.zeros(b, 18)
        d.topology_code = torch.tensor([3], dtype=torch.long)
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


def _case(n, bs, varying=False):
    ds = FakeDS(n, False)
    data = FakeData()
    last_n = 1 + ((n - 1) % 3 if varying else 0)
    last_b = 1 + ((n - 1) % 2 if varying else 0)

    def predict(ds_, ids):
        pd = np.zeros((len(ids), ds_.n_nodes, 6))
        pf = np.zeros((len(ids), ds_.n_beams, 12))
        for k, i in enumerate(ids):
            if int(i) == n - 1:
                pd[k, -1, :] = 1.0
                pf[k, -1, :] = 1.0
        return pd, pf

    out = eval_mod.evaluate_predictor(data, {"val_design": data_mod.RoleData("val_design", ds)},
                                      predict, batch_size=bs, collect_rows=True)
    s = out["val_design"]
    exp = 1.0 / n
    ev = Path(tempfile.gettempdir()) / f"r2_metric_{n}_{bs}.npz"
    data_mod.export_slice_evidence(ev, out)
    rec = data_mod.recompute_selection_from_evidence(ev, data.train_std())
    return {"n": n, "batch_size": bs,
            "graphs_disp": s["metrics"]["disp"]["n_graphs"],
            "graphs_force": s["metrics"]["force"]["n_graphs"],
            "reported": s["selection_metric"], "recomputed": rec["selection"],
            "expected": exp,
            "correct": (s["metrics"]["disp"]["n_graphs"] == n
                        and s["metrics"]["force"]["n_graphs"] == n
                        and abs(float(s["selection_metric"]) - exp) < 1e-12
                        and abs(float(rec["selection"]) - exp) < 1e-12)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/r2_round2/metric_regression.json")
    args = ap.parse_args(argv)
    rows = []
    for n in (9, 475, 637, 65, 504, 440, 60):
        for bs in (1, 4, 8, 9, 16):
            if n == 9 or bs == 8:
                rows.append(_case(n, bs, varying=False))
    # Different entity counts: direct graph-reduced accumulator check.
    acc = data_mod.GraphMetricsAccumulator()
    sizes = [2, 3, 5]
    gd = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])
    pd = np.zeros((sum(sizes), 6)); pf = np.zeros((sum(sizes), 12))
    pd[-1] = 1.0; pf[-1] = 1.0
    td = np.zeros_like(pd); tf = np.zeros_like(pf)
    acc.update(pd, td, gd, np.full(len(gd), 3), pf, tf, gd, np.full(len(gd), 3))
    m = acc.finalize({"y_disp": np.ones(6), "y_force": np.ones(12)})
    # errors are per-row; last graph has 5 rows -> MSE 1/5, mean over 3 graphs = 1/15 each task.
    exp_var = 1.0 / 15.0
    rows.append({"n": 3, "batch_size": "varying", "graphs_disp": m["disp"]["n_graphs"],
                 "graphs_force": m["force"]["n_graphs"],
                 "reported": m["selection_metric"], "expected": exp_var,
                 "correct": (m["disp"]["n_graphs"] == 3 and m["force"]["n_graphs"] == 3
                             and abs(m["selection_metric"] - exp_var) < 1e-12)})
    ok = all(r["correct"] for r in rows)
    rec = {"schema": "r2-round2-metric-regression-v1",
           "result": "PASS" if ok else "FAIL", "cases": rows,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), rec)
    print(json.dumps({"result": rec["result"], "cases": len(rows),
                      "failed": [r for r in rows if not r["correct"]][:2]}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
