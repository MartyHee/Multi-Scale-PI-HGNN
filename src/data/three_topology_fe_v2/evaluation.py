"""Three-slice validation evaluator for the common checkpoint selection rule."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from src.train.three_topology_v2 import engine


class SliceBundle:
    def __init__(self, datasets: Iterable):
        self.datasets = list(datasets)
        self.sample_ids = [sid for ds in self.datasets for sid in ds.sample_ids]

    def __len__(self):
        return sum(len(ds) for ds in self.datasets)


class MultiSliceEvaluator:
    def __init__(self, slices: List[Tuple[str, Any]], stats: Dict[str, Any],
                 max_batches: int | None = None, predictions_format: str = "json"):
        if predictions_format not in ("json", "npz"):
            raise ValueError(f"unknown predictions_format {predictions_format!r}")
        self.slices = slices
        self.stats = stats
        self.max_batches = max_batches
        self.predictions_format = predictions_format
        self.last = None
        self.last_per_slice: Dict[str, Dict[str, Any]] = {}

    def __call__(self, model, batch_size: int, device, collect_predictions: bool = False,
                 timing: bool = False, collect_errors: bool = False):
        results = []
        self.last_per_slice = {}
        for name, ds in self.slices:
            r = engine.validate(model, ds, self.stats, batch_size, device,
                                max_batches=self.max_batches,
                                collect_predictions=collect_predictions,
                                timing=timing, collect_errors=collect_errors)
            results.append((name, r))
            self.last_per_slice[name] = r
        vals = [r["selection_metric"] for _, r in results
                if r["selection_metric"] is not None]
        selection = float(sum(vals) / len(vals)) if vals else None
        ew = [r["entity_weighted_norm_mse"] for _, r in results
              if r["entity_weighted_norm_mse"] is not None]
        out = {
            "selection_metric": selection,
            "entity_weighted_norm_mse": float(sum(ew) / len(ew)) if ew else None,
            "n_batches": sum(r["n_batches"] for _, r in results),
            "slice_selection": {name: r["selection_metric"] for name, r in results},
            "slice_metrics": {name: r["metrics"] for name, r in results},
            "slice_entity_weighted_norm_mse": {
                name: r["entity_weighted_norm_mse"] for name, r in results},
            "slice_timing": {name: r.get("timing") for name, r in results},
            "timing": ({
                "data_sec": sum((r.get("timing") or {}).get("data_sec", 0.0)
                                for _, r in results),
                "forward_sec": sum((r.get("timing") or {}).get("forward_sec", 0.0)
                                   for _, r in results),
            } if timing else None),
            "metrics": {"slice_metrics": {name: r["metrics"] for name, r in results}},
            "exported": [x for _, r in results for x in r.get("exported", [])],
            "errors": [dict(x, slice=name) for name, r in results
                       for x in r.get("errors", [])],
        }
        self.last = out
        return out

    def write_slice_artifacts(self, out_dir, run_label: str = "best") -> Dict[str, Any]:
        """Write per-slice metrics and predictions from the last evaluation only.

        The last evaluation must be the final one after loading the best
        checkpoint; the run log records the checkpoint hash so the provenance
        is auditable.  Writing is explicit so a stale evaluation cannot leak in.
        """
        import json
        from pathlib import Path
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        records = {}
        for name, r in self.last_per_slice.items():
            exported = r.get("exported", [])
            if self.predictions_format == "npz":
                from .predictions import write_predictions_npz
                pred_path = out / f"val_predictions_{name}.npz"
                meta = write_predictions_npz(pred_path, exported,
                                             checkpoint_source=run_label, slice_name=name)
                n_pred = meta["n_samples"]
            else:
                pred_path = out / f"val_predictions_{name}.json"
                pred_path.write_text(json.dumps(exported, ensure_ascii=False),
                                     encoding="utf-8")
                n_pred = len(exported)
            records[name] = {
                "checkpoint_source": run_label,
                "n_batches": r["n_batches"],
                "selection_metric": r["selection_metric"],
                "entity_weighted_norm_mse": r["entity_weighted_norm_mse"],
                "metrics": r["metrics"],
                "predictions_file": pred_path.name,
                "predictions_format": self.predictions_format,
                "n_predictions": n_pred,
            }
        agg = {
            "checkpoint_source": run_label,
            "selection_metric_equal_mean": (
                float(sum(v["selection_metric"] for v in records.values()
                          if v["selection_metric"] is not None)
                      / max(1, sum(1 for v in records.values()
                                   if v["selection_metric"] is not None)))),
            "slices": records,
        }
        (out / "slice_metrics.json").write_text(
            json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        # Compact per-sample/component error table from the same final best
        # validation pass; no second forward and no target arrays.
        error_rows = [dict(x, slice=name) for name, r in self.last_per_slice.items()
                      for x in r.get("errors", [])]
        if error_rows:
            import csv
            best_sha = run_label.split(":")[-1]
            stats_sha = self.stats.get("_file_sha256", "")
            path = out / "val_component_errors.csv"
            fields = ["sample_id", "slice", "task", "component_index", "component",
                      "unit", "n_entities", "abs_err_sum", "sq_err_sum", "norm_mse",
                      "sample_selection", "best_sha256", "stats_sha256"]
            with path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                for row in error_rows:
                    row = dict(row)
                    row["best_sha256"] = best_sha
                    row["stats_sha256"] = stats_sha
                    w.writerow({k: row.get(k) for k in fields})
            meta = {
                "schema": "qt-fe-v2-val-component-errors-v1",
                "best_sha256": best_sha, "stats_sha256": stats_sha,
                "n_rows": len(error_rows),
                "component_order": {
                    "disp": [{"index": i, "component": c["name"], "unit": c["unit"]}
                             for i, c in enumerate(self.stats["columns"]["y_disp"])],
                    "force": [{"index": i, "component": c["name"], "unit": c["unit"]}
                              for i, c in enumerate(self.stats["columns"]["y_force"])],
                },
                "aggregation": {
                    "entity_normalized_mse": "sq_err_sum / n_entities / train_std^2",
                    "sample_selection": "0.5 * (mean_6_disp_norm_mse + mean_12_force_norm_mse)",
                    "group_mse": "mean over samples in the group (graph-equal); do not average per-graph RMSE",
                    "slice_selection": "equal mean of task means; total = equal mean of design/load/joint slices",
                },
            }
            (out / "val_component_errors.meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return agg
