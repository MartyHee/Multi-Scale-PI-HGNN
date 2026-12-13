"""Unified result inventory and ranking over all round-1 run manifests."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

from . import paths


def scan(root: Path) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(Path(root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(path)
        except Exception as exc:  # noqa: BLE001
            rows.append({"status": "UNREADABLE", "run_dir": str(path.parent),
                         "error": f"{type(exc).__name__}: {exc}"})
            continue
        ident = m.get("identity", {})
        score = m.get("eval_selection", m.get("selection_metric"))
        slices = m.get("slice_selection", {})
        rows.append({
            "status": m.get("status"),
            "model": ident.get("model"),
            "config_id": ident.get("config_id"),
            "seed": ident.get("seed"),
            "mode": ident.get("mode"),
            "selection": score,
            "val_design": slices.get("val_design"),
            "val_load": slices.get("val_load"),
            "val_joint": slices.get("val_joint"),
            "best_epoch": m.get("best_epoch"),
            "n_params": m.get("n_params"),
            "run_dir": str(path.parent),
            "manifest_sha256": paths.sha256_file(path),
            "config_sha256": ident.get("config_sha256"),
            "dataset_manifest_sha256": ident.get("dataset_manifest_sha256"),
            "t3_stats_sha256": ident.get("t3_stats_sha256"),
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-prefix", default="outputs/r2_baseline/ranking")
    args = ap.parse_args(argv)
    rows = scan(Path(args.runs_root))
    valid = [r for r in rows if r.get("status") == "COMPLETE"
             and isinstance(r.get("selection"), (int, float))]
    valid.sort(key=lambda r: (str(r.get("model")), float(r["selection"]),
                              str(r.get("config_id")), int(r.get("seed") or 0)))
    for i, r in enumerate(valid, 1):
        r["rank_within_all_valid"] = i
    out_rows = rows
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fields = ["status", "model", "config_id", "seed", "mode", "selection",
              "val_design", "val_load", "val_joint", "best_epoch", "n_params",
              "rank_within_all_valid", "run_dir", "manifest_sha256",
              "config_sha256", "dataset_manifest_sha256", "t3_stats_sha256",
              "error"]
    with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    paths.write_json_atomic(prefix.with_suffix(".json"), {
        "schema": "r2-result-ranking-v1",
        "runs_root": str(args.runs_root),
        "n_manifests": len(rows),
        "n_complete": len(valid),
        "ranking_rule": "model, then selection ascending, then config id, then seed; "
                        "incomplete/failed runs are retained but not ranked",
        "rows": out_rows,
    })
    print(json.dumps({"n_manifests": len(rows), "n_complete": len(valid),
                      "csv": str(prefix.with_suffix(".csv"))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
