#!/usr/bin/env python
"""Print run status and optional GPU telemetry."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="outputs/r2_baseline/runs")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    rows = []
    for p in sorted(Path(args.runs_root).rglob("run_manifest.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        ident = m.get("identity", {})
        rows.append({"task": ident.get("task_id"), "model": ident.get("model"),
                     "config": ident.get("config_id"), "seed": ident.get("seed"),
                     "status": m.get("status"),
                     "selection": m.get("eval_selection", m.get("selection_metric")),
                     "best_epoch": m.get("best_epoch"),
                     "run": str(p.parent)})
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    print(f"{'task':42s} {'model':10s} {'cfg':3s} {'seed':9s} {'status':16s} {'selection':>10s}")
    for r in rows:
        print(f"{str(r['task']):42s} {str(r['model']):10s} {str(r['config']):3s} "
              f"{str(r['seed']):9s} {str(r['status']):16s} {str(r['selection']):>10s}")
    try:
        print("\nGPU:")
        print(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader"], text=True, timeout=10))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
