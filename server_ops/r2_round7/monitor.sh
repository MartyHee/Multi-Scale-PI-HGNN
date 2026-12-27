#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
"$R2_PYTHON" - "$R2_OUT_ROOT/runs" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
if not root.exists():
    print("no runs directory")
    raise SystemExit(0)
import csv
for p in sorted(root.glob("*/run_manifest.json")):
    try:
        m = json.loads(p.read_text())
    except Exception as e:
        print(p.parent.name, "manifest_error", e); continue
    base = [p.parent.name, m.get("status"), "epochs", m.get("epochs_completed"),
            "best_epoch", m.get("best_epoch"), "best_val", m.get("best_val"),
            "reload_ok", m.get("reload_ok")]
    logp = p.parent / "train_log.csv"
    if logp.is_file():
        try:
            with logp.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            if rows:
                last = rows[-1]
                cols = ["epoch", "train_loss", "val_selection", "best_val",
                        "improved", "no_improve", "grad_norm", "epoch_sec"]
                base.append({k: last.get(k) for k in cols if k in last})
        except Exception as e:
            base.append({"log_error": str(e)})
    print(*base)
PY
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
