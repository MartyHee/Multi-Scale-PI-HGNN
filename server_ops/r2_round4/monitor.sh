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
for p in sorted(root.glob("*/run_manifest.json")):
    try:
        m = json.loads(p.read_text())
    except Exception as e:
        print(p.parent.name, "manifest_error", e); continue
    print(p.parent.name, m.get("status"), "best_epoch", m.get("best_epoch"),
          "best_val", m.get("best_val"), "reload_ok", m.get("reload_ok"))
PY
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader || true
