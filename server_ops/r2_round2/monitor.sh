#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
python - <<'PY'
import json, subprocess, os
from pathlib import Path
root=Path(os.environ.get("R2_OUT_ROOT", "outputs/r2_round2")) / "runs"
for p in sorted(root.rglob("run_manifest.json")):
    m=json.loads(p.read_text()); i=m.get("identity",{})
    print(f"{i.get('task_id'):42s} {m.get('status'):16s} {m.get('eval_selection', m.get('selection_metric'))}")
try:
    print(subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,memory.total","--format=csv,noheader"],text=True))
except Exception: pass
PY
