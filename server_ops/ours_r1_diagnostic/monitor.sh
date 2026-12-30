#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
BATCH="${1:-$OURS_P_BATCH}"
"$OURS_P_PYTHON" -B - "$OURS_P_OUT_ROOT" "$BATCH" <<'PY'
import json, sys
from pathlib import Path
# Resolve repository root from the batch path (remote_jobs/ours_r1_diagnostic/batch_p.json)
# so this monitor body works both from shell and from read-only audit harnesses.
repo = Path(sys.argv[2]).resolve().parents[2]
if str(repo) not in sys.path:
    sys.path.insert(0, str(repo))
from src.ours_r1_diagnostic import task_state
root = Path(sys.argv[1]); batch = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
for t in batch["tasks"]:
    tid = t["task_id"]
    st = task_state.inspect_task_status(root, tid)
    print(f"{tid}\t{st['status']}\t{st['size_bytes']}")
PY
