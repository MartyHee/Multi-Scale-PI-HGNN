#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: run_task.sh <task_id>}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
PHYS="${OURS_G_PHYSICAL_GPU:-}"
VIS="${CUDA_VISIBLE_DEVICES-__UNSET__}"
if [ "$VIS" = "__UNSET__" ]; then
  [ -n "$PHYS" ] || { echo "missing OURS_G_PHYSICAL_GPU/CUDA_VISIBLE_DEVICES" >&2; exit 4; }
  export CUDA_VISIBLE_DEVICES="$PHYS"
else
  [ -n "${VIS//[[:space:]]/}" ] || { echo "explicit empty CUDA_VISIBLE_DEVICES refused" >&2; exit 4; }
  [[ "$VIS" =~ ^[0-7]$ ]] || { echo "single visible physical GPU required, got '$VIS'" >&2; exit 4; }
  if [ -n "$PHYS" ] && [ "$PHYS" != "$VIS" ]; then echo "OURS_G_PHYSICAL_GPU=$PHYS != CUDA_VISIBLE_DEVICES=$VIS" >&2; exit 4; fi
  PHYS="$VIS"
  export CUDA_VISIBLE_DEVICES="$PHYS"
fi
[[ "$PHYS" =~ ^[0-7]$ ]] || { echo "physical GPU must be 0-7: $PHYS" >&2; exit 4; }
export OURS_G_PHYSICAL_GPU="$PHYS"
TASK_FILE="$OURS_G_TASK_DIR/${TASK_ID}.json"
[ -f "$TASK_FILE" ] || { echo "task file missing: $TASK_FILE" >&2; exit 4; }
[ -n "${OURS_G_PREFLIGHT_JSON:-}" ] && [ -f "$OURS_G_PREFLIGHT_JSON" ] || { echo "missing OURS_G_PREFLIGHT_JSON" >&2; exit 4; }
"$OURS_G_PYTHON" -B - "$TASK_FILE" "$TASK_ID" <<'PY'
import json,sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.ours_r1_g_paired import make_tasks
tf=Path(sys.argv[1]); t=json.loads(tf.read_text(encoding='utf-8'))
if t.get('task_id')!=sys.argv[2]: raise SystemExit('task id/file mismatch')
if t.get('mode')!='formal' or t.get('fixture') is not False or t.get('smoke') is not False: raise SystemExit('non-formal task refused')
if tf.read_bytes()!=make_tasks.canonical_json_bytes(t): raise SystemExit('task file bytes not canonical')
PY
ARGS=(--task-file "$TASK_FILE" --out-root "$OURS_G_OUT_ROOT" --device cuda:0 --preflight-receipt "$OURS_G_PREFLIGHT_JSON")
if [ -n "${OURS_G_RESUME:-}" ]; then
  [[ "$OURS_G_RESUME" = /* || "$OURS_G_RESUME" =~ ^[A-Za-z]:[\\/] ]] || { echo "resume path must be absolute: $OURS_G_RESUME" >&2; exit 4; }
  [ "$OURS_G_RESUME" = "$OURS_G_OUT_ROOT/runs/$TASK_ID/checkpoints/last.pt" ] || { echo "resume path mismatch" >&2; exit 4; }
  ARGS+=(--resume "$OURS_G_RESUME")
fi
exec "$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.run_task "${ARGS[@]}"
