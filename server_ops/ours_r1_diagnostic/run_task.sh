#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: run_task.sh <task_id>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
TASK_FILE="${OURS_P_TASK_FILE:-$OURS_P_TASK_DIR/${TASK_ID}.json}"
if [ "$TASK_FILE" != "$OURS_P_TASK_DIR/${TASK_ID}.json" ]; then
  echo "OURS_P_TASK_FILE conflicts with task id/path: $TASK_FILE" >&2; exit 2
fi
[ -f "$TASK_FILE" ] || { echo "missing task file: $TASK_FILE" >&2; exit 2; }
PREFLIGHT_JSON="${OURS_P_PREFLIGHT_JSON:?set OURS_P_PREFLIGHT_JSON from preflight.sh}"
[ -f "$PREFLIGHT_JSON" ] || { echo "missing preflight receipt: $PREFLIGHT_JSON" >&2; exit 6; }
"$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.preflight --validate-receipt "$PREFLIGHT_JSON" >/dev/null \
  || { echo "preflight receipt validation failed" >&2; exit 6; }
r2_check_task_gpu 0 || exit 4
if [[ -v CUDA_VISIBLE_DEVICES && "${CUDA_VISIBLE_DEVICES//[[:space:]]/}" != "0" ]]; then
  echo "P batch formal tasks require CUDA_VISIBLE_DEVICES=0 only" >&2; exit 4
fi
REQ_MIB="$("$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.preflight --required-free-mib "$PREFLIGHT_JSON" | \
  "$OURS_P_PYTHON" -c 'import json,sys; print(json.load(sys.stdin)["required_free_mib"])')"
export OURS_P_REQUIRED_FREE_MIB="$REQ_MIB"
if [ "${OURS_P_LAUNCH_DRY_RUN:-0}" = "1" ]; then
  echo "DRY_RUN_OK task=$TASK_ID gpu=0 required_free_mib=$REQ_MIB NO_BUSINESS_OUTPUT"
  exit 0
fi
FREE="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
case "$FREE" in ''|*[!0-9]*) echo "cannot query free memory on GPU 0" >&2; exit 5;; esac
echo "GPU 0 free=${FREE} MiB required=${REQ_MIB} MiB"
[ "$FREE" -ge "$REQ_MIB" ] || { echo "GPU 0 free=${FREE} MiB too low (required ${REQ_MIB} MiB)" >&2; exit 5; }
export CUDA_VISIBLE_DEVICES=0 R2_PHYSICAL_GPU=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
exec "$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.run_task --task-file "$TASK_FILE" \
  --out-root "$OURS_P_OUT_ROOT" --device cuda:0 --preflight-receipt "$PREFLIGHT_JSON"
