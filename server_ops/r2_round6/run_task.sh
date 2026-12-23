#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: run_task.sh <task_id>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
TASK_FILE="$R2_TASK_DIR/${TASK_ID}.json"
[ -f "$TASK_FILE" ] || { echo "missing task file: $TASK_FILE" >&2; exit 2; }
MODEL="$("$R2_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$TASK_FILE")"
PHYS="$("$R2_PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("" if d.get("physical_gpu") is None else d["physical_gpu"])' "$TASK_FILE")"
[ -n "$PHYS" ] || { echo "round-6 task needs a physical GPU" >&2; exit 3; }
# Range 0-6, respect outer visibility set, explicit empty set refused, R2_PHYSICAL_GPU consistent.
r2_check_task_gpu "$PHYS" || exit 4
PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:?set R2_PREFLIGHT_JSON from preflight.sh}"
[ -f "$PREFLIGHT_JSON" ] || { echo "missing preflight receipt: $PREFLIGHT_JSON" >&2; exit 6; }
# Validate the server receipt (including per-config HGT shared init and GPU0 RNG check)
# before any training process starts.
"$R2_PYTHON" -B -m src.r2_round6.preflight --validate-receipt "$PREFLIGHT_JSON" \
  --task-file "$TASK_FILE" --batch "${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round6/batch_search.json}" \
  --origin-batch "${R2_ORIGIN_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round6/batch_search.json}" \
  --task-dir "$R2_TASK_DIR" --runs-root "$R2_OUT_ROOT/runs" \
  --selection-dir "$R2_SELECTION_DIR" --sync-manifest "$R2_SYNC_MANIFEST" \
  --physical-gpu "$PHYS" >/dev/null || { echo "preflight receipt validation failed" >&2; exit 6; }
# Required free memory: max(floor, ceil(measured train/eval peak + headroom)).
REQ_MIB="$("$R2_PYTHON" -B - "$PREFLIGHT_JSON" "$R2_MIN_FREE_MIB" "$R2_HEADROOM_MIB" <<'PY'
import sys
from src.r2_round6 import preflight
info = preflight.required_free_memory(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
print(info["required_free_mib"])
PY
)"
if [ -z "$REQ_MIB" ]; then echo "missing required free memory value" >&2; exit 5; fi
case "$REQ_MIB" in *[!0-9]*) echo "bad required free memory value: $REQ_MIB" >&2; exit 5;; esac
FREE="$(nvidia-smi --id="$PHYS" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
case "$FREE" in ''|*[!0-9]*) echo "cannot query free memory on GPU $PHYS" >&2; exit 5;; esac
echo "GPU $PHYS free=${FREE} MiB required=${REQ_MIB} MiB (floor=${R2_MIN_FREE_MIB}, preflight_peak_plus_headroom=${R2_HEADROOM_MIB})"
[ "$FREE" -ge "$REQ_MIB" ] || { echo "GPU $PHYS free=${FREE} MiB too low (required ${REQ_MIB} MiB)" >&2; exit 5; }
export CUDA_VISIBLE_DEVICES="$PHYS"
export R2_PHYSICAL_GPU="$PHYS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [ "${R2_LAUNCH_DRY_RUN:-0}" = "1" ]; then
  echo "DRY_RUN_OK task=$TASK_ID model=$MODEL gpu=$PHYS required_free_mib=$REQ_MIB free_mib=$FREE"
  exit 0
fi
exec "$R2_PYTHON" -m src.r2_round6.train_model --task-file "$TASK_FILE" \
  --out-root "$R2_OUT_ROOT" --processed-root "$PROJECT_ROOT/processed" --device cuda:0
