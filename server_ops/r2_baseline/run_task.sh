#!/usr/bin/env bash
# Run one frozen neural task on exactly one physical GPU (0-6).
set -euo pipefail
TASK_ID="${1:?usage: run_task.sh <task_id>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
TASK_FILE="$R2_TASK_DIR/${TASK_ID}.json"
[ -f "$TASK_FILE" ] || { echo "missing task file: $TASK_FILE" >&2; exit 2; }
PHYS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["physical_gpu"])' "$TASK_FILE")"
case "$PHYS" in
  0|1|2|3|4|5|6) ;;
  *) echo "refusing physical GPU $PHYS (allowed 0..6)" >&2; exit 3 ;;
esac

# Never widen an upper-level restriction.  A list is narrowed to the target;
# a different single card is refused.
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a _vis <<< "$CUDA_VISIBLE_DEVICES"
  if [ "${#_vis[@]}" -eq 1 ] && [ "${_vis[0]}" != "$PHYS" ]; then
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} conflicts with task GPU $PHYS" >&2
    exit 4
  fi
  _has=0
  for _v in "${_vis[@]}"; do [ "$_v" = "$PHYS" ] && _has=1; done
  [ "$_has" -eq 1 ] || { echo "task GPU $PHYS is outside visible set $CUDA_VISIBLE_DEVICES" >&2; exit 4; }
fi
if [ -n "${R2_PHYSICAL_GPU:-}" ] && [ "$R2_PHYSICAL_GPU" != "$PHYS" ]; then
  echo "R2_PHYSICAL_GPU=$R2_PHYSICAL_GPU conflicts with task GPU $PHYS" >&2
  exit 4
fi
export CUDA_VISIBLE_DEVICES="$PHYS"
export R2_PHYSICAL_GPU="$PHYS"

FREE="$(nvidia-smi --id="$PHYS" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
case "$FREE" in
  ''|*[!0-9]*) echo "cannot query free memory on GPU $PHYS" >&2; exit 5 ;;
esac
[ "$FREE" -ge "${R2_MIN_FREE_MIB:-2000}" ] || {
  echo "GPU $PHYS free=${FREE} MiB below ${R2_MIN_FREE_MIB:-2000}" >&2; exit 5; }

PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:?set R2_PREFLIGHT_JSON to a server PASS receipt}"
python -m src.r2_baseline.preflight --validate-receipt "$PREFLIGHT_JSON" \
  --task-file "$TASK_FILE" --physical-gpu "$PHYS" \
  --batch "${R2_BATCH:-remote_jobs/r2_baseline/batch_search.json}" \
  --origin-batch "${R2_ORIGIN_BATCH:-remote_jobs/r2_baseline/batch_search.json}" \
  --selection-dir "${R2_SELECTION_DIR:-outputs/r2_baseline/selection}" \
  --sync-manifest "${R2_SYNC_MANIFEST:-remote_jobs/r2_baseline/sync_manifest.json}" \
  >/dev/null || { echo "preflight receipt validation failed" >&2; exit 6; }

export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python -m src.r2_baseline.train_neural \
  --task-file "$TASK_FILE" \
  --out-root "$R2_OUT_ROOT" \
  --processed-root "$PROJECT_ROOT/processed" \
  --device cuda:0
