#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: resume.sh <task_id>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
TASK_FILE="$R2_TASK_DIR/${TASK_ID}.json"
RUN_DIR="$R2_OUT_ROOT/runs/${TASK_ID}"
LAST="$RUN_DIR/checkpoints/last.pt"
[ -f "$TASK_FILE" ] && [ -f "$LAST" ] || { echo "missing task/last checkpoint" >&2; exit 2; }
MODEL="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$TASK_FILE")"
[ "$MODEL" = "deeponet" ] || { echo "resume is DeepONet-only (tree fits are atomic)" >&2; exit 3; }
PHYS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["physical_gpu"])' "$TASK_FILE")"
case "$PHYS" in 0|1|2|3|4|5|6) ;; *) echo "bad GPU $PHYS" >&2; exit 3;; esac
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a _vis <<< "$CUDA_VISIBLE_DEVICES"
  _has=0; for _v in "${_vis[@]}"; do [ "$_v" = "$PHYS" ] && _has=1; done
  [ "$_has" -eq 1 ] || { echo "GPU outside visible set" >&2; exit 4; }
fi
export CUDA_VISIBLE_DEVICES="$PHYS" R2_PHYSICAL_GPU="$PHYS"
PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:?set R2_PREFLIGHT_JSON}"
python -m src.r2_round2.preflight --validate-receipt "$PREFLIGHT_JSON" \
  --task-file "$TASK_FILE" --physical-gpu "$PHYS" \
  --batch "${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round2/batch_search.json}" \
  --origin-batch "${R2_ORIGIN_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round2/batch_search.json}" \
  --selection-dir "$R2_SELECTION_DIR" --sync-manifest "$R2_SYNC_MANIFEST" \
  >/dev/null || { echo "preflight receipt validation failed" >&2; exit 6; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python -m src.r2_round2.train_deeponet --task-file "$TASK_FILE" \
  --out-root "$R2_OUT_ROOT" --processed-root "$PROJECT_ROOT/processed" \
  --device cuda:0 --resume "$LAST"
