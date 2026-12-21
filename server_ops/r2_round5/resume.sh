#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: resume.sh <task_id>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
RUN_DIR="$R2_OUT_ROOT/runs/$TASK_ID"
TASK_FILE="$R2_TASK_DIR/${TASK_ID}.json"
[ -d "$RUN_DIR" ] || { echo "missing run dir: $RUN_DIR" >&2; exit 2; }
[ -f "$TASK_FILE" ] || { echo "missing task file: $TASK_FILE" >&2; exit 2; }
STAGE="$("$R2_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("stage",""))' "$TASK_FILE")"
MODEL="$("$R2_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["model"])' "$TASK_FILE")"
PHYS="$("$R2_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1]))["physical_gpu"])' "$TASK_FILE")"
BATCH_ID="$("$R2_PYTHON" -c 'import json,sys;print(json.load(open(sys.argv[1])).get("batch_id",""))' "$TASK_FILE")"
case "$STAGE" in
  search)
    BATCH="${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round5/batch_search.json}"
    ORIGIN="$PROJECT_ROOT/remote_jobs/r2_round5/batch_search.json"
    ;;
  seed)
    BATCH="$PROJECT_ROOT/remote_jobs/r2_round5/batch_${BATCH_ID}.json"
    ORIGIN="${R2_SEARCH_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round5/batch_search.json}"
    [ -f "$BATCH" ] || { echo "missing seed batch for task stage=seed: $BATCH" >&2; exit 2; }
    ;;
  *) echo "unknown task stage: $STAGE" >&2; exit 2;;
esac
case "$PHYS" in 0|1|2|3|4|5|6) ;; *) echo "bad GPU $PHYS (GPU7 forbidden)" >&2; exit 3;; esac
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  IFS=',' read -r -a _vis <<< "$CUDA_VISIBLE_DEVICES"
  if [ "${#_vis[@]}" -eq 1 ] && [ "${_vis[0]}" != "$PHYS" ]; then
    echo "CUDA_VISIBLE_DEVICES conflicts with task GPU $PHYS" >&2; exit 4
  fi
  _has=0; for _v in "${_vis[@]}"; do [ "$_v" = "$PHYS" ] && _has=1; done
  [ "$_has" -eq 1 ] || { echo "task GPU $PHYS outside visible set" >&2; exit 4; }
fi
if [ -n "${R2_PHYSICAL_GPU:-}" ] && [ "$R2_PHYSICAL_GPU" != "$PHYS" ]; then
  echo "R2_PHYSICAL_GPU conflicts with task GPU $PHYS" >&2; exit 4
fi
export CUDA_VISIBLE_DEVICES="$PHYS" R2_PHYSICAL_GPU="$PHYS" CUBLAS_WORKSPACE_CONFIG=:4096:8
FREE="$(nvidia-smi --id="$PHYS" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
case "$FREE" in ''|*[!0-9]*) echo "cannot query free memory on GPU $PHYS" >&2; exit 5;; esac
[ "$FREE" -ge "$R2_MIN_FREE_MIB" ] || { echo "GPU $PHYS free=${FREE} MiB too low" >&2; exit 5; }
PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:?set R2_PREFLIGHT_JSON}"
"$R2_PYTHON" -m src.r2_round5.preflight --validate-receipt "$PREFLIGHT_JSON" \
  --task-file "$TASK_FILE" --batch "$BATCH" --origin-batch "$ORIGIN" \
  --task-dir "$R2_TASK_DIR" --runs-root "$R2_OUT_ROOT/runs" \
  --selection-dir "$R2_SELECTION_DIR" --sync-manifest "$R2_SYNC_MANIFEST" \
  --physical-gpu "$PHYS" >/dev/null || { echo "preflight receipt validation failed" >&2; exit 6; }
exec "$R2_PYTHON" -m src.r2_round5.train_model --task-file "$TASK_FILE" \
  --out-root "$R2_OUT_ROOT" --processed-root "$PROJECT_ROOT/processed" \
  --device cuda:0 --resume "$RUN_DIR/checkpoints/last.pt"
