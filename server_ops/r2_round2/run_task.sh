#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: run_task.sh <task_id>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
TASK_FILE="$R2_TASK_DIR/${TASK_ID}.json"
[ -f "$TASK_FILE" ] || { echo "missing task file: $TASK_FILE" >&2; exit 2; }
MODEL="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$TASK_FILE")"
PHYS="$(python -c 'import json,sys; d=json.load(open(sys.argv[1])); print("" if d.get("physical_gpu") is None else d["physical_gpu"])' "$TASK_FILE")"
if [ "$MODEL" = "deeponet" ]; then
  [ -n "$PHYS" ] || { echo "deeponet task needs a physical GPU" >&2; exit 3; }
  case "$PHYS" in 0|1|2|3|4|5|6) ;; *) echo "bad GPU $PHYS" >&2; exit 3;; esac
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
  export CUDA_VISIBLE_DEVICES="$PHYS"
  export R2_PHYSICAL_GPU="$PHYS"
  FREE="$(nvidia-smi --id="$PHYS" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
  case "$FREE" in ''|*[!0-9]*) echo "cannot query free memory on GPU $PHYS" >&2; exit 5;; esac
  [ "$FREE" -ge "$R2_MIN_FREE_MIB" ] || { echo "GPU $PHYS free=${FREE} MiB too low" >&2; exit 5; }
fi
PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:?set R2_PREFLIGHT_JSON from preflight.sh}"
EXTRA=(); [ -n "$PHYS" ] && EXTRA+=(--physical-gpu "$PHYS")
python -m src.r2_round2.preflight --validate-receipt "$PREFLIGHT_JSON" \
  --task-file "$TASK_FILE" --batch "${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round2/batch_search.json}" \
  --origin-batch "${R2_ORIGIN_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round2/batch_search.json}" \
  --selection-dir "$R2_SELECTION_DIR" --sync-manifest "$R2_SYNC_MANIFEST" \
  "${EXTRA[@]}" >/dev/null || { echo "preflight receipt validation failed" >&2; exit 6; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [ "$MODEL" = "deeponet" ]; then
  exec python -m src.r2_round2.train_deeponet --task-file "$TASK_FILE" \
    --out-root "$R2_OUT_ROOT" --processed-root "$PROJECT_ROOT/processed" --device cuda:0
else
  exec python -m src.r2_round2.train_tree --task-file "$TASK_FILE" \
    --out-root "$R2_OUT_ROOT" --processed-root "$PROJECT_ROOT/processed"
fi
