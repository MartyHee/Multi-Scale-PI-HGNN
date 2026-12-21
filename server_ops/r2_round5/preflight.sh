#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && [ "$CUDA_VISIBLE_DEVICES" != "0" ]; then
  echo "preflight requires CUDA_VISIBLE_DEVICES=0" >&2; exit 4
fi
if [ -n "${R2_PHYSICAL_GPU:-}" ] && [ "$R2_PHYSICAL_GPU" != "0" ]; then
  echo "preflight requires R2_PHYSICAL_GPU=0" >&2; exit 4
fi
OUT="${R2_PREFLIGHT_JSON:-$R2_OUT_ROOT/preflight/preflight_$(date -u +%Y%m%dT%H%M%SZ)_$$.json}"
mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 R2_PHYSICAL_GPU=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
"$R2_PYTHON" -m src.r2_round5.preflight --server \
  --processed-root "$PROJECT_ROOT/processed" \
  --task-dir "$R2_TASK_DIR" --batch "$R2_BATCH" \
  --sync-manifest "$R2_SYNC_MANIFEST" --json-out "$OUT"
echo "PREFLIGHT_RECEIPT=$OUT"
echo "export R2_PREFLIGHT_JSON=$OUT"
