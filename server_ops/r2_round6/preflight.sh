#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
# GPU0 must be inside the caller's visibility set; an explicit empty set is refused.
r2_check_task_gpu 0 || exit 4
OUT="${R2_PREFLIGHT_JSON:-$R2_OUT_ROOT/preflight/preflight_$(date -u +%Y%m%dT%H%M%SZ)_$$.json}"
mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Bind this one preflight child to physical GPU0 only; do not export GPU0 binding.
CUDA_VISIBLE_DEVICES=0 R2_PHYSICAL_GPU=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
"$R2_PYTHON" -B -m src.r2_round6.preflight --server \
  --processed-root "$PROJECT_ROOT/processed" \
  --task-dir "$R2_TASK_DIR" --batch "$R2_BATCH" \
  --sync-manifest "$R2_SYNC_MANIFEST" --json-out "$OUT"
export R2_PREFLIGHT_JSON="$OUT"
echo "PREFLIGHT_RECEIPT=$OUT"
echo "export R2_PREFLIGHT_JSON=$OUT"
