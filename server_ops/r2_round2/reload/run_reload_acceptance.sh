#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
export R2_SUPPLEMENT_ROOT="${R2_SUPPLEMENT_ROOT:-$R2_OUT_ROOT/reload_supplement}"
TASKS=("$@")
if [ "${#TASKS[@]}" -eq 0 ]; then
  TASKS=(r2_search_deeponet_C1_s20261117 r2_search_deeponet_C2_s20261117 \
         r2_search_deeponet_C3_s20261117 r2_search_deeponet_C4_s20261117)
fi
for TASK_ID in "${TASKS[@]}"; do
  echo "=== reload acceptance: $TASK_ID ==="
  CUDA_VISIBLE_DEVICES=0 R2_PHYSICAL_GPU=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python -m src.r2_round2.reload_acceptance \
    --run-dir "$R2_OUT_ROOT/runs/$TASK_ID" \
    --supplement-root "$R2_SUPPLEMENT_ROOT" ${R2_RELOAD_EXTRA_ARGS:-}
done
