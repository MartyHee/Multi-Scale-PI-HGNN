#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
r2_check_task_gpu 0 || exit 4
OUT="${OURS_P_PREFLIGHT_JSON:-$OURS_P_OUT_ROOT/preflight/preflight_$(date -u +%Y%m%dT%H%M%SZ)_$$.json}"
if [[ -e "$OUT" || -L "$OUT" ]]; then echo "STOP existing receipt"; exit 1; fi
mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0 R2_PHYSICAL_GPU=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
"$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.preflight --server --json-out "$OUT"
export OURS_P_PREFLIGHT_JSON="$OUT"
echo "PREFLIGHT_RECEIPT=$OUT"
echo "export OURS_P_PREFLIGHT_JSON=$OUT"
