#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
if [ -n "${R2_PREFLIGHT_JSON:-}" ]; then
  python -m src.r2_baseline.preflight --validate-receipt "$R2_PREFLIGHT_JSON" \
    --task-file "$R2_TASK_DIR/r2_search_ridge_pod_C1.json" \
    --batch "${R2_BATCH:-remote_jobs/r2_baseline/batch_search.json}" \
    --sync-manifest "${R2_SYNC_MANIFEST:-remote_jobs/r2_baseline/sync_manifest.json}" \
    >/dev/null || { echo "preflight receipt validation failed" >&2; exit 6; }
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec python -m src.r2_baseline.ridge_pod \
  --all-configs \
  --out-root "$R2_OUT_ROOT" \
  --processed-root "$PROJECT_ROOT/processed"
