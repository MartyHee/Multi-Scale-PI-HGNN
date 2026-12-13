#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
OUT="${R2_PREFLIGHT_JSON:-outputs/r2_baseline/preflight/preflight_$(date -u +%Y%m%dT%H%M%SZ)_$$.json}"
mkdir -p "$(dirname "$OUT")"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m src.r2_baseline.preflight \
  --server \
  --processed-root "$PROJECT_ROOT/processed" \
  --task-dir "$R2_TASK_DIR" \
  --batch "${R2_BATCH:-remote_jobs/r2_baseline/batch_search.json}" \
  --sync-manifest "${R2_SYNC_MANIFEST:-remote_jobs/r2_baseline/sync_manifest.json}" \
  --json-out "$OUT"
echo "PREFLIGHT_RECEIPT=$OUT"
echo "export R2_PREFLIGHT_JSON=$OUT"
