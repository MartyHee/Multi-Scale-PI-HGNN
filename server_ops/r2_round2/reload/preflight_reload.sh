#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
export R2_SUPPLEMENT_ROOT="${R2_SUPPLEMENT_ROOT:-$R2_OUT_ROOT/reload_supplement}"
RECEIPT="${1:-${R2_PREFLIGHT_JSON:-}}"
[ -n "$RECEIPT" ] || { echo "usage: preflight_reload.sh <receipt.json> (or set R2_PREFLIGHT_JSON)" >&2; exit 2; }
ORIGIN_BATCH="${R2_ORIGIN_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round2/batch_search.json}"
SYNC="${R2_SYNC_MANIFEST_RELOAD:-$PROJECT_ROOT/remote_jobs/r2_round2/sync_manifest_reload_20261215.json}"
ARGS=(--validate-receipt "$RECEIPT" --batch "$R2_BATCH" --origin-batch "$ORIGIN_BATCH" \
      --selection-dir "$R2_SELECTION_DIR" --supplement-root "$R2_SUPPLEMENT_ROOT" \
      --runs-root "$R2_OUT_ROOT/runs" \
      --sync-manifest "$SYNC")
if [ -n "${R2_TASK_FILE:-}" ]; then ARGS+=(--task-file "$R2_TASK_FILE"); fi
if [ -n "${R2_PHYSICAL_GPU:-}" ]; then ARGS+=(--physical-gpu "$R2_PHYSICAL_GPU"); fi
if [ "${R2_ALLOW_FIXTURE:-0}" = "1" ]; then ARGS+=(--allow-fixture); fi
python -m src.r2_round2.preflight_reload "${ARGS[@]}"
