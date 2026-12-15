#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
export R2_SUPPLEMENT_ROOT="${R2_SUPPLEMENT_ROOT:-$R2_OUT_ROOT/reload_supplement}"
SYNC="${R2_SYNC_MANIFEST_RELOAD:-$PROJECT_ROOT/remote_jobs/r2_round2/sync_manifest_reload_20261215.json}"
ORIGIN_BATCH="${R2_ORIGIN_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round2/batch_search.json}"
PREFLIGHT="${R2_PREFLIGHT_JSON:?set R2_PREFLIGHT_JSON}"
BATCH="${1:?usage: launch_deeponet_seed.sh <batch_round2_seed_deeponet.json>}"
shift || true
python -m src.r2_round2.supplement_seed_launch \
  --batch "$BATCH" --task-dir "$R2_TASK_DIR" \
  --runs-root "$R2_OUT_ROOT/runs" --out-root "$R2_OUT_ROOT" \
  --origin-batch "$ORIGIN_BATCH" --selection-dir "$R2_SELECTION_DIR" \
  --supplement-root "$R2_SUPPLEMENT_ROOT" --sync-manifest "$SYNC" \
  --preflight-receipt "$PREFLIGHT" \
  --processed-root "$PROJECT_ROOT/processed" "$@"
