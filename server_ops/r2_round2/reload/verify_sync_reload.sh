#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
SYNC="${R2_SYNC_MANIFEST_RELOAD:-$PROJECT_ROOT/remote_jobs/r2_round2/sync_manifest_reload_20261215.json}"
OUT="${R2_SYNC_VERIFY_RELOAD_JSON:-$R2_OUT_ROOT/sync_verify_reload.json}"
python -m src.r2_round2.verify_sync_reload --manifest "$SYNC" --json-out "$OUT"
