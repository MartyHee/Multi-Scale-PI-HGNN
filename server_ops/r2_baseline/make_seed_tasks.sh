#!/usr/bin/env bash
# Usage: make_seed_tasks.sh <frozen selection.json>
set -euo pipefail
SEL="${1:?usage: make_seed_tasks.sh <selection.json> [batch_id]}"
BATCH="${2:-round1_r2_seed_20261213}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
python -m src.r2_baseline.make_seed_tasks \
  --selection "$SEL" \
  --out-dir "$PROJECT_ROOT/remote_jobs/r2_baseline" \
  --batch "$BATCH"
