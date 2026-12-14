#!/usr/bin/env bash
set -euo pipefail
SEL="${1:?usage: make_seed_tasks.sh <selection.json> [batch]}"
BATCH="${2:-round2_r2_seed_20261214}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
python -m src.r2_round2.make_seed_tasks --selection "$SEL" \
  --out-dir "$PROJECT_ROOT/remote_jobs/r2_round2" --batch "$BATCH"
