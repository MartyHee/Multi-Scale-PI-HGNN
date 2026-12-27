#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
"$R2_PYTHON" -m src.r2_round7.make_seed_tasks --selection-dir "$R2_SELECTION_DIR" --runs-root "$R2_OUT_ROOT/runs" \
  --out-dir "$PROJECT_ROOT/remote_jobs/r2_round7" --batch round7_r7_seed_20261227
