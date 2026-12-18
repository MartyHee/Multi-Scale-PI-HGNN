#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
"$R2_PYTHON" -m src.r2_round4.make_seed_tasks --selection-dir "$R2_SELECTION_DIR" --runs-root "$R2_OUT_ROOT/runs" \
  --out-dir "$PROJECT_ROOT/remote_jobs/r2_round4" --batch round4_r4_seed_20261218
