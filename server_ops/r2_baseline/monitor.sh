#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
python server_ops/r2_baseline/monitor.py --runs-root "$R2_OUT_ROOT/runs" "$@"
