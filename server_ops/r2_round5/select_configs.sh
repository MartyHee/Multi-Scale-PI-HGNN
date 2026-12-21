#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
mkdir -p "$R2_SELECTION_DIR"
for m in meshgraphnets graphgps; do
  "$R2_PYTHON" -m src.r2_round5.select --model "$m" --runs-root "$R2_OUT_ROOT/runs" \
    --out "$R2_SELECTION_DIR/$m.json"
done
