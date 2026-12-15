#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
mkdir -p "$R2_SELECTION_DIR"
for m in gino transolver transolver_plus; do
  python -m src.r2_round3.select --model "$m" --runs-root "$R2_OUT_ROOT/runs" \
    --out "$R2_SELECTION_DIR/$m.json"
done
