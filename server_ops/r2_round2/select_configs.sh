#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
mkdir -p "$R2_OUT_ROOT/selection"
for m in extratrees xgboost histgb deeponet; do
  python -m src.r2_round2.select --model "$m" --runs-root "$R2_OUT_ROOT/runs" \
    --out "$R2_OUT_ROOT/selection/$m.json"
done
