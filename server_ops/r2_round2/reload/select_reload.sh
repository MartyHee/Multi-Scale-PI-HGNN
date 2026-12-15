#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
export R2_SUPPLEMENT_ROOT="${R2_SUPPLEMENT_ROOT:-$R2_OUT_ROOT/reload_supplement}"
mkdir -p "$R2_SELECTION_DIR"
for m in extratrees xgboost histgb; do
  python -m src.r2_round2.select --model "$m" --runs-root "$R2_OUT_ROOT/runs" \
    --out "$R2_SELECTION_DIR/$m.json"
done
python -m src.r2_round2.select_supplement --model deeponet \
  --runs-root "$R2_OUT_ROOT/runs" --supplement-root "$R2_SUPPLEMENT_ROOT" \
  --out "$R2_SELECTION_DIR/deeponet.json"
