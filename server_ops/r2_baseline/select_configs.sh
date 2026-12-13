#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
SEL_DIR="$R2_OUT_ROOT/selection"
mkdir -p "$SEL_DIR"
python -m src.r2_baseline.select --model mlp --runs-root "$R2_OUT_ROOT/runs" \
  --out "$SEL_DIR/mlp.json"
python -m src.r2_baseline.select --model linearno --runs-root "$R2_OUT_ROOT/runs" \
  --out "$SEL_DIR/linearno.json"
python -m src.r2_baseline.select --model ridge_pod --runs-root "$R2_OUT_ROOT/runs" \
  --out "$SEL_DIR/ridge_pod.json"
