#!/usr/bin/env bash
# Validation-only rehearsal of the benchmark evaluation path.  No test access.
set -euo pipefail
MODEL="${1:?usage: benchmark_rehearsal.sh <mlp|linearno|ridge_pod>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
SEL="$R2_OUT_ROOT/selection/${MODEL}.json"
python -m src.r2_baseline.benchmark_eval \
  --model "$MODEL" --selection "$SEL" \
  --runs-root "$R2_OUT_ROOT/runs" \
  --val-rehearsal --device cpu \
  --out "$R2_OUT_ROOT/rehearsal/${MODEL}_val.json"
