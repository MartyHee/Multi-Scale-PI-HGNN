#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
MODE="${1:-full}"
OUT="${2:-$R2_OUT_ROOT/packages/results_${MODE}_$(date +%Y%m%dT%H%M%SZ).tar.gz}"
SEL="${R2_SELECTION_DIR:-$R2_OUT_ROOT/selection}"
cd "$PROJECT_ROOT"
python -m src.r2_baseline.package_results \
  --runs-root "$R2_OUT_ROOT/runs" \
  --out "$OUT" \
  --mode "$MODE" \
  --selection-dir "$SEL"
python -m src.r2_baseline.verify_package --tar "$OUT" \
  --expected "$OUT.expected.json" \
  --json-out "${OUT%.tar.gz}.verify.json"
echo "$OUT"
