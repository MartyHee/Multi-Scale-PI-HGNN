#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
MODE="${1:-full}"
OUT="${2:-$R2_OUT_ROOT/packages/results_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).tar.gz}"
python -m src.r2_round3.package_results --runs-root "$R2_OUT_ROOT/runs" \
  --out "$OUT" --mode "$MODE" --selection-dir "$R2_SELECTION_DIR"
python -m src.r2_round3.verify_package --tar "$OUT" \
  --expected "$OUT.expected.json" --json-out "${OUT%.tar.gz}.verify.json"
echo "$OUT"
