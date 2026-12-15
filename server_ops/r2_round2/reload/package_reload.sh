#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
export R2_SUPPLEMENT_ROOT="${R2_SUPPLEMENT_ROOT:-$R2_OUT_ROOT/reload_supplement}"
MODE="${1:-full}"
OUT="${2:-$R2_OUT_ROOT/packages/results_${MODE}_$(date -u +%Y%m%dT%H%M%SZ).tar.gz}"
if [ "$MODE" = "full" ] && [ -z "${R2_S5_RESIDENT_BYTES:-}" ]; then
  echo "full collection requires R2_S5_RESIDENT_BYTES measured from runs directory" >&2
  exit 7
fi
python -m src.r2_round2.package_results_supplement \
  --runs-root "$R2_OUT_ROOT/runs" --out "$OUT" --mode "$MODE" \
  --selection-dir "$R2_SELECTION_DIR" --supplement-root "$R2_SUPPLEMENT_ROOT"
python -m src.r2_round2.verify_results_supplement --tar "$OUT" \
  --expected "$OUT.expected.json" --json-out "${OUT%.tar.gz}.verify.json"
echo "$OUT"
