#!/usr/bin/env bash
# Prepared one-shot T3 final-test command. NOT executed by cc.
# Requires explicit user authorization; test/blocked is read only after the
# Python entry passes its manifest/data/checkpoint checks.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/_load_config.sh"

if [ "${T3_FINAL_TEST_AUTHORIZED:-0}" != "1" ]; then
  echo "REFUSED: set T3_FINAL_TEST_AUTHORIZED=1 only after explicit user approval." >&2
  exit 2
fi
if [ -z "${T3_FINAL_TEST_NOTE:-}" ]; then
  echo "REFUSED: set T3_FINAL_TEST_NOTE to the authorization note/date." >&2
  exit 2
fi

MANIFEST="${MANIFEST:-$PROJECT_ROOT/remote_jobs/three_topology_fe_v2/manifests/final_eval_t3_36_v2.json}"
OUT="${OUT_ROOT:-$PROJECT_ROOT/outputs/three_topology_fe_v2/final_eval/final_test_$(date -u +%Y%m%dT%H%M%SZ)}"
DEVICE="${DEVICE:-cuda:0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
mkdir -p "$(dirname "$OUT")"

echo "config_file : ${THREE_TOPO_SERVER_CONFIG:-<unset>}"
echo "device      : $DEVICE (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>})"
echo "out         : $OUT"
echo "manifest    : $MANIFEST"

"$PYTHON" -B "$PROJECT_ROOT/scripts/three_topology_fe_v2/eval_t3_final_test_v2.py" \
  --mode final_test \
  --manifest "$MANIFEST" \
  --project-root "$PROJECT_ROOT" \
  --package-root "$PACKAGE_ROOT" \
  --processed-root "$PROCESSED_ROOT" \
  --formal-output-root "$THREE_TOPO_FORMAL_OUTPUT_ROOT" \
  --checkpoint-source server \
  --device "$DEVICE" \
  --out "$OUT" \
  --batch-size "$BATCH_SIZE" \
  --save-predictions \
  --execute-final-test \
  --authorization-note "$T3_FINAL_TEST_NOTE"
