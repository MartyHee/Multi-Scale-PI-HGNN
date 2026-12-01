#!/usr/bin/env bash
# Val-only rehearsal for the frozen T3 final-eval manifest.
# Uses design_val/load_val/joint_val only; it cannot construct test/blocked.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/_load_config.sh"

MANIFEST="${MANIFEST:-$PROJECT_ROOT/remote_jobs/three_topology_fe_v2/manifests/final_eval_t3_36_v2.json}"
OUT="${OUT_ROOT:-$PROJECT_ROOT/outputs/three_topology_fe_v2/final_eval/val_rehearsal_$(date -u +%Y%m%dT%H%M%SZ)}"
DEVICE="${DEVICE:-cuda:0}"
PER_SLICE="${PER_SLICE:-3}"
BATCH_SIZE="${BATCH_SIZE:-4}"
mkdir -p "$(dirname "$OUT")"

echo "config_file : ${THREE_TOPO_SERVER_CONFIG:-<unset>}"
echo "device      : $DEVICE (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>})"
echo "out         : $OUT"

"$PYTHON" -B "$PROJECT_ROOT/scripts/three_topology_fe_v2/eval_t3_final_test_v2.py" \
  --mode val_rehearsal \
  --manifest "$MANIFEST" \
  --project-root "$PROJECT_ROOT" \
  --package-root "$PACKAGE_ROOT" \
  --processed-root "$PROCESSED_ROOT" \
  --formal-output-root "$THREE_TOPO_FORMAL_OUTPUT_ROOT" \
  --checkpoint-source server \
  --device "$DEVICE" \
  --out "$OUT" \
  --rehearsal-per-slice "$PER_SLICE" \
  --batch-size "$BATCH_SIZE" \
  --save-predictions
