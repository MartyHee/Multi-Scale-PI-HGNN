#!/usr/bin/env bash
# Read-only readiness check for the frozen T3 final-eval manifest.
# No dataset, test/blocked response or label is read.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/_load_config.sh"

MANIFEST="${MANIFEST:-$PROJECT_ROOT/remote_jobs/three_topology_fe_v2/manifests/final_eval_t3_36_v2.json}"
OUT="${OUT_ROOT:-$PROJECT_ROOT/outputs/three_topology_fe_v2/final_eval/readiness_$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$(dirname "$OUT")"

echo "config_file : ${THREE_TOPO_SERVER_CONFIG:-<unset>}"
echo "project_root: $PROJECT_ROOT"
echo "package_root: $PACKAGE_ROOT"
echo "processed   : $PROCESSED_ROOT"
echo "formal_out  : $THREE_TOPO_FORMAL_OUTPUT_ROOT"
echo "manifest    : $MANIFEST"
echo "out         : $OUT"

"$PYTHON" -B "$PROJECT_ROOT/scripts/three_topology_fe_v2/check_t3_final_eval_v2.py" \
  --manifest "$MANIFEST" \
  --project-root "$PROJECT_ROOT" \
  --package-root "$PACKAGE_ROOT" \
  --processed-root "$PROCESSED_ROOT" \
  --formal-output-root "$THREE_TOPO_FORMAL_OUTPUT_ROOT" \
  --checkpoint-source server \
  --out "$OUT"
