#!/usr/bin/env bash
set -euo pipefail
# Server stage 1 (fix2): verify environment + create ONE fresh preflight receipt, then STOP.
# No training, diagnostics, aggregate, packaging, or Git operation is launched here.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/server_config.example.sh" ]; then
  OPS_DIR="$SCRIPT_DIR"
else
  : "${PROJECT_ROOT:?set PROJECT_ROOT or copy this script beside server_config.example.sh}"
  OPS_DIR="$PROJECT_ROOT/server_ops/ours_r1_g_paired"
fi
source "$OPS_DIR/server_config.example.sh"
[ -n "${OURS_G_PREFLIGHT_JSON:-}" ] || { echo "STOP: export OURS_G_PREFLIGHT_JSON to a fresh receipt path" >&2; exit 4; }
[ ! -e "$OURS_G_PREFLIGHT_JSON" ] || { echo "STOP existing preflight receipt: $OURS_G_PREFLIGHT_JSON" >&2; exit 1; }
cd "$PROJECT_ROOT"
bash "$OPS_DIR/check_env.sh"
bash "$OPS_DIR/preflight.sh"
"$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.preflight --validate-receipt "$OURS_G_PREFLIGHT_JSON"
sha256sum "$OURS_G_PREFLIGHT_JSON"
echo "PREFLIGHT_ONLY_DONE_STOP: no training or diagnostics launched"
