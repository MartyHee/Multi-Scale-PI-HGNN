#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
OUT="${1:-$OURS_G_OUT_ROOT/aggregate}"
[ ! -e "$OUT" ] || { echo "STOP aggregate output exists: $OUT" >&2; exit 1; }
exec "$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.aggregate --out-root "$OURS_G_OUT_ROOT" --out-dir "$OUT"
