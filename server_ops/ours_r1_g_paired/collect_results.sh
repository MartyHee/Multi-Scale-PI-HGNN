#!/usr/bin/env bash
set -euo pipefail
PKG="${1:?usage: collect_results.sh <remote_artifacts/.../results_full.tar.gz>}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
[ ! -e "$PKG" ] || { echo "STOP package exists: $PKG" >&2; exit 1; }
exec "$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.package_results --out-root "$OURS_G_OUT_ROOT" --package "$PKG" --mode full
