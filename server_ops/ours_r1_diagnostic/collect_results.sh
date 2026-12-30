#!/usr/bin/env bash
set -euo pipefail
PACKAGE="${1:?usage: collect_results.sh <package.tar.gz>}"
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
SIDE="$PACKAGE.sha256"
EXPECTED="$PACKAGE.expected.json"
for p in "$PACKAGE" "$SIDE" "$EXPECTED"; do
  if [ -e "$p" ] || [ -L "$p" ]; then echo "STOP existing package artifact: $p" >&2; exit 1; fi
done
mkdir -p "$(dirname "$PACKAGE")"
"$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.package_results \
  --mode full --out-root "$OURS_P_OUT_ROOT" --out-tar "$PACKAGE"
"$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.verify_package \
  --mode full --package "$PACKAGE"
SHA="$(sha256sum "$PACKAGE" | awk '{print $1}')"
echo "RESULT_PACKAGE=$PACKAGE"
echo "RESULT_PACKAGE_SHA256=$SHA"
echo "RESULT_PACKAGE_SIDECAR=$SIDE"
echo "RESULT_PACKAGE_EXPECTED=$EXPECTED"
