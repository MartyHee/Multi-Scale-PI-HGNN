#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
TAR="${1:?usage: verify_package_reload.sh <package.tar.gz> [expected.json]}"
EXPECTED="${2:-$TAR.expected.json}"
ARGS=(--tar "$TAR" --json-out "${TAR%.tar.gz}.offline_verify.json")
if [ -f "$EXPECTED" ]; then ARGS+=(--expected "$EXPECTED"); fi
python -m src.r2_round2.verify_results_supplement "${ARGS[@]}"
