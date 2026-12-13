#!/usr/bin/env bash
# First item: MLP C1 seed 20261117 on physical GPU 0.
set -euo pipefail
exec bash "$(dirname "$0")/run_task.sh" r2_search_mlp_C1_s20261117
