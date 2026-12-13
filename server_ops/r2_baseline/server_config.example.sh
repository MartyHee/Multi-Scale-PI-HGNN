#!/usr/bin/env bash
# Copy to server_config.sh and adjust only if the project path differs.
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/miniconda/Bishe/Multi-Scale-PI-HGNN}"
export CONDA_ENV="${CONDA_ENV:-pi_hgnn}"
export R2_OUT_ROOT="${R2_OUT_ROOT:-$PROJECT_ROOT/outputs/r2_baseline}"
export R2_TASK_DIR="${R2_TASK_DIR:-$PROJECT_ROOT/remote_jobs/r2_baseline/tasks}"
export R2_BATCH="${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_baseline/batch_search.json}"
export R2_SYNC_MANIFEST="${R2_SYNC_MANIFEST:-$PROJECT_ROOT/remote_jobs/r2_baseline/sync_manifest.json}"
# Prefer a unique receipt from preflight.sh; do not default to a shared file.
export R2_PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:-}"
export PATH="$HOME/miniconda/envs/$CONDA_ENV/bin:$PATH"
