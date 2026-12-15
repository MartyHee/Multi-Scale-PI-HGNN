#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/miniconda/Bishe/Multi-Scale-PI-HGNN}"
export CONDA_ENV="${CONDA_ENV:-pi_hgnn}"
export R2_OUT_ROOT="${R2_OUT_ROOT:-$PROJECT_ROOT/outputs/r2_round3}"
export R2_TASK_DIR="${R2_TASK_DIR:-$PROJECT_ROOT/remote_jobs/r2_round3/tasks}"
export R2_BATCH="${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round3/batch_search.json}"
export R2_SYNC_MANIFEST="${R2_SYNC_MANIFEST:-$PROJECT_ROOT/remote_jobs/r2_round3/sync_manifest.json}"
export R2_SELECTION_DIR="${R2_SELECTION_DIR:-$R2_OUT_ROOT/selection}"
export R2_PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:-}"
export R2_MIN_FREE_MIB="${R2_MIN_FREE_MIB:-2000}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH="$HOME/miniconda/envs/$CONDA_ENV/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [ -d "$PROJECT_ROOT/local_backups/r2_round2_pydeps" ]; then
  export PYTHONPATH="$PROJECT_ROOT/local_backups/r2_round2_pydeps:$PYTHONPATH"
fi
