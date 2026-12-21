#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/miniconda/Bishe/Multi-Scale-PI-HGNN}"
export CONDA_ENV="${CONDA_ENV:-pi_hgnn}"
export R2_OUT_ROOT="${R2_OUT_ROOT:-$PROJECT_ROOT/outputs/r2_round5}"
export R2_TASK_DIR="${R2_TASK_DIR:-$PROJECT_ROOT/remote_jobs/r2_round5/tasks}"
export R2_BATCH="${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round5/batch_search.json}"
export R2_SYNC_MANIFEST="${R2_SYNC_MANIFEST:-$PROJECT_ROOT/remote_jobs/r2_round5/sync_manifest.json}"
export R2_SELECTION_DIR="${R2_SELECTION_DIR:-$R2_OUT_ROOT/selection}"
export R2_PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:-}"
export R2_MIN_FREE_MIB="${R2_MIN_FREE_MIB:-2000}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
if [ ! -f "$CONDA_SH" ]; then
  echo "missing conda init script: $CONDA_SH" >&2
  exit 4
fi
# shellcheck disable=SC1090
set +u
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u
if [ -z "${CONDA_PREFIX:-}" ] || [ "$(basename "$CONDA_PREFIX")" != "$CONDA_ENV" ]; then
  echo "conda env $CONDA_ENV not activated (CONDA_PREFIX=${CONDA_PREFIX:-})" >&2
  exit 4
fi
export R2_PYTHON="$CONDA_PREFIX/bin/python"
if [ ! -x "$R2_PYTHON" ]; then
  echo "missing activated python: $R2_PYTHON" >&2
  exit 4
fi
# Use the activated env python only; never prepend legacy $HOME/miniconda/envs paths.
export PATH="$CONDA_PREFIX/bin:$PATH"
if [ "$(command -v python || true)" != "$R2_PYTHON" ]; then
  echo "python on PATH is not activated env python: $(command -v python || true) != $R2_PYTHON" >&2
  exit 4
fi
export R2_PYDEPS="$PROJECT_ROOT/local_backups/r2_round2_pydeps"
export PYTHONPATH="$R2_PYDEPS:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
