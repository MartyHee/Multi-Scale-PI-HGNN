#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/miniconda/Bishe/Multi-Scale-PI-HGNN}"
export CONDA_ENV="${CONDA_ENV:-pi_hgnn}"
export R2_OUT_ROOT="${R2_OUT_ROOT:-$PROJECT_ROOT/outputs/r2_round6}"
export R2_TASK_DIR="${R2_TASK_DIR:-$PROJECT_ROOT/remote_jobs/r2_round6/tasks}"
export R2_BATCH="${R2_BATCH:-$PROJECT_ROOT/remote_jobs/r2_round6/batch_search.json}"
export R2_SYNC_MANIFEST="${R2_SYNC_MANIFEST:-$PROJECT_ROOT/remote_jobs/r2_round6/sync_manifest.json}"
export R2_SELECTION_DIR="${R2_SELECTION_DIR:-$R2_OUT_ROOT/selection}"
export R2_PREFLIGHT_JSON="${R2_PREFLIGHT_JSON:-}"
export R2_MIN_FREE_MIB="${R2_MIN_FREE_MIB:-2000}"
export R2_HEADROOM_MIB="${R2_HEADROOM_MIB:-1024}"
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

# Respect the caller's GPU visibility set. An explicitly empty set disables
# all GPUs and is refused; an unset set means no outer restriction.
r2_check_task_gpu() {
  local phys="$1"
  case "$phys" in 0|1|2|3|4|5|6) ;; *) echo "bad GPU $phys (GPU7 forbidden)" >&2; return 3;; esac
  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    local raw="${CUDA_VISIBLE_DEVICES}"
    if [[ -z "${raw//[[:space:]]/}" ]]; then
      echo "empty CUDA_VISIBLE_DEVICES refused (no visible GPU)" >&2
      return 4
    fi
    local _r2_vis _v _has=0
    IFS=',' read -r -a _r2_vis <<< "$raw"
    for _v in "${_r2_vis[@]}"; do
      _v="${_v//[[:space:]]/}"
      if [[ -z "$_v" || ! "$_v" =~ ^[0-9]+$ ]]; then
        echo "invalid CUDA_VISIBLE_DEVICES entry in '$raw'" >&2
        return 4
      fi
      if [ "$_v" = "$phys" ]; then _has=1; fi
    done
    if [ "$_has" -ne 1 ]; then
      echo "task GPU $phys outside visible set CUDA_VISIBLE_DEVICES=$raw" >&2
      return 4
    fi
  fi
  if [[ -v R2_PHYSICAL_GPU && -n "${R2_PHYSICAL_GPU:-}" && "$R2_PHYSICAL_GPU" != "$phys" ]]; then
    echo "R2_PHYSICAL_GPU conflicts with task GPU $phys" >&2
    return 4
  fi
  return 0
}
