#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/miniconda/Bishe/Multi-Scale-PI-HGNN}"
export CONDA_ENV="${CONDA_ENV:-pi_hgnn}"
export OURS_P_OUT_ROOT="${OURS_P_OUT_ROOT:-$PROJECT_ROOT/outputs/ours_study1_p}"
export OURS_P_TASK_DIR="${OURS_P_TASK_DIR:-$PROJECT_ROOT/remote_jobs/ours_r1_diagnostic/tasks}"
export OURS_P_BATCH="${OURS_P_BATCH:-$PROJECT_ROOT/remote_jobs/ours_r1_diagnostic/batch_p.json}"
export OURS_P_SYNC_MANIFEST="${OURS_P_SYNC_MANIFEST:-$PROJECT_ROOT/remote_jobs/ours_r1_diagnostic/sync_manifest.json}"
export OURS_P_PREFLIGHT_JSON="${OURS_P_PREFLIGHT_JSON:-}"
export OURS_P_MIN_FREE_MIB="${OURS_P_MIN_FREE_MIB:-2000}"
export OURS_P_HEADROOM_MIB="${OURS_P_HEADROOM_MIB:-1024}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export PYTHONDONTWRITEBYTECODE=1
CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
if [ ! -f "$CONDA_SH" ]; then echo "missing conda init script: $CONDA_SH" >&2; exit 4; fi
set +u
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate "$CONDA_ENV"
set -u
if [ -z "${CONDA_PREFIX:-}" ] || [ "$(basename "$CONDA_PREFIX")" != "$CONDA_ENV" ]; then
  echo "conda env $CONDA_ENV not activated (CONDA_PREFIX=${CONDA_PREFIX:-})" >&2; exit 4
fi
export OURS_P_PYTHON="$CONDA_PREFIX/bin/python"
if [ ! -x "$OURS_P_PYTHON" ]; then echo "missing activated python: $OURS_P_PYTHON" >&2; exit 4; fi
export PATH="$CONDA_PREFIX/bin:$PATH"
if [ "$(command -v python || true)" != "$OURS_P_PYTHON" ]; then
  echo "python on PATH is not activated env python: $(command -v python || true) != $OURS_P_PYTHON" >&2; exit 4
fi
export R2_PYDEPS="$PROJECT_ROOT/local_backups/r2_round2_pydeps"
export PYTHONPATH="$R2_PYDEPS:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
r2_check_task_gpu() {
  local phys="$1"
  case "$phys" in 0|1|2|3|4|5|6) ;; *) echo "bad GPU $phys (GPU7 forbidden)" >&2; return 3;; esac
  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    local raw="${CUDA_VISIBLE_DEVICES}"
    if [[ -z "${raw//[[:space:]]/}" ]]; then echo "empty CUDA_VISIBLE_DEVICES refused (no visible GPU)" >&2; return 4; fi
    local _v _has=0
    IFS=',' read -r -a _r2_vis <<< "$raw"
    for _v in "${_r2_vis[@]}"; do
      _v="${_v//[[:space:]]/}"
      if [[ -z "$_v" || ! "$_v" =~ ^[0-9]+$ ]]; then echo "invalid CUDA_VISIBLE_DEVICES entry in '$raw'" >&2; return 4; fi
      if [ "$_v" = "$phys" ]; then _has=1; fi
    done
    if [ "$_has" -ne 1 ]; then echo "task GPU $phys outside visible set CUDA_VISIBLE_DEVICES=$raw" >&2; return 4; fi
  fi
  if [[ -v R2_PHYSICAL_GPU && -n "${R2_PHYSICAL_GPU:-}" && "$R2_PHYSICAL_GPU" != "$phys" ]]; then
    echo "R2_PHYSICAL_GPU conflicts with task GPU $phys" >&2; return 4
  fi
  return 0
}
