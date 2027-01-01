#!/usr/bin/env bash
set -euo pipefail
export PROJECT_ROOT="${PROJECT_ROOT:-/home/miniconda/Bishe/Multi-Scale-PI-HGNN}"
export CONDA_ENV="${CONDA_ENV:-pi_hgnn}"
export OURS_G_OUT_ROOT="${OURS_G_OUT_ROOT:-$PROJECT_ROOT/outputs/ours_study1_g_paired}"
export OURS_G_TASK_DIR="${OURS_G_TASK_DIR:-$PROJECT_ROOT/remote_jobs/ours_r1_g_paired/tasks}"
export OURS_G_BATCH="${OURS_G_BATCH:-$PROJECT_ROOT/remote_jobs/ours_r1_g_paired/batch_g_paired.json}"
export OURS_G_SYNC_MANIFEST="${OURS_G_SYNC_MANIFEST:-$PROJECT_ROOT/remote_jobs/ours_r1_g_paired/sync_manifest.json}"
export OURS_G_PREFLIGHT_JSON="${OURS_G_PREFLIGHT_JSON:-}"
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
export OURS_G_PYTHON="$CONDA_PREFIX/bin/python"
if [ ! -x "$OURS_G_PYTHON" ]; then echo "missing activated python: $OURS_G_PYTHON" >&2; exit 4; fi
export R2_PYDEPS="${R2_PYDEPS:-$PROJECT_ROOT/local_backups/r2_round2_pydeps}"
export PYTHONPATH="$R2_PYDEPS:$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
# G batch supports physical GPUs 0-7 (including GPU7). No GPU0-only / GPU7-forbidden rule.
r2_check_task_gpu() {
  local phys="$1"
  case "$phys" in 0|1|2|3|4|5|6|7) ;; *) echo "bad physical GPU $phys (allowed 0-7)" >&2; return 3;; esac
  if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    local raw="${CUDA_VISIBLE_DEVICES}"
    if [[ -z "${raw//[[:space:]]/}" ]]; then echo "empty CUDA_VISIBLE_DEVICES refused" >&2; return 4; fi
    local _v _has=0
    IFS=',' read -r -a _r2_vis <<< "$raw"
    for _v in "${_r2_vis[@]}"; do
      _v="${_v//[[:space:]]/}"
      if [[ ! "$_v" =~ ^[0-7]$ ]]; then echo "invalid/unauthorized CUDA_VISIBLE_DEVICES entry '$_v' in '$raw'" >&2; return 4; fi
      if [ "$_v" = "$phys" ]; then _has=1; fi
    done
    if [ "$_has" -ne 1 ]; then echo "task GPU $phys outside visible set CUDA_VISIBLE_DEVICES=$raw" >&2; return 4; fi
  fi
  if [[ -v OURS_G_PHYSICAL_GPU && -n "${OURS_G_PHYSICAL_GPU:-}" && "$OURS_G_PHYSICAL_GPU" != "$phys" ]]; then
    echo "OURS_G_PHYSICAL_GPU conflicts with task GPU $phys" >&2; return 4
  fi
  return 0
}
