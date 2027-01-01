#!/usr/bin/env bash
set -euo pipefail
VARIANT="${1:?usage: diagnose.sh <G1|G2|G3> <20261118|20261119> [physical_gpu_0_7]}"
SEED="${2:?usage: diagnose.sh <G1|G2|G3> <20261118|20261119> [physical_gpu_0_7]}"
[ "$#" -le 3 ] || { echo "STOP too many arguments: usage diagnose.sh <G1|G2|G3> <20261118|20261119> [physical_gpu_0_7]" >&2; exit 4; }
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
[[ "$VARIANT" =~ ^G[123]$ ]] || { echo "variant must be G1/G2/G3" >&2; exit 4; }
[[ "$SEED" =~ ^2026111[89]$ ]] || { echo "paired seed must be 20261118 or 20261119" >&2; exit 4; }
ORIG_VIS="${CUDA_VISIBLE_DEVICES-__UNSET__}"
OUTER_DECL="${OURS_G_PHYSICAL_GPU:-}"
if [ "$#" -ge 3 ]; then
  PHYS="${3:-}"
  [ -n "$PHYS" ] || { echo "STOP empty physical GPU argument refused" >&2; exit 4; }
elif [ -n "$OUTER_DECL" ]; then
  PHYS="$OUTER_DECL"
elif [ "$ORIG_VIS" != "__UNSET__" ]; then
  [ -n "${ORIG_VIS//[[:space:]]/}" ] || { echo "STOP explicit empty CUDA_VISIBLE_DEVICES refused" >&2; exit 4; }
  IFS=',' read -r -a _vis <<< "$ORIG_VIS"
  PHYS="${_vis[0]//[[:space:]]/}"
else
  PHYS="0"
fi
[[ "$PHYS" =~ ^[0-7]$ ]] || { echo "physical GPU must be 0-7: $PHYS" >&2; exit 4; }
if [ "$ORIG_VIS" != "__UNSET__" ]; then
  [ -n "${ORIG_VIS//[[:space:]]/}" ] || { echo "STOP explicit empty CUDA_VISIBLE_DEVICES refused" >&2; exit 4; }
  IFS=',' read -r -a _vis <<< "$ORIG_VIS"
  FOUND=0
  for _v in "${_vis[@]}"; do
    _v="${_v//[[:space:]]/}"
    [[ "$_v" =~ ^[0-7]$ ]] || { echo "STOP invalid/unauthorized visible GPU '$_v' in '$ORIG_VIS'" >&2; exit 4; }
    [ "$_v" = "$PHYS" ] && FOUND=1
  done
  [ "$FOUND" -eq 1 ] || { echo "STOP physical GPU $PHYS not in external visible set $ORIG_VIS" >&2; exit 4; }
fi
r2_check_task_gpu "$PHYS" || exit 4
TASK_ID="study1g_${VARIANT}_s${SEED}"
TR="$OURS_G_OUT_ROOT/runs/$TASK_ID"
OUT="$OURS_G_OUT_ROOT/diagnostics/$TASK_ID"
[ -d "$TR" ] || { echo "missing training run: $TR" >&2; exit 4; }
[ ! -e "$OUT" ] || { echo "STOP diagnostic output exists: $OUT" >&2; exit 1; }
[ -n "${OURS_G_PREFLIGHT_JSON:-}" ] && [ -f "$OURS_G_PREFLIGHT_JSON" ] || { echo "missing OURS_G_PREFLIGHT_JSON" >&2; exit 4; }
export CUDA_VISIBLE_DEVICES="$PHYS" OURS_G_PHYSICAL_GPU="$PHYS"
export OURS_G_OUT_ROOT="${OURS_G_OUT_ROOT}"
exec "$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.diagnostics --variant "$VARIANT" --training-run "$TR" --out-dir "$OUT" --device cuda:0 --preflight-receipt "$OURS_G_PREFLIGHT_JSON"
