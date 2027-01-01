#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
[ -n "${OURS_G_PREFLIGHT_JSON:-}" ] || { echo "set OURS_G_PREFLIGHT_JSON" >&2; exit 4; }
if [ -e "$OURS_G_PREFLIGHT_JSON" ]; then echo "STOP existing preflight receipt: $OURS_G_PREFLIGHT_JSON" >&2; exit 1; fi
# Respect existing external CUDA_VISIBLE_DEVICES; never widen an explicit empty/limited set.
ORIG_VIS="${CUDA_VISIBLE_DEVICES-__UNSET__}"
if [ "$ORIG_VIS" = "__UNSET__" ]; then
  PHYS="${OURS_G_PHYSICAL_GPU:-0}"
elif [ -z "${ORIG_VIS//[[:space:]]/}" ]; then
  echo "STOP explicit empty CUDA_VISIBLE_DEVICES refused" >&2; exit 4
else
  IFS=',' read -r -a _vis <<< "$ORIG_VIS"
  PHYSTOK=""
  for _v in "${_vis[@]}"; do
    _v="${_v//[[:space:]]/}"
    [[ "$_v" =~ ^[0-7]$ ]] || { echo "STOP invalid/unauthorized visible GPU '$_v' in '$ORIG_VIS'" >&2; exit 4; }
    if [ -z "$PHYSTOK" ]; then PHYSTOK="$_v"; fi
  done
  if [ -n "${OURS_G_PHYSICAL_GPU:-}" ]; then
    PHYS="$OURS_G_PHYSICAL_GPU"
    FOUND=0
    for _v in "${_vis[@]}"; do _v="${_v//[[:space:]]/}"; [ "$_v" = "$PHYS" ] && FOUND=1; done
    [ "$FOUND" -eq 1 ] || { echo "STOP OURS_G_PHYSICAL_GPU=$PHYS outside external visible set $ORIG_VIS" >&2; exit 4; }
  else
    PHYS="$PHYSTOK"
  fi
fi
[[ "$PHYS" =~ ^[0-7]$ ]] || { echo "preflight physical GPU must be 0-7: $PHYS" >&2; exit 4; }
export CUDA_VISIBLE_DEVICES="$PHYS" OURS_G_PHYSICAL_GPU="$PHYS"
mkdir -p "$(dirname "$OURS_G_PREFLIGHT_JSON")"
exec "$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.preflight --server --device cuda:0 --json-out "$OURS_G_PREFLIGHT_JSON"
