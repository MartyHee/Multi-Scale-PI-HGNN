#!/usr/bin/env bash
set -euo pipefail
TASK_ID="${1:?usage: recover.sh <task_id> [physical_gpu_0_7]}"
[ "$#" -le 2 ] || { echo "STOP too many arguments: usage recover.sh <task_id> [physical_gpu_0_7]" >&2; exit 4; }
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
ORIG_VIS="${CUDA_VISIBLE_DEVICES-__UNSET__}"
OUTER_DECL="${OURS_G_PHYSICAL_GPU:-}"
if [ "$#" -ge 2 ]; then
  PHYS="${2:-}"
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
RD="$OURS_G_OUT_ROOT/runs/$TASK_ID"
[ -f "$RD/run_manifest.json" ] || { echo "missing manifest: $RD" >&2; exit 4; }
[ -n "${OURS_G_PREFLIGHT_JSON:-}" ] && [ -f "$OURS_G_PREFLIGHT_JSON" ] || { echo "missing OURS_G_PREFLIGHT_JSON" >&2; exit 4; }
TASK_FILE="$OURS_G_TASK_DIR/${TASK_ID}.json"
[ -f "$TASK_FILE" ] || { echo "missing task file: $TASK_FILE" >&2; exit 4; }
DECISION="$("$OURS_G_PYTHON" -B - "$RD" "$TASK_ID" "$TASK_FILE" "$OURS_G_PREFLIGHT_JSON" "$PHYS" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from src.ours_r1_g_paired import paths, integrity, preflight as gpf
rd = Path(sys.argv[1]).resolve(); tid = sys.argv[2]; tf = Path(sys.argv[3])
recp = Path(sys.argv[4]); phys = int(sys.argv[5])
task = paths.read_json(tf)
if task.get("task_id") != tid:
    raise SystemExit("STOP task id/file mismatch")
rv = gpf.validate_receipt(recp, offline=False)
if rv.get("result") != "PASS":
    raise SystemExit("STOP preflight receipt rejected for recovery")
probe_problem = gpf.require_cuda_single_card_problem(paths.read_json(recp))
if probe_problem:
    raise SystemExit("STOP recovery requires cuda_single_card preflight receipt: " + probe_problem)
m = paths.read_json(rd / "run_manifest.json")
status = m.get("status")
if rd.joinpath("TASK_COMPLETE.json").exists():
    probs, info = integrity.validate_training_run(rd, task, allow_test_fixture=False,
                                                   require_completion=True, check_receipt=True)
    if not probs and info.get("ok"):
        raise SystemExit("STOP valid completed task must not be overwritten or retrained")
    raise SystemExit("STOP existing invalid TASK_COMPLETE preserved for audit")
if status == "COMPLETE":
    print("RECONCILE")
elif status == "RUNNING":
    rprobs, rinfo = integrity.inspect_resume_run(rd, task, allow_test_fixture=False)
    if rprobs:
        raise SystemExit("STOP invalid resume state: " + "; ".join(rprobs[:5]))
    if rinfo.get("required_gpu") != phys:
        raise SystemExit(f"STOP resume identity requires physical GPU {rinfo.get('required_gpu')} != {phys}")
    print("RESUME")
else:
    raise SystemExit(f"STOP cannot resume status {status!r}; only valid RUNNING or COMPLETE-finalization reconciliation")
PY
)"
case "$DECISION" in
  RESUME)
    export CUDA_VISIBLE_DEVICES="$PHYS" OURS_G_PHYSICAL_GPU="$PHYS"
    export OURS_G_RESUME="$RD/checkpoints/last.pt"
    exec bash "$SCRIPT_DIR/run_task.sh" "$TASK_ID"
    ;;
  RECONCILE)
    export CUDA_VISIBLE_DEVICES="$PHYS" OURS_G_PHYSICAL_GPU="$PHYS"
    exec "$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.run_task --reconcile-completed \
      --task-file "$TASK_FILE" --out-root "$OURS_G_OUT_ROOT" --preflight-receipt "$OURS_G_PREFLIGHT_JSON"
    ;;
  *) echo "STOP unexpected recovery decision: $DECISION" >&2; exit 4 ;;
esac
