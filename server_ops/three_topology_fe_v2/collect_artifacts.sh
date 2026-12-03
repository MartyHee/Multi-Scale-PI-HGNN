#!/usr/bin/env bash
# Collect ONE FE v2 batch's lightweight artifacts.
#   bash server_ops/three_topology_fe_v2/collect_artifacts.sh <job.yaml|BATCH_ID>
# Default: $PROJECT_ROOT/remote_artifacts/fe_v2_<batch>_artifacts.tar.gz
# Existing targets are never overwritten.  The archive is built in a unique
# temporary file, checked with gzip/tar, and only then published under OUT_TAR.
# Missing/failed tasks or a failed integrity check leave a clearly named
# *.failed.<timestamp> temporary file, never a success-looking final archive.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_load_config.sh"
ARG="${1:-}"
[ -n "$ARG" ] || { echo "Usage: bash $0 <job.yaml|BATCH_ID>" >&2; exit 2; }
case "$ARG" in
  *.yaml|*.yml) BATCH_ID=$("$PYTHON" -B "$THREE_TOPO_HERE/_job_parse.py" --batch "$ARG") ;;
  *) BATCH_ID="$ARG" ;;
esac
export BATCH_ID
MANIFEST="$THREE_TOPO_MANIFEST_ROOT/$BATCH_ID.json"
[ -f "$MANIFEST" ] || { echo "frozen manifest not found: $MANIFEST" >&2; exit 2; }
"$PYTHON" -B "$THREE_TOPO_HERE/_batch_manifest.py" --batch "$BATCH_ID" --verify || exit 2

OUT_TAR="${OUT_TAR:-$PROJECT_ROOT/remote_artifacts/fe_v2_${BATCH_ID}_artifacts.tar.gz}"
# Git-Bash/GNU tar needs POSIX drive paths (/d/...), not D:/...; no-op on Linux.
case "$OUT_TAR" in
  [A-Za-z]:/*) command -v cygpath >/dev/null 2>&1 && OUT_TAR="$(cygpath -u "$OUT_TAR")" ;;
esac
mkdir -p "$(dirname "$OUT_TAR")"
if [ -e "$OUT_TAR" ]; then
  echo "REFUSE: archive already exists: $OUT_TAR" >&2
  echo "Use OUT_TAR=<new path> to write elsewhere." >&2
  exit 3
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE"/{manifests,configs,processed,code,summary,batch}

cp "$MANIFEST" "$STAGE/manifests/batch_manifest.json"
cp -a "$PROJECT_ROOT/remote_jobs/three_topology_fe_v2" "$STAGE/manifests/jobs"
# Copy the effective protocol/ledger/split/stats/config/schema named by the
# frozen manifest, and verify each hash before archiving.  This is deliberately
# not a copy of the old default splits/stats directories.
"$PYTHON" -B "$THREE_TOPO_HERE/_collect_inputs.py"   --manifest "$MANIFEST" --stage "$STAGE"   --processed-root "$PROCESSED_ROOT" --project-root "$PROJECT_ROOT" || exit 2
if [ "${THREE_TOPO_SKIP_GIT:-0}" = "1" ]; then
  echo "not_queried_local_collect" > "$STAGE/code/CODE_VERSION.txt"
else
  git -C "$PROJECT_ROOT" rev-parse HEAD > "$STAGE/code/CODE_VERSION.txt" 2>/dev/null || echo unknown > "$STAGE/code/CODE_VERSION.txt"
  git -C "$PROJECT_ROOT" status --porcelain >> "$STAGE/code/CODE_VERSION.txt" 2>/dev/null || true
fi
"$PYTHON" - <<'PY' > "$STAGE/code/ENV.txt" 2>&1 || true
import sys, torch, torch_geometric, numpy, sklearn
print("python", sys.version.split()[0]); print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torch_geometric", torch_geometric.__version__, "numpy", numpy.__version__, "sklearn", sklearn.__version__)
PY

SUM_JSON="$STAGE/summary/batch_summary.json"
set +e
"$PYTHON" -B "$THREE_TOPO_HERE/summarize_batch.py" --batch "$BATCH_ID" --json > "$SUM_JSON"
SUM_RC=$?
set -e
"$PYTHON" -B "$THREE_TOPO_HERE/_batch_manifest.py" --batch "$BATCH_ID" --effective > "$STAGE/manifests/TASKS.tsv"

INCOMPLETE=0
[ "$SUM_RC" -eq 0 ] || INCOMPLETE=1
"$PYTHON" - "$SUM_JSON" "$STAGE" <<'PY' || INCOMPLETE=1
import json, shutil, sys
from pathlib import Path
summ = json.load(open(sys.argv[1], encoding="utf-8"))
stage = Path(sys.argv[2])
req_grad = ["STATUS.json","TASK.json","console.log","run_log.json","summary.json",
            "train_log.csv","slice_metrics.json","checkpoints/best.pt","checkpoints/last.pt"]
req_ml = ["STATUS.json","TASK.json","console.log","summary.json","slice_metrics.json","ml_fit.json"]
slices = ("design_val","load_val","joint_val")
def missing(dst, req):
    miss = [f for f in req if not (dst / f).is_file()]
    for s in slices:
        if not any((dst / f"val_predictions_{s}.{ext}").is_file() for ext in ("json","npz")):
            miss.append(f"val_predictions_{s}.json|npz")
    return miss
bad = 0
supersedes = []
for r in summ["rows"]:
    src = Path(r.get("run_dir", ""))
    dst = stage / "batch" / r["topology"] / r["worker"] / r["run"]
    if r.get("resolved_by") and src.is_dir():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        req = req_grad if r["kind"] == "gradient" else req_ml + [f"ml_{r['run']}.pkl"]
        for f in missing(dst, req):
            print(f"MISSING required: {dst / f}", file=sys.stderr); bad = 1
        if r.get("superseded_by"):
            supersedes.append(f"{r['topology']}/{r['worker']}/{r['run']} <- {r['superseded_by']}")
    else:
        print(f"NOT RESOLVED: {r['topology']}/{r['worker']}/{r['run']} state={r.get('state')}",
              file=sys.stderr); bad = 1
(stage / "batch" / "SUPERSEDES.txt").write_text("\n".join(supersedes) + ("\n" if supersedes else ""),
                                                encoding="utf-8")
raise SystemExit(0 if bad == 0 else 1)
PY
[ $? -eq 0 ] || INCOMPLETE=1

( cd "$STAGE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
NFILES=$(wc -l < "$STAGE/SHA256SUMS")
OUT_DIR="$(dirname "$OUT_TAR")"; OUT_BASE="$(basename "$OUT_TAR")"
TMP_TAR="$(mktemp "$OUT_DIR/.${OUT_BASE}.tmp.XXXXXX")"
FAILED_TAR="$OUT_DIR/${OUT_BASE}.failed.$(date -u +%Y%m%dT%H%M%SZ).$$"
cleanup_tmp() { [ -f "$TMP_TAR" ] && rm -f "$TMP_TAR" || true; }
trap cleanup_tmp EXIT

tar -czf "$TMP_TAR" -C "$STAGE" .
if ! gzip -t "$TMP_TAR"; then
  mv "$TMP_TAR" "$FAILED_TAR"; trap - EXIT
  echo "FAILED archive gzip integrity; kept temporary failure file: $FAILED_TAR" >&2
  exit 1
fi
if ! tar -tzf "$TMP_TAR" >/dev/null; then
  mv "$TMP_TAR" "$FAILED_TAR"; trap - EXIT
  echo "FAILED archive tar readability; kept temporary failure file: $FAILED_TAR" >&2
  exit 1
fi
TAR_FILES=$(tar -tzf "$TMP_TAR" | grep -vc '/$' || true)
if [ "$TAR_FILES" -ne "$((NFILES + 1))" ]; then
  mv "$TMP_TAR" "$FAILED_TAR"; trap - EXIT
  echo "FAILED archive file count: tar=$TAR_FILES expected=$((NFILES + 1)); kept $FAILED_TAR" >&2
  exit 1
fi
if [ "$INCOMPLETE" -ne 0 ]; then
  mv "$TMP_TAR" "$FAILED_TAR"; trap - EXIT
  echo "INCOMPLETE batch: temporary failure archive kept at $FAILED_TAR; no final archive published." >&2
  exit 1
fi
mv "$TMP_TAR" "$OUT_TAR"; trap - EXIT
echo "artifacts: $OUT_TAR"
echo "outer_sha256: $(sha256sum "$OUT_TAR" | awk '{print $1}')"
echo "files: $NFILES"
