#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
[ -d "$R2_PYDEPS" ] || { echo "missing $R2_PYDEPS (isolated pandas dependency)"; exit 4; }
[ -f "$OURS_P_SYNC_MANIFEST" ] || { echo "missing sync manifest: $OURS_P_SYNC_MANIFEST" >&2; exit 4; }
[ -f "${OURS_P_SYNC_MANIFEST%.json}.sha256" ] || { echo "missing sync sidecar" >&2; exit 4; }
"$OURS_P_PYTHON" -B -m src.ours_r1_diagnostic.verify_sync --manifest "$OURS_P_SYNC_MANIFEST"
CUDA_VISIBLE_DEVICES=0 "$OURS_P_PYTHON" -B - <<'PY'
import hashlib, os, sys, json
from pathlib import Path
import numpy, torch, pandas
from src.ours_r1_diagnostic import paths
print("python_exe", sys.executable, "conda_prefix", os.environ.get("CONDA_PREFIX"))
expected = os.environ["OURS_P_PYTHON"]
if not os.path.samefile(sys.executable, expected):
    raise SystemExit(f"wrong interpreter: {sys.executable} != {expected}")
pydeps = os.path.realpath(os.environ["R2_PYDEPS"])
if pydeps not in [os.path.realpath(p) for p in sys.path]:
    raise SystemExit(f"isolated pydeps not on sys.path: {pydeps}")
pandas_file = os.path.realpath(pandas.__file__)
isolated = os.path.join(pydeps, "pandas")
if os.path.isdir(isolated) and not pandas_file.startswith(isolated + os.sep):
    raise SystemExit(f"pandas not loaded from isolated pydeps: {pandas_file}")
print("python", sys.version.split()[0], "numpy", numpy.__version__,
      "pandas", pandas.__version__, "pandas_file", pandas_file)
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available(), "visible", torch.cuda.device_count())
try:
    import torch_geometric, scipy
    print("torch_geometric", torch_geometric.__version__, "scipy", scipy.__version__)
except Exception as exc:
    print("torch_geometric/scipy unavailable:", exc)
if torch.cuda.is_available():
    if torch.cuda.device_count() != 1:
        raise SystemExit("server environment check requires exactly one visible CUDA GPU (GPU0)")
    print("gpu0", torch.cuda.get_device_name(0))
for k, rel in (("dataset_manifest_sha256", "dataset_manifest.json"),
               ("t3_stats_sha256", "T3/stats/train_stats.json"),
               ("loader_sha256", "v3_loader.py"),
               ("data_spec_sha256", "data_spec.md")):
    p = paths.PROCESSED / rel
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if h != paths.EXPECTED_DATA[k]:
        raise SystemExit(f"data identity mismatch {k}: {h}")
for k, spec in paths.ARCHIVES.items():
    h = hashlib.sha256()
    with open(spec["path"], "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != spec["sha256"]:
        raise SystemExit(f"archive identity mismatch {k}: {h.hexdigest()}")
print("DATA_AND_ARCHIVE_HASHES_OK")
PY
echo "ENV_OK python=$OURS_P_PYTHON out_root=$OURS_P_OUT_ROOT"
