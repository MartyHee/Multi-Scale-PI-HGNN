#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/server_config.example.sh"
cd "$PROJECT_ROOT"
if [ ! -d "$R2_PYDEPS" ]; then
  echo "missing $R2_PYDEPS (load before checking pandas)" >&2
  exit 4
fi
if [ ! -f "$R2_SYNC_MANIFEST" ] || [ ! -f "${R2_SYNC_MANIFEST%.json}.sha256" ]; then
  echo "missing sync manifest/sidecar under remote_jobs/r2_round6" >&2
  exit 4
fi
(cd "$(dirname "$R2_SYNC_MANIFEST")" && sha256sum -c "$(basename "${R2_SYNC_MANIFEST%.json}.sha256")")
"$R2_PYTHON" - <<'PY'
import os, sys, numpy, torch, pandas
print("python_exe", sys.executable)
print("conda_prefix", os.environ.get("CONDA_PREFIX"))
expected = os.environ["R2_PYTHON"]
if not os.path.samefile(sys.executable, expected):
    raise SystemExit(f"wrong interpreter: {sys.executable} != {expected}")
print("python", sys.version.split()[0], "numpy", numpy.__version__)
pydeps = os.path.realpath(os.environ["R2_PYDEPS"])
sys_paths = [os.path.realpath(p) for p in sys.path]
if pydeps not in sys_paths:
    raise SystemExit(f"isolated pydeps not on sys.path: {pydeps}")
pandas_file = os.path.realpath(pandas.__file__)
isolated_pandas = os.path.join(pydeps, "pandas")
if os.path.isdir(isolated_pandas) and not pandas_file.startswith(isolated_pandas + os.sep):
    raise SystemExit(f"pandas not loaded from isolated pydeps: {pandas_file}")
print("pandas", pandas.__version__, pandas_file)
print("pandas_isolated_from_pydeps", pandas_file.startswith(pydeps + os.sep))
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available(), "visible", torch.cuda.device_count())
try:
    import torch_geometric
    print("torch_geometric", torch_geometric.__version__)
except Exception as e:
    print("torch_geometric unavailable:", e)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print("gpu", i, torch.cuda.get_device_name(i))
PY
