#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
python - <<'PY'
import sys, numpy, torch
print("python", sys.version.split()[0], "numpy", numpy.__version__)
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
