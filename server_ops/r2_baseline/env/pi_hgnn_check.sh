#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
python - <<'PY'
import sys, torch, torch_geometric, sklearn, numpy
print("python", sys.version.split()[0])
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("torch_geometric", torch_geometric.__version__)
print("sklearn", sklearn.__version__, "numpy", numpy.__version__)
print("visible", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(i, p.name, round(p.total_memory / 1024**3, 2), "GiB")
PY
