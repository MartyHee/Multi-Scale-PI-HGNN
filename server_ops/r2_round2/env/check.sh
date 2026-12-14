#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../server_config.example.sh"
cd "$PROJECT_ROOT"
python - <<'PY'
import sys, numpy, sklearn
print("python", sys.version.split()[0], "numpy", numpy.__version__, "sklearn", sklearn.__version__)
try:
    import xgboost; print("xgboost", xgboost.__version__)
except Exception as e:
    print("xgboost unavailable:", e)
try:
    import torch; print("torch", torch.__version__, "cuda", torch.version.cuda,
                        "available", torch.cuda.is_available(), "visible", torch.cuda.device_count())
except Exception as e:
    print("torch unavailable:", e)
PY
