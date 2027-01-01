#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$SCRIPT_DIR/server_config.example.sh"
cd "$PROJECT_ROOT"
if [ ! -d "$R2_PYDEPS" ]; then
  echo "missing isolated pandas dependency dir: $R2_PYDEPS" >&2
  exit 4
fi
if [ ! -f "$OURS_G_SYNC_MANIFEST" ] || [ ! -f "${OURS_G_SYNC_MANIFEST%.json}.sha256" ]; then
  echo "missing G sync manifest/sidecar: $OURS_G_SYNC_MANIFEST" >&2
  exit 4
fi
(cd "$(dirname "$OURS_G_SYNC_MANIFEST")" && sha256sum -c "$(basename "${OURS_G_SYNC_MANIFEST%.json}.sha256")")
"$OURS_G_PYTHON" -B - <<'PY'
import os, sys, numpy, torch, torch_geometric, pandas
from pathlib import Path
sys.path.insert(0, os.getcwd())
from src.ours_r1_g_paired import data, g0_reference, config, paths
print("python_exe", sys.executable, "conda_prefix", os.environ.get("CONDA_PREFIX"))
expected_py = os.environ["OURS_G_PYTHON"]
if not os.path.samefile(sys.executable, expected_py):
    raise SystemExit(f"wrong interpreter: {sys.executable} != {expected_py}")
print("python", sys.version.split()[0], "numpy", numpy.__version__,
      "pandas", pandas.__version__, pandas.__file__)
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available(), "visible_count", torch.cuda.device_count())
print("torch_geometric", torch_geometric.__version__)
# Server pi_hgnn contract: Torch 2.6.0+cu118, PyG 2.7.0, isolated pandas loaded from R2_PYDEPS.
if torch.__version__ != "2.6.0+cu118":
    raise SystemExit(f"server torch version must be 2.6.0+cu118, got {torch.__version__}")
if str(torch.version.cuda) != "11.8":
    raise SystemExit(f"server torch CUDA must be 11.8, got {torch.version.cuda}")
if torch_geometric.__version__ != "2.7.0":
    raise SystemExit(f"server PyG must be 2.7.0, got {torch_geometric.__version__}")
pydeps = Path(os.environ["R2_PYDEPS"]).resolve()
pfile = Path(pandas.__file__).resolve()
if pydeps not in pfile.parents:
    raise SystemExit(f"pandas not loaded from isolated R2_PYDEPS: {pfile} not under {pydeps}")
print("visible_env", os.environ.get("CUDA_VISIBLE_DEVICES"), "allowed", paths.ALLOWED_PHYSICAL_GPUS)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print("gpu_visible_index", i, torch.cuda.get_device_name(i))
s = data.validate_data()
print("data_124_ok", s["g_subset_124"]["n_total_files"], s["g_subset_124"]["ok"],
      "subset_manifest_sha256", s["g_subset_124"]["subset_manifest_sha256"])
print("portable_data_identity_sha256", s["portable_data_identity_sha256"],
      "g_data_identity_sha256", s["g_data_identity_sha256"])
for seed in paths.ALL_SEEDS:
    r5 = g0_reference.verify_r5_reference(seed)
    p = g0_reference.verify_p_package(seed, r5_vm=r5["val_metrics_obj"])
    print("G0 seed", seed, "R5 verified", r5["eval_selection"], "P0 verified", p["p_summary_p0"])
print("config_hashes", {v: config.config_hash(v) for v in paths.ALL_VARIANTS})
PY
"$OURS_G_PYTHON" -B -m src.ours_r1_g_paired.verify_sync --manifest "$OURS_G_SYNC_MANIFEST"
