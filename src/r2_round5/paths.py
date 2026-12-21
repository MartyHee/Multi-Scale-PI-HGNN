"""Round-5 paths, constants and frozen identities; rounds 1-4 stay read-only."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
from src.r2_baseline import paths as r1paths
from src.r2_round2 import paths as r2paths
from src.r2_round3 import paths as r3paths
from src.r2_round4 import paths as r4paths

MODEL_ROOT = r1paths.MODEL_ROOT
PROCESSED = r1paths.PROCESSED
ROUND1_CODE_IDENTITY_SHA256 = r2paths.ROUND1_CODE_IDENTITY_SHA256
ROUND2_CODE_IDENTITY_SHA256 = "953cc6eba7223b59f265e6ff905a98eaf392275fead4a5532452f9bc660b5b6c"
ROUND3_CODE_IDENTITY_SHA256 = "33dcc081f4db741ff1e9ea2a01db8b0e343a25bf431cd21a63725eba794a2063"
ROUND4_CODE_IDENTITY_SHA256 = "24661c0d189253678e7bf522774795676a9e4768cc4ac9abf252f7f7d41cdff3"
ROUND4_SYNC_MANIFEST_SHA256 = "6bc5257afb9099e18f3c0537d386510ddac8a4c1a1873ec976df9f1b08e6b250"
EXPECTED = dict(r1paths.EXPECTED)
ROLE_COUNTS = dict(r1paths.ROLE_COUNTS)
TRAIN_ROLES = ("train",)
VAL_ROLES = ("val_design", "val_load", "val_joint")
VAL_COUNTS = {"val_design": 475, "val_load": 637, "val_joint": 65}
TRAIN_COUNT = 4655
BENCHMARK_ROLES = ("benchmark_design", "benchmark_load", "benchmark_joint")
BENCHMARK_COUNTS = {"benchmark_design": 504, "benchmark_load": 440, "benchmark_joint": 60}
MODELS = ("meshgraphnets", "graphgps")
CONFIG_IDS = ("C1", "C2", "C3", "C4")
SEEDS = (20261117, 20261118, 20261119)
SEARCH_SEED = 20261117
SEED_SEEDS = (20261118, 20261119)
SEARCH_PREFIX = "r5_search_"
SEED_PREFIX = "r5_seed_"
SEARCH_BATCH = "round5_r5_search_20261221"
SEED_BATCH = "round5_r5_seed_20261221"
ROUND5_OUT = MODEL_ROOT / "outputs/r2_round5"
ROUND5_CACHE = ROUND5_OUT / "cache"
CONFIG_YAML = MODEL_ROOT / "configs/r2_round5/round5.yaml"
GEOMETRY_SHA256 = "74acd92d3318a03319e1098b10a70cb23adc5816509db727f52e7745fdafe229"
MAX_EDGE_LENGTH_M = 11.936915000000003
SINGLE_GRAPH_EDGES_SHA256 = "28e1ce53e127e2a22cc73fa75990bbdc82c1cb38cb4f2f6e2b27894455a3e00e"
SINGLE_GRAPH_ENTITIES = 10039
SINGLE_GRAPH_COUNTS = {"mesh": 4770, "beam": 3477, "plate": 1792}
RWSE_STEPS = (2, 4, 6, 8, 10, 12, 14, 16)
RWSE_DIM = 8
RWSE_ALGORITHM_VERSION = "rwse_sparse_csr_power_v1"
RWSE_F32_LE_SHA256 = "27b7d59fcb56610a03f22b9baa5b520ea94cd9239b1869074c25e41874574196"
MICRO_BATCH_SIZE = 2
EFFECTIVE_BATCH_SIZE = 8
VAL_BATCH_SIZE = 8
RUNTIME_NAMES = (
    "__init__.py", "paths.py", "config.py", "graph.py", "rwse.py", "models.py",
    "training.py", "train_model.py", "reload_check.py", "select.py",
    "make_tasks.py", "make_seed_tasks.py", "package_results.py",
    "verify_package.py", "benchmark_eval.py", "diagnostic.py",
    "preflight.py", "local_acceptance.py", "sync_manifest.py",
    "verify_sync.py",
)
REUSED_DEPENDENCIES = (
    "src/models/baselines/decoders.py",
    "src/r2_baseline/data.py", "src/r2_baseline/paths.py",
    "src/r2_baseline/config.py", "src/r2_baseline/ridge_pod.py",
    "src/r2_round2/locking.py", "src/r2_round2/paths.py",
    "src/r2_round2/verify_sync.py", "src/r2_round3/reload_check.py",
    "src/r2_round4/__init__.py", "src/r2_round4/paths.py",
    "src/r2_round4/graph.py",
    "processed/v3_loader.py", "src/data/three_topology_fe_v2/assemble.py",
    "src/data/three_topology_fe_v2/graph.py",
    "src/data/three_topology_fe_v2/schema.py",
    "src/data/three_topology_fe_v2/stats.py",
    "src/data/three_topology_v2/graph_io.py",
    "src/train/three_topology_v2/metrics.py",
)

def sha256_file(path): return r1paths.sha256_file(path)
def sha256_lf(path): return r1paths.sha256_lf(path)
def sha256_json(obj): return r1paths.sha256_json(obj)
def sha256_ids(ids): return r1paths.sha256_ids(ids)
def read_json(path): return r1paths.read_json(path)
def write_json_atomic(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(payload); os.replace(tmp, path)
def check_release_identity(root=None): return r1paths.check_release_identity(root)

def check_frozen_identities():
    r1 = sha256_json(r1paths.code_identity())
    if r1 != ROUND1_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-1 code identity drift: {r1}")
    r2 = r2paths.code_identity_sha()
    if r2 != ROUND2_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-2 code identity drift: {r2}")
    r3 = r3paths.code_identity_sha()
    if r3 != ROUND3_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-3 code identity drift: {r3}")
    r4 = r4paths.code_identity_sha()
    if r4 != ROUND4_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-4 code identity drift: {r4}")
    r4m = MODEL_ROOT / "remote_jobs/r2_round4/sync_manifest.json"
    if not r4m.is_file() or sha256_file(r4m) != ROUND4_SYNC_MANIFEST_SHA256:
        raise RuntimeError("round-4 sync manifest drift")
    return {"round1_code_identity_sha256": r1, "round2_code_identity_sha256": r2,
            "round3_code_identity_sha256": r3, "round4_code_identity_sha256": r4,
            "round4_sync_manifest_sha256": ROUND4_SYNC_MANIFEST_SHA256}

def code_identity():
    files = [MODEL_ROOT / "src/r2_round5" / n for n in RUNTIME_NAMES]
    files += [CONFIG_YAML, MODEL_ROOT / "server_ops/r2_round5/launch_wave.py"]
    files += [MODEL_ROOT / rel for rel in REUSED_DEPENDENCIES]
    out = {}
    for p in sorted(set(files)):
        if not p.is_file(): raise FileNotFoundError(f"missing round-5 identity file: {p}")
        out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out

def code_identity_sha(): return sha256_json(code_identity())
