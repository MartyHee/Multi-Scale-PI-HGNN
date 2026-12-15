"""Round-3 paths and frozen identities.  Rounds 1-2 remain untouched."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from src.r2_baseline import paths as r1paths
from src.r2_round2 import paths as r2paths

MODEL_ROOT = r1paths.MODEL_ROOT
PROCESSED = r1paths.PROCESSED
ROUND1_CODE_IDENTITY_SHA256 = r2paths.ROUND1_CODE_IDENTITY_SHA256
ROUND2_CODE_IDENTITY_SHA256 = "953cc6eba7223b59f265e6ff905a98eaf392275fead4a5532452f9bc660b5b6c"

EXPECTED = dict(r1paths.EXPECTED)
ROLE_COUNTS = dict(r1paths.ROLE_COUNTS)
TRAIN_ROLES = ("train",)
VAL_ROLES = ("val_design", "val_load", "val_joint")
VAL_COUNTS = {"val_design": 475, "val_load": 637, "val_joint": 65}
BENCHMARK_ROLES = ("benchmark_design", "benchmark_load", "benchmark_joint")
BENCHMARK_COUNTS = {"benchmark_design": 504, "benchmark_load": 440, "benchmark_joint": 60}
MODELS = ("gino", "transolver", "transolver_plus")
CONFIG_IDS = ("C1", "C2", "C3", "C4")
SEEDS = (20261117, 20261118, 20261119)
SEARCH_SEED = 20261117
SEED_SEEDS = (20261118, 20261119)

ROUND3_OUT = MODEL_ROOT / "outputs/r2_round3"
CONFIG_YAML = MODEL_ROOT / "configs/r2_round3/round3.yaml"

RUNTIME_NAMES = (
    "__init__.py", "paths.py", "config.py", "geometry.py", "gino_model.py",
    "transolver_models.py", "training.py", "train_model.py", "reload_check.py",
    "select.py", "make_tasks.py", "make_seed_tasks.py", "package_results.py",
    "verify_package.py", "benchmark_eval.py", "preflight.py",
    "local_acceptance.py", "sync_manifest.py", "verify_sync.py", "prepare_geometry.py",
)
REUSED_DEPENDENCIES = (
    "src/models/strong_baselines/_tokens.py",
    "src/models/baselines/decoders.py",
    "src/r2_baseline/data.py",
    "src/r2_baseline/paths.py",
    "src/r2_baseline/config.py",
    "src/r2_baseline/ridge_pod.py",
    "processed/v3_loader.py",
    "src/data/three_topology_fe_v2/assemble.py",
    "src/data/three_topology_fe_v2/graph.py",
    "src/data/three_topology_fe_v2/schema.py",
    "src/data/three_topology_fe_v2/stats.py",
    "src/data/three_topology_v2/graph_io.py",
    "src/train/three_topology_v2/metrics.py",
    "src/r2_round2/locking.py",
    "src/r2_round2/paths.py",
    "src/r2_round2/verify_sync.py",
)


def sha256_file(path: Path) -> str:
    return r1paths.sha256_file(path)


def sha256_lf(path: Path) -> str:
    return r1paths.sha256_lf(path)


def sha256_json(obj: Any) -> str:
    return r1paths.sha256_json(obj)


def sha256_ids(ids) -> str:
    return r1paths.sha256_ids(ids)


def read_json(path: Path):
    return r1paths.read_json(path)


def write_json_atomic(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def check_release_identity(root=None) -> dict:
    return r1paths.check_release_identity(root)


def check_frozen_identities() -> dict:
    r1 = sha256_json(r1paths.code_identity())
    if r1 != ROUND1_CODE_IDENTITY_SHA256:
        raise RuntimeError(f"round-1 code identity drift: {r1}")
    r2 = r2paths.code_identity_sha()
    if r2 != ROUND2_CODE_IDENTITY_SHA256:
        raise RuntimeError(f"round-2 code identity drift: {r2}")
    return {"round1_code_identity_sha256": r1,
            "round2_code_identity_sha256": r2}


def code_identity() -> dict:
    """Effective round-3 source and read-only reused dependencies."""
    files = [MODEL_ROOT / "src/r2_round3" / n for n in RUNTIME_NAMES]
    files += [CONFIG_YAML, MODEL_ROOT / "server_ops/r2_round3/launch_wave.py"]
    files += [MODEL_ROOT / rel for rel in REUSED_DEPENDENCIES]
    out = {}
    for p in sorted(set(files)):
        if not p.is_file():
            raise FileNotFoundError(f"missing round-3 identity file: {p}")
        out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out


def code_identity_sha() -> str:
    return sha256_json(code_identity())
