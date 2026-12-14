"""Round-2 paths and identities; round-1 code remains frozen."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from src.r2_baseline import paths as r1paths

MODEL_ROOT = r1paths.MODEL_ROOT
PROCESSED = r1paths.PROCESSED
ROUND1_CODE_IDENTITY_SHA256 = "61db5f24aff8312c5c95f6d4f1fbe4bdab0ea226edf9d924998dc0cac9d9c457"

EXPECTED = dict(r1paths.EXPECTED)
ROLE_COUNTS = dict(r1paths.ROLE_COUNTS)
TRAIN_ROLES = ("train",)
VAL_ROLES = ("val_design", "val_load", "val_joint")
BENCHMARK_ROLES = ("benchmark_design", "benchmark_load", "benchmark_joint")
BENCHMARK_COUNTS = {"benchmark_design": 504, "benchmark_load": 440, "benchmark_joint": 60}

ROUND2_OUT = MODEL_ROOT / "outputs/r2_round2"
ROUND2_SMOKE = MODEL_ROOT / "outputs/r2_round2_smoke"
CONFIG_YAML = MODEL_ROOT / "configs/r2_round2/round2.yaml"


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
    r1paths.write_json_atomic(path, obj)


def check_release_identity(root=None) -> dict:
    return r1paths.check_release_identity(root)


def check_round1_identity() -> dict:
    current = sha256_json(r1paths.code_identity())
    if current != ROUND1_CODE_IDENTITY_SHA256:
        raise RuntimeError(f"round-1 code identity drift: {current} != {ROUND1_CODE_IDENTITY_SHA256}")
    return {"sha256": current, "files": len(r1paths.code_identity())}


def code_identity() -> dict:
    """Round-2 implementation + reused round-1/data dependencies."""
    runtime_names = (
        "__init__.py", "paths.py", "config.py", "pod.py", "trees.py",
        "evaluate.py", "train_tree.py", "deeponet_model.py", "train_deeponet.py",
        "select.py", "package_results.py", "benchmark_eval.py", "preflight.py",
        "make_tasks.py", "make_seed_tasks.py", "sync_manifest.py",
        "verify_sync.py", "locking.py", "prebuild_transform.py")
    files = [MODEL_ROOT / "src/r2_round2" / n for n in runtime_names]
    files += [CONFIG_YAML,
              MODEL_ROOT / "server_ops/r2_round2/launch_wave.py"]
    files += [
        MODEL_ROOT / "src/r2_baseline/data.py",
        MODEL_ROOT / "src/r2_baseline/ridge_pod.py",
        MODEL_ROOT / "src/r2_baseline/paths.py",
        MODEL_ROOT / "src/r2_baseline/config.py",
        MODEL_ROOT / "src/r2_baseline/verify_package.py",
        PROCESSED / "v3_loader.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/assemble.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/graph.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/schema.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/stats.py",
        MODEL_ROOT / "src/data/three_topology_v2/graph_io.py",
        MODEL_ROOT / "src/models/baselines/decoders.py",
        MODEL_ROOT / "src/models/strong_baselines/_tokens.py",
        MODEL_ROOT / "src/train/three_topology_v2/metrics.py",
    ]
    out = {}
    for p in sorted(set(files)):
        if p.is_file():
            out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out


def code_identity_sha() -> str:
    return sha256_json(code_identity())


def distributed_smoke_ids(ds, n_designs: int = 49, per_design: int = 2,
                          n_fields: int = 95):
    """Deterministic dispersed smoke subset: 49 designs x 2 fields cycling 95 loads."""
    rows = list(ds.rows)
    designs = sorted({str(r["design_id"]) for r in rows})
    fields = sorted({str(r["field_id"]) for r in rows})
    if len(designs) < n_designs or len(fields) < n_fields:
        raise RuntimeError(f"insufficient train designs/fields: {len(designs)}/{len(fields)}")
    fields = fields[:n_fields]
    pair = {(str(r["design_id"]), str(r["field_id"])): i for i, r in enumerate(rows)}
    dsel = [designs[round(k * (len(designs) - 1) / max(n_designs - 1, 1))]
            for k in range(n_designs)]
    out = []
    for k, did in enumerate(dsel):
        for j in range(per_design):
            fid = fields[(k * per_design + j) % n_fields]
            if (did, fid) in pair:
                out.append(pair[(did, fid)])
    out = sorted(set(out))
    got_d = {str(rows[i]["design_id"]) for i in out}
    got_f = {str(rows[i]["field_id"]) for i in out}
    if len(got_d) < n_designs or len(got_f) < n_fields:
        raise RuntimeError(f"distributed smoke subset too small: designs={len(got_d)} fields={len(got_f)}")
    return out
