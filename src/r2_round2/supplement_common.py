"""Shared identities/constants for the round-2 DeepONet reload supplement.

New isolated tooling: it never edits the frozen training/validation code or
run directories.  The original round-2 code identity (953cc6...) and the
original sync manifest bytes (b9e413...) remain valid and are bound here.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import paths

SUPPLEMENT_TOOL_VERSION = "r2-reload-supplement-v2"
SUPPLEMENT_TOOL_SCHEMA = "r2-round2-reload-supplement-tool-v2"
SUPPLEMENT_RECORD_SCHEMA = "r2-round2-reload-supplement-record-v2"
SUPPLEMENT_SELECTION_SCHEMA = "r2-round2-selection-v2-reload"
SELECTION_FROZEN_SUPPLEMENT = "FROZEN_SUPPLEMENT"
RECORD_KIND_SUPPLEMENT = "reload_supplement"
RECORD_KIND_COMPLETE_SEED_REVIEW = "complete_seed_reload_review"
ELIG_ORIGINAL_COMPLETE = "ORIGINAL_COMPLETE"
ELIG_SUPPLEMENTED = "SUPPLEMENTED"
ELIG_COMPLETE_REVIEWED = "COMPLETE_RELOAD_REVIEWED"
PACKAGE_SCHEMA = "r2-results-package-v2-reload"
BENCHMARK_SCHEMA = "r2-round2-benchmark-eval-v2-reload"
PREFLIGHT_RELOAD_VALIDATION_SCHEMA = "r2-round2-preflight-reload-validation-v1"
SYNC_RELOAD_MANIFEST_SCHEMA = "r2-round2-reload-sync-manifest-v1"

ORIGINAL_CODE_IDENTITY_SHA256 = (
    "953cc6eba7223b59f265e6ff905a98eaf392275fead4a5532452f9bc660b5b6c")
ORIGINAL_ROUND1_CODE_IDENTITY_SHA256 = (
    "61db5f24aff8312c5c95f6d4f1fbe4bdab0ea226edf9d924998dc0cac9d9c457")
ORIGINAL_SYNC_MANIFEST_SHA256 = (
    "b9e41315671657591c2ebf2584fc73394a4e2436fa10f33c71e6da0dfc66b14b")
FORMAL_TRANSFORM_KEY = (
    "8e702d2aeaa829995d1e6770fbc1be448cd1f5673863bef8a92c30f06b8f76db")
FORMAL_SYNC_MANIFEST_REL = "remote_jobs/r2_round2/sync_manifest.json"
RELOAD_SYNC_MANIFEST_REL = "remote_jobs/r2_round2/sync_manifest_reload_20261215.json"
RELOAD_SYNC_MANIFEST_SHA_REL = "remote_jobs/r2_round2/sync_manifest_reload_20261215.sha256"

DEFAULT_VALID_DAYS = 90
RELOAD_RTOL = 1e-6
RELOAD_ATOL = 1e-8
RELOAD_ROUNDS = 6
EXPECTED_RELOAD_SAMPLE_ID = "T3-R3-C04|LF01"

SUPPLEMENT_TOOL_FILES = (
    "src/r2_round2/supplement_common.py",
    "src/r2_round2/supplement_eligibility.py",
    "src/r2_round2/reload_acceptance.py",
    "src/r2_round2/select_supplement.py",
    "src/r2_round2/make_seed_tasks_supplement.py",
    "src/r2_round2/preflight_reload.py",
    "src/r2_round2/package_results_supplement.py",
    "src/r2_round2/verify_results_supplement.py",
    "src/r2_round2/benchmark_eval_supplement.py",
    "src/r2_round2/supplement_seed_launch.py",
    "src/r2_round2/sync_manifest_reload.py",
    "src/r2_round2/verify_sync_reload.py",
    "server_ops/r2_round2/reload/run_reload_acceptance.sh",
    "server_ops/r2_round2/reload/preflight_reload.sh",
    "server_ops/r2_round2/reload/launch_deeponet_seed.sh",
    "server_ops/r2_round2/reload/select_reload.sh",
    "server_ops/r2_round2/reload/package_reload.sh",
    "server_ops/r2_round2/reload/verify_package_reload.sh",
    "server_ops/r2_round2/reload/verify_sync_reload.sh",
)


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_utc(value: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError("missing UTC timestamp")
    try:
        dt = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError(f"invalid UTC timestamp: {value!r}") from exc
    return dt.replace(tzinfo=timezone.utc)


def expires_utc(created: str, valid_days: int = DEFAULT_VALID_DAYS) -> str:
    dt = parse_utc(created) + timedelta(days=int(valid_days))
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj) -> str:
    return paths.sha256_json(obj)


def _tool_files() -> dict:
    out = {}
    for rel in SUPPLEMENT_TOOL_FILES:
        p = paths.MODEL_ROOT / rel
        if not p.is_file():
            raise RuntimeError(f"missing supplement tool file: {rel}")
        out[rel] = paths.sha256_lf(p)
    return out


def assert_original_identity() -> dict:
    """Verify frozen original code/sync identities are untouched."""
    paths.check_round1_identity()
    current = paths.code_identity_sha()
    if current != ORIGINAL_CODE_IDENTITY_SHA256:
        raise RuntimeError(
            f"original round-2 code identity drift: {current} != "
            f"{ORIGINAL_CODE_IDENTITY_SHA256}")
    sync_old = paths.MODEL_ROOT / FORMAL_SYNC_MANIFEST_REL
    if not sync_old.is_file():
        raise RuntimeError(f"original sync manifest missing: {sync_old}")
    old_sha = paths.sha256_file(sync_old)
    if old_sha != ORIGINAL_SYNC_MANIFEST_SHA256:
        raise RuntimeError(
            f"original sync manifest bytes changed: {old_sha} != "
            f"{ORIGINAL_SYNC_MANIFEST_SHA256}")
    return {"code_identity_sha256": current, "sync_manifest_sha256": old_sha,
            "round1_code_identity_sha256": paths.ROUND1_CODE_IDENTITY_SHA256}


def tool_identity() -> dict:
    original = assert_original_identity()
    files = _tool_files()
    return {
        "schema": SUPPLEMENT_TOOL_SCHEMA,
        "version": SUPPLEMENT_TOOL_VERSION,
        "files": files,
        "sha256": sha256_json(files),
        "original_code_identity_sha256": original["code_identity_sha256"],
        "original_round1_code_identity_sha256": original["round1_code_identity_sha256"],
        "original_sync_manifest_sha256": original["sync_manifest_sha256"],
    }


def tool_summary() -> dict:
    t = tool_identity()
    return {k: t[k] for k in (
        "schema", "version", "sha256", "original_code_identity_sha256",
        "original_round1_code_identity_sha256", "original_sync_manifest_sha256")}


def environment_info() -> dict:
    """Record process/device environment; torch is imported lazily."""
    out = {
        "python": __import__("sys").version.split()[0],
        "platform": __import__("sys").platform,
        "timestamp_utc": utc_now(),
        "cwd": os.getcwd(),
        "env": {k: os.environ.get(k) for k in (
            "CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES", "R2_PHYSICAL_GPU",
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS")},
    }
    try:
        import numpy
        out["numpy"] = numpy.__version__
    except Exception as exc:  # noqa: BLE001
        out["numpy"] = f"unavailable: {exc}"
    try:
        import torch
        out["torch"] = torch.__version__
        out["torch_cuda"] = torch.version.cuda
        out["cuda_available"] = bool(torch.cuda.is_available())
        out["cuda_device_count"] = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        if torch.cuda.is_available() and torch.cuda.device_count() >= 1:
            out["cuda_device_name"] = torch.cuda.get_device_name(0)
            out["cudnn_version"] = torch.backends.cudnn.version()
        out["torch_num_threads"] = int(torch.get_num_threads())
    except Exception as exc:  # noqa: BLE001
        out["torch"] = f"unavailable: {exc}"
    return out


def resolve_under(root: Path, rel: str) -> Path:
    """Resolve a relative path under root; reject absolute/.. and escape."""
    if not isinstance(rel, str) or not rel:
        raise ValueError("empty relative path")
    p = Path(rel)
    if p.is_absolute() or any(part == ".." for part in p.parts) or "\\" in rel:
        raise ValueError(f"unsafe relative path: {rel!r}")
    root_res = Path(root).resolve()
    target = (root_res / p).resolve()
    if target != root_res and root_res not in target.parents:
        raise ValueError(f"path escapes root: {rel!r}")
    return target


def write_file_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def publish_record_dir(root: Path, task_id: str, record: dict) -> Path:
    """Atomically publish <root>/<task_id>/record.json + record.sha256.

    Refuses to overwrite an existing record directory.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if any(ch in task_id for ch in "/\\") or task_id in ("", ".", ".."):
        raise ValueError(f"invalid task_id: {task_id!r}")
    final_dir = root / task_id
    if final_dir.exists():
        raise RuntimeError(f"supplement record already exists: {final_dir}")
    # Reject duplicate task record elsewhere under the root.
    for p in root.glob("*/record.json"):
        try:
            other = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if other.get("task_id") == task_id or other.get("identity", {}).get("task_id") == task_id:
            raise RuntimeError(f"duplicate supplement record for {task_id}: {p}")
    payload = (json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp_dir = root / f".{task_id}.{uuid.uuid4().hex}.tmp"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    try:
        rec_path = tmp_dir / "record.json"
        write_file_atomic(rec_path, payload)
        side = f"{sha256_bytes(payload)}  record.json\n".encode("utf-8")
        write_file_atomic(tmp_dir / "record.sha256", side)
        # Atomic directory publish (same filesystem, target nonexistent).
        os.rename(tmp_dir, final_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return final_dir


def read_sidecar(record_path: Path):
    sidecar = Path(record_path).with_name("record.sha256")
    if not sidecar.is_file():
        raise RuntimeError(f"missing record sidecar: {sidecar}")
    text = sidecar.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError("record sidecar must contain exactly one line")
    m = re.fullmatch(r"([0-9a-f]{64})\s+\*?record\.json", lines[0].strip())
    if not m:
        raise RuntimeError("record sidecar format invalid")
    digest = sha256_bytes(Path(record_path).read_bytes())
    if m.group(1) != digest:
        raise RuntimeError("record sidecar SHA mismatch (tampered record)")
    return {"sidecar": str(sidecar), "sidecar_sha256": sha256_bytes(Path(sidecar).read_bytes()),
            "record_sha256": digest}


def safe_record_paths(supplement_root: Path, task_id: str):
    """Return canonical record path and validate containment/symlinks."""
    root = Path(supplement_root)
    if not root.is_dir():
        raise RuntimeError(f"supplement root missing: {root}")
    if any(ch in task_id for ch in "/\\") or task_id in ("", ".", ".."):
        raise RuntimeError(f"invalid task_id: {task_id!r}")
    root_res = root.resolve()
    task_dir = (root_res / task_id)
    if task_dir.is_symlink():
        raise RuntimeError("supplement task directory is a symlink")
    if not task_dir.is_dir():
        raise RuntimeError(f"supplement task directory missing: {task_dir}")
    rec_path = task_dir / "record.json"
    if rec_path.is_symlink() or not rec_path.is_file():
        raise RuntimeError(f"supplement record missing/symlink: {rec_path}")
    resolved = rec_path.resolve()
    if root_res not in resolved.parents or resolved.name != "record.json" or resolved.parent.name != task_id:
        raise RuntimeError("supplement record path escapes canonical location")
    if resolved != (root_res / task_id / "record.json"):
        raise RuntimeError("supplement record path is not canonical")
    extra = sorted(p.name for p in task_dir.iterdir()
                   if p.name not in ("record.json", "record.sha256"))
    if extra:
        raise RuntimeError(f"unexpected files in supplement record dir: {extra}")
    # Duplicate detection across the supplement root.
    for p in root.glob("*/record.json"):
        if p.resolve() == resolved:
            continue
        try:
            other = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if other.get("task_id") == task_id or other.get("identity", {}).get("task_id") == task_id:
            raise RuntimeError(f"duplicate supplement record for {task_id}: {p}")
    return rec_path
