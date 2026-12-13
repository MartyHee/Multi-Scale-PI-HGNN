"""Paths, frozen release identities and small hashing helpers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

MODEL_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = MODEL_ROOT / "processed"

# Frozen processed-v3 R2 release identities (2026-12-13).
DATASET_MANIFEST = PROCESSED / "dataset_manifest.json"
RECEIPT = PROCESSED / "processed_receipt.json"
DATA_SPEC = PROCESSED / "data_spec.md"
FROZEN_DATA_SPEC = MODEL_ROOT / "server_ops/r2_baseline/frozen/data_spec.md.raw"
LOADER = PROCESSED / "v3_loader.py"
T3_ROOT = PROCESSED / "T3"
T3_STATS = T3_ROOT / "stats/train_stats.json"
T3_MANIFEST = T3_ROOT / "manifest.json"

EXPECTED = {
    "dataset_manifest_sha256":
        "19cf7dbd394fa34034d960427ab4bf93d97b5e26db08432dae52795424096e65",
    "processed_receipt_sha256":
        "e6c348aa71df420dded95afb2a92aaea915a6d6228bc6cb43fcc2a46d7788080",
    "data_spec_sha256":
        "07e05f3845b45af16294b2b9a3a6c73eadafaa214e418989353be6223aa4bcad",
    "data_spec_lf_sha256":
        "85c1d2197300d84845ba4c16adb08498170acec4ec8200cad939f86be1b5ddc9",
    "loader_sha256":
        "44b23bbf83f524ab1f48fcf3911263f37cffe3f0ba64b5b1cfc95d3ac9e5628b",
    "t3_stats_sha256":
        "91d7ec9e2ba86b58e102999550cc51f36c77a9666786b46e3396bc8a442121df",
    "t3_manifest_sha256":
        "432ac5f8c444ac5ba96e90fc4f189d2700996201073c57109eff7fa8bf39bdb6",
    "train_sample_list_sha256":
        "1af0b8d0483929512f75278d5e279205bf05c137e8b968592d1909f5f2c57594",
}

ROLE_COUNTS = {
    "train": 4655,
    "val_design": 475,
    "val_load": 637,
    "val_joint": 65,
    "benchmark_design": 504,
    "benchmark_load": 440,
    "benchmark_joint": 60,
    "confirmation_design": 672,
    "confirmation_load": 440,
    "confirmation_joint": 80,
    "blocked": 676,
}

TRAIN_ROLES = ("train",)
VAL_ROLES = ("val_design", "val_load", "val_joint")
SEARCH_ROLES = TRAIN_ROLES + VAL_ROLES
BENCHMARK_ROLES = ("benchmark_design", "benchmark_load", "benchmark_joint")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lf(path: Path) -> str:
    """SHA256 with CRLF -> LF, for Git text identity checks."""
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any, *, sort_keys: bool = True) -> str:
    payload = json.dumps(obj, sort_keys=sort_keys, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_ids(ids) -> str:
    # Match the published stats convention: json.dumps(sorted(ids)) default separators.
    payload = json.dumps(sorted(str(x) for x in ids), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def code_identity() -> dict:
    """LF-normalized hashes of code that defines the round-1 results."""
    files = [
        *(MODEL_ROOT / "src/r2_baseline").glob("*.py"),
        LOADER,
        MODEL_ROOT / "src/models/strong_baselines/fullfield.py",
        MODEL_ROOT / "src/models/strong_baselines/linearno.py",
        MODEL_ROOT / "src/models/strong_baselines/_tokens.py",
        MODEL_ROOT / "src/models/baselines/decoders.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/assemble.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/graph.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/schema.py",
        MODEL_ROOT / "src/data/three_topology_fe_v2/stats.py",
        MODEL_ROOT / "src/data/three_topology_v2/graph_io.py",
        MODEL_ROOT / "src/train/three_topology_v2/metrics.py",
    ]
    out = {}
    for path in sorted(files):
        rel = path.relative_to(MODEL_ROOT).as_posix()
        out[rel] = sha256_lf(path)
    return out


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def check_release_identity(root: Path | str | None = None) -> dict:
    """Check the frozen release bytes; raises on mismatch.

    ``root`` is the actual processed data root used by the run.  It must be the
    canonical published tree, or a byte-identical independent copy.  The only
    allowed textual variation is ``data_spec.md``: a Git checkout with LF is
    accepted only when the frozen raw copy still matches the published raw
    hash and the LF-normalized bytes are equivalent.
    """
    root = Path(root) if root is not None else PROCESSED
    files = {
        "dataset_manifest_sha256": root / "dataset_manifest.json",
        "processed_receipt_sha256": root / "processed_receipt.json",
        "loader_sha256": root / "v3_loader.py",
        "t3_stats_sha256": root / "T3/stats/train_stats.json",
        "t3_manifest_sha256": root / "T3/manifest.json",
    }
    checks = {}
    for key, path in files.items():
        actual = sha256_file(path)
        ok = actual == EXPECTED[key]
        checks[key] = {"path": str(path), "expected": EXPECTED[key],
                       "actual": actual, "ok": ok}
        if not ok:
            raise RuntimeError(f"frozen release mismatch for {key}: {actual} != {EXPECTED[key]}")
    data_spec = root / "data_spec.md"
    raw = sha256_file(data_spec)
    if raw == EXPECTED["data_spec_sha256"]:
        checks["data_spec_sha256"] = {"path": str(data_spec),
                                     "expected": EXPECTED["data_spec_sha256"],
                                     "actual": raw, "ok": True, "mode": "raw"}
    else:
        lf = sha256_lf(data_spec)
        frozen_raw = sha256_file(FROZEN_DATA_SPEC) if FROZEN_DATA_SPEC.is_file() else None
        frozen_lf = sha256_lf(FROZEN_DATA_SPEC) if FROZEN_DATA_SPEC.is_file() else None
        ok = (lf == EXPECTED["data_spec_lf_sha256"]
              and frozen_raw == EXPECTED["data_spec_sha256"]
              and frozen_lf == EXPECTED["data_spec_lf_sha256"])
        checks["data_spec_sha256"] = {
            "path": str(data_spec), "expected": EXPECTED["data_spec_sha256"],
            "actual": raw, "actual_lf": lf,
            "frozen_raw": str(FROZEN_DATA_SPEC), "frozen_raw_sha256": frozen_raw,
            "frozen_lf_sha256": frozen_lf, "ok": ok,
            "mode": "lf_equivalent_with_frozen_raw",
        }
        if not ok:
            raise RuntimeError(
                "data_spec.md is neither the published raw bytes nor an LF-equivalent "
                "with a verified frozen raw copy")
    return checks
