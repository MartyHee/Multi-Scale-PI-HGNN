"""Round-3 minimal Git sync manifest + external self SHA."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import paths
import hashlib

GIT_DIRS = ("src/r2_round7", "configs/r2_round7",
            "server_ops/r2_round7", "remote_jobs/r2_round7")
DATA_PACKAGE = "remote_jobs/r2_baseline/packages/r2_t3_trainval_20261213.tar.gz"
DATA_PACKAGE_SHA = "970b716810e22d78172ba647438ca68752e3f8fc1586a0ae70c6bfa46d4ce66d"


def _text_entry(p: Path, rel: str):
    raw = p.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {"path": rel, "sha256_lf": hashlib.sha256(lf).hexdigest(),
            "bytes": len(lf), "bytes_raw": len(raw),
            "sha256_raw": hashlib.sha256(raw).hexdigest()}


def _files():
    out = []
    for d in GIT_DIRS:
        root = paths.MODEL_ROOT / d
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            if "packages" in p.parts or p.suffix == ".gz" or p.name in (
                    "sync_manifest.json", "sync_manifest.sha256"):
                continue
            if p.name.endswith(".pyc"):
                continue
            out.append(_text_entry(p, p.relative_to(paths.MODEL_ROOT).as_posix()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="remote_jobs/r2_round7/sync_manifest.json")
    args = ap.parse_args(argv)
    runtime = []
    for rel in paths.REUSED_DEPENDENCIES:
        p = paths.MODEL_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        ent = _text_entry(p, rel)
        ent["role"] = "reused_read_only_dependency"
        runtime.append(ent)
    out = Path(args.out)
    data_pkg = paths.MODEL_ROOT / DATA_PACKAGE
    man = {
        "schema": "r2-round7-sync-manifest-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "round1_code_identity_sha256": paths.ROUND1_CODE_IDENTITY_SHA256,
        "round2_code_identity_sha256": paths.ROUND2_CODE_IDENTITY_SHA256,
        "round3_code_identity_sha256": paths.ROUND3_CODE_IDENTITY_SHA256,
        "round4_code_identity_sha256": paths.ROUND4_CODE_IDENTITY_SHA256,
        "round4_sync_manifest_sha256": paths.ROUND4_SYNC_MANIFEST_SHA256,
        "round5_code_identity_sha256": paths.ROUND5_CODE_IDENTITY_SHA256,
        "round5_sync_manifest_sha256": paths.ROUND5_SYNC_MANIFEST_SHA256,
        "round6_code_identity_sha256": paths.ROUND6_CODE_IDENTITY_SHA256,
        "round6_sync_manifest_sha256": paths.ROUND6_SYNC_MANIFEST_SHA256,
        "round7_code_identity_sha256": paths.code_identity_sha(),
        "hash_convention": {
            "text_files": "sha256_lf is SHA256 over CRLF->LF normalized bytes; bytes is LF byte length; bytes_raw/sha256_raw are informational raw-byte metadata",
            "self_sidecar": "sha256 over raw sync_manifest.json bytes (manifest itself is LF)",
        },
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "git_code": {"files": _files(),
                     "self_manifest": "remote_jobs/r2_round7/sync_manifest.json",
                     "self_sha256_file": "remote_jobs/r2_round7/sync_manifest.sha256"},
        "runtime_dependencies": runtime,
        "existing_data_package": {
            "path": DATA_PACKAGE,
            "sha256": paths.sha256_file(data_pkg) if data_pkg.is_file() else None,
            "expected_sha256": DATA_PACKAGE_SHA,
            "note": "reuse round-1/2 123-file train/val package; no repack",
            "subset_manifest_candidates": [
                "SUBSET_MANIFEST.json",
                "remote_jobs/r2_baseline/SUBSET_MANIFEST.json",
                "remote_jobs/r2_baseline/sync_manifest.json",
            ],
        },
        "reference_sources": {
            "upstream_manifest": "../docs/research_reset_20261209/round7_references_20261227/upstream.json",
            "operator_library": "torch_geometric 2.7.0 HGTConv; legacy project HGTRegionalBaseline/RegionalContext references read-only",
            "license": "PyG 2.7.0 MIT; legacy project files reference-only; no copied source or pretrained weights",
        },
    }
    if data_pkg.is_file() and paths.sha256_file(data_pkg) != DATA_PACKAGE_SHA:
        raise RuntimeError("existing round-1/2 data package SHA mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(out)
    sha = paths.sha256_file(out)
    out.with_name("sync_manifest.sha256").write_bytes(
        f"{sha}  {out.name}\n".encode("utf-8"))
    print(json.dumps({"n_git": len(man["git_code"]["files"]),
                      "n_runtime": len(runtime), "self_sha": sha,
                      "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
