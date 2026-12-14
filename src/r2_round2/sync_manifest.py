"""Round-2 minimal Git sync manifest + external self SHA."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import paths

GIT_DIRS = ("src/r2_round2", "configs/r2_round2",
            "server_ops/r2_round2", "remote_jobs/r2_round2")
RUNTIME = (
    "src/r2_baseline/data.py", "src/r2_baseline/ridge_pod.py",
    "src/r2_baseline/paths.py", "src/r2_baseline/config.py",
    "src/r2_baseline/verify_package.py",
    "processed/v3_loader.py", "src/data/three_topology_fe_v2/assemble.py",
    "src/data/three_topology_fe_v2/graph.py",
    "src/data/three_topology_fe_v2/schema.py",
    "src/data/three_topology_fe_v2/stats.py",
    "src/data/three_topology_v2/graph_io.py",
    "src/models/baselines/decoders.py",
    "src/models/strong_baselines/_tokens.py",
    "src/train/three_topology_v2/metrics.py",
    "server_ops/r2_baseline/frozen/data_spec.md.raw",
)
DATA_PACKAGE = "remote_jobs/r2_baseline/packages/r2_t3_trainval_20261213.tar.gz"
DATA_PACKAGE_SHA = "970b716810e22d78172ba647438ca68752e3f8fc1586a0ae70c6bfa46d4ce66d"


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
            out.append({"path": p.relative_to(paths.MODEL_ROOT).as_posix(),
                        "sha256_lf": paths.sha256_lf(p),
                        "bytes": p.stat().st_size})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="remote_jobs/r2_round2/sync_manifest.json")
    args = ap.parse_args(argv)
    runtime = []
    for rel in RUNTIME:
        p = paths.MODEL_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        runtime.append({"path": rel, "sha256_lf": paths.sha256_lf(p),
                        "bytes": p.stat().st_size,
                        "binary": p.suffix == ".raw",
                        **({"sha256_raw": paths.sha256_file(p)} if p.suffix == ".raw" else {})})
    out = Path(args.out)
    data_pkg = paths.MODEL_ROOT / DATA_PACKAGE
    man = {
        "schema": "r2-round2-sync-manifest-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "round1_code_identity_sha256": paths.ROUND1_CODE_IDENTITY_SHA256,
        "round2_code_identity_sha256": paths.code_identity_sha(),
        "data_identity": {k: paths.EXPECTED[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "git_code": {"files": _files(),
                     "self_manifest": "remote_jobs/r2_round2/sync_manifest.json",
                     "self_sha256_file": "remote_jobs/r2_round2/sync_manifest.sha256"},
        "runtime_dependencies": runtime,
        "existing_data_package": {
            "path": DATA_PACKAGE,
            "sha256": paths.sha256_file(data_pkg) if data_pkg.is_file() else None,
            "expected_sha256": DATA_PACKAGE_SHA,
            "note": "reuse round-1 123-file train/val package; no repack",
            "subset_manifest_candidates": [
                "SUBSET_MANIFEST.json",
                "remote_jobs/r2_baseline/SUBSET_MANIFEST.json",
                "remote_jobs/r2_baseline/sync_manifest.json",
            ],
        },
    }
    if data_pkg.is_file() and paths.sha256_file(data_pkg) != DATA_PACKAGE_SHA:
        raise RuntimeError("existing round-1 data package SHA mismatch")
    paths.write_json_atomic(out, man)
    sha = paths.sha256_file(out)
    out.with_name("sync_manifest.sha256").write_text(
        f"{sha}  {out.name}\n", encoding="utf-8", newline="\n")
    print(json.dumps({"n_git": len(man["git_code"]["files"]),
                      "n_runtime": len(runtime), "self_sha": sha,
                      "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
