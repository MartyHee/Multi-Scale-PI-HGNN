"""Build the minimal delta sync manifest for the reload-supplement files.

The original remote_jobs/r2_round2/sync_manifest.json and its .sha256 are
never modified; this manifest binds their exact bytes as the base identity.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import paths
from . import supplement_common as sc


def build_manifest():
    files = []
    for rel in sorted(sc.SUPPLEMENT_TOOL_FILES):
        p = paths.MODEL_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        files.append({"path": rel, "sha256_lf": paths.sha256_lf(p),
                      "bytes": p.stat().st_size})
    return {
        "schema": sc.SYNC_RELOAD_MANIFEST_SCHEMA,
        "created_utc": sc.utc_now(),
        "tool_version": sc.SUPPLEMENT_TOOL_VERSION,
        "round1_code_identity_sha256": paths.ROUND1_CODE_IDENTITY_SHA256,
        "round2_code_identity_sha256": paths.code_identity_sha(),
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "base_sync_manifest": {
            "path": sc.FORMAL_SYNC_MANIFEST_REL,
            "sha256": paths.sha256_file(paths.MODEL_ROOT / sc.FORMAL_SYNC_MANIFEST_REL),
            "expected_sha256": sc.ORIGINAL_SYNC_MANIFEST_SHA256,
            "preserved": True,
        },
        "git_code": {
            "files": files,
            "self_manifest": sc.RELOAD_SYNC_MANIFEST_REL,
            "self_sha256_file": sc.RELOAD_SYNC_MANIFEST_SHA_REL,
        },
        "runtime_dependencies_changed": False,
        "note": "minimal added-file sync manifest; original sync bytes preserved",
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=sc.RELOAD_SYNC_MANIFEST_REL)
    args = ap.parse_args(argv)
    sc.assert_original_identity()
    man = build_manifest()
    out = Path(args.out)
    if not out.is_absolute():
        out = paths.MODEL_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(payload)
    tmp.replace(out)
    sha = paths.sha256_file(out)
    side = out.with_suffix(".sha256")
    side.write_bytes(f"{sha}  {out.name}\n".encode("utf-8"))
    print(json.dumps({"n_files": len(man["git_code"]["files"]),
                      "self_sha": sha, "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
