#!/usr/bin/env python
"""Copy the *effective* input identity files for one FE v2 batch into a stage.

The batch manifest carries explicit protocol/ledger/split/stats paths.  This
helper copies those paths (not the old default splits/stats directories) and
verifies their hashes before the collector writes the archive.  Missing files
or hash drift exit non-zero; no old default silently substitutes.

For historical manifests without explicit paths, the old protocol_v1/stats
defaults are used, preserving old-batch collection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def sha_raw(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def native(s):
    p = str(s)
    import re
    m = re.match(r"^/([A-Za-z])/(.*)$", p)
    return f"{m.group(1).upper()}:/{m.group(2)}" if (os.name == "nt" and m) else p


def copy_checked(src: Path, dst: Path, expected: str, mode: str) -> None:
    if not src.is_file():
        raise SystemExit(f"collector: missing effective input: {src}")
    actual = sha_raw(src) if mode == "raw" else sha_lf(src)
    if actual != expected:
        raise SystemExit(f"collector: hash mismatch for {src}: {actual} != {expected}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--processed-root", required=True)
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--config-root", default=None)
    a = ap.parse_args()
    man = json.loads(Path(native(a.manifest)).read_text(encoding="utf-8"))
    ii = man.get("input_identity") or {}
    processed = Path(native(a.processed_root))
    project = Path(native(a.project_root))
    config_root = Path(native(a.config_root or (project / "configs" / "three_topology_fe_v2")))
    stage = Path(native(a.stage))

    # New manifests carry explicit paths; old ones fall back to protocol_v1.
    protocol_rel = ii.get("protocol_file") or "splits/protocol_v1.json"
    ledger_rel = ii.get("role_ledger_file") or "splits/role_ledger_v1.csv"
    split_rel = ii.get("split_manifest_file") or "splits/split_manifest.json"
    stats_dir = ii.get("stats_dir") or "stats"
    copy_checked(processed / protocol_rel, stage / "processed" / protocol_rel,
                 ii["protocol_sha256"], "raw")
    copy_checked(processed / ledger_rel, stage / "processed" / ledger_rel,
                 ii["role_ledger_sha256"], "raw")
    copy_checked(processed / split_rel, stage / "processed" / split_rel,
                 ii["split_manifest_sha256"], "raw")
    for topo, expected in (ii.get("stats_sha256") or {}).items():
        rel = f"{stats_dir}/{topo}.json"
        copy_checked(processed / rel, stage / "processed" / rel, expected, "raw")

    # Effective config and schema, preserving their repository-relative paths.
    cfg_rel = man["train_config"]
    cfg_src = project / cfg_rel
    cfg_dst = stage / cfg_rel if cfg_rel.startswith("configs/") else stage / "configs" / Path(cfg_rel).name
    copy_checked(cfg_src, cfg_dst, man["train_config_sha256"], "lf")
    schema_src = config_root / "feature_schema.json"
    schema_dst = stage / "configs/three_topology_fe_v2/feature_schema.json"
    copy_checked(schema_src, schema_dst, ii["feature_schema_sha256"], "lf")

    print(json.dumps({
        "batch_id": man.get("batch_id"),
        "protocol": protocol_rel, "ledger": ledger_rel, "split_manifest": split_rel,
        "stats": sorted((ii.get("stats_sha256") or {}).keys()),
        "train_config": cfg_rel, "feature_schema": "configs/three_topology_fe_v2/feature_schema.json",
        "verified": True,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
