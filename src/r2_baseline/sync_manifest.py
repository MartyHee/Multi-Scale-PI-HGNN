"""Build the minimal server data-subset manifest (no data copy)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

from . import config as cfg_mod
from . import paths

DATA_ROLES = ("train", "val_design", "val_load", "val_joint")
GIT_DIRS = ("src/r2_baseline", "configs/r2_baseline",
            "server_ops/r2_baseline", "remote_jobs/r2_baseline")
RUNTIME_DEPS = (
    "processed/v3_loader.py",
    "src/data/three_topology_fe_v2/assemble.py",
    "src/data/three_topology_fe_v2/graph.py",
    "src/data/three_topology_fe_v2/schema.py",
    "src/data/three_topology_fe_v2/stats.py",
    "src/data/three_topology_v2/graph_io.py",
    "src/models/baselines/decoders.py",
    "src/models/strong_baselines/_tokens.py",
    "src/models/strong_baselines/fullfield.py",
    "src/models/strong_baselines/linearno.py",
    "src/train/three_topology_v2/metrics.py",
)


def _rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _data_files() -> List[dict]:
    files = {}
    for role in DATA_ROLES:
        split = paths.T3_ROOT / "splits" / f"{role}.jsonl"
        for row in _rows(split):
            rel = f"processed/T3/{row['array_path']}"
            files[rel] = {"source": rel, "target": rel,
                          "kind": "response_array", "role": role}
    for rel in (
        "processed/T3/schema.json",
        "processed/T3/manifest.json",
        "processed/T3/shared/T3_geometry.npz",
        "processed/T3/shared/T3_design_members.npz",
        "processed/T3/shared/units.json",
        "processed/T3/fields/T3_loads.npz",
        "processed/T3/stats/train_stats.json",
        "processed/T3/splits/train.jsonl",
        "processed/T3/splits/val_design.jsonl",
        "processed/T3/splits/val_load.jsonl",
        "processed/T3/splits/val_joint.jsonl",
        "processed/dataset_manifest.json",
        "processed/processed_receipt.json",
        "processed/data_spec.md",
        "processed/v3_loader.py",
    ):
        files[rel] = {"source": rel, "target": rel, "kind": "metadata_or_code",
                      "role": None}
    return [files[k] for k in sorted(files)]


def _git_files() -> List[dict]:
    out = []
    for d in GIT_DIRS:
        root = paths.MODEL_ROOT / d
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.name in ("sync_manifest.json", "sync_manifest.sha256"):
                continue
            if "packages" in p.parts or p.suffix == ".gz":
                continue
            if p.is_file() and "__pycache__" not in p.parts:
                entry = {"path": p.relative_to(paths.MODEL_ROOT).as_posix(),
                         "sha256_lf": paths.sha256_lf(p),
                         "bytes": p.stat().st_size}
                if p.suffix == ".raw":
                    entry["binary"] = True
                    entry["sha256_raw"] = paths.sha256_file(p)
                out.append(entry)
    # data_spec is the only processed file intended for Git; loader and data
    # arrays are manual/controlled.
    out.append({"path": "processed/data_spec.md",
                "sha256_lf": paths.sha256_lf(paths.DATA_SPEC),
                "bytes": paths.DATA_SPEC.stat().st_size})
    gitattr = paths.MODEL_ROOT / ".gitattributes"
    if gitattr.is_file():
        out.append({"path": ".gitattributes", "sha256_lf": paths.sha256_lf(gitattr),
                    "bytes": gitattr.stat().st_size})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="remote_jobs/r2_baseline/sync_manifest.json")
    ap.add_argument("--target-root", default="/home/miniconda/Bishe/Multi-Scale-PI-HGNN")
    args = ap.parse_args(argv)
    files = _data_files()
    total = 0
    for item in files:
        src = paths.MODEL_ROOT / item["source"]
        if not src.is_file():
            raise FileNotFoundError(src)
        item["bytes"] = src.stat().st_size
        item["sha256"] = paths.sha256_file(src)
        if item["source"] == "processed/data_spec.md":
            item["sha256_lf"] = paths.sha256_lf(src)
            item["bytes_lf"] = len(src.read_bytes().replace(b"\r\n", b"\n"))
            item["frozen_raw"] = paths.FROZEN_DATA_SPEC.relative_to(paths.MODEL_ROOT).as_posix()
            item["frozen_raw_sha256"] = paths.sha256_file(paths.FROZEN_DATA_SPEC)
            item["frozen_lf_sha256"] = paths.sha256_lf(paths.FROZEN_DATA_SPEC)
        total += item["bytes"]
    runtime = []
    for rel in RUNTIME_DEPS:
        p = paths.MODEL_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        runtime.append({"path": rel, "sha256_lf": paths.sha256_lf(p),
                        "bytes": p.stat().st_size,
                        "kind": "existing_runtime_dependency"})
    manifest = {
        "schema": "r2-server-sync-manifest-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_root": args.target_root,
        "conda_env": "pi_hgnn",
        "data_identity": {
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
            "data_spec_lf_sha256": paths.EXPECTED["data_spec_lf_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
        },
        "manual_data_subset": {
            "n_files": len(files),
            "bytes": total,
            "gib": round(total / 1024 ** 3, 3),
            "files": files,
            "note": "only train and three validation slices; no benchmark/confirmation/blocked arrays",
        },
        "git_code": {
            "repo": "Multi-Scale-PI-HGNN",
            "files": _git_files(),
            "self_manifest": "remote_jobs/r2_baseline/sync_manifest.json",
            "self_sha256_file": "remote_jobs/r2_baseline/sync_manifest.sha256",
        },
        "runtime_dependencies": runtime,
        "frozen_artifacts": [{
            "path": paths.FROZEN_DATA_SPEC.relative_to(paths.MODEL_ROOT).as_posix(),
            "sha256_raw": paths.sha256_file(paths.FROZEN_DATA_SPEC),
            "sha256_lf": paths.sha256_lf(paths.FROZEN_DATA_SPEC),
            "bytes": paths.FROZEN_DATA_SPEC.stat().st_size,
            "note": "raw bytes of processed/data_spec.md; .gitattributes marks *.raw binary",
        }],
        "excluded": [
            {"path": "processed/T3/arrays/benchmark_*", "reason": "test responses not in training package"},
            {"path": "processed/T3/arrays/confirmation_*", "reason": "sealed confirmation responses"},
            {"path": "processed/T3/arrays/blocked", "reason": "blocked responses"},
            {"path": "processed/T3/designs", "reason": "not used by v3_loader; design_members is the loader source"},
            {"path": "processed/T1, processed/T2", "reason": "auxiliary historical topologies; not mixed with T3"},
            {"path": "raw_data", "reason": "raw publication is a separate manual/controlled transfer"},
            {"path": "outputs", "reason": "local smoke/formal outputs, not source data"},
            {"path": "remote_jobs/r2_baseline/tasks/*_seed*.json", "reason": "generated only after frozen selection"},
        ],
        "notes": [
            "Git sync is text-only; response arrays are manual/controlled transfer.",
            "v3_loader.py and data_spec.md are hash-bound to the processed manifest; verify after transfer.",
            "Do not copy T1/T2, raw caches, benchmark/confirmation/blocked arrays into this subset.",
        ],
    }
    out = Path(args.out)
    # The detached SHA covers the exact bytes checked out by Git on Linux.
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    tmp.replace(out)
    sha_path = out.with_name("sync_manifest.sha256")
    sha_path.write_text(paths.sha256_file(out) + "  " + out.name + "\n",
                        encoding="utf-8", newline="\n")
    print(json.dumps({"n_files": len(files), "gib": manifest["manual_data_subset"]["gib"],
                      "out": str(out), "self_sha256": paths.sha256_file(out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
