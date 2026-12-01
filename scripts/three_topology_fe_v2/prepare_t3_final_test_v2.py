#!/usr/bin/env python
"""Build the portable v2 T3 final-evaluation manifest.

Local-only manifest generation.  The server does NOT execute this file (nor its
local v1 helper import); it only consumes the generated runtime manifest.

The v1 manifest is left untouched.  v2 stores:
  * explicit root keys (project/package/processed/formal output),
  * POSIX relative data and checkpoint paths,
  * both the local review path (for the local rehearsal) and the server
    original training path (for the server read-only check),
  * raw-byte hashes for data/checkpoints and LF-normalized hashes for code.

This script is test-blind: it reads protocol roles/sample IDs for counts and
hashes, but never opens a response/label shard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prepare_t3_final_test import (  # noqa: E402
    SEEDS, TOPO, specs, inspect, resolve_path, test_contract,
)
from src.data.three_topology_fe_v2 import paths  # noqa: E402

SERVER_MARKER = "outputs/three_topology_fe_v2/formal/"
SERVER_PREFIX = SERVER_MARKER
CODE_FILES = [
    "scripts/three_topology_fe_v2/prepare_t3_final_test_v2.py",
    "scripts/three_topology_fe_v2/check_t3_final_eval_v2.py",
    "scripts/three_topology_fe_v2/eval_t3_final_test_v2.py",
    "src/models/baselines/hgt_baseline.py",
    "src/models/baselines/hgt_global.py",
    "src/models/baselines/hgt_global_beam.py",
    "src/models/baselines/hgt_regional.py",
    "src/models/baselines/decoders.py",
    "src/models/strong_baselines/transolver.py",
    "src/models/strong_baselines/linearno.py",
    "src/models/strong_baselines/fullfield_query.py",
    "src/train/three_topology_v2/engine.py",
    "src/train/three_topology_v2/metrics.py",
    "src/train/three_topology_v2/registry.py",
    "src/data/three_topology_fe_v2/evaluation.py",
    "src/data/three_topology_fe_v2/dataset.py",
    "src/data/three_topology_fe_v2/predictions.py",
    "src/data/three_topology_fe_v2/shared_cache.py",
    "src/data/three_topology_fe_v2/assemble.py",
    "src/data/three_topology_fe_v2/graph.py",
]


def sha_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def server_relpath_from_log(local_ckpt: Path) -> str:
    log = json.loads((local_ckpt.parents[1] / "run_log.json").read_text(encoding="utf-8"))
    raw = str((log.get("best") or {}).get("checkpoint_path") or "")
    i = raw.find(SERVER_MARKER)
    if i < 0:
        raise RuntimeError(f"cannot map server checkpoint path: {raw}")
    rel = raw[i:].replace("\\", "/")
    if not rel.endswith("/checkpoints/best.pt"):
        raise RuntimeError(f"unexpected server checkpoint path: {raw}")
    # v2 stores this relative to formal_output_root, not project_root.
    return rel[len(SERVER_PREFIX):]


def data_contract_local() -> Dict[str, Any]:
    package = Path(paths.PACKAGE_ROOT)
    processed = Path(paths.PROCESSED_ROOT)
    files = {
        "samples_jsonl": ("package_root", package / "samples.jsonl"),
        "dataset_manifest": ("package_root", package / "dataset_manifest.json"),
        "stats": ("processed_root", processed / "stats" / f"{TOPO}.json"),
        "protocol": ("processed_root", processed / "splits/protocol_v1.json"),
        "role_ledger": ("processed_root", processed / "splits/role_ledger_v1.csv"),
        "split_manifest": ("processed_root", processed / "splits/split_manifest.json"),
        "feature_schema": ("project_root", ROOT / "configs/three_topology_fe_v2/feature_schema.json"),
        "design_cache": ("processed_root", processed / "shared" / f"{TOPO}_design_members.npz"),
        "design_cache_meta": ("processed_root", processed / "shared" / f"{TOPO}_design_cache.json"),
        "geometry_cache": ("processed_root", processed / "shared" / f"{TOPO}_geometry.npz"),
        "field_loads": ("processed_root", processed / "fields" / f"{TOPO}_loads.npz"),
    }
    # Git text uses LF-normalized hashes; package/processed artifacts remain
    # raw-byte hashes.  feature_schema.json is the only Git text here.
    text_keys = {"feature_schema"}
    out = {}
    for key, (root_key, p) in files.items():
        if not p.is_file():
            raise FileNotFoundError(p)
        mode = "sha256_lf" if key in text_keys else "raw_bytes"
        digest = sha_lf(p) if mode == "sha256_lf" else sha_raw(p)
        out[key] = {
            "root": root_key,
            "relpath": p.relative_to(package if root_key == "package_root"
                                     else processed if root_key == "processed_root"
                                     else ROOT).as_posix(),
            "sha256": digest,
            "hash_mode": mode,
        }
    return out


def code_bundle() -> Dict[str, Any]:
    rows = []
    for rel in CODE_FILES:
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        rows.append({"relpath": rel, "sha256_lf": sha_lf(p), "hash_mode": "sha256_lf"})
    bundle = hashlib.sha256(
        "".join(f"{r['relpath']}\0{r['sha256_lf']}\n" for r in rows).encode()
    ).hexdigest()
    return {"hash_mode": "sha256_lf", "sha256_lf": bundle, "files": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT.parent / "docs/fe_v2_paper_plan_20261201/artifacts")
    ap.add_argument("--runtime-dir", type=Path,
                    default=ROOT / "remote_jobs/three_topology_fe_v2/manifests")
    args = ap.parse_args()
    out = args.out_dir.resolve()
    runtime = args.runtime_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runtime.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for spec in specs():
        for seed in SEEDS:
            local = resolve_path(spec, seed)
            row = inspect(spec, seed)
            if not row.get("checks_ok"):
                raise RuntimeError(f"checkpoint check failed: {spec.label}/{seed}: {row.get('missing_reason')}")
            row["local_checkpoint_relpath"] = Path(row["checkpoint_path"]).as_posix()
            row["checkpoint_relpath"] = server_relpath_from_log(local)
            row["checkpoint_root"] = "formal_output_root"
            row["identity_core"] = {
                k: row.get(k) for k in (
                    "stats_sha256", "samples_jsonl_sha256", "protocol_sha256",
                    "role_ledger_sha256", "split_manifest_sha256",
                    "feature_schema_sha256", "model_config_sha256",
                    "q_mode", "membership_mode")
            }
            rows.append(row)

    data = data_contract_local()
    tests = test_contract()
    old_manifest = out / "final_test_manifest.json"
    old_sha = sha_raw(old_manifest) if old_manifest.is_file() else None
    roles = {r: sum(1 for x in rows if x["role"] == r) for r in sorted({x["role"] for x in rows})}
    manifest = {
        "schema": "fe-v2-t3-final-eval-manifest-v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "prepared_not_executed",
        "formal_test_authorized": False,
        "method_frozen": True,
        "method_name": "hgt_ctx_entity (V3)",
        "topology": TOPO,
        "seeds": list(SEEDS),
        "supersedes": {
            "path": "final_test_manifest.json",
            "manifest_sha256": old_sha,
            "change": "portable roots; POSIX relative paths; server checkpoint mapping; code/data hash separation; component and atomic-run contract",
        },
        "roots_contract": {
            "project_root": {"env": "PROJECT_ROOT", "default_local": str(ROOT)},
            "package_root": {"env": "PACKAGE_ROOT", "default_local": str(paths.PACKAGE_ROOT)},
            "processed_root": {"env": "PROCESSED_ROOT", "default_local": str(paths.PROCESSED_ROOT)},
            "formal_output_root": {
                "env": "THREE_TOPO_FORMAL_OUTPUT_ROOT",
                "default_local": str(ROOT / "outputs/three_topology_fe_v2/formal"),
            },
        },
        "hash_policy": {
            "data_and_checkpoints": "sha256 over raw bytes",
            "code_and_text": "sha256 over bytes with CRLF normalized to LF",
            "do_not_compare": "raw-byte hashes and LF-normalized hashes are different algorithms and must never be compared",
        },
        "data_contract": {"files": data},
        "code_bundle": code_bundle(),
        "test_slices": tests,
        "metric_contract": {
            "primary": "equal mean of design_test/load_test/joint_test",
            "slice_selection": "graph-equal, task-equal, component-equal normalized MSE using train stats",
            "components": "6 displacement + 12 beam-end force components per slice; physical MAE/RMSE plus graph-equal normalized MSE",
            "do_not": "do not pool all test samples across slices; do not average RMSE and call it a merged RMSE",
            "aggregation": "per seed first; then mean and seed SD",
            "test_used_for_model_selection": False,
        },
        "cost_contract": {
            "batch_size": 4,
            "max_batches": None,
            "timing_scope": {
                "load_sec": "checkpoint load + model construction + state_dict load",
                "eval_e2e_sec": "three-slice evaluation including data loading, forward, metrics and export",
                "forward_sec": "pure model forward, CUDA synchronized",
                "data_sec": "batch construction/transfer inside validation",
            },
            "memory": "peak_rss_mb sampled; peak_gpu_mb from CUDA allocator",
            "note": "do not compare wall-clock across different hardware; do not call e2e time pure inference",
        },
        "execution_modes": {
            "read_only_check": "no dataset construction, no test/blocked read",
            "val_rehearsal": "design_val/load_val/joint_val only; marked VAL_REHEARSAL",
            "final_test": "requires --execute-final-test and --authorization-note; one-shot",
        },
        "roles": roles,
        "expected_runs": len(rows),
        "required_runs": sum(1 for r in rows if r["required"]),
        "runs": [{k: r.get(k) for k in (
            "model", "label", "role", "source", "seed", "required",
            "checkpoint_root", "checkpoint_relpath", "local_checkpoint_relpath", "checkpoint_sha256",
            "config_sha256", "params", "best_epoch_zero_based", "best_val_selection",
            "completed_epochs", "stop_reason", "train_sec", "infer_sec",
            "init_policy", "read_path", "identity_core", "checks_ok")} for r in rows],
    }
    manifest["manifest_sha256"] = canonical_hash(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"})
    file_hashes = {}
    for d in (out, runtime):
        target = d / "final_eval_t3_36_v2.json"
        target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        file_hashes[str(target)] = sha_raw(target)
        (d / "final_eval_t3_36_v2.sha256").write_text(
            file_hashes[str(target)] + "  final_eval_t3_36_v2.json\n", encoding="utf-8")
    summary = {
        "manifest": str(out / "final_eval_t3_36_v2.json"),
        "runtime_manifest": str(runtime / "final_eval_t3_36_v2.json"),
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_file_sha256": file_hashes[str(out / "final_eval_t3_36_v2.json")],
        "runs": len(rows), "roles": roles,
        "required_runs": manifest["required_runs"],
        "test_slices": {k: v["n_samples"] for k, v in tests["slices"].items()},
        "code_bundle_sha256_lf": manifest["code_bundle"]["sha256_lf"],
        "test_data_read": False,
        "inference_run": False,
    }
    (out / "final_eval_t3_36_v2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
