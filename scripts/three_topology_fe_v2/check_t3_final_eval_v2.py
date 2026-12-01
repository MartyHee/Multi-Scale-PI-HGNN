#!/usr/bin/env python
"""Read-only T3 final-eval readiness check.

No dataset is constructed; no test/blocked response or label is read.  This
script checks the v2 manifest, root resolution, raw data hashes, LF code hashes,
and all 36 checkpoint identities/state dicts before any evaluation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def resolve(root: Path, rel: str) -> Path:
    return (root / Path(rel.replace("\\", "/"))).resolve()


def file_digest(path: Path, mode: str) -> str:
    if mode == "raw_bytes":
        return sha_raw(path)
    if mode == "sha256_lf":
        return sha_lf(path)
    raise ValueError(f"unknown hash_mode: {mode!r}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "remote_jobs/three_topology_fe_v2/manifests/final_eval_t3_36_v2.json")
    ap.add_argument("--project-root", default=os.environ.get("PROJECT_ROOT", str(ROOT)))
    ap.add_argument("--package-root", default=os.environ.get("PACKAGE_ROOT", ""))
    ap.add_argument("--processed-root", default=os.environ.get("PROCESSED_ROOT", ""))
    ap.add_argument("--formal-output-root", default=os.environ.get("THREE_TOPO_FORMAL_OUTPUT_ROOT", ""))
    ap.add_argument("--checkpoint-source", choices=["auto", "server", "local"], default="auto")
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/fe_v2_t3_final_eval_check")
    a = ap.parse_args()

    manifest_path = a.manifest.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    stored = manifest.get("manifest_sha256")
    calc = canonical_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    if stored != calc:
        raise SystemExit(f"manifest hash mismatch: stored={stored} calc={calc}")

    project = Path(a.project_root).resolve()
    roots = {
        "project_root": project,
        "package_root": Path(a.package_root).resolve() if a.package_root
        else Path(manifest["roots_contract"]["package_root"]["default_local"]).resolve(),
        "processed_root": Path(a.processed_root).resolve() if a.processed_root
        else Path(manifest["roots_contract"]["processed_root"]["default_local"]).resolve(),
        "formal_output_root": Path(a.formal_output_root).resolve() if a.formal_output_root
        else Path(manifest["roots_contract"]["formal_output_root"]["default_local"]).resolve(),
    }
    # Server check should pass --checkpoint-source server explicitly; auto uses
    # server paths when they exist, otherwise the local review path.
    source = a.checkpoint_source
    if source == "auto":
        first = manifest["runs"][0]
        source = "server" if (roots["formal_output_root"] / first["checkpoint_relpath"]).is_file() else "local"
    cp_root = roots["formal_output_root"] if source == "server" else project
    cp_key = "checkpoint_relpath" if source == "server" else "local_checkpoint_relpath"

    problems = []
    data_rows = []
    for key, rec in manifest["data_contract"]["files"].items():
        p = resolve(roots[rec["root"]], rec["relpath"])
        mode = rec.get("hash_mode")
        try:
            ok = p.is_file() and file_digest(p, mode) == rec.get("sha256")
        except ValueError as exc:
            ok = False
            problems.append(f"data:{key}:{exc}")
        data_rows.append({"file": key, "path": str(p), "exists": p.is_file(),
                          "hash_ok": ok, "hash_mode": mode})
        if not ok and not any(str(x).startswith(f"data:{key}:") for x in problems):
            problems.append(f"data:{key}")
    bundle = manifest["code_bundle"]
    if bundle.get("hash_mode") != "sha256_lf":
        problems.append("code_bundle:unknown_hash_mode")
    for rec in bundle["files"]:
        p = resolve(project, rec["relpath"])
        mode = rec.get("hash_mode")
        if mode != "sha256_lf":
            ok = False
            problems.append(f"code:{rec['relpath']}:unknown_hash_mode")
        else:
            ok = p.is_file() and sha_lf(p) == rec.get("sha256_lf")
        data_rows.append({"file": "code:" + rec["relpath"], "path": str(p),
                          "exists": p.is_file(), "hash_ok": ok,
                          "hash_mode": mode})
        if not ok and not any(str(x).startswith(f"code:{rec['relpath']}:") for x in problems):
            problems.append(f"code:{rec['relpath']}")

    runs = []
    for i, run in enumerate(manifest["runs"], 1):
        ckpt = resolve(cp_root, run[cp_key])
        row = {"index": i, "label": run["label"], "model": run["model"],
               "seed": run["seed"], "role": run["role"], "checkpoint": str(ckpt),
               "exists": ckpt.is_file()}
        if not ckpt.is_file():
            row["ok"] = False
            row["error"] = "checkpoint missing"
            runs.append(row); continue
        if sha_raw(ckpt) != run["checkpoint_sha256"]:
            row["ok"] = False
            row["error"] = "checkpoint sha256 mismatch"
            runs.append(row); continue
        import torch

        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        ident = ck.get("identity", {})
        core = run.get("identity_core", {})
        checks = {
            "model_name": ident.get("model_name") == run["model"],
            "seed": int(ident.get("seed", -1)) == int(run["seed"]),
            "topology": ident.get("fold_id") == manifest["topology"],
            "protocol": ident.get("protocol_sha256") == core.get("protocol_sha256"),
            "stats": ident.get("stats_sha256") == core.get("stats_sha256"),
            "samples": ident.get("samples_jsonl_sha256") == core.get("samples_jsonl_sha256"),
            "ledger": ident.get("role_ledger_sha256") == core.get("role_ledger_sha256"),
            "split": ident.get("split_manifest_sha256") == core.get("split_manifest_sha256"),
            "schema": ident.get("feature_schema_sha256") == core.get("feature_schema_sha256"),
            "config": ident.get("model_config_sha256") == core.get("model_config_sha256"),
        }
        if "q_mode" in core:
            checks["q_mode"] = ident.get("q_mode") == core.get("q_mode")
        if "membership_mode" in core:
            checks["membership_mode"] = ident.get("membership_mode") == core.get("membership_mode")
        try:
            params = int(sum(v.numel() for k, v in ck["model_state"].items()
                             if not k.endswith(("running_mean", "running_var",
                                                "num_batches_tracked"))))
            checks["state_dict_load"] = True
            checks["params"] = params == int(run.get("params") or -1)
        except Exception as exc:  # noqa: BLE001
            checks["state_dict_load"] = False
            row["error"] = f"state_dict: {exc}"
        row["checks"] = checks
        row["ok"] = all(checks.values())
        if not row["ok"]:
            row["error"] = "identity/parameter check failed: " + ",".join(
                k for k, v in checks.items() if not v)
        runs.append(row)
        if not row["ok"]:
            problems.append(f"run:{run['label']}/{run['seed']}")

    expected = int(manifest["expected_runs"])
    done = sum(1 for r in runs if r["ok"])
    result = {
        "schema": "fe-v2-t3-final-eval-readiness-v1",
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "manifest": str(manifest_path),
        "manifest_sha256": stored,
        "checkpoint_source": source,
        "roots": {k: str(v) for k, v in roots.items()},
        "expected_runs": expected,
        "done_runs": done,
        "failed_runs": [f"{r['label']}/{r['seed']}" for r in runs if not r["ok"]],
        "problems": problems,
        "overall_ok": len(problems) == 0 and done == expected,
        "test_data_read": False,
        "inference_run": False,
        "data_files": data_rows,
        "runs": runs,
    }
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "read_only_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "manifest_sha256", "checkpoint_source", "expected_runs", "done_runs",
        "failed_runs", "overall_ok", "test_data_read", "inference_run")},
        ensure_ascii=False, indent=2))
    return 0 if result["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
