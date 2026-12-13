"""Verify the manual data subset after transfer (hashes and counts)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import paths


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="remote_jobs/r2_baseline/sync_manifest.json")
    ap.add_argument("--target-root", default=None)
    ap.add_argument("--json-out", default="outputs/r2_baseline/sync_verify.json")
    ap.add_argument("--data-only", action="store_true",
                    help="SUBSET_MANIFEST contains data only; do not claim full code verification")
    args = ap.parse_args(argv)
    man = paths.read_json(Path(args.manifest))
    root = Path(args.target_root or man["target_root"])
    bad = []
    total = 0
    for item in man["manual_data_subset"]["files"]:
        p = root / item["target"]
        if not p.is_file():
            bad.append({"path": item["target"], "reason": "missing"})
            continue
        allowed_sizes = {item["bytes"]}
        if item["target"] == "processed/data_spec.md":
            allowed_sizes.add(item.get("bytes_lf", item["bytes"]))
        if p.stat().st_size not in allowed_sizes:
            bad.append({"path": item["target"], "reason": "size"})
            continue
        raw_ok = paths.sha256_file(p) == item["sha256"]
        if item["target"] == "processed/data_spec.md":
            lf_ok = paths.sha256_lf(p) == paths.EXPECTED["data_spec_lf_sha256"]
            frozen = paths.MODEL_ROOT / item.get("frozen_raw", "")
            frozen_ok = (frozen.is_file()
                         and paths.sha256_file(frozen) == paths.EXPECTED["data_spec_sha256"]
                         and paths.sha256_lf(frozen) == paths.EXPECTED["data_spec_lf_sha256"])
            if not (raw_ok or (lf_ok and frozen_ok)):
                bad.append({"path": item["target"], "reason": "raw/LF+frozen-equivalence"})
        elif not raw_ok:
            bad.append({"path": item["target"], "reason": "sha256"})
        total += item["bytes"]
    for item in man.get("git_code", {}).get("files", []):
        p = paths.MODEL_ROOT / item["path"]
        if not p.is_file():
            bad.append({"path": item["path"], "reason": "git missing"})
            continue
        actual = paths.sha256_file(p) if item.get("binary") else paths.sha256_lf(p)
        expected = item.get("sha256_raw") if item.get("binary") else item["sha256_lf"]
        if actual != expected:
            bad.append({"path": item["path"], "reason": "git LF/sha256"})
    for item in man.get("frozen_artifacts", []):
        p = paths.MODEL_ROOT / item["path"]
        if not p.is_file() or paths.sha256_file(p) != item["sha256_raw"]:
            bad.append({"path": item["path"], "reason": "frozen raw sha256"})
    for item in man.get("runtime_dependencies", []):
        p = paths.MODEL_ROOT / item["path"]
        if not p.is_file() or paths.sha256_lf(p) != item["sha256_lf"]:
            bad.append({"path": item["path"], "reason": "runtime dependency LF/sha256"})
    git = man.get("git_code", {})
    self_path = git.get("self_manifest")
    self_sha = git.get("self_sha256_file")
    if self_path:
        p = paths.MODEL_ROOT / self_path
        if not p.is_file():
            bad.append({"path": self_path, "reason": "manifest missing"})
        elif self_sha:
            sp = paths.MODEL_ROOT / self_sha
            if not sp.is_file():
                bad.append({"path": self_sha, "reason": "external manifest SHA missing"})
            else:
                token = sp.read_text(encoding="utf-8").split()[0]
                if token != paths.sha256_file(p):
                    bad.append({"path": self_path, "reason": "external manifest SHA mismatch"})
    if not args.data_only:
        if not git.get("files"):
            bad.append({"path": "git_code.files", "reason": "no code files listed"})
        if not man.get("runtime_dependencies"):
            bad.append({"path": "runtime_dependencies", "reason": "no runtime dependency hashes"})
    result = {"schema": "r2-sync-verify-v1",
              "manifest": str(args.manifest),
              "target_root": str(root),
              "n_expected": len(man["manual_data_subset"]["files"]),
              "n_code_files": len(man.get("git_code", {}).get("files", [])),
              "n_runtime_dependencies": len(man.get("runtime_dependencies", [])),
              "data_only": bool(args.data_only),
              "bytes_verified": total,
              "problems": bad,
              "status": "PASS" if not bad else "FAIL"}
    paths.write_json_atomic(Path(args.json_out), result)
    print(json.dumps({"status": result["status"], "n_expected": result["n_expected"],
                      "problems": len(bad), "out": str(args.json_out)}, ensure_ascii=False))
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
