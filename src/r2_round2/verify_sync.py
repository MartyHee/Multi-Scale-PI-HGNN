"""Verify round-2 Git files, runtime dependencies, self SHA and existing data package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import paths


def _verify_data_subset(man, project_root: Path):
    files = man.get("manual_data_subset", {}).get("files", [])
    if not files:
        return {"ok": False, "reason": "subset manifest has no files"}, 0
    bad = []
    for item in files:
        target = item["target"]
        if any(x in target for x in ("benchmark", "confirmation", "blocked")):
            bad.append({"path": target, "reason": "test/sealed path in train/val subset"})
            continue
        p = project_root / target
        if not p.is_file():
            bad.append({"path": target, "reason": "missing"})
            continue
        allowed = {item["bytes"]}
        if target == "processed/data_spec.md":
            allowed.add(item.get("bytes_lf", item["bytes"]))
        if p.stat().st_size not in allowed:
            bad.append({"path": target, "reason": "size"})
            continue
        raw_ok = paths.sha256_file(p) == item["sha256"]
        if target == "processed/data_spec.md":
            lf_ok = paths.sha256_lf(p) == paths.EXPECTED["data_spec_lf_sha256"]
            frozen = paths.MODEL_ROOT / item.get("frozen_raw", "")
            frozen_ok = (frozen.is_file()
                         and paths.sha256_file(frozen) == paths.EXPECTED["data_spec_sha256"]
                         and paths.sha256_lf(frozen) == paths.EXPECTED["data_spec_lf_sha256"])
            if not (raw_ok or (lf_ok and frozen_ok)):
                bad.append({"path": target, "reason": "raw/LF+frozen"})
        elif not raw_ok:
            bad.append({"path": target, "reason": "sha256"})
    return {"ok": not bad, "problems": bad, "n_files": len(files)}, len(files)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="remote_jobs/r2_round2/sync_manifest.json")
    ap.add_argument("--json-out", default="outputs/r2_round2/sync_verify.json")
    ap.add_argument("--data-package", default=None)
    ap.add_argument("--project-root", default=str(paths.MODEL_ROOT))
    args = ap.parse_args(argv)
    man = paths.read_json(Path(args.manifest))
    project_root = Path(args.project_root)
    bad = []
    for item in man.get("git_code", {}).get("files", []):
        p = paths.MODEL_ROOT / item["path"]
        actual = paths.sha256_file(p) if p.is_file() and item.get("binary") else (
            paths.sha256_lf(p) if p.is_file() else None)
        exp = item.get("sha256_raw") if item.get("binary") else item["sha256_lf"]
        if not p.is_file() or actual != exp:
            bad.append({"path": item["path"], "reason": "git LF/sha256"})
    for item in man.get("runtime_dependencies", []):
        p = paths.MODEL_ROOT / item["path"]
        actual = paths.sha256_file(p) if p.is_file() and item.get("binary") else (
            paths.sha256_lf(p) if p.is_file() else None)
        exp = item.get("sha256_raw") if item.get("binary") else item["sha256_lf"]
        if not p.is_file() or actual != exp:
            bad.append({"path": item["path"], "reason": "runtime sha256"})
    git = man.get("git_code", {})
    self_path = git.get("self_manifest")
    if self_path:
        p = paths.MODEL_ROOT / self_path
        sp = paths.MODEL_ROOT / git.get("self_sha256_file", "")
        if not p.is_file() or not sp.is_file() or \
                sp.read_text(encoding="utf-8").split()[0] != paths.sha256_file(p):
            bad.append({"path": self_path, "reason": "self external SHA"})
    pkg = man.get("existing_data_package", {})
    expected_sha = pkg.get("expected_sha256")
    pkg_candidates = []
    if args.data_package:
        pkg_candidates.append(Path(args.data_package))
    pkg_candidates += [project_root / "r2_t3_trainval_20261213.tar.gz",
                       project_root / pkg.get("path", "")]
    if project_root.resolve() == paths.MODEL_ROOT.resolve():
        pkg_candidates.append(paths.MODEL_ROOT / pkg.get("path", ""))
    data_mode = None
    data_report = None
    for cand in pkg_candidates:
        if cand.is_file():
            if paths.sha256_file(cand) != expected_sha:
                bad.append({"path": str(cand), "reason": "data package SHA mismatch"})
            data_mode = "package"
            data_report = {"path": str(cand), "sha256": paths.sha256_file(cand)}
            break
    # Always verify the actual extracted 123-file train/val subset, even when
    # a package archive is also present.
    sub_candidates = [project_root / x for x in pkg.get("subset_manifest_candidates", [])]
    sub_candidates += [project_root / "remote_jobs/r2_baseline/sync_manifest.json"]
    extracted_ok = False
    for sub in sub_candidates:
        if sub.is_file():
            subman = paths.read_json(sub)
            res, n = _verify_data_subset(subman, project_root)
            if not res["ok"]:
                bad.extend(res["problems"])
            extracted_ok = res["ok"]
            if data_mode is None:
                data_mode = "extracted_subset"
            if data_report is None:
                data_report = {}
            data_report["extracted"] = {"manifest": str(sub), "n_files": n, **res}
            break
    if not extracted_ok:
        bad.append({"path": "extracted_trainval_subset",
                    "reason": "123-file extracted subset manifest/files not verified"})
    if data_mode is None:
        bad.append({"path": "existing_data_package", "reason": "package and subset manifest missing"})
    if man.get("round1_code_identity_sha256") != paths.ROUND1_CODE_IDENTITY_SHA256:
        bad.append({"path": "round1_identity", "reason": "manifest round1 identity"})
    try:
        paths.check_round1_identity()
    except Exception as exc:
        bad.append({"path": "round1_identity", "reason": str(exc)})
    res = {"schema": "r2-round2-sync-verify-v1", "result": "PASS" if not bad else "FAIL",
           "problems": bad, "manifest": args.manifest, "data_mode": data_mode,
           "data_report": data_report,
           "n_git": len(man.get("git_code", {}).get("files", [])),
           "n_runtime": len(man.get("runtime_dependencies", []))}
    paths.write_json_atomic(Path(args.json_out), res)
    print(json.dumps({"result": res["result"], "problems": bad[:5],
                      "data_mode": data_mode, "n_git": res["n_git"],
                      "n_runtime": res["n_runtime"]}, ensure_ascii=False))
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
