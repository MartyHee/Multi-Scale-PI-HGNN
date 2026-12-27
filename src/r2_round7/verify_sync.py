"""Verify round-6 Git files, reused dependencies, frozen identities and data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import paths


def file_entry_ok(p: Path, item: dict):
    """LF-normalized text comparison; changing content must fail.

    CRLF and LF copies of the same text are both accepted; raw-byte metadata
    (if present) is informational only.
    """
    if not Path(p).is_file():
        return False, "missing"
    raw = Path(p).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() != item.get("sha256_lf"):
        return False, "sha256_lf"
    if len(lf) != item.get("bytes"):
        return False, "bytes_lf"
    return True, "ok"


def _data_subset_check(project_root: Path):
    from src.r2_round2 import verify_sync as r2_verify
    cands = [project_root / x for x in (
        "SUBSET_MANIFEST.json", "remote_jobs/r2_baseline/SUBSET_MANIFEST.json",
        "remote_jobs/r2_baseline/sync_manifest.json")]
    for p in cands:
        if p.is_file():
            man = paths.read_json(p)
            res, n = r2_verify._verify_data_subset(man, project_root)
            return {"manifest": str(p), "n_files": n, **res}, p
    return {"ok": False, "problems": [{"path": "subset", "reason": "no subset manifest"}]}, None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="remote_jobs/r2_round7/sync_manifest.json")
    ap.add_argument("--json-out", default="outputs/r2_round7/sync_verify.json")
    ap.add_argument("--project-root", default=str(paths.MODEL_ROOT))
    ap.add_argument("--data-package", default=None)
    args = ap.parse_args(argv)
    man = paths.read_json(Path(args.manifest))
    project_root = Path(args.project_root)
    bad = []
    for item in man.get("git_code", {}).get("files", []):
        p = paths.MODEL_ROOT / item["path"]
        ok, why = file_entry_ok(p, item)
        if not ok:
            bad.append({"path": item["path"], "reason": f"git LF/sha256/size ({why})"})
    for item in man.get("runtime_dependencies", []):
        p = paths.MODEL_ROOT / item["path"]
        ok, why = file_entry_ok(p, item)
        if not ok:
            bad.append({"path": item["path"], "reason": f"runtime dependency sha256/size ({why})"})
    git = man.get("git_code", {})
    sp = paths.MODEL_ROOT / git.get("self_sha256_file", "")
    self_p = paths.MODEL_ROOT / git.get("self_manifest", "")
    if not self_p.is_file() or not sp.is_file() or \
            sp.read_text(encoding="utf-8").split()[0] != paths.sha256_file(self_p):
        bad.append({"path": "self_manifest", "reason": "self external SHA"})
    try:
        frozen = paths.check_frozen_identities()
    except Exception as exc:  # noqa: BLE001
        bad.append({"path": "frozen_identities", "reason": str(exc)})
        frozen = None
    if man.get("round7_code_identity_sha256") != paths.code_identity_sha():
        bad.append({"path": "round7_code_identity", "reason": "code identity drift"})
    if man.get("round5_code_identity_sha256") != paths.ROUND5_CODE_IDENTITY_SHA256 or \
            man.get("round5_sync_manifest_sha256") != paths.ROUND5_SYNC_MANIFEST_SHA256:
        bad.append({"path": "round5_frozen", "reason": "round-5 reference drift"})
    if man.get("round6_code_identity_sha256") != paths.ROUND6_CODE_IDENTITY_SHA256 or \
            man.get("round6_sync_manifest_sha256") != paths.ROUND6_SYNC_MANIFEST_SHA256:
        bad.append({"path": "round6_frozen", "reason": "round-6 reference drift"})
    if man.get("round4_code_identity_sha256") != paths.ROUND4_CODE_IDENTITY_SHA256 or \
            man.get("round4_sync_manifest_sha256") != paths.ROUND4_SYNC_MANIFEST_SHA256:
        bad.append({"path": "round4_frozen", "reason": "round-4 reference drift"})
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "loader_sha256", "data_spec_sha256"):
        if man.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
            bad.append({"path": "data_identity", "reason": k})
    try:
        paths.check_release_identity(project_root / "processed"
                                     if (project_root / "processed").is_dir()
                                     else paths.PROCESSED)
    except Exception as exc:  # noqa: BLE001
        bad.append({"path": "release_identity", "reason": str(exc)})
    pkg = man.get("existing_data_package", {})
    data_mode = None
    data_report = None
    cands = []
    if args.data_package:
        cands.append(Path(args.data_package))
    cands += [project_root / "r2_t3_trainval_20261213.tar.gz",
              project_root / pkg.get("path", ""),
              paths.MODEL_ROOT / pkg.get("path", "")]
    for cand in cands:
        if cand.is_file():
            if paths.sha256_file(cand) != pkg.get("expected_sha256"):
                bad.append({"path": str(cand), "reason": "data package SHA mismatch"})
            data_mode = "package"
            data_report = {"path": str(cand), "sha256": paths.sha256_file(cand)}
            break
    sub, sub_p = _data_subset_check(project_root)
    if not sub.get("ok"):
        bad.append({"path": "extracted_trainval_subset",
                    "reason": sub.get("problems", [])[:3]})
    if data_mode is None:
        data_mode = "extracted_subset"
    if isinstance(data_report, dict):
        data_report["extracted"] = sub
    res = {
        "schema": "r2-round7-sync-verify-v1",
        "result": "PASS" if not bad else "FAIL",
        "problems": bad, "manifest": args.manifest, "data_mode": data_mode,
        "data_report": data_report, "frozen": frozen,
        "n_git": len(man.get("git_code", {}).get("files", [])),
        "n_runtime": len(man.get("runtime_dependencies", [])),
    }
    out = Path(args.json_out)
    if not out.is_absolute():
        out = paths.MODEL_ROOT / out
    paths.write_json_atomic(out, res)
    print(json.dumps({"result": res["result"], "problems": bad[:5],
                      "data_mode": data_mode, "n_git": res["n_git"],
                      "n_runtime": res["n_runtime"]}, ensure_ascii=False))
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
