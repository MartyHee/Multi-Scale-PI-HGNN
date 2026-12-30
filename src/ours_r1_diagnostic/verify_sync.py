"""Verify Studio-1 P batch sync manifest, LF hashes, code identity and frozen inputs."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from . import paths


def file_entry_ok(p, item):
    p = Path(p)
    if not p.is_file():
        return False, "missing"
    raw = p.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() != item.get("sha256_lf"):
        return False, "sha256_lf"
    if len(lf) != int(item.get("bytes", -1)):
        return False, "bytes"
    return True, "ok"


def verify(manifest_path=None, processed_root=None):
    manifest_path = Path(manifest_path or paths.SYNC_MANIFEST)
    problems = []
    if not manifest_path.is_file():
        return {"schema": "ours-study1-p-sync-verify-v1", "result": "FAIL",
                "problems": ["manifest missing"]}
    man = paths.read_json(manifest_path)
    side = manifest_path.with_name("sync_manifest.sha256")
    msha = paths.sha256_file(manifest_path)
    if not side.is_file() or side.read_text(encoding="utf-8").strip().split() != [msha, "sync_manifest.json"]:
        problems.append("external sidecar mismatch")
    for item in man.get("git_code", {}).get("files", []) + man.get("runtime_dependencies", []):
        ok, why = file_entry_ok(paths.MODEL_ROOT / item["path"], item)
        if not ok:
            problems.append(f"{item['path']}: {why}")
    if man.get("code_identity_sha256") != paths.code_identity_sha():
        problems.append("code identity drift")
    exp_data = {k: paths.EXPECTED_DATA[k] for k in
                ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256", "data_spec_sha256")}
    if man.get("data_identity") != exp_data:
        problems.append("data identity mismatch")
    if man.get("archive_sha256") != {k: paths.ARCHIVES[k]["sha256"] for k in paths.ARCHIVES}:
        problems.append("archive identity mismatch")
    return {
        "schema": "ours-study1-p-sync-verify-v1",
        "result": "PASS" if not problems else "FAIL",
        "problems": problems, "manifest": str(manifest_path),
        "manifest_sha256": msha,
        "sidecar_sha256": paths.sha256_file(side) if side.is_file() else None,
        "code_identity_sha256": paths.code_identity_sha(),
        "n_git": len(man.get("git_code", {}).get("files", [])),
        "n_runtime": len(man.get("runtime_dependencies", [])),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(paths.SYNC_MANIFEST))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    res = verify(args.manifest)
    if args.json_out:
        paths.write_json_atomic(args.json_out, res)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
