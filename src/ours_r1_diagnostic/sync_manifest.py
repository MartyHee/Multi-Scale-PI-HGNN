"""Generate exact sync manifest + external sidecar for Study-1 P batch."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
from . import paths


def _text_entry(p, rel):
    raw = p.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return {"path": rel, "sha256_lf": hashlib.sha256(lf).hexdigest(),
            "bytes": len(lf), "bytes_raw": len(raw),
            "sha256_raw": hashlib.sha256(raw).hexdigest()}


def _files():
    out = []
    for d in paths.GIT_DIRS:
        root = paths.MODEL_ROOT / d
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            if p.name in ("sync_manifest.json", "sync_manifest.sha256") or p.name.endswith(".tmp"):
                continue
            out.append(_text_entry(p, p.relative_to(paths.MODEL_ROOT).as_posix()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(paths.SYNC_MANIFEST))
    args = ap.parse_args(argv)
    out = Path(args.out)
    runtime = []
    for rel in paths.REUSED_DEPENDENCIES:
        p = paths.MODEL_ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        ent = _text_entry(p, rel)
        ent["role"] = "reused_read_only_dependency"
        runtime.append(ent)
    man = {
        "schema": "ours-study1-p-sync-manifest-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_identity_sha256": paths.code_identity_sha(),
        "data_identity": {k: paths.EXPECTED_DATA[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "archive_sha256": {k: paths.ARCHIVES[k]["sha256"] for k in paths.ARCHIVES},
        "hash_convention": {
            "text_files": "sha256_lf over CRLF->LF normalized bytes; bytes is LF length; raw metadata informational",
            "self_sidecar": "sha256 over raw sync_manifest.json bytes",
        },
        "git_code": {"files": _files(),
                     "self_manifest": "remote_jobs/ours_r1_diagnostic/sync_manifest.json",
                     "self_sha256_file": "remote_jobs/ours_r1_diagnostic/sync_manifest.sha256"},
        "runtime_dependencies": runtime,
        "notes": ["frozen model archives are read from existing remote_artifacts and verified by SHA256",
                  "no model/data/previous-round file is modified"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_bytes(payload); tmp.replace(out)
    sha = paths.sha256_file(out)
    out.with_name("sync_manifest.sha256").write_bytes(f"{sha}  {out.name}\n".encode("utf-8"))
    print(json.dumps({"n_git": len(man["git_code"]["files"]), "n_runtime": len(runtime),
                      "self_sha": sha, "code_identity_sha256": man["code_identity_sha256"],
                      "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
