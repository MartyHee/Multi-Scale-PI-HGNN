"""Generate exact paired G sync manifest + external sidecar."""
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
        ent = _text_entry(p, rel); ent["role"] = "reused_read_only_dependency"
        runtime.append(ent)
    man = {
        "schema": "ours-study1-g-paired-sync-manifest-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_identity_sha256": paths.code_identity_sha(),
        "data_identity": {k: paths.EXPECTED_DATA[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "g_data_extra": {"subset_manifest_sha256": paths.sha256_file(paths.SUBSET_MANIFEST),
                         "n_subset_files": paths.SUBSET_COUNT,
                         "t3_csv_sha256": paths.T3_CSV_SHA256,
                         "n_total_files": paths.TOTAL_DATA_FILES},
        "g0_reference": {
            "R5_archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
            "P_archive_sha256": paths.P_ARCHIVE_SHA256,
            "G0_config_sha256": paths.G0_CONFIG_SHA256,
            "seeds": {str(s): paths.G0_SEED_REFERENCE[s] for s in paths.ALL_SEEDS},
            "initial_screen_package_sha256": paths.INITIAL_SCREEN_PACKAGE_SHA256,
            "initial_screen_code_identity": paths.INITIAL_SCREEN_CODE_IDENTITY,
            "initial_screen_sync_manifest_sha256": paths.INITIAL_SCREEN_SYNC_MANIFEST_SHA256,
        },
        "batch_id": paths.BATCH_ID,
        "task_ids": paths.paired_task_ids(),
        "allowed_physical_gpus": list(paths.ALLOWED_PHYSICAL_GPUS),
        "paired_seeds": list(paths.PAIRED_SEEDS),
        "hash_convention": {
            "text_files": "sha256_lf over CRLF->LF normalized bytes; bytes is LF length; raw metadata informational",
            "self_sidecar": "sha256 over raw sync_manifest.json bytes",
        },
        "git_code": {"files": _files(),
                     "self_manifest": "remote_jobs/ours_r1_g_paired/sync_manifest.json",
                     "self_sha256_file": "remote_jobs/ours_r1_g_paired/sync_manifest.sha256"},
        "runtime_dependencies": runtime,
        "notes": ["G0 reuses frozen R5/P same-seed references for seeds 20261117/18/19; no G0 retraining",
                  "Initial screening seed 20261117 G1-G3 is reused from verified repack1 package; paired queue contains six new tasks only",
                  "model/math/data/reload logic is imported read-only from src/ours_r1_g; old files unchanged"],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = out.with_name(out.name + ".tmp"); tmp.write_bytes(payload); tmp.replace(out)
    sha = paths.sha256_file(out)
    out.with_name("sync_manifest.sha256").write_bytes(f"{sha}  {out.name}\n".encode("utf-8"))
    print(json.dumps({"n_git": len(man["git_code"]["files"]), "n_runtime": len(runtime),
                      "self_sha": sha, "code_identity_sha256": man["code_identity_sha256"],
                      "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
