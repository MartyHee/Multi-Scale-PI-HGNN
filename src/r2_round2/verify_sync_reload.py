"""Verify the minimal added-file reload sync manifest and base identity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import paths
from . import supplement_common as sc


def verify_manifest_file(manifest_path: Path):
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return {"schema": "r2-round2-reload-sync-verify-v1", "result": "FAIL",
                "problems": ["manifest missing"], "manifest": str(manifest_path)}
    try:
        man = paths.read_json(manifest_path)
    except Exception as exc:  # noqa: BLE001
        return {"schema": "r2-round2-reload-sync-verify-v1", "result": "FAIL",
                "problems": [f"manifest JSON invalid: {exc}"],
                "manifest": str(manifest_path)}
    problems = []
    if man.get("schema") != sc.SYNC_RELOAD_MANIFEST_SCHEMA:
        problems.append("manifest schema mismatch")
    if man.get("round2_code_identity_sha256") != sc.ORIGINAL_CODE_IDENTITY_SHA256:
        problems.append("base round2 code identity mismatch")
    if man.get("round1_code_identity_sha256") != sc.ORIGINAL_ROUND1_CODE_IDENTITY_SHA256:
        problems.append("base round1 code identity mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "loader_sha256", "data_spec_sha256"):
        if man.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
            problems.append(f"data identity mismatch {k}")
    base = man.get("base_sync_manifest", {})
    old_path = paths.MODEL_ROOT / sc.FORMAL_SYNC_MANIFEST_REL
    if base.get("path") != sc.FORMAL_SYNC_MANIFEST_REL:
        problems.append("base sync manifest path mismatch")
    if base.get("expected_sha256") != sc.ORIGINAL_SYNC_MANIFEST_SHA256:
        problems.append("base sync manifest expected SHA mismatch")
    if not old_path.is_file():
        problems.append("base sync manifest missing")
    elif paths.sha256_file(old_path) != sc.ORIGINAL_SYNC_MANIFEST_SHA256:
        problems.append("base sync manifest bytes changed (must be preserved)")
    git = man.get("git_code", {})
    files = git.get("files", [])
    if not files:
        problems.append("empty file list")
    seen = set()
    for item in files:
        rel = item.get("path")
        if rel in seen:
            problems.append(f"duplicate file {rel}")
            continue
        seen.add(rel)
        if str(rel).startswith("processed/") and any(
                x in str(rel) for x in ("benchmark", "confirmation", "blocked")):
            problems.append(f"sealed/test data path in sync manifest: {rel}")
            continue
        try:
            p = sc.resolve_under(paths.MODEL_ROOT, rel)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"unsafe path {rel}: {exc}")
            continue
        if not p.is_file():
            problems.append(f"missing file {rel}")
            continue
        if paths.sha256_lf(p) != item.get("sha256_lf"):
            problems.append(f"sha256_lf mismatch {rel}")
        if p.stat().st_size != item.get("bytes"):
            problems.append(f"size mismatch {rel}")
    # Self sidecar binding.
    self_rel = git.get("self_sha256_file")
    if self_rel:
        sp = paths.MODEL_ROOT / self_rel
        if not sp.is_file():
            problems.append("self sha256 sidecar missing")
        else:
            line = sp.read_text(encoding="utf-8").strip().split()
            if not line or line[0] != paths.sha256_file(manifest_path):
                problems.append("self external SHA mismatch")
    # Verify original code identity remains unchanged.
    try:
        sc.assert_original_identity()
    except Exception as exc:  # noqa: BLE001
        problems.append(f"original identity error: {exc}")
    return {
        "schema": "r2-round2-reload-sync-verify-v1",
        "result": "PASS" if not problems else "FAIL",
        "problems": problems,
        "manifest": str(manifest_path),
        "manifest_sha256": paths.sha256_file(manifest_path) if manifest_path.is_file() else None,
        "n_files": len(files),
        "base_sync_manifest_sha256": sc.ORIGINAL_SYNC_MANIFEST_SHA256,
        "round2_code_identity_sha256": paths.code_identity_sha(),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=sc.RELOAD_SYNC_MANIFEST_REL)
    ap.add_argument("--json-out", default="outputs/r2_round2/sync_verify_reload.json")
    args = ap.parse_args(argv)
    mp = Path(args.manifest)
    if not mp.is_absolute():
        mp = paths.MODEL_ROOT / mp
    res = verify_manifest_file(mp)
    out = Path(args.json_out)
    if not out.is_absolute():
        out = paths.MODEL_ROOT / out
    paths.write_json_atomic(out, res)
    print(json.dumps({"result": res["result"], "problems": res["problems"][:5],
                      "n_files": res.get("n_files")}, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
