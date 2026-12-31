"""Verify G sync manifest, LF hashes, tasks, frozen references and data identity."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from . import paths, make_tasks, config, data as gdata


def file_entry_ok(p, item):
    p = Path(p)
    if not p.is_file():
        return False, "missing"
    raw = p.read_bytes(); lf = raw.replace(b"\r\n", b"\n")
    if hashlib.sha256(lf).hexdigest() != item.get("sha256_lf"):
        return False, "sha256_lf"
    if len(lf) != int(item.get("bytes", -1)):
        return False, "bytes"
    return True, "ok"


def verify(manifest_path=None, offline=False):
    manifest_path = Path(manifest_path or paths.SYNC_MANIFEST)
    problems = []
    if not manifest_path.is_file():
        return {"schema": "ours-study1-g-sync-verify-v1", "result": "FAIL",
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
    gx = man.get("g_data_extra", {})
    if gx.get("subset_manifest_sha256") != paths.sha256_file(paths.SUBSET_MANIFEST) or \
            gx.get("n_subset_files") != paths.SUBSET_COUNT or gx.get("t3_csv_sha256") != paths.T3_CSV_SHA256 or \
            gx.get("n_total_files") != paths.TOTAL_DATA_FILES:
        problems.append("g_data_extra mismatch")
    g0 = man.get("g0_reference", {})
    if g0.get("R5_archive_sha256") != paths.ROUND5_ARCHIVE_SHA256 or \
            g0.get("P_archive_sha256") != paths.P_ARCHIVE_SHA256 or \
            g0.get("G0_config_sha256") != paths.G0_CONFIG_SHA256 or \
            g0.get("G0_best_sha256") != paths.G0_BEST_SHA256 or g0.get("G0_task_id") != paths.G0_TASK_ID:
        problems.append("g0 reference constants mismatch")
    if man.get("batch_id") != paths.BATCH_ID or man.get("task_ids") != list(paths.TASK_IDS.values()):
        problems.append("task matrix identity mismatch")
    if man.get("allowed_physical_gpus") != list(paths.ALLOWED_PHYSICAL_GPUS):
        problems.append("allowed physical GPU set mismatch")
    if man.get("reserved_paired_seeds") != list(paths.RESERVED_SEEDS):
        problems.append("reserved paired seeds mismatch")
    # task files and batch exact (manifest does not contain them? they are under remote_jobs/ours_r1_g yes included git files)
    try:
        for t in make_tasks.initial_tasks():
            p = paths.TASK_DIR / f"{t['task_id']}.json"
            if not p.is_file() or paths.read_json(p) != t:
                problems.append(f"task file mismatch {t['task_id']}")
        if paths.read_json(paths.BATCH_PATH) != make_tasks.initial_batch():
            problems.append("batch_g.json mismatch")
    except Exception as exc:
        problems.append(f"task package invalid: {exc}")
    for v in paths.ALL_VARIANTS:
        try:
            if man.get("code_identity_sha256") and config.config_hash(v) != config.config_hash(v):
                pass
        except Exception as exc:
            problems.append(f"config invalid {v}: {exc}")
    if not offline:
        try:
            gdata.check_124_subset()
        except Exception as exc:
            problems.append(f"124 data subset failed: {exc}")
        try:
            from src.r2_baseline import paths as r1paths
            r1paths.check_release_identity(paths.PROCESSED)
        except Exception as exc:
            problems.append(f"release identity failed: {exc}")
    return {
        "schema": "ours-study1-g-sync-verify-v1",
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
