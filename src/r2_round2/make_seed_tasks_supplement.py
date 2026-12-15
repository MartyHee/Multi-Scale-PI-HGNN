"""Create DeepONet seed tasks from a v2 reload-supplement selection.

Only the two registered follow-up seeds (20261118/20261119) are created; the
original training path/command is unchanged.  Every use revalidates the
selection and its original/supplement bindings.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths
from . import supplement_common as sc
from . import supplement_eligibility as elig


GPU_SEED = {20261118: 0, 20261119: 1}


def build_tasks(master, selection_path: Path, batch: str, runs_root: Path,
                supplement_root: Path, ctx=None, allow_fixture=False):
    info = elig.validate_selection_v2(
        selection_path, master, runs_root, supplement_root, model="deeponet",
        ctx=ctx, allow_fixture=allow_fixture)
    sel = info["selection"]
    cid = info["selected_config_id"]
    resolved = info["selected_config"]
    sel_sha = info["selection_sha256"]
    tasks = []
    for seed in (20261118, 20261119):
        gpu = GPU_SEED[seed]
        sup = info["selected_supplement"]
        tasks.append({
            "schema": "r2-round2-task-v1",
            "task_id": f"r2_seed_deeponet_{cid}_s{seed}",
            "batch_id": batch, "stage": "seed", "model": "deeponet",
            "config_id": cid, "config_sha256": cfg_mod.config_hash(resolved),
            "seed": int(seed), "physical_gpu": gpu, "worker_type": "gpu",
            "queue_order": 0,
            "depends_on_selection_sha256": sel_sha,
            "depends_on_selection_schema": sc.SUPPLEMENT_SELECTION_SCHEMA,
            "depends_on_selection_status": sc.SELECTION_FROZEN_SUPPLEMENT,
            "origin_search_manifest_sha256": sel["selected_run_manifest_sha256"],
            "origin_search_config_sha256": sel["selected_config_sha256"],
            "origin_search_eligibility": sel["selected_eligibility"],
            "origin_search_original_status": sel["selected_original_status"],
            "origin_search_supplement_record_sha256":
                None if sup is None else sup["record_sha256"],
        })
    return tasks, info


def _write_task_file(path: Path, task: dict):
    if path.exists():
        old = paths.read_json(path)
        if old != task:
            raise RuntimeError(f"refusing to overwrite different task file: {path}")
        return
    paths.write_json_atomic(path, task)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--selection", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--supplement-root", required=True)
    ap.add_argument("--out-dir", default="remote_jobs/r2_round2")
    ap.add_argument("--batch", default="round2_r2_seed_20261214")
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    ctx = elig.prepare_context()
    sel_path = Path(args.selection)
    tasks, info = build_tasks(master, sel_path, args.batch, Path(args.runs_root),
                              Path(args.supplement_root), ctx=ctx,
                              allow_fixture=args.allow_fixture)
    out = Path(args.out_dir)
    tdir = out / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        _write_task_file(tdir / f"{t['task_id']}.json", t)
    sel = info["selection"]
    sup = info["selected_supplement"]
    manifest = {
        "schema": "r2-round2-batch-manifest-v1",
        "batch_id": args.batch, "stage": "seed",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_sha256": info["selection_sha256"],
        "selection_schema": sc.SUPPLEMENT_SELECTION_SCHEMA,
        "selection_status": sc.SELECTION_FROZEN_SUPPLEMENT,
        "selection": sel,
        "supplement_record_sha256": None if sup is None else sup["record_sha256"],
        "supplement_tool": sc.tool_summary(),
        "fixture": bool(sel.get("fixture")),
        "tasks": tasks, "n_tasks": len(tasks),
    }
    bpath = out / f"batch_{args.batch}.json"
    if bpath.exists():
        old = paths.read_json(bpath)
        old_cmp = dict(old); old_cmp.pop("created_utc", None)
        new_cmp = dict(manifest); new_cmp.pop("created_utc", None)
        if old_cmp != new_cmp:
            raise RuntimeError(f"refusing to overwrite different batch manifest: {bpath}")
    else:
        paths.write_json_atomic(bpath, manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks),
                      "selected_config_id": sel["selected_config_id"],
                      "model": "deeponet"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
