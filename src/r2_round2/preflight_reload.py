"""Supplement-aware preflight receipt validation (explicit v2 entry).

Uses the frozen preflight receipt format and calls the original basic receipt
validator for host/code/data/GPU0/required-checks/sync binding.  For seed
batches using a v2 FROZEN_SUPPLEMENT selection it revalidates the selection,
original source run and supplement record instead of trusting booleans.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from . import config as cfg_mod
from . import paths
from . import preflight as preflight_mod
from . import supplement_common as sc
from . import supplement_eligibility as elig


def _validate(args, master):
    problems = []
    if not args.receipt or not Path(args.receipt).is_file():
        base = {"result": "FAIL", "problems": ["receipt missing"]}
    else:
        base_args = SimpleNamespace(
            receipt=args.receipt, task_file=None, batch=None, origin_batch=None,
            sync_manifest=args.sync_manifest, selection_dir=None, physical_gpu=None)
        try:
            base = preflight_mod._validate_receipt(base_args, master)
        except Exception as exc:  # noqa: BLE001
            base = {"result": "FAIL", "problems": [f"basic receipt error: {exc}"]}
    if base.get("result") != "PASS":
        problems.append("basic receipt validation failed: " + "; ".join(base.get("problems", [])))
    # Sync manifest must be the versioned reload manifest, verifiable.
    try:
        from . import verify_sync_reload
        sv = verify_sync_reload.verify_manifest_file(Path(args.sync_manifest))
        if sv.get("result") != "PASS":
            problems.append("reload sync manifest verification failed: "
                            + "; ".join(sv.get("problems", [])[:5]))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"reload sync manifest verification error: {exc}")
    rec = paths.read_json(Path(args.receipt)) if args.receipt and Path(args.receipt).is_file() else {}
    if not args.batch or not Path(args.batch).is_file():
        problems.append("batch file missing")
    else:
        bobj = paths.read_json(Path(args.batch))
        bsha = paths.sha256_file(Path(args.batch))
        stage = bobj.get("stage")
        btasks = bobj.get("tasks", [])
        if not btasks:
            problems.append("empty batch")
        if stage == "search":
            if bsha != rec.get("batch_sha256"):
                problems.append("search batch SHA mismatch")
            if {bt.get("task_id") for bt in btasks} != set(rec.get("task_ids", [])):
                problems.append("search batch task mapping mismatch")
        elif stage == "seed":
            origin = Path(args.origin_batch) if args.origin_batch else None
            if not origin or not origin.is_file():
                problems.append("seed batch requires origin search batch")
            elif paths.sha256_file(origin) != rec.get("batch_sha256"):
                problems.append("origin search batch changed since preflight")
            if not args.selection_dir:
                problems.append("seed batch requires selection dir")
            if not args.supplement_root:
                problems.append("seed batch requires supplement root")
            if not getattr(args, "runs_root", None):
                problems.append("seed batch requires caller runs-root")
            elif not Path(args.runs_root).is_dir():
                problems.append("seed batch caller runs-root missing")
            ctx = ctx = None
            if not problems:
                try:
                    ctx = elig.prepare_context()
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"context load failed: {exc}")
            seen = set()
            models = set()
            configs = set()
            for bt in btasks:
                tid = bt.get("task_id")
                if tid in seen or not str(tid).startswith("r2_seed_"):
                    problems.append("invalid/duplicate seed task")
                seen.add(tid)
                model, cid, seed = bt.get("model"), bt.get("config_id"), bt.get("seed")
                models.add(model); configs.add(cid)
                if model != "deeponet":
                    problems.append(f"supplement receipt validation supports only deeponet seeds: {tid}")
                    continue
                if cid not in cfg_mod.CONFIG_IDS:
                    problems.append(f"seed task config invalid {tid}")
                    continue
                if int(seed) not in (20261118, 20261119):
                    problems.append(f"seed task seed invalid {tid}")
                    continue
                if bt.get("config_sha256") != cfg_mod.config_hash(
                        cfg_mod.resolve(master, model, cid)):
                    problems.append(f"seed task config hash mismatch {tid}")
                expected_gpu = 0 if int(seed) == 20261118 else 1
                if bt.get("physical_gpu") != expected_gpu:
                    problems.append(f"seed task physical GPU mismatch {tid}")
                if args.allow_fixture and not bt.get("fixture"):
                    # fixture batch marker optional; selection/record carry marker
                    pass
                if not args.selection_dir:
                    continue
                sp = Path(args.selection_dir) / f"{model}.json"
                if not sp.is_file():
                    problems.append(f"missing selection for {model}")
                    continue
                if bt.get("depends_on_selection_sha256") != paths.sha256_file(sp):
                    problems.append(f"seed task selection SHA mismatch {tid}")
                if (bt.get("depends_on_selection_schema") != sc.SUPPLEMENT_SELECTION_SCHEMA
                        or bt.get("depends_on_selection_status")
                        != sc.SELECTION_FROZEN_SUPPLEMENT):
                    problems.append(f"seed task selection schema/status binding mismatch {tid}")
                try:
                    if ctx is None:
                        ctx = elig.prepare_context()
                    info = elig.validate_selection_v2(
                        sp, master,
                        Path(args.runs_root),
                        Path(args.supplement_root), model=model, ctx=ctx,
                        allow_fixture=args.allow_fixture)
                    sel = info["selection"]
                    if sel.get("selected_config_id") != cid:
                        problems.append(f"seed task not matching frozen selection {tid}")
                    if bt.get("origin_search_manifest_sha256") != sel.get(
                            "selected_run_manifest_sha256"):
                        problems.append(f"seed task origin manifest binding mismatch {tid}")
                    if bt.get("origin_search_config_sha256") != sel.get(
                            "selected_config_sha256"):
                        problems.append(f"seed task origin config binding mismatch {tid}")
                    sup = info["selected_supplement"]
                    exp_sup_sha = None if sup is None else sup["record_sha256"]
                    if bt.get("origin_search_supplement_record_sha256") != exp_sup_sha:
                        problems.append(f"seed task origin supplement binding mismatch {tid}")
                    if bt.get("origin_search_original_status") != sel.get(
                            "selected_original_status"):
                        problems.append(f"seed task origin status binding mismatch {tid}")
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"seed selection/supplement validation failed {tid}: {exc}")
            if len(btasks) != 2 or {bt.get("seed") for bt in btasks} != {20261118, 20261119}:
                problems.append("seed batch must contain two registered seeds 20261118/20261119")
            if len(models) != 1 or len(configs) != 1:
                problems.append("seed batch must share one model/config")
            if args.task_file:
                tp = Path(args.task_file)
                if not tp.is_file():
                    problems.append("task file missing")
                else:
                    t = paths.read_json(tp)
                    tid = t.get("task_id")
                    bmatch = [bt for bt in btasks if bt.get("task_id") == tid]
                    if len(bmatch) != 1:
                        problems.append(f"task {tid} not present in batch")
                    else:
                        bt = bmatch[0]
                        for k in ("model", "config_id", "seed", "config_sha256",
                                  "physical_gpu", "worker_type"):
                            if t.get(k) != bt.get(k):
                                problems.append(f"task/batch mismatch {tid} {k}")
                        if args.physical_gpu is not None:
                            if int(args.physical_gpu) != int(t.get("physical_gpu", -1)):
                                problems.append("task physical GPU mismatch")
        else:
            problems.append("unknown batch stage")
        if args.task_file and stage != "seed":
            # Search batch task-file validation: task must be in receipt task_ids.
            tp = Path(args.task_file)
            if tp.is_file():
                t = paths.read_json(tp); tid = t.get("task_id")
                if tid not in rec.get("task_ids", []):
                    problems.append(f"task {tid} not covered by receipt")
                if args.batch and paths.sha256_file(Path(args.batch)) != rec.get("batch_sha256"):
                    problems.append("batch changed since preflight")
                if args.physical_gpu is not None and t.get("physical_gpu") is not None:
                    if int(args.physical_gpu) != int(t["physical_gpu"]):
                        problems.append("task physical GPU mismatch")
                if args.task_file and t.get("config_sha256") != cfg_mod.config_hash(
                        cfg_mod.resolve(master, t["model"], t["config_id"])):
                    problems.append("task config hash mismatch")
    return {"schema": sc.PREFLIGHT_RELOAD_VALIDATION_SCHEMA,
            "result": "PASS" if not problems else "FAIL",
            "problems": problems,
            "receipt": str(args.receipt)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--validate-receipt", required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--origin-batch", default=None)
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--supplement-root", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--sync-manifest", required=True)
    ap.add_argument("--task-file", default=None)
    ap.add_argument("--physical-gpu", default=None)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    args.receipt = args.validate_receipt
    master = cfg_mod.load_master(args.config)
    res = _validate(args, master)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
