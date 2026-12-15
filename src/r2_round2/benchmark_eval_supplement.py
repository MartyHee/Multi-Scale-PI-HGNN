"""Explicit versioned benchmark entry for reload-supplemented DeepONet.

Closed by default; supports only the same val-rehearsal flag pattern as the
original benchmark_eval.  Reuses the original evaluation/evidence machinery
(benchmark_eval._eval_one_instance/build_roles) and resolves runs through the
shared supplement eligibility entry.  Formal benchmark remains gated and is
never executed by local acceptance.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import benchmark_eval as orig_bench
from . import config as cfg_mod
from . import paths
from . import supplement_common as sc
from . import supplement_eligibility as elig
from src.r2_baseline import data as data_mod


def _find_seed_run(runs_root: Path, model: str, cid: str, seed: int):
    stage = "search" if int(seed) == 20261117 else "seed"
    expected = (f"r2_search_{model}_{cid}_s20261117" if stage == "search"
                else f"r2_seed_{model}_{cid}_s{seed}")
    matches = []
    for p in sorted(Path(runs_root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(p)
        except Exception:
            continue
        ident = m.get("identity", {})
        if (ident.get("model") == model and ident.get("config_id") == cid
                and int(ident.get("seed", -999999)) == int(seed)):
            matches.append((p.parent, m, ident))
    if len(matches) != 1:
        raise RuntimeError(f"expected one run {model}/{cid}/seed{seed}, got {len(matches)}")
    d, m, ident = matches[0]
    if ident.get("task_id") != expected or ident.get("stage") != stage:
        raise RuntimeError(f"task/stage mismatch for {model}/{cid}/seed{seed}")
    return d, m


def _delegate_original(args):
    argv = ["--config", args.config, "--model", args.model,
            "--selection", args.selection, "--runs-root", args.runs_root,
            "--out", args.out, "--processed-root", args.processed_root,
            "--device", args.device]
    if args.execute_benchmark:
        argv.append("--execute-benchmark")
    if args.ack_no_selection:
        argv.append("--ack-no-selection")
    if args.val_rehearsal:
        argv.append("--val-rehearsal")
    if args.max_samples is not None:
        argv += ["--max-samples", str(args.max_samples)]
    return orig_bench.main(argv)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", required=True, choices=cfg_mod.MODELS)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--supplement-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--execute-benchmark", action="store_true")
    ap.add_argument("--ack-no-selection", action="store_true")
    ap.add_argument("--val-rehearsal", action="store_true")
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    if args.execute_benchmark and args.val_rehearsal:
        raise SystemExit("formal benchmark and --val-rehearsal are mutually exclusive")
    if not args.execute_benchmark and not args.val_rehearsal:
        raise SystemExit("benchmark entry closed; use --val-rehearsal or --execute-benchmark --ack-no-selection")
    if args.execute_benchmark and not args.ack_no_selection:
        raise SystemExit("formal benchmark requires --ack-no-selection")
    if args.execute_benchmark and args.max_samples is not None:
        raise SystemExit("formal benchmark refuses --max-samples")
    if Path(args.out).exists():
        raise SystemExit(f"refusing to overwrite: {args.out}")
    sel_path = Path(args.selection)
    if not sel_path.is_file():
        raise SystemExit("selection missing")
    sel = paths.read_json(sel_path)
    # Trees and old v1 FROZEN selections delegate to original entry (original validation).
    if args.model != "deeponet" or sel.get("status") == "FROZEN":
        if args.allow_fixture:
            raise SystemExit("fixture benchmark rehearsal is only implemented for v2 deeponet selection")
        return _delegate_original(args)
    if args.model != "deeponet":
        raise SystemExit("model mismatch")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    master = cfg_mod.load_master(args.config)
    ctx = elig.prepare_context()
    info = elig.validate_selection_v2(
        sel_path, master, Path(args.runs_root), Path(args.supplement_root),
        model="deeponet", ctx=ctx, allow_fixture=args.allow_fixture)
    sel = info["selection"]
    cid = info["selected_config_id"]
    resolved = info["selected_config"]
    fixture = bool(args.allow_fixture)
    if fixture and not args.val_rehearsal:
        raise SystemExit("fixture selection only allowed for val rehearsal")
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    seeds = (20261117, 20261118, 20261119)
    runs = {}
    for seed in seeds:
        d, m = _find_seed_run(Path(args.runs_root), "deeponet", cid, seed)
        stage = "search" if seed == 20261117 else "seed"
        res = elig.validate_eligible_run(
            d, master, "deeponet", cid, seed, stage,
            Path(args.supplement_root), ctx=ctx, allow_fixture=args.allow_fixture)
        core = res["core"]
        if seed == 20261117:
            if core["manifest_sha256"] != sel.get("selected_run_manifest_sha256"):
                raise SystemExit("selection source manifest mismatch")
            if core["checkpoint_sha256"]["best"] != sel.get("selected_checkpoint_sha256"):
                raise SystemExit("selection source checkpoint mismatch")
        runs[seed] = {"dir": d, "manifest": core["manifest"], "core": core,
                      "result": res}
    roles = orig_bench.build_roles(data, args.val_rehearsal)
    out = Path(args.out)
    evidence_dir = out.parent / (out.stem + "_evidence")
    instances = []
    reload_records = []
    for seed in seeds:
        d = runs[seed]["dir"]
        man = runs[seed]["manifest"]
        inst = orig_bench._eval_one_instance(
            data, roles, "deeponet", d, man, master, cid, seed,
            device, args.max_samples, evidence_dir, out.stem)
        res = runs[seed]["result"]
        core = res["core"]
        rec = res.get("record")
        rec_info = None if rec is None else {
            "relpath": rec["record_relpath"],
            "sha256": rec["record_sha256"],
            "sidecar_sha256": rec["sidecar_sha256"],
            "tool_version": rec["tool_version"],
            "tool_sha256": rec["tool_sha256"],
            "review_kind": rec["review_kind"],
            "original_status": rec["original_status"],
            "original_reload_ok": bool(rec["original_reload_ok"]),
        }
        inst = dict(inst)
        inst["eligibility"] = res["eligibility"]
        inst["original_status"] = core["original_status"]
        inst["original_reload_ok"] = bool(core["original_reload_ok"])
        inst["reload_record"] = rec_info
        inst["supplement_record"] = (rec_info if res["eligibility"] == sc.ELIG_SUPPLEMENTED
                                     else None)
        inst["complete_review_record"] = (
            rec_info if res["eligibility"] == sc.ELIG_COMPLETE_REVIEWED else None)
        inst["instance"]["eligibility"] = res["eligibility"]
        inst["instance"]["original_status"] = core["original_status"]
        inst["instance"]["original_reload_ok"] = bool(core["original_reload_ok"])
        inst["instance"]["reload_record_sha256"] = (
            None if rec_info is None else rec_info["sha256"])
        instances.append(inst)
        if rec_info is not None:
            reload_records.append({
                "task_id": core["task_id"], "seed": seed,
                "review_kind": rec_info["review_kind"],
                "original_status": rec_info["original_status"],
                "relpath": rec_info["relpath"], "sha256": rec_info["sha256"],
                "tool_sha256": rec_info["tool_sha256"]})
    totals = [x["three_slice_total"] for x in instances]
    mean = float(np.mean(totals))
    sd = float(np.std(totals, ddof=1)) if len(totals) > 1 else None
    role_keys = list(instances[0]["per_slice_selection"].keys())
    per_slice_mean = {r: float(np.mean([x["per_slice_selection"][r] for x in instances]))
                      for r in role_keys}
    per_slice_sd = {r: (float(np.std([x["per_slice_selection"][r] for x in instances], ddof=1))
                         if len(instances) > 1 else None) for r in role_keys}
    mode = ("val_rehearsal_fixture" if fixture else
            ("val_rehearsal" if args.val_rehearsal else "benchmark"))
    rec = {
        "schema": sc.BENCHMARK_SCHEMA,
        "mode": mode,
        "fixture": fixture,
        "model": "deeponet", "selected_config_id": cid,
        "selection_schema": sc.SUPPLEMENT_SELECTION_SCHEMA,
        "selection_status": sc.SELECTION_FROZEN_SUPPLEMENT,
        "selection_sha256": info["selection_sha256"],
        "device_requested": str(device),
        "device_actual": str(device),
        "roles": list(roles), "counts": {r: len(b.dataset) for r, b in roles.items()},
        "instances": instances,
        "reload_records": reload_records,
        "supplement_tool": sc.tool_summary(),
        "model_mean_three_slice": mean, "model_sd_three_slice": sd,
        "per_slice_mean": per_slice_mean, "per_slice_sd": per_slice_sd,
        "no_selection_on_test": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(out, rec)
    print(json.dumps({"mode": rec["mode"], "model": "deeponet",
                      "roles": list(roles), "instances": len(instances),
                      "mean": mean, "out": str(out),
                      "reload_records": len(reload_records)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
