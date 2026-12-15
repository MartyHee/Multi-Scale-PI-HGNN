"""Explicit versioned DeepONet selection using reload supplement records.

Ranking uses only the saved eval_selection values (no re-scoring of any
validation sample).  All four configs must be eligible; winner consistency
between selection score and best_val is enforced as in the original select.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths
from . import supplement_common as sc
from . import supplement_eligibility as elig


def _scan_runs(root: Path, model: str):
    out = []
    for p in sorted(Path(root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(p)
        except Exception:
            continue
        ident = m.get("identity", {})
        if (ident.get("model") == model
                and int(ident.get("seed", -999999)) == 20261117
                and str(ident.get("task_id", "")).startswith("r2_search_")):
            out.append((p.parent, p, m))
    return out


def assemble_selection(master, model, per: dict, allow_fixture=False):
    schema = sc.SUPPLEMENT_SELECTION_SCHEMA
    base = {
        "schema": schema, "model": model, "configs": per,
        "selection_rule": "lowest validation selection; tie -> lowest config id",
        "no_rescoring": True,
        "all_four_configs_required": list(cfg_mod.CONFIG_IDS),
        "fixture": bool(allow_fixture),
        "deterministic": model in master["training"].get("deterministic_models", []),
    }
    if set(per) != set(cfg_mod.CONFIG_IDS) or not all(
            isinstance(per[c], dict) and per[c].get("status") == "PASS"
            for c in cfg_mod.CONFIG_IDS):
        base.update({
            "status": "INCOMPLETE", "selected_config_id": None,
            "selected_config_sha256": None, "selection_metric": None,
            "selected_run_dir": None, "selected_run_manifest_sha256": None,
            "selected_checkpoint_sha256": None,
            "selected_original_status": None, "selected_eligibility": None,
            "selected_supplement_record": None,
            "reason": "all four configs must pass",
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        return base
    ordered = sorted(per.items(), key=lambda kv: (float(kv[1]["score"]), kv[0]))
    wid, w = ordered[0]
    if model == "deeponet":
        by_best = sorted(per.items(), key=lambda kv: (float(kv[1]["best_val"]), kv[0]))
        if by_best[0][0] != wid:
            base.update({
                "status": "INCOMPLETE", "selected_config_id": None,
                "selected_config_sha256": None, "selection_metric": None,
                "selected_run_dir": None, "selected_run_manifest_sha256": None,
                "selected_checkpoint_sha256": None,
                "selected_original_status": None, "selected_eligibility": None,
                "selected_supplement_record": None,
                "reason": "epoch/reload winners disagree",
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })
            return base
    resolved = cfg_mod.resolve(master, model, wid)
    base.update({
        "status": sc.SELECTION_FROZEN_SUPPLEMENT,
        "selected_config_id": wid,
        "selected_config_sha256": cfg_mod.config_hash(resolved),
        "selection_metric": float(w["score"]),
        "selected_run_dir": w["run_dir"],
        "selected_run_manifest_sha256": w["run_manifest_sha256"],
        "selected_checkpoint_sha256": w["checkpoint_sha256"],
        "selected_original_status": w["original_status"],
        "selected_eligibility": w["eligibility"],
        "selected_supplement_record": w.get("supplement_record"),
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "code_sha256": paths.code_identity(),
        "supplement_tool": sc.tool_summary(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    return base


def select_deeponet(master, runs_root: Path, supplement_root: Path, ctx=None,
                    allow_fixture=False):
    if ctx is None:
        ctx = elig.prepare_context()
    sc.assert_original_identity()
    runs = _scan_runs(Path(runs_root), "deeponet")
    per = {}
    for cid in cfg_mod.CONFIG_IDS:
        matches = [r for r in runs if r[2].get("identity", {}).get("config_id") == cid]
        if len(matches) != 1:
            per[cid] = {"status": "MISSING_OR_DUPLICATE", "n_runs": len(matches),
                        "reason": "expected exactly one formal search run"}
            continue
        d, mp, _m = matches[0]
        try:
            res = elig.validate_eligible_run(
                d, master, "deeponet", cid, 20261117, "search",
                Path(supplement_root), ctx=ctx, allow_fixture=allow_fixture)
            core = res["core"]
            sup = res["supplement"]
            per[cid] = {
                "status": "PASS",
                "original_status": core["original_status"],
                "original_reload_ok": bool(core["original_reload_ok"]),
                "eligibility": res["eligibility"],
                "score": float(core["score"]),
                "best_val": float(core["best_val"]),
                "best_epoch": int(core["best_epoch"]),
                "run_dir": str(d.resolve()),
                "run_manifest_sha256": core["manifest_sha256"],
                "checkpoint_sha256": core["checkpoint_sha256"]["best"],
                "val_metrics_sha256": core["val_metrics_sha256"],
                "val_evidence_sha256": core["val_evidence_sha256"],
                "config_sha256": core["identity"]["config_sha256"],
                "supplement_record": None if sup is None else {
                    "relpath": sup["record_relpath"],
                    "sha256": sup["record_sha256"],
                    "sidecar_sha256": sup["sidecar_sha256"],
                    "tool_version": sup["tool_version"],
                    "tool_sha256": sup["tool_sha256"],
                },
                "reason": None,
            }
        except Exception as exc:  # noqa: BLE001
            per[cid] = {"status": "FAILED",
                        "reason": f"{type(exc).__name__}: {exc}",
                        "score": None, "best_val": None,
                        "run_dir": str(d.resolve()),
                        "run_manifest_sha256": paths.sha256_file(mp)}
    return assemble_selection(master, "deeponet", per, allow_fixture=allow_fixture)


def _comparable(rec):
    if not isinstance(rec, dict):
        return rec
    out = dict(rec)
    out.pop("created_utc", None)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", default="deeponet")
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--supplement-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    if args.model != "deeponet":
        raise SystemExit("select_supplement supports only deeponet; use original select for trees")
    master = cfg_mod.load_master(args.config)
    out = Path(args.out)
    rec = select_deeponet(master, Path(args.runs_root), Path(args.supplement_root),
                          ctx=elig.prepare_context(), allow_fixture=args.allow_fixture)
    if out.exists():
        old = paths.read_json(out)
        if _comparable(old) == _comparable(rec):
            print(json.dumps({"status": "EXISTING_IDENTICAL", "model": args.model,
                              "out": str(out)}, ensure_ascii=False))
            return 0
        raise SystemExit(f"refusing to overwrite selection: {out}")
    paths.write_json_atomic(out, rec)
    print(json.dumps({"status": rec["status"], "model": rec["model"],
                      "selected_config_id": rec.get("selected_config_id"),
                      "selection_metric": rec.get("selection_metric"),
                      "reason": rec.get("reason")}, ensure_ascii=False))
    return 0 if rec["status"] == sc.SELECTION_FROZEN_SUPPLEMENT else 2


if __name__ == "__main__":
    raise SystemExit(main())
