"""Freeze the winning configuration from complete seed-17 validation runs.

A model is selectable only when all four pre-registered configurations have a
formal, COMPLETE run with matching identity.  Missing or failed runs are
reported and no silent selection is made.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from . import config as cfg_mod
from . import data as data_mod
from . import paths


def _formal_runs(root: Path) -> List[Dict[str, Any]]:
    out = []
    for path in sorted(Path(root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(path)
        except Exception:
            continue
        out.append({"path": path, "manifest": m,
                    "sha256": paths.sha256_file(path)})
    return out


def _split_identity():
    data = data_mod.R2Data()
    train = data.train().dataset
    vals = data.val_slices()
    return {
        "train_hash": paths.sha256_ids(list(train.sample_ids)),
        "train_count": len(train.sample_ids),
        "val_hashes": {r: paths.sha256_ids(list(b.dataset.sample_ids))
                       for r, b in vals.items()},
        "val_counts": {r: len(b.dataset) for r, b in vals.items()},
    }


def _finite_score(value):
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _validate(master, model: str, cid: str, run: Dict[str, Any],
              expected: Dict[str, Any]) -> Dict[str, Any]:
    m = run["manifest"]
    ident = m.get("identity", {})
    run_dir = run["path"].parent
    if ident.get("mode") != "formal":
        return {"ok": False, "reason": "not a formal run"}
    if m.get("status") != "COMPLETE":
        return {"ok": False, "reason": f"status={m.get('status')}"}
    if ident.get("model") != model or ident.get("config_id") != cid:
        return {"ok": False, "reason": "model/config identity mismatch"}
    resolved = cfg_mod.resolve_neural(master, model, cid)
    if ident.get("config_sha256") != cfg_mod.config_hash(resolved):
        return {"ok": False, "reason": "config hash mismatch"}
    for key in ("dataset_manifest_sha256", "t3_stats_sha256",
                "data_spec_sha256", "loader_sha256"):
        if ident.get(key) != paths.EXPECTED[key]:
            return {"ok": False, "reason": f"{key} mismatch"}
    if ident.get("train_sample_list_sha256") != expected["train_hash"]:
        return {"ok": False, "reason": "train sample-ID hash mismatch"}
    if int(ident.get("train_sample_count", -1)) != expected["train_count"]:
        return {"ok": False, "reason": "train sample count mismatch"}
    if ident.get("val_sample_list_sha256") != expected["val_hashes"]:
        return {"ok": False, "reason": "validation sample-ID hash mismatch"}
    if ident.get("val_sample_counts") != expected["val_counts"]:
        return {"ok": False, "reason": "validation sample counts mismatch"}
    if ident.get("code_sha256") != paths.code_identity():
        return {"ok": False, "reason": "code identity changed since the run"}
    score = m.get("eval_selection", m.get("selection_metric"))
    if not _finite_score(score):
        return {"ok": False, "reason": "missing/non-finite eval_selection"}
    vm_path = run_dir / "val_metrics.json"
    ev_path = run_dir / "val_errors.npz"
    best_path = run_dir / "checkpoints/best.pt"
    last_path = run_dir / "checkpoints/last.pt"
    for p in (vm_path, ev_path, best_path, last_path):
        if not p.is_file():
            return {"ok": False, "reason": f"missing required artifact {p.name}"}
    vm = paths.read_json(vm_path)
    if not _finite_score(vm.get("selection_metric")):
        return {"ok": False, "reason": "non-finite val_metrics selection"}
    if abs(float(vm["selection_metric"]) - float(score)) > 1e-9:
        return {"ok": False, "reason": "manifest/val_metrics selection mismatch"}
    if set(vm.get("slice_selection", {})) != {"val_design", "val_load", "val_joint"}:
        return {"ok": False, "reason": "missing validation slices"}
    for role, expected_n in expected["val_counts"].items():
        if int(vm.get("slices", {}).get(role, {}).get("n_samples", -1)) != expected_n:
            return {"ok": False, "reason": f"validation slice count mismatch {role}"}
    data = data_mod.R2Data()
    recomputed = data_mod.recompute_selection_from_evidence(ev_path, data.train_std())
    if abs(float(recomputed["selection"]) - float(score)) > 1e-9:
        return {"ok": False, "reason": "val evidence recomputation mismatch"}
    ck_info = m.get("checkpoint_sha256")
    if not isinstance(ck_info, dict) or not ck_info.get("best") or not ck_info.get("last"):
        return {"ok": False, "reason": "checkpoint SHA record missing"}
    if paths.sha256_file(best_path) != ck_info["best"]:
        return {"ok": False, "reason": "best checkpoint SHA mismatch"}
    if paths.sha256_file(last_path) != ck_info["last"]:
        return {"ok": False, "reason": "last checkpoint SHA mismatch"}
    ck = torch.load(best_path, map_location="cpu", weights_only=False)
    if ck.get("identity", {}).get("config_sha256") != ident.get("config_sha256"):
        return {"ok": False, "reason": "checkpoint config identity mismatch"}
    if int(ck.get("identity", {}).get("seed", -1)) != int(ident.get("seed", -2)):
        return {"ok": False, "reason": "checkpoint seed identity mismatch"}
    if int(ck.get("epoch", -1)) < 0 or not isinstance(ck.get("model_state"), dict):
        return {"ok": False, "reason": "checkpoint content incomplete"}
    if abs(float(ck.get("best_val", float("nan"))) - float(score)) > 1e-9:
        return {"ok": False, "reason": "checkpoint best_val mismatch"}
    return {"ok": True, "score": float(score),
            "checkpoint_sha256": ck_info,
            "val_metrics_sha256": paths.sha256_file(vm_path),
            "val_evidence_sha256": paths.sha256_file(ev_path)}


def _validate_ridge(master, cid: str, run: Dict[str, Any],
                    expected: Dict[str, Any]) -> Dict[str, Any]:
    m = run["manifest"]
    ident = m.get("identity", {})
    run_dir = run["path"].parent
    if ident.get("mode") != "formal":
        return {"ok": False, "reason": "not a formal Ridge run"}
    if m.get("status") != "COMPLETE":
        return {"ok": False, "reason": f"status={m.get('status')}"}
    resolved = cfg_mod.resolve_ridge(master, cid)
    if ident.get("config_sha256") != cfg_mod.config_hash(resolved):
        return {"ok": False, "reason": "config hash mismatch"}
    for key in ("dataset_manifest_sha256", "t3_stats_sha256",
                "data_spec_sha256", "loader_sha256"):
        if ident.get(key) != paths.EXPECTED[key]:
            return {"ok": False, "reason": f"{key} mismatch"}
    if ident.get("train_sample_list_sha256") != expected["train_hash"]:
        return {"ok": False, "reason": "train sample-ID hash mismatch"}
    if int(ident.get("train_sample_count", -1)) != expected["train_count"]:
        return {"ok": False, "reason": "train sample count mismatch"}
    if ident.get("val_sample_list_sha256") != expected["val_hashes"]:
        return {"ok": False, "reason": "validation sample-ID hash mismatch"}
    if ident.get("val_sample_counts") != expected["val_counts"]:
        return {"ok": False, "reason": "validation sample counts mismatch"}
    if ident.get("code_sha256") != paths.code_identity():
        return {"ok": False, "reason": "code identity changed since the run"}
    score = m.get("selection_metric")
    if not _finite_score(score):
        return {"ok": False, "reason": "missing/non-finite selection_metric"}
    if not (m.get("reload_ok") and m.get("slice_counts_ok") and m.get("recompute_ok")
            and m.get("finite_metrics")):
        return {"ok": False, "reason": "Ridge completion criteria not all true"}
    vm_path = run_dir / "val_metrics.json"
    ev_path = run_dir / "val_errors.npz"
    ck_path = run_dir / "checkpoints/ridge_pod.npz"
    for p in (vm_path, ev_path, ck_path):
        if not p.is_file():
            return {"ok": False, "reason": f"missing required artifact {p.name}"}
    ck_sha = m.get("checkpoint_sha256")
    if not ck_sha or paths.sha256_file(ck_path) != ck_sha:
        return {"ok": False, "reason": "Ridge checkpoint SHA mismatch"}
    vm = paths.read_json(vm_path)
    if not _finite_score(vm.get("selection_metric")) or             abs(float(vm["selection_metric"]) - float(score)) > 1e-9:
        return {"ok": False, "reason": "Ridge val_metrics mismatch or NaN"}
    data = data_mod.R2Data()
    recomputed = data_mod.recompute_selection_from_evidence(ev_path, data.train_std())
    if abs(float(recomputed["selection"]) - float(score)) > 1e-9:
        return {"ok": False, "reason": "Ridge evidence recomputation mismatch"}
    z = np.load(ck_path, allow_pickle=False)
    for key in ("disp_coef", "force_coef", "disp_vt", "force_vt"):
        if key not in z.files or not np.isfinite(z[key]).all():
            return {"ok": False, "reason": f"Ridge bundle {key} missing/non-finite"}
    rec = vm.get("reconstruction", {})
    if int(rec.get("disp_actual_rank", -1)) <= 0 or int(rec.get("force_actual_rank", -1)) <= 0:
        return {"ok": False, "reason": "Ridge actual ranks invalid"}
    return {"ok": True, "score": float(score),
            "checkpoint_sha256": ck_sha,
            "val_metrics_sha256": paths.sha256_file(vm_path),
            "val_evidence_sha256": paths.sha256_file(ev_path),
            "disp_actual_rank": rec.get("disp_actual_rank"),
            "force_actual_rank": rec.get("force_actual_rank")}


def select_neural(master, model: str, root: Path, seed: int = 20261117) -> Dict[str, Any]:
    runs = _formal_runs(root)
    expected = _split_identity()
    per_config = {}
    for cid in cfg_mod.CONFIG_IDS:
        matches = [r for r in runs
                   if r["manifest"].get("identity", {}).get("mode") == "formal"
                   and r["manifest"].get("identity", {}).get("model") == model
                   and r["manifest"].get("identity", {}).get("config_id") == cid
                   and int(r["manifest"].get("identity", {}).get("seed", -1)) == int(seed)]
        if len(matches) != 1:
            per_config[cid] = {"status": "MISSING_OR_DUPLICATE", "n_runs": len(matches)}
            continue
        run = matches[0]
        valid = _validate(master, model, cid, run, expected)
        per_config[cid] = {
            "status": "PASS" if valid["ok"] else "FAILED",
            "reason": valid.get("reason"),
            "score": valid.get("score"),
            "run_dir": str(run["path"].parent),
            "run_manifest_sha256": run["sha256"],
            "checkpoint_sha256": valid.get("checkpoint_sha256"),
            "val_metrics_sha256": valid.get("val_metrics_sha256"),
            "val_evidence_sha256": valid.get("val_evidence_sha256"),
            "best_epoch": run["manifest"].get("best_epoch"),
            "n_params": run["manifest"].get("n_params"),
        }
    complete = all(v.get("status") == "PASS" for v in per_config.values())
    if not complete:
        return {"schema": "r2-config-selection-v1", "model": model, "seed": seed,
                "status": "INCOMPLETE", "configs": per_config,
                "selected_config_id": None, "selected_config_sha256": None,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ordered = sorted(per_config.items(), key=lambda kv: (float(kv[1]["score"]), kv[0]))
    winner_id, winner = ordered[0]
    resolved = cfg_mod.resolve_neural(master, model, winner_id)
    return {
        "schema": "r2-config-selection-v1",
        "model": model,
        "seed": seed,
        "status": "FROZEN",
        "configs": per_config,
        "selected_config_id": winner_id,
        "selected_config_sha256": cfg_mod.config_hash(resolved),
        "selection_metric": float(winner["score"]),
        "selection_rule": "lowest validation selection; tie -> lowest config id",
        "selected_run_dir": winner["run_dir"],
        "selected_run_manifest_sha256": winner["run_manifest_sha256"],
        "selected_checkpoint_sha256": (winner["checkpoint_sha256"] or {}).get("best")
        if isinstance(winner.get("checkpoint_sha256"), dict)
        else winner.get("checkpoint_sha256"),
        "data_identity": {
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        },
        "code_sha256": paths.code_identity(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def select_ridge(master, root: Path) -> Dict[str, Any]:
    runs = _formal_runs(root)
    expected = _split_identity()
    per_config = {}
    for cid in cfg_mod.CONFIG_IDS:
        matches = [r for r in runs
                   if r["manifest"].get("identity", {}).get("mode") == "formal"
                   and r["manifest"].get("identity", {}).get("model") == "ridge_pod"
                   and r["manifest"].get("identity", {}).get("config_id") == cid]
        if len(matches) != 1:
            per_config[cid] = {"status": "MISSING_OR_DUPLICATE", "n_runs": len(matches)}
            continue
        run = matches[0]
        valid = _validate_ridge(master, cid, run, expected)
        per_config[cid] = {
            "status": "PASS" if valid["ok"] else "FAILED",
            "reason": valid.get("reason"),
            "score": valid.get("score"),
            "run_dir": str(run["path"].parent),
            "run_manifest_sha256": run["sha256"],
            "checkpoint_sha256": valid.get("checkpoint_sha256"),
            "val_metrics_sha256": valid.get("val_metrics_sha256"),
            "val_evidence_sha256": valid.get("val_evidence_sha256"),
            "disp_actual_rank": valid.get("disp_actual_rank"),
            "force_actual_rank": valid.get("force_actual_rank"),
            "n_params": None,
        }
    complete = all(v.get("status") == "PASS" for v in per_config.values())
    if not complete:
        return {"schema": "r2-config-selection-v1", "model": "ridge_pod",
                "status": "INCOMPLETE", "configs": per_config,
                "selected_config_id": None, "selected_config_sha256": None,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ordered = sorted(per_config.items(), key=lambda kv: (float(kv[1]["score"]), kv[0]))
    winner_id, winner = ordered[0]
    resolved = cfg_mod.resolve_ridge(master, winner_id)
    return {
        "schema": "r2-config-selection-v1", "model": "ridge_pod",
        "status": "FROZEN", "configs": per_config,
        "selected_config_id": winner_id,
        "selected_config_sha256": cfg_mod.config_hash(resolved),
        "selection_metric": float(winner["score"]),
        "selection_rule": "lowest validation selection; tie -> lowest config id",
        "deterministic": True,
        "selected_run_dir": winner["run_dir"],
        "selected_run_manifest_sha256": winner["run_manifest_sha256"],
        "selected_checkpoint_sha256": (winner["checkpoint_sha256"] or {}).get("best")
        if isinstance(winner.get("checkpoint_sha256"), dict)
        else winner.get("checkpoint_sha256"),
        "data_identity": {
            "dataset_manifest_sha256": paths.EXPECTED["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED["t3_stats_sha256"],
            "loader_sha256": paths.EXPECTED["loader_sha256"],
            "data_spec_sha256": paths.EXPECTED["data_spec_sha256"],
        },
        "code_sha256": paths.code_identity(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", required=True,
                    choices=list(cfg_mod.NEURAL_MODELS) + ["ridge_pod"])
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261117)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    record = (select_ridge(master, Path(args.runs_root))
              if args.model == "ridge_pod"
              else select_neural(master, args.model, Path(args.runs_root), args.seed))
    paths.write_json_atomic(Path(args.out), record)
    print(json.dumps({"status": record["status"],
                      "model": record["model"],
                      "selected_config_id": record.get("selected_config_id"),
                      "selection_metric": record.get("selection_metric")},
                     ensure_ascii=False))
    return 0 if record["status"] == "FROZEN" else 2


if __name__ == "__main__":
    raise SystemExit(main())
