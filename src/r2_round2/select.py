"""Freeze round-2 winners from complete seed-17 formal runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from . import config as cfg_mod
from . import paths
from src.r2_baseline import data as data_mod


def _runs(root: Path) -> List[Dict[str, Any]]:
    out = []
    for p in sorted(Path(root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(p)
        except Exception:
            continue
        out.append({"path": p, "manifest": m, "sha256": paths.sha256_file(p)})
    return out


def _expected_identity():
    data = data_mod.R2Data()
    tr = data.train().dataset
    vals = data.val_slices()
    return {
        "train_hash": paths.sha256_ids(list(tr.sample_ids)),
        "train_count": len(tr.sample_ids),
        "val_hashes": {r: paths.sha256_ids(list(b.dataset.sample_ids))
                       for r, b in vals.items()},
        "val_counts": {r: len(b.dataset) for r, b in vals.items()},
        "val_ids": {r: list(b.dataset.sample_ids) for r, b in vals.items()},
    }


def _same(a, b, reason):
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))
            and math.isfinite(float(a)) and math.isfinite(float(b))
            and abs(float(a) - float(b)) < 1e-9):
        raise ValueError(f"{reason}: {a} != {b}")


def _check_evidence_ids(ev_path, expected, model):
    z = np.load(ev_path, allow_pickle=False)
    roles = [str(x) for x in z["roles"]]
    if set(roles) != set(expected["val_counts"]):
        raise ValueError("evidence roles mismatch")
    for role in expected["val_counts"]:
        ids = [str(x) for x in z[f"{role}_sample_ids"]]
        if len(ids) != len(set(ids)) or len(ids) != expected["val_counts"][role]:
            raise ValueError(f"{role} evidence ID count/duplicate")
        if ids != expected["val_ids"][role]:
            raise ValueError(f"{role} evidence ID order/missing")
        if not (np.isfinite(z[f"{role}_disp_sq_sum"]).all()
                and np.isfinite(z[f"{role}_force_sq_sum"]).all()):
            raise ValueError(f"{role} evidence non-finite")


def _check_train_log(run_dir, m, best, score, epoch):
    log = run_dir / "train_log.csv"
    if not log.is_file():
        raise ValueError("missing train_log.csv")
    if m.get("train_log_sha256") != paths.sha256_file(log):
        raise ValueError("train_log SHA mismatch")
    with log.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != int(m.get("epochs_completed", -1)):
        raise ValueError("train_log row count mismatch")
    if not (0 <= epoch < len(rows)):
        raise ValueError("best_epoch out of range")
    vals = [float(r["val_selection"]) for r in rows]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("non-finite train_log selection")
    first_best = min(range(len(vals)), key=lambda i: (vals[i], i))
    if first_best != epoch:
        raise ValueError("best_epoch is not earliest optimum")
    if int(rows[epoch]["improved"]) != 1:
        raise ValueError("best epoch improved flag")
    _same(best, float(rows[epoch]["val_selection"]), "best_val vs epoch log")
    _same(best, float(rows[-1]["best_val"]), "best_val vs last log")
    if not math.isclose(float(best), float(score), rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"cross-forward drift: best={best} score={score}")


def _validate(master, model, cid, run, expected, allow_fixture=False) -> dict:
    try:
        m = run["manifest"]
        ident = m.get("identity", {})
        if (m.get("fixture") or ident.get("fixture")) and not allow_fixture:
            raise ValueError("fixture identity is not a formal selection source")
        run_dir = run["path"].parent
        if m.get("status") != "COMPLETE" or ident.get("mode") != "formal":
            raise ValueError("not formal COMPLETE")
        if ident.get("model") != model or ident.get("config_id") != cid:
            raise ValueError("model/config mismatch")
        resolved = cfg_mod.resolve(master, model, cid)
        if ident.get("config_sha256") != cfg_mod.config_hash(resolved):
            raise ValueError("config hash mismatch")
        for k in ("dataset_manifest_sha256", "t3_stats_sha256",
                  "data_spec_sha256", "loader_sha256"):
            if ident.get(k) != paths.EXPECTED[k]:
                raise ValueError(f"{k} mismatch")
        if ident.get("train_sample_list_sha256") != expected["train_hash"]:
            raise ValueError("train sample-ID hash mismatch")
        if int(ident.get("train_sample_count", -1)) != expected["train_count"]:
            raise ValueError("train count mismatch")
        if ident.get("val_sample_list_sha256") != expected["val_hashes"]:
            raise ValueError("val sample-ID hash mismatch")
        if ident.get("val_sample_counts") != expected["val_counts"]:
            raise ValueError("val counts mismatch")
        if ident.get("code_sha256") != paths.code_identity():
            raise ValueError("code identity changed")
        score = m.get("eval_selection", m.get("selection_metric"))
        if not (isinstance(score, (int, float)) and math.isfinite(float(score))):
            raise ValueError("non-finite/missing score")
        for name in ("val_metrics.json", "val_errors.npz"):
            if not (run_dir / name).is_file():
                raise ValueError(f"missing {name}")
        vm = paths.read_json(run_dir / "val_metrics.json")
        _same(vm.get("selection_metric"), score, "val_metrics score")
        _check_evidence_ids(run_dir / "val_errors.npz", expected, model)
        for r, n in expected["val_counts"].items():
            sl = vm.get("slices", {}).get(r, {})
            if int(sl.get("n_samples", -1)) != n:
                raise ValueError(f"slice count mismatch {r}")
            for task in ("disp", "force"):
                if int(sl.get("metrics", {}).get(task, {}).get("n_graphs", -1)) != n:
                    raise ValueError(f"{r}/{task} graph count mismatch")
        data = data_mod.R2Data()
        rec = data_mod.recompute_selection_from_evidence(run_dir / "val_errors.npz",
                                                         data.train_std())
        _same(rec["selection"], score, "evidence recomputation mismatch")
        ck = m.get("checkpoint_sha256", {})
        best_val = None
        if model == "deeponet":
            for key, name in (("best", "checkpoints/best.pt"), ("last", "checkpoints/last.pt")):
                p = run_dir / name
                if not p.is_file() or not ck.get(key) or paths.sha256_file(p) != ck[key]:
                    raise ValueError(f"checkpoint {key} missing/SHA mismatch")
            for fn in ("checkpoints/transform.npz", "checkpoints/transform_meta.json",
                       "train_log.csv"):
                if not (run_dir / fn).is_file():
                    raise ValueError(f"missing {fn}")
            if ck.get("transform") != paths.sha256_file(run_dir / "checkpoints/transform.npz"):
                raise ValueError("transform SHA mismatch")
            if m.get("transform_meta_sha256") != paths.sha256_file(run_dir / "checkpoints/transform_meta.json"):
                raise ValueError("transform meta SHA mismatch")
            best = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu",
                              weights_only=False)
            if best.get("identity", {}).get("config_sha256") != ident.get("config_sha256"):
                raise ValueError("checkpoint identity mismatch")
            best_val = float(best.get("best_val", float("nan")))
            if not math.isfinite(best_val):
                raise ValueError("non-finite checkpoint best_val")
            if not math.isclose(best_val, float(score), rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(f"cross-forward drift: best={best_val} score={score}")
            _check_train_log(run_dir, m, best_val, score, int(m.get("best_epoch", -1)))
            if int(best.get("epoch", -1)) != int(m.get("best_epoch", -2)):
                raise ValueError("checkpoint/latest best_epoch mismatch")
            ck_sha = ck["best"]
        else:
            p = run_dir / "checkpoints/tree_model.pkl"
            t = run_dir / "checkpoints/transform.npz"
            if not p.is_file() or not t.is_file():
                raise ValueError("missing tree model/transform")
            if ck.get("tree_model") != paths.sha256_file(p):
                raise ValueError("tree model SHA mismatch")
            if ck.get("transform") != paths.sha256_file(t):
                raise ValueError("transform SHA mismatch")
            if not (run_dir / "checkpoints/transform_meta.json").is_file():
                raise ValueError("missing transform_meta.json")
            if m.get("transform_meta_sha256") != paths.sha256_file(run_dir / "checkpoints/transform_meta.json"):
                raise ValueError("transform meta SHA mismatch")
            if not m.get("reload_ok"):
                raise ValueError("tree reload_ok false")
            ck_sha = ck["tree_model"]
        return {"ok": True, "score": float(score), "best_val": best_val,
                "checkpoint_sha256": ck_sha,
                "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
                "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
                "run_manifest_sha256": run["sha256"], "run_dir": str(run_dir)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def select_model(master, model, root: Path, allow_fixture: bool = False) -> dict:
    if model not in cfg_mod.MODELS:
        raise ValueError(model)
    runs = _runs(root)
    expected = _expected_identity()
    per = {}
    for cid in cfg_mod.CONFIG_IDS:
        matches = [r for r in runs
                   if r["manifest"].get("identity", {}).get("model") == model
                   and r["manifest"].get("identity", {}).get("config_id") == cid
                   and str(r["manifest"].get("identity", {}).get("task_id", "")).startswith("r2_search_")
                   and int(r["manifest"].get("identity", {}).get("seed", -1)) == 20261117]
        if len(matches) != 1:
            per[cid] = {"status": "MISSING_OR_DUPLICATE", "n_runs": len(matches)}
            continue
        v = _validate(master, model, cid, matches[0], expected, allow_fixture=allow_fixture)
        per[cid] = {"status": "PASS" if v["ok"] else "FAILED",
                    "reason": v.get("reason"), "score": v.get("score"),
                    "best_val": v.get("best_val"),
                    "run_dir": v.get("run_dir"), "run_manifest_sha256": v.get("run_manifest_sha256"),
                    "checkpoint_sha256": v.get("checkpoint_sha256"),
                    "val_metrics_sha256": v.get("val_metrics_sha256"),
                    "val_evidence_sha256": v.get("val_evidence_sha256")}
    if not all(v["status"] == "PASS" for v in per.values()):
        return {"schema": "r2-round2-selection-v1", "model": model,
                "status": "INCOMPLETE", "configs": per,
                "selected_config_id": None, "selected_config_sha256": None,
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ordered = sorted(per.items(), key=lambda kv: (float(kv[1]["score"]), kv[0]))
    wid, w = ordered[0]
    if model == "deeponet":
        by_best = sorted(per.items(), key=lambda kv: (float(kv[1]["best_val"]), kv[0]))
        if by_best[0][0] != wid:
            return {"schema": "r2-round2-selection-v1", "model": model,
                    "status": "INCOMPLETE", "configs": per,
                    "reason": "epoch/reload winners disagree",
                    "selected_config_id": None, "selected_config_sha256": None}
    res = cfg_mod.resolve(master, model, wid)
    return {
        "schema": "r2-round2-selection-v1", "model": model, "status": "FROZEN",
        "configs": per, "selected_config_id": wid,
        "selected_config_sha256": cfg_mod.config_hash(res),
        "selection_metric": float(w["score"]),
        "selection_rule": "lowest validation selection; tie -> lowest config id",
        "deterministic": model in master["training"].get("deterministic_models", []),
        "fixture": bool(allow_fixture),
        "selected_run_dir": w["run_dir"],
        "selected_run_manifest_sha256": w["run_manifest_sha256"],
        "selected_checkpoint_sha256": w["checkpoint_sha256"],
        "data_identity": {k: paths.EXPECTED[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "code_sha256": paths.code_identity(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", required=True, choices=cfg_mod.MODELS)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    out = Path(args.out)
    if out.exists():
        old = paths.read_json(out)
        rec = select_model(master, args.model, Path(args.runs_root), allow_fixture=args.allow_fixture)
        if old == rec:
            print(json.dumps({"status": "EXISTING_IDENTICAL", "model": args.model,
                              "out": str(out)}, ensure_ascii=False))
            return 0
        raise SystemExit(f"refusing to overwrite selection: {out}")
    rec = select_model(master, args.model, Path(args.runs_root), allow_fixture=args.allow_fixture)
    paths.write_json_atomic(out, rec)
    print(json.dumps({"status": rec["status"], "model": rec["model"],
                      "selected_config_id": rec.get("selected_config_id"),
                      "selection_metric": rec.get("selection_metric")}, ensure_ascii=False))
    return 0 if rec["status"] == "FROZEN" else 2


if __name__ == "__main__":
    raise SystemExit(main())
