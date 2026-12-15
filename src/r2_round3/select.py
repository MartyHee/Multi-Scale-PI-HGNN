"""Freeze round-3 winners from complete seed-20261117 formal runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import paths
from .training import TRAIN_LOG_HEADER
from src.r2_baseline import data as data_mod


def _runs(root: Path):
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


def _check_evidence_ids(ev_path, expected):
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
        reader = csv.DictReader(fh)
        if reader.fieldnames != TRAIN_LOG_HEADER:
            raise ValueError("train_log header mismatch")
        rows = list(reader)
    if len(rows) != int(m.get("epochs_completed", -1)):
        raise ValueError("train_log row count mismatch")
    if not (0 <= epoch < len(rows)):
        raise ValueError("best_epoch out of range")
    vals = []
    for i, r in enumerate(rows):
        if int(r["epoch"]) != i:
            raise ValueError("train_log epoch continuity mismatch")
        for k in TRAIN_LOG_HEADER[1:]:
            v = float(r[k])
            if not math.isfinite(v):
                raise ValueError(f"non-finite train_log {k} row {i}")
        vals.append(float(r["val_selection"]))
    first_best = min(range(len(vals)), key=lambda i: (vals[i], i))
    if first_best != epoch:
        raise ValueError("best_epoch is not earliest optimum")
    if int(rows[epoch]["improved"]) != 1:
        raise ValueError("best epoch improved flag")
    _same(best, float(rows[epoch]["val_selection"]), "best_val vs epoch log")
    _same(best, float(rows[-1]["best_val"]), "best_val vs last log")
    if not math.isclose(float(best), float(score), rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(f"cross-forward drift: best={best} score={score}")


def _validate(master, model, cid, run, expected, allow_fixture=False):
    try:
        m = run["manifest"]
        ident = m.get("identity", {})
        if (m.get("fixture") or ident.get("fixture")) and not allow_fixture:
            raise ValueError("fixture identity is not a formal selection source")
        if bool(m.get("fixture") or ident.get("fixture")) != bool(allow_fixture):
            raise ValueError("fixture flag mismatch")
        run_dir = run["path"].parent
        if m.get("status") != "COMPLETE" or ident.get("mode") != "formal":
            raise ValueError("not formal COMPLETE")
        if ident.get("model") != model or ident.get("config_id") != cid:
            raise ValueError("model/config mismatch")
        resolved = cfg_mod.resolve(master, model, cid)
        if ident.get("config_sha256") != cfg_mod.config_hash(resolved):
            raise ValueError("config hash mismatch")
        if m.get("resolved_config") != resolved:
            raise ValueError("manifest resolved_config mismatch")
        for k in ("dataset_manifest_sha256", "t3_stats_sha256",
                  "data_spec_sha256", "loader_sha256"):
            if ident.get(k) != paths.EXPECTED[k]:
                raise ValueError(f"{k} mismatch")
        if ident.get("schema") != "r2-round3-run-identity-v1":
            raise ValueError("identity schema mismatch")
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
        caps = ident.get("caps", {})
        if caps and any(v is not None for v in caps.values()):
            raise ValueError("smoke caps in formal run")
        score = m.get("eval_selection")
        if not (isinstance(score, (int, float)) and math.isfinite(float(score))):
            raise ValueError("non-finite/missing score")
        for name in ("val_metrics.json", "val_errors.npz"):
            if not (run_dir / name).is_file():
                raise ValueError(f"missing {name}")
        if m.get("val_metrics_sha256") != paths.sha256_file(run_dir / "val_metrics.json"):
            raise ValueError("val_metrics SHA mismatch")
        if m.get("val_evidence_sha256") != paths.sha256_file(run_dir / "val_errors.npz"):
            raise ValueError("val_errors SHA mismatch")
        vm = paths.read_json(run_dir / "val_metrics.json")
        if vm.get("schema") != "r2-round3-val-metrics-v1":
            raise ValueError("val_metrics schema mismatch")
        if not vm.get("reload_ok"):
            raise ValueError("reload_ok false")
        _same(vm.get("selection_metric"), score, "val_metrics score")
        rd = vm.get("reload_details") or {}
        if not rd.get("overall_passed"):
            raise ValueError("reload details not passed")
        _check_evidence_ids(run_dir / "val_errors.npz", expected)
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
        best_path = run_dir / "checkpoints/best.pt"
        last_path = run_dir / "checkpoints/last.pt"
        for key, p in (("best", best_path), ("last", last_path)):
            if not p.is_file() or not ck.get(key) or paths.sha256_file(p) != ck[key]:
                raise ValueError(f"checkpoint {key} missing/SHA mismatch")
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        if best.get("identity") != ident:
            raise ValueError("checkpoint identity mismatch")
        best_val = float(best.get("best_val", float("nan")))
        if not math.isfinite(best_val):
            raise ValueError("non-finite checkpoint best_val")
        if not math.isclose(best_val, float(score), rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"cross-forward drift: best={best_val} score={score}")
        _check_train_log(run_dir, m, best_val, score, int(m.get("best_epoch", -1)))
        if int(best.get("epoch", -1)) != int(m.get("best_epoch", -2)):
            raise ValueError("checkpoint/latest best_epoch mismatch")
        return {
            "ok": True, "score": float(score), "best_val": best_val,
            "checkpoint_sha256": ck["best"],
            "val_metrics_sha256": paths.sha256_file(run_dir / "val_metrics.json"),
            "val_evidence_sha256": paths.sha256_file(run_dir / "val_errors.npz"),
            "run_manifest_sha256": run["sha256"], "run_dir": str(run_dir),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}


def assemble_selection(model, per, allow_fixture=False):
    schema = "r2-round3-selection-v1"
    if set(per) != set(cfg_mod.CONFIG_IDS) or not all(
            isinstance(per[c], dict) and per[c].get("status") == "PASS"
            for c in cfg_mod.CONFIG_IDS):
        return {"schema": schema, "model": model, "status": "INCOMPLETE",
                "configs": per, "selected_config_id": None,
                "selected_config_sha256": None, "selection_metric": None,
                "reason": "all four configs must pass",
                "fixture": bool(allow_fixture),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ordered = sorted(per.items(), key=lambda kv: (float(kv[1]["score"]), kv[0]))
    wid, w = ordered[0]
    by_best = sorted(per.items(), key=lambda kv: (float(kv[1]["best_val"]), kv[0]))
    if by_best[0][0] != wid:
        return {"schema": schema, "model": model, "status": "INCOMPLETE",
                "configs": per, "selected_config_id": None,
                "selected_config_sha256": None, "selection_metric": None,
                "reason": "epoch/reload winners disagree",
                "fixture": bool(allow_fixture),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return {
        "schema": schema, "model": model, "status": "FROZEN",
        "configs": per, "selected_config_id": wid,
        "selected_config_sha256": w["config_sha256"],
        "selection_metric": float(w["score"]),
        "selection_rule": "lowest validation selection; tie -> lowest config id",
        "deterministic": False,
        "fixture": bool(allow_fixture),
        "selected_run_dir": w["run_dir"],
        "selected_run_manifest_sha256": w["run_manifest_sha256"],
        "selected_checkpoint_sha256": w["checkpoint_sha256"],
        "data_identity": {k: paths.EXPECTED[k] for k in (
            "dataset_manifest_sha256", "t3_stats_sha256",
            "loader_sha256", "data_spec_sha256")},
        "code_sha256": paths.code_identity(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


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
        resolved = cfg_mod.resolve(master, model, cid)
        per[cid] = {
            "status": "PASS" if v["ok"] else "FAILED",
            "reason": v.get("reason"), "score": v.get("score"),
            "best_val": v.get("best_val"),
            "run_dir": v.get("run_dir"),
            "run_manifest_sha256": v.get("run_manifest_sha256"),
            "checkpoint_sha256": v.get("checkpoint_sha256"),
            "val_metrics_sha256": v.get("val_metrics_sha256"),
            "val_evidence_sha256": v.get("val_evidence_sha256"),
            "config_sha256": cfg_mod.config_hash(resolved),
        }
    return assemble_selection(model, per, allow_fixture=allow_fixture)



def _locate_search_runs(root: Path, model: str):
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"runs_root missing/not directory: {root}")
    root_res = root.resolve()
    found = {c: [] for c in cfg_mod.CONFIG_IDS}
    paths_found = []
    for p in sorted(root.rglob("run_manifest.json")):
        if p.is_symlink() or p.parent.is_symlink():
            raise ValueError(f"symlink run path rejected: {p}")
        rp = p.resolve()
        if root_res not in rp.parents:
            raise ValueError(f"run_manifest escapes runs_root: {p}")
        run_dir = p.parent.resolve()
        if run_dir.parent != root_res:
            raise ValueError(f"run not a direct child of runs_root: {run_dir}")
        try:
            m = paths.read_json(p)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid run_manifest {p}: {exc}") from exc
        ident = m.get("identity", {})
        if (ident.get("model") == model and ident.get("seed") == 20261117
                and str(ident.get("task_id", "")).startswith("r2_search_")):
            cid = ident.get("config_id")
            if cid not in cfg_mod.CONFIG_IDS:
                raise ValueError(f"unexpected config_id {cid!r}")
            found[cid].append(run_dir)
    out = {}
    for cid in cfg_mod.CONFIG_IDS:
        if len(found[cid]) != 1:
            raise ValueError(f"expected one search run for {cid}, got {len(found[cid])}")
        d = found[cid][0]
        tid = f"r2_search_{model}_{cid}_s20261117"
        if d.name != tid:
            raise ValueError(f"search run path/task mismatch {d.name} != {tid}")
        out[cid] = d
    return out


def _stable_diff(a, b, path=""):
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            return f"{path}: type mismatch"
        if set(a) != set(b):
            return f"{path}: keys differ"
        for k in sorted(a):
            d = _stable_diff(a[k], b[k], f"{path}.{k}" if path else str(k))
            if d:
                return d
        return None
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)):
            return f"{path}: type mismatch"
        if len(a) != len(b):
            return f"{path}: length mismatch"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _stable_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, bool) or isinstance(b, bool):
        return None if (type(a) is type(b) and a == b) else f"{path}: bool mismatch"
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            return f"{path}: non-finite"
        return None if abs(float(a) - float(b)) <= 1e-9 else f"{path}: numeric mismatch"
    return None if a == b else f"{path}: value mismatch"


def validate_selection(selection_path: Path, master, model: str, runs_root: Path,
                       allow_fixture: bool = False):
    sel_path = Path(selection_path)
    if not sel_path.is_file():
        raise ValueError(f"selection missing: {sel_path}")
    sel = paths.read_json(sel_path)
    if sel.get("schema") != "r2-round3-selection-v1" or sel.get("status") != "FROZEN":
        raise ValueError("selection schema/status mismatch")
    if sel.get("model") != model:
        raise ValueError("selection model mismatch")
    if not isinstance(sel.get("fixture"), bool) or sel["fixture"] != bool(allow_fixture):
        raise ValueError("selection fixture flag mismatch")
    if sel.get("code_sha256") != paths.code_identity():
        raise ValueError("selection code identity mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "data_spec_sha256", "loader_sha256"):
        if sel.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
            raise ValueError(f"selection data identity mismatch {k}")
    configs = sel.get("configs")
    if not isinstance(configs, dict) or set(configs) != set(cfg_mod.CONFIG_IDS):
        raise ValueError("selection configs incomplete")
    if not all(isinstance(configs[c], dict) and configs[c].get("status") == "PASS"
               for c in cfg_mod.CONFIG_IDS):
        raise ValueError("selection has non-PASS config")
    cid = sel.get("selected_config_id")
    if cid not in cfg_mod.CONFIG_IDS:
        raise ValueError("selection winner invalid")
    if sel.get("selected_config_sha256") != cfg_mod.config_hash(
            cfg_mod.resolve(master, model, cid)):
        raise ValueError("selection config hash mismatch")
    expected = _expected_identity()
    actual_dirs = _locate_search_runs(runs_root, model)
    per = {}
    for c in cfg_mod.CONFIG_IDS:
        d = actual_dirs[c]
        mp = d / "run_manifest.json"
        run = {"path": mp, "manifest": paths.read_json(mp), "sha256": paths.sha256_file(mp)}
        v = _validate(master, model, c, run, expected, allow_fixture=allow_fixture)
        if not v["ok"]:
            raise ValueError(f"actual run {c} failed validation: {v.get('reason')}")
        resolved = cfg_mod.resolve(master, model, c)
        per[c] = {
            "status": "PASS", "reason": None, "score": v["score"],
            "best_val": v["best_val"], "run_dir": str(d.resolve()),
            "run_manifest_sha256": v["run_manifest_sha256"],
            "checkpoint_sha256": v["checkpoint_sha256"],
            "val_metrics_sha256": v["val_metrics_sha256"],
            "val_evidence_sha256": v["val_evidence_sha256"],
            "config_sha256": cfg_mod.config_hash(resolved),
        }
    rebuilt = assemble_selection(model, per, allow_fixture=allow_fixture)
    if rebuilt["status"] != "FROZEN":
        raise ValueError(f"rebuilt selection not FROZEN: {rebuilt.get('reason')}")
    if rebuilt["selected_config_id"] != cid:
        raise ValueError("selection winner mismatch against real runs_root")
    stored_cmp = {k: v for k, v in sel.items() if k != "created_utc"}
    rebuilt_cmp = {k: v for k, v in rebuilt.items() if k != "created_utc"}
    diff = _stable_diff(stored_cmp, rebuilt_cmp)
    if diff:
        raise ValueError(f"selection differs from real sources: {diff}")
    return {"selection": rebuilt, "selection_sha256": paths.sha256_file(sel_path),
            "model": model, "selected_config_id": cid,
            "selected_config": cfg_mod.resolve(master, model, cid),
            "runs": {c: str(actual_dirs[c].resolve()) for c in actual_dirs}}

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
    rec = select_model(master, args.model, Path(args.runs_root),
                       allow_fixture=args.allow_fixture)
    if out.exists():
        old = paths.read_json(out)
        oc = {k: v for k, v in old.items() if k != "created_utc"}
        nc = {k: v for k, v in rec.items() if k != "created_utc"}
        if oc == nc:
            print(json.dumps({"status": "EXISTING_IDENTICAL", "model": args.model,
                              "out": str(out)}, ensure_ascii=False))
            return 0
        raise SystemExit(f"refusing to overwrite selection: {out}")
    paths.write_json_atomic(out, rec)
    print(json.dumps({"status": rec["status"], "model": rec["model"],
                      "selected_config_id": rec.get("selected_config_id"),
                      "selection_metric": rec.get("selection_metric"),
                      "reason": rec.get("reason")}, ensure_ascii=False))
    return 0 if rec["status"] == "FROZEN" else 2


if __name__ == "__main__":
    raise SystemExit(main())
