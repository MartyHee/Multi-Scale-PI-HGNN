"""Default-closed round-3 benchmark entry with shared val evidence path."""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import paths
from . import reload_check
from . import select as select_mod
from src.r2_baseline import data as data_mod

if str(paths.PROCESSED) not in sys.path:
    sys.path.insert(0, str(paths.PROCESSED))
from v3_loader import V3Dataset  # noqa: E402


def build_roles(data, val_rehearsal: bool, dataset_factory=None):
    if val_rehearsal:
        base = data.val_slices()
        return {r: data_mod.RoleData(r, base[r].dataset) for r in paths.VAL_ROLES}
    factory = dataset_factory or (lambda root, topo, role: V3Dataset(
        root, "T3", [role], allow_benchmark=True))
    roles = {}
    for role in paths.BENCHMARK_ROLES:
        ds = factory(paths.PROCESSED, "T3", role)
        if len(ds) != paths.BENCHMARK_COUNTS[role]:
            raise RuntimeError(f"benchmark {role} count {len(ds)} != {paths.BENCHMARK_COUNTS[role]}")
        roles[role] = data_mod.RoleData(role, ds)
    return roles


def _find_run(root: Path, model: str, cid: str, seed: int, allow_fixture=False):
    matches = []
    for p in sorted(Path(root).rglob("run_manifest.json")):
        try:
            m = paths.read_json(p)
        except Exception:
            continue
        ident = m.get("identity", {})
        if (ident.get("model") == model and ident.get("config_id") == cid
                and int(ident.get("seed", -1)) == int(seed)):
            matches.append((p.parent, m))
    stage = "search" if seed == 20261117 else "seed"
    expected_tid = (f"r2_search_{model}_{cid}_s20261117" if stage == "search"
                    else f"r2_seed_{model}_{cid}_s{seed}")
    strict = [x for x in matches if x[1].get("identity", {}).get("task_id") == expected_tid]
    if len(strict) != 1:
        raise RuntimeError(f"expected one run {expected_tid}, got {len(strict)}")
    d, m = strict[0]
    if bool(m.get("fixture") or m.get("identity", {}).get("fixture")) != bool(allow_fixture):
        raise RuntimeError("run fixture flag mismatch")
    run = {"path": d / "run_manifest.json", "manifest": m,
           "sha256": paths.sha256_file(d / "run_manifest.json")}
    expected = select_mod._expected_identity()
    v = select_mod._validate(cfg_mod.load_master(), model, cid, run, expected,
                             allow_fixture=allow_fixture)
    if not v["ok"]:
        raise RuntimeError(f"{expected_tid} validation failed: {v.get('reason')}")
    return d, m, v



def validate_evidence_rows(rows, expected_ids):
    """Reject missing, reordered, non-finite or malformed per-sample evidence."""
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise ValueError(f"evidence rows count {len(rows) if isinstance(rows, list) else None} "
                         f"!= expected {len(expected_ids)}")
    ids = [str(r.get("sample_id")) for r in rows]
    if ids != [str(x) for x in expected_ids]:
        raise ValueError("evidence sample IDs missing/reordered")
    for i, r in enumerate(rows):
        for key in ("n_nodes", "n_beams"):
            v = r.get(key)
            if not isinstance(v, (int, np.integer)) or int(v) <= 0:
                raise ValueError(f"evidence {key} invalid row {i}")
        for key in ("disp_abs_sum", "disp_sq_sum", "force_abs_sum", "force_sq_sum"):
            a = np.asarray(r.get(key), dtype=np.float64)
            if a.shape != ((6,) if key.startswith("disp") else (12,)):
                raise ValueError(f"evidence {key} shape invalid row {i}")
            if not bool(np.isfinite(a).all()) or bool((a < 0).any()):
                raise ValueError(f"evidence {key} non-finite/negative row {i}")
    return True


def eval_instance(data, roles, model_name, run_dir, manifest, master, cid, seed,
                  device, max_samples, evidence_dir, out_stem, fixture=False):
    resolved = cfg_mod.resolve(master, model_name, cid)
    evidence_dir = Path(evidence_dir)
    ev_paths = {role: evidence_dir / f"{out_stem}.{role}.seed{seed}.npz"
                for role in roles}
    for role, p in ev_paths.items():
        if p.exists():
            raise FileExistsError(f"refusing to overwrite existing evidence: {p}")
    model = cfg_mod.build_model(model_name, resolved)
    ck = torch.load(Path(run_dir) / "checkpoints/best.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["model_state"], strict=True)
    model.to(device)
    model.eval()
    per_slice = {}
    evidence = {}
    det_settings = None
    with torch.no_grad():
        with reload_check.deterministic_eval_context(device) as det:
            det_settings = dict(det)
            for role, bundle in roles.items():
                res = data_mod.evaluate_slices(
                    data, model, {role: bundle}, device, batch_size=8,
                    max_samples=max_samples, collect_rows=True)
                per_slice[role] = res[role]
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for role, res in per_slice.items():
        rows = res["sample_rows"]
        ds = roles[role].dataset
        expected_ids = list(ds.sample_ids[:len(rows)])
        validate_evidence_rows(rows, expected_ids)
        ev_path = ev_paths[role]
        if ev_path.exists():
            raise FileExistsError(f"refusing to overwrite existing evidence: {ev_path}")
        arrays = {"sample_ids": np.asarray([r["sample_id"] for r in rows])}
        for key in ("n_nodes", "n_beams"):
            arrays[key] = np.asarray([r[key] for r in rows], dtype=np.int64)
        for key in ("disp_abs_sum", "disp_sq_sum", "force_abs_sum", "force_sq_sum"):
            arrays[key] = np.asarray([r[key] for r in rows], dtype=np.float64)
        tmp_ev = ev_path.with_name(ev_path.stem + ".tmp.npz")
        np.savez_compressed(tmp_ev, **arrays)
        os.replace(tmp_ev, ev_path)
        z = np.load(ev_path, allow_pickle=False)
        if [str(x) for x in z["sample_ids"]] != [str(x) for x in expected_ids]:
            raise RuntimeError("saved evidence ID order mismatch")
        std = data.train_std()
        d_mse = z["disp_sq_sum"] / z["n_nodes"][:, None]
        f_mse = z["force_sq_sum"] / z["n_beams"][:, None]
        rec = 0.5 * (float(np.mean(d_mse / (std["y_disp"] ** 2))) +
                     float(np.mean(f_mse / (std["y_force"] ** 2))))
        if abs(rec - float(res["selection_metric"])) > 1e-9:
            raise RuntimeError("evidence recomputation mismatch")
        evidence[role] = {
            "path": str(ev_path), "sha256": paths.sha256_file(ev_path),
            "n_samples": len(rows),
            "n_graphs_disp": res["metrics"]["disp"]["n_graphs"],
            "n_graphs_force": res["metrics"]["force"]["n_graphs"],
            "recomputed_selection": rec}
    total = float(np.mean([per_slice[r]["selection_metric"] for r in per_slice]))
    return {
        "seed": int(seed), "task_id": manifest["identity"]["task_id"],
        "run_manifest_sha256": paths.sha256_file(Path(run_dir) / "run_manifest.json"),
        "config_sha256": manifest["identity"]["config_sha256"],
        "fixture": bool(fixture),
        "deterministic_eval": det_settings,
        "device_actual": str(device),
        "per_slice_selection": {r: float(per_slice[r]["selection_metric"])
                                for r in per_slice},
        "per_slice_metrics": {r: per_slice[r]["metrics"] for r in per_slice},
        "slice_total": total, "evidence": evidence}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", required=True, choices=cfg_mod.MODELS)
    ap.add_argument("--selection", required=True)
    ap.add_argument("--runs-root", required=True)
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
        raise SystemExit("benchmark and val-rehearsal are mutually exclusive")
    if not args.execute_benchmark and not args.val_rehearsal:
        raise SystemExit("benchmark entry closed; use --val-rehearsal or --execute-benchmark --ack-no-selection")
    if args.execute_benchmark and not args.ack_no_selection:
        raise SystemExit("formal benchmark requires --ack-no-selection")
    if args.execute_benchmark and args.max_samples is not None:
        raise SystemExit("formal benchmark refuses --max-samples")
    if args.execute_benchmark and args.allow_fixture:
        raise SystemExit("formal benchmark refuses fixture identity")
    if args.allow_fixture and not args.val_rehearsal:
        raise SystemExit("fixture only allowed for val-rehearsal")
    if Path(args.out).exists():
        raise SystemExit(f"refusing to overwrite: {args.out}")
    master = cfg_mod.load_master(args.config)
    sel_path = Path(args.selection)
    sinfo = select_mod.validate_selection(
        sel_path, master, args.model, Path(args.runs_root),
        allow_fixture=args.allow_fixture)
    sel = sinfo["selection"]
    cid = sinfo["selected_config_id"]
    resolved = sinfo["selected_config"]
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    seeds = (20261117, 20261118, 20261119)
    runs = {}
    for seed in seeds:
        runs[seed] = _find_run(Path(args.runs_root), args.model, cid, seed,
                               allow_fixture=args.allow_fixture)
    src_dir, src_man, _ = runs[20261117]
    if paths.sha256_file(src_dir / "run_manifest.json") != sel.get("selected_run_manifest_sha256"):
        raise SystemExit("selection source manifest mismatch")
    if paths.sha256_file(src_dir / "checkpoints/best.pt") != sel.get("selected_checkpoint_sha256"):
        raise SystemExit("selection source checkpoint mismatch")
    roles = build_roles(data, args.val_rehearsal)
    out = Path(args.out)
    evidence_dir = out.parent / (out.stem + "_evidence")
    instances = []
    device = torch.device(args.device)
    for seed in seeds:
        d, man, _ = runs[seed]
        if man["identity"].get("config_sha256") != cfg_mod.config_hash(resolved):
            raise SystemExit("run config hash mismatch")
        instances.append(eval_instance(
            data, roles, args.model, d, man, master, cid, seed, device,
            args.max_samples, evidence_dir, out.stem,
            fixture=args.allow_fixture))
    totals = [x["slice_total"] for x in instances]
    role_keys = list(instances[0]["per_slice_selection"].keys())
    rec = {
        "schema": "r2-round3-benchmark-eval-v1",
        "mode": "val_rehearsal_fixture" if args.allow_fixture else
                ("val_rehearsal" if args.val_rehearsal else "benchmark"),
        "fixture": bool(args.allow_fixture),
        "model": args.model, "selected_config_id": cid,
        "selection_sha256": paths.sha256_file(sel_path),
        "device_requested": str(device), "device_actual": str(device),
        "roles": list(roles), "counts": {r: len(b.dataset) for r, b in roles.items()},
        "instances": instances,
        "model_mean_three_slice": float(np.mean(totals)),
        "model_sd_three_slice": float(np.std(totals, ddof=1)) if len(totals) > 1 else None,
        "per_slice_mean": {r: float(np.mean([x["per_slice_selection"][r] for x in instances]))
                           for r in role_keys},
        "per_slice_sd": {r: (float(np.std([x["per_slice_selection"][r] for x in instances], ddof=1))
                             if len(instances) > 1 else None) for r in role_keys},
        "no_selection_on_test": True,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(out, rec)
    print(json.dumps({"mode": rec["mode"], "model": args.model,
                      "roles": list(roles), "instances": len(instances),
                      "mean": rec["model_mean_three_slice"], "out": str(out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
