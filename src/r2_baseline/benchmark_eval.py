"""Closed-by-default benchmark entry (and validation rehearsal).

Formal benchmark use requires ``--execute-benchmark`` plus
``--ack-no-selection`` and a frozen selection record.  No training, no
statistics update and no selection on benchmark slices.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch

from . import config as cfg_mod
from . import data as data_mod
from . import paths
from . import ridge_pod
from src.train.three_topology_v2.metrics import MetricsAccumulator

if str(paths.PROCESSED) not in sys.path:
    sys.path.insert(0, str(paths.PROCESSED))
from v3_loader import V3Dataset  # noqa: E402


def _eval_roles(data, roles: Dict[str, data_mod.RoleData],
                predict: Callable, batch_size: int) -> Dict:
    std = data.train_std()
    out = {}
    with torch.no_grad():
        for role, bundle in roles.items():
            ds = bundle.dataset
            idx = list(range(len(ds)))
            acc = data_mod.GraphMetricsAccumulator()
            sample_rows = []
            graph_offset = 0
            for batch, ids, chunk in data_mod.iter_batches(ds, idx, batch_size, "cpu"):
                pred_disp, pred_force = predict(batch)
                tgt_disp = data.inverse_disp(batch["mesh_node"].y_disp).cpu().numpy().astype(np.float64)
                tgt_force = data.inverse_force(batch["beam_element"].y_force).cpu().numpy().astype(np.float64)
                pred_disp = np.asarray(pred_disp, dtype=np.float64)
                pred_force = np.asarray(pred_force, dtype=np.float64)
                gd = batch["mesh_node"].batch.numpy() + graph_offset
                gb = batch["beam_element"].batch.numpy() + graph_offset
                acc.update(pred_disp, tgt_disp, gd, np.full(len(gd), 3),
                           pred_force, tgt_force, gb, np.full(len(gb), 3))
                graph_offset += len(ids)
                mp = batch["mesh_node"].ptr.tolist()
                bp = batch["beam_element"].ptr.tolist()
                for k, sid in enumerate(ids):
                    d0, d1 = mp[k], mp[k + 1]
                    b0, b1 = bp[k], bp[k + 1]
                    dd = pred_disp[d0:d1] - tgt_disp[d0:d1]
                    ff = pred_force[b0:b1] - tgt_force[b0:b1]
                    sample_rows.append({
                        "sample_id": sid, "n_nodes": int(d1 - d0), "n_beams": int(b1 - b0),
                        "disp_abs_sum": np.abs(dd).sum(axis=0),
                        "disp_sq_sum": (dd ** 2).sum(axis=0),
                        "force_abs_sum": np.abs(ff).sum(axis=0),
                        "force_sq_sum": (ff ** 2).sum(axis=0),
                    })
            out[role] = {"role": role, "n_samples": len(idx),
                         "metrics": acc.finalize(std), "sample_rows": sample_rows,
                         "selection_metric": acc.finalize(std)["selection_metric"]}
    return out


def _run_record(root: Path, model: str, cid: str, seed: int) -> tuple[Path, dict]:
    matches = []
    for p in Path(root).rglob("run_manifest.json"):
        m = paths.read_json(p)
        ident = m.get("identity", {})
        if (ident.get("mode") == "formal" and ident.get("model") == model
                and ident.get("config_id") == cid
                and int(ident.get("seed", -1)) == int(seed)):
            matches.append((p.parent, m))
    if len(matches) != 1:
        raise RuntimeError(f"expected one formal run for {model}/{cid}/seed{seed}, got {len(matches)}")
    run_dir, m = matches[0]
    if m.get("status") != "COMPLETE":
        raise RuntimeError(f"run is not COMPLETE: {run_dir}")
    resolved = (cfg_mod.resolve_ridge if model == "ridge_pod"
                else lambda master, c: cfg_mod.resolve_neural(master, model, c))
    # config/data identity is checked by the caller with the loaded master.
    for key in ("dataset_manifest_sha256", "t3_stats_sha256",
                "data_spec_sha256", "loader_sha256"):
        if m.get("identity", {}).get(key) != paths.EXPECTED[key]:
            raise RuntimeError(f"{run_dir} {key} mismatch")
    if model == "ridge_pod":
        ck = run_dir / "checkpoints/ridge_pod.npz"
        expected = m.get("checkpoint_sha256")
    else:
        ck = run_dir / "checkpoints/best.pt"
        expected = (m.get("checkpoint_sha256") or {}).get("best")
    if not ck.is_file() or not expected or paths.sha256_file(ck) != expected:
        raise RuntimeError(f"{run_dir} checkpoint missing/SHA mismatch")
    return run_dir, m


def _check_selection_binding(selection: dict, master: dict, model: str,
                             run_map: dict):
    if not selection.get("selected_run_dir") or not selection.get(
            "selected_run_manifest_sha256") or not selection.get(
            "selected_checkpoint_sha256"):
        raise RuntimeError("selection is not bound to a source run/checkpoint")
    src = Path(selection["selected_run_dir"])
    man = src / "run_manifest.json"
    if not man.is_file() or paths.sha256_file(man) != selection["selected_run_manifest_sha256"]:
        raise RuntimeError("selection source manifest missing/SHA mismatch")
    if model == "ridge_pod":
        ck = src / "checkpoints/ridge_pod.npz"
    else:
        ck = src / "checkpoints/best.pt"
    if not ck.is_file() or paths.sha256_file(ck) != selection["selected_checkpoint_sha256"]:
        raise RuntimeError("selection source checkpoint missing/SHA mismatch")
    seeds = (20261117,) if model == "ridge_pod" else (20261117, 20261118, 20261119)
    for seed in seeds:
        if seed not in run_map:
            raise RuntimeError(f"missing formal run for seed {seed}")


def _save_evidence(path: Path, role: str, seed: int, rows: list) -> str:
    arrays = {
        "sample_ids": np.asarray([r["sample_id"] for r in rows]),
        "n_nodes": np.asarray([r["n_nodes"] for r in rows], dtype=np.int64),
        "n_beams": np.asarray([r["n_beams"] for r in rows], dtype=np.int64),
        "disp_sq_sum": np.asarray([r["disp_sq_sum"] for r in rows], dtype=np.float64),
        "disp_abs_sum": np.asarray([r["disp_abs_sum"] for r in rows], dtype=np.float64),
        "force_sq_sum": np.asarray([r["force_sq_sum"] for r in rows], dtype=np.float64),
        "force_abs_sum": np.asarray([r["force_abs_sum"] for r in rows], dtype=np.float64),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return paths.sha256_file(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--model", required=True, choices=list(cfg_mod.NEURAL_MODELS) + ["ridge_pod"])
    ap.add_argument("--selection", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--execute-benchmark", action="store_true")
    ap.add_argument("--ack-no-selection", action="store_true")
    ap.add_argument("--val-rehearsal", action="store_true")
    ap.add_argument("--max-samples", type=int)
    args = ap.parse_args(argv)
    if args.execute_benchmark and args.val_rehearsal:
        raise SystemExit("--execute-benchmark and --val-rehearsal are mutually exclusive")
    if not args.execute_benchmark and not args.val_rehearsal:
        raise SystemExit("benchmark entry is closed; pass --val-rehearsal or "
                         "--execute-benchmark --ack-no-selection")
    if args.execute_benchmark and not args.ack_no_selection:
        raise SystemExit("formal benchmark requires --ack-no-selection (no test-based selection)")
    if args.execute_benchmark and args.max_samples is not None:
        raise SystemExit("formal benchmark refuses --max-samples")
    if Path(args.out).exists():
        raise SystemExit(f"refusing to overwrite existing result: {args.out}")
    selection = paths.read_json(args.selection)
    if selection.get("status") != "FROZEN":
        raise SystemExit("selection is not FROZEN")
    for key, expected in (("dataset_manifest_sha256", paths.EXPECTED["dataset_manifest_sha256"]),
                          ("t3_stats_sha256", paths.EXPECTED["t3_stats_sha256"]),
                          ("loader_sha256", paths.EXPECTED["loader_sha256"]),
                          ("data_spec_sha256", paths.EXPECTED["data_spec_sha256"])):
        if selection.get("data_identity", {}).get(key) != expected:
            raise SystemExit(f"selection data identity mismatch: {key}")
    if selection.get("code_sha256") != paths.code_identity():
        raise SystemExit("selection code identity changed")
    model = args.model
    if selection.get("model") != model:
        raise SystemExit("selection model mismatch")
    master = cfg_mod.load_master(args.config)
    cid = selection["selected_config_id"]
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()

    if model == "ridge_pod":
        resolved = cfg_mod.resolve_ridge(master, cid)
        if selection.get("selected_config_sha256") != cfg_mod.config_hash(resolved):
            raise SystemExit("selection config hash mismatch")
        run_dir, run_man = _run_record(Path(args.runs_root), "ridge_pod", cid, 20261117)
        if run_man.get("identity", {}).get("config_sha256") != cfg_mod.config_hash(resolved):
            raise RuntimeError("Ridge run config hash mismatch")
        _check_selection_binding(selection, master, "ridge_pod", {20261117: run_man})
        predictor = ridge_pod.RidgeBundlePredictor(
            run_dir / "checkpoints/ridge_pod.npz", data)
        if args.val_rehearsal:
            roles = data.val_slices()
        else:
            roles = {r: data_mod.RoleData(r, V3Dataset(args.processed_root, "T3", [r],
                                                       allow_benchmark=True))
                     for r in paths.BENCHMARK_ROLES}
        if not args.val_rehearsal:
            for role, expected in zip(paths.BENCHMARK_ROLES, (504, 440, 60)):
                if len(roles[role].dataset) != expected:
                    raise RuntimeError(f"benchmark {role} count is not {expected}")
        out = {}
        for role, bundle in roles.items():
            ds = bundle.dataset
            idx = list(range(len(ds)))
            if args.max_samples:
                idx = idx[:int(args.max_samples)]
            pd, pf = predictor.predict(ds, idx)
            tgt_d = np.concatenate([data.inverse_disp(ds[int(i)]["mesh_node"].y_disp).cpu().numpy()
                                    for i in idx], axis=0)
            tgt_f = np.concatenate([data.inverse_force(ds[int(i)]["beam_element"].y_force).cpu().numpy()
                                    for i in idx], axis=0)
            acc = data_mod.GraphMetricsAccumulator()
            acc.update(pd.reshape(-1, 6), tgt_d,
                       np.repeat(np.arange(len(idx)), ds.n_nodes), np.full(len(idx) * ds.n_nodes, 3),
                       pf.reshape(-1, 12), tgt_f,
                       np.repeat(np.arange(len(idx)), ds.n_beams), np.full(len(idx) * ds.n_beams, 3))
            rows = []
            for k, i in enumerate(idx):
                dd = pd[k] - tgt_d[k * ds.n_nodes:(k + 1) * ds.n_nodes]
                ff = pf[k] - tgt_f[k * ds.n_beams:(k + 1) * ds.n_beams]
                rows.append({"sample_id": ds.sample_ids[int(i)], "n_nodes": ds.n_nodes,
                             "n_beams": ds.n_beams,
                             "disp_sq_sum": (dd ** 2).sum(axis=0),
                             "disp_abs_sum": np.abs(dd).sum(axis=0),
                             "force_sq_sum": (ff ** 2).sum(axis=0),
                             "force_abs_sum": np.abs(ff).sum(axis=0)})
            ev = _save_evidence(Path(str(args.out) + f".{role}.ridge_errors.npz"), role, 20261117, rows)
            out[role] = {"n_samples": len(idx), "metrics": acc.finalize(data.train_std()),
                         "evidence_sha256": ev}
    else:
        resolved = cfg_mod.resolve_neural(master, model, cid)
        if selection.get("selected_config_sha256") != cfg_mod.config_hash(resolved):
            raise SystemExit("selection config hash mismatch")
        models = []
        run_map = {}
        for seed in (20261117, 20261118, 20261119):
            run_dir, run_man = _run_record(Path(args.runs_root), model, cid, seed)
            if run_man.get("identity", {}).get("config_sha256") != cfg_mod.config_hash(resolved):
                raise RuntimeError(f"run config hash mismatch seed {seed}")
            run_map[seed] = run_man
            ck = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu",
                            weights_only=False)
            m = cfg_mod.build_model(model, resolved["arch"])
            m.load_state_dict(ck["model_state"])
            m.eval()
            models.append(m)
        _check_selection_binding(selection, master, model, run_map)
        device = torch.device(args.device)
        for m in models:
            m.to(device)
        if args.val_rehearsal:
            roles = data.val_slices()
        else:
            roles = {r: data_mod.RoleData(r, V3Dataset(args.processed_root, "T3", [r],
                                                       allow_benchmark=True))
                     for r in paths.BENCHMARK_ROLES}
        if not args.val_rehearsal:
            for role, expected in zip(paths.BENCHMARK_ROLES, (504, 440, 60)):
                if len(roles[role].dataset) != expected:
                    raise RuntimeError(f"benchmark {role} count is not {expected}")
        out = {}
        for role, bundle in roles.items():
            ds = bundle.dataset
            idx = list(range(len(ds)))
            if args.max_samples:
                idx = idx[:int(args.max_samples)]
            per_seed = []
            evidence = []
            for si, (seed, m) in enumerate(zip((20261117, 20261118, 20261119), models)):
                acc = data_mod.GraphMetricsAccumulator()
                rows = []
                graph_offset = 0
                with torch.no_grad():
                    for batch, ids, chunk in data_mod.iter_batches(ds, idx, 8, device):
                        pd, pf = m(batch)
                        pd = data.inverse_disp(pd).cpu().numpy().astype(np.float64)
                        pf = data.inverse_force(pf).cpu().numpy().astype(np.float64)
                        td = data.inverse_disp(batch["mesh_node"].y_disp).cpu().numpy().astype(np.float64)
                        tf = data.inverse_force(batch["beam_element"].y_force).cpu().numpy().astype(np.float64)
                        gd = batch["mesh_node"].batch.cpu().numpy() + graph_offset
                        gb = batch["beam_element"].batch.cpu().numpy() + graph_offset
                        acc.update(pd.reshape(-1, 6), td, gd, np.full(len(gd), 3),
                                   pf.reshape(-1, 12), tf, gb, np.full(len(gb), 3))
                        graph_offset += len(ids)
                        mp = batch["mesh_node"].ptr.tolist()
                        bp = batch["beam_element"].ptr.tolist()
                        for k, sid in enumerate(ids):
                            d0, d1 = mp[k], mp[k + 1]
                            b0, b1 = bp[k], bp[k + 1]
                            dd = pd[d0:d1] - td[d0:d1]
                            ff = pf[b0:b1] - tf[b0:b1]
                            rows.append({"sample_id": sid, "n_nodes": d1 - d0,
                                         "n_beams": b1 - b0,
                                         "disp_sq_sum": (dd ** 2).sum(axis=0),
                                         "disp_abs_sum": np.abs(dd).sum(axis=0),
                                         "force_sq_sum": (ff ** 2).sum(axis=0),
                                         "force_abs_sum": np.abs(ff).sum(axis=0)})
                per_seed.append(acc.finalize(data.train_std()))
                evidence.append(_save_evidence(
                    Path(str(args.out) + f".{role}.seed{seed}_errors.npz"), role, seed, rows))
            vals = [float(x["selection_metric"]) for x in per_seed]
            out[role] = {"n_samples": len(idx), "per_seed": per_seed,
                         "evidence_sha256": evidence,
                         "mean_selection": float(np.mean(vals)),
                         "sd_selection": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    record = {"schema": "r2-benchmark-eval-v1",
              "mode": "val_rehearsal" if args.val_rehearsal else "benchmark",
              "model": model, "selected_config_id": cid,
              "selection_sha256": paths.sha256_file(Path(args.selection)),
              "results": out,
              "runs": {str(k): {"task_id": v.get("identity", {}).get("task_id"),
                                 "manifest_sha256": paths.sha256_json(v),
                                 "checkpoint_sha256": v.get("checkpoint_sha256")}
                       for k, v in (run_map.items() if 'run_map' in locals() else [])},
              "selection_sha256": paths.sha256_file(Path(args.selection)),
              "counts": {r: len(b.dataset) for r, b in roles.items()},
              "no_selection_on_test": True,
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), record)
    print(json.dumps({"mode": record["mode"], "roles": list(out),
                      "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
