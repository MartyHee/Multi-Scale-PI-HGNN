"""Closed-by-default round-2 benchmark entry with shared val/formal path."""
from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import evaluate as eval_mod
from . import paths
from . import pod as pod_mod
from . import trees
from .deeponet_model import DeepONetDataset
from src.r2_baseline import data as data_mod

if str(paths.PROCESSED) not in sys.path:
    sys.path.insert(0, str(paths.PROCESSED))
from v3_loader import V3Dataset  # noqa: E402


def _formal_identity_ok(ident, m, model, cid, seed):
    """Strict shared formal identity check (no fixture/smoke copies)."""
    from . import select
    if m.get("fixture") or ident.get("fixture"):
        raise RuntimeError("fixture identity is never formal")
    if ident.get("mode") != "formal" or m.get("status") != "COMPLETE":
        raise RuntimeError("not formal COMPLETE")
    stage = "search" if seed == 20261117 else "seed"
    expected_tid = (f"r2_search_{model}_{cid}_s20261117" if stage == "search"
                    else f"r2_seed_{model}_{cid}_s{seed}")
    if ident.get("task_id") != expected_tid or ident.get("stage") != stage:
        raise RuntimeError("task/stage/seed identity mismatch")
    if ident.get("model") != model or ident.get("config_id") != cid or int(ident.get("seed", -1)) != int(seed):
        raise RuntimeError("model/config/seed identity mismatch")
    caps = ident.get("caps", {})
    if caps and any(v is not None for v in caps.values()):
        raise RuntimeError("truncated/smoke caps in formal identity")
    if m.get("smoke_caps") and any(v is not None for v in m["smoke_caps"].values()):
        raise RuntimeError("smoke caps in formal manifest")
    exp = select._expected_identity()
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "data_spec_sha256", "loader_sha256"):
        if ident.get(k) != paths.EXPECTED[k]:
            raise RuntimeError(f"identity {k} mismatch")
    if ident.get("code_sha256") != paths.code_identity():
        raise RuntimeError("code identity mismatch")
    if not re.fullmatch(r"[0-9a-f]{64}", str(ident.get("transform_key", ""))):
        raise RuntimeError("transform key is not a real frozen POD key")
    if ident.get("train_sample_list_sha256") != exp["train_hash"] or int(ident.get("train_sample_count", -1)) != exp["train_count"]:
        raise RuntimeError("train sample identity mismatch")
    if ident.get("val_sample_list_sha256") != exp["val_hashes"] or ident.get("val_sample_counts") != exp["val_counts"]:
        raise RuntimeError("validation sample identity mismatch")
    return exp


def _check_artifacts(d: Path, m: dict, model: str):
    ident = m.get("identity", {})
    meta_path = d / "checkpoints/transform_meta.json"
    tr_path = d / "checkpoints/transform.npz"
    if not meta_path.is_file() or not tr_path.is_file():
        raise RuntimeError("transform/meta missing")
    meta = paths.read_json(meta_path)
    if bool(meta.get("smoke")) or meta.get("key") != ident.get("transform_key"):
        raise RuntimeError("transform smoke/key mismatch")
    if meta.get("key_fields", {}).get("schema") != "r2-round2-pod-transform-key-v1":
        raise RuntimeError("transform meta key_fields missing")
    if not {"design_vt", "load_vt", "disp_vt", "force_vt"}.issubset(set(meta.get("actual_rows", {}))):
        raise RuntimeError("transform meta actual_rows missing")
    if m.get("transform_meta_sha256") != paths.sha256_file(meta_path):
        raise RuntimeError("transform meta SHA mismatch")
    if m.get("val_metrics_sha256") != paths.sha256_file(d / "val_metrics.json"):
        raise RuntimeError("val_metrics SHA mismatch")
    if m.get("val_evidence_sha256") != paths.sha256_file(d / "val_errors.npz"):
        raise RuntimeError("val_evidence SHA mismatch")
    ck = m.get("checkpoint_sha256", {})
    if model == "deeponet":
        p = d / "checkpoints/best.pt"
        if not p.is_file() or ck.get("best") != paths.sha256_file(p):
            raise RuntimeError("deeponet checkpoint missing/SHA")
        if ck.get("last") != paths.sha256_file(d / "checkpoints/last.pt"):
            raise RuntimeError("deeponet last checkpoint SHA")
        if ck.get("transform") != paths.sha256_file(tr_path):
            raise RuntimeError("deeponet transform SHA")
        if m.get("train_log_sha256") != paths.sha256_file(d / "train_log.csv"):
            raise RuntimeError("deeponet train_log SHA")
    else:
        p = d / "checkpoints/tree_model.pkl"
        if not p.is_file() or ck.get("tree_model") != paths.sha256_file(p):
            raise RuntimeError("tree checkpoint missing/SHA")
        if ck.get("transform") != paths.sha256_file(tr_path):
            raise RuntimeError("tree transform SHA")
    return meta


def _find_run(root: Path, model: str, cid: str, seed: int):
    matches = []
    for p in Path(root).rglob("run_manifest.json"):
        try:
            m = paths.read_json(p); ident = m.get("identity", {})
        except Exception:
            continue
        if (ident.get("model") == model and ident.get("config_id") == cid
                and int(ident.get("seed", -1)) == int(seed)):
            matches.append((p.parent, m))
    if len(matches) != 1:
        raise RuntimeError(f"expected one formal run {model}/{cid}/seed{seed}, got {len(matches)}")
    d, m = matches[0]
    _formal_identity_ok(m.get("identity", {}), m, model, cid, seed)
    _check_artifacts(d, m, model)
    return d, m


def _instance_binding(run_dir: Path, m: dict, model: str) -> dict:
    ident = m.get("identity", {})
    meta_path = run_dir / "checkpoints/transform_meta.json"
    tr_path = run_dir / "checkpoints/transform.npz"
    meta = paths.read_json(meta_path)
    return {
        "seed": int(ident["seed"]),
        "task_id": ident.get("task_id"),
        "run_dir": str(run_dir),
        "run_manifest_sha256": paths.sha256_file(run_dir / "run_manifest.json"),
        "config_sha256": ident.get("config_sha256"),
        "transform_sha256": paths.sha256_file(tr_path),
        "transform_meta_sha256": paths.sha256_file(meta_path),
        "transform_key": meta.get("key"),
        "model_sha256": (m.get("checkpoint_sha256", {}).get("best")
                         if model == "deeponet" else
                         m.get("checkpoint_sha256", {}).get("tree_model")),
    }


def _tree_predictor(run_dir: Path, data, master, model, cid):
    resolved = cfg_mod.resolve(master, model, cid)
    meta = paths.read_json(run_dir / "checkpoints/transform_meta.json")
    tr = pod_mod.PodTransform.load(run_dir / "checkpoints/transform.npz", data, meta)
    obj = pickle.loads((run_dir / "checkpoints/tree_model.pkl").read_bytes())
    rank = int(obj.get("effective_rank", resolved["rank"]))
    fit = obj["fit"]

    def predict(ds, ids):
        X = tr.features_for(ds, ids)
        cd = trees.predict_coeff(fit, "disp", X)
        cf = trees.predict_coeff(fit, "force", X)
        return (tr.physical_prediction(data, cd, "disp", rank),
                tr.physical_prediction(data, cf, "force", rank))
    return predict, rank


def _deeponet_predictor(run_dir: Path, data, device):
    m = paths.read_json(run_dir / "run_manifest.json")
    ck = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    model = cfg_mod.build_model("deeponet", m["resolved_config"])
    model.load_state_dict(ck["model_state"]); model.eval(); model.to(device)
    meta = paths.read_json(run_dir / "checkpoints/transform_meta.json")
    tr = pod_mod.PodTransform.load(run_dir / "checkpoints/transform.npz", data, meta)
    return model, tr


def _eval_one_instance(data, roles, model_name, run_dir, m, master, cid, seed,
                       device, max_samples, evidence_dir: Path, out_stem: str):
    t0 = time.time()
    binding = _instance_binding(run_dir, m, model_name)
    per_slice = {}
    evidence = {}
    if model_name == "deeponet":
        model, tr = _deeponet_predictor(run_dir, data, device)
        for role, bundle in roles.items():
            wds = DeepONetDataset(bundle.dataset, tr)

            def predict(ds, ids, _wds=wds):
                batch = data_mod.R2Data.batch(_wds, ids, device=device)[0]
                with torch.no_grad():
                    pd, pf = model(batch)
                dphys = data.inverse_disp(pd).cpu().numpy().astype(np.float64)
                fphys = data.inverse_force(pf).cpu().numpy().astype(np.float64)
                return (dphys.reshape(len(ids), _wds.n_nodes, 6),
                        fphys.reshape(len(ids), _wds.n_beams, 12))
            res = eval_mod.evaluate_predictor(
                data, {role: data_mod.RoleData(role, wds)}, predict,
                batch_size=8, max_samples=max_samples, collect_rows=True)
            per_slice[role] = res[role]
    else:
        predict, rank = _tree_predictor(run_dir, data, master, model_name, cid)
        for role, bundle in roles.items():
            res = eval_mod.evaluate_predictor(
                data, {role: data_mod.RoleData(role, bundle.dataset)}, predict,
                batch_size=8, max_samples=max_samples, collect_rows=True)
            per_slice[role] = res[role]
    evidence_dir.mkdir(parents=True, exist_ok=True)
    for role, res in per_slice.items():
        rows = res["sample_rows"]
        ev_path = evidence_dir / f"{out_stem}.{role}.seed{seed}.npz"
        np.savez_compressed(
            ev_path,
            sample_ids=np.asarray([r["sample_id"] for r in rows]),
            n_nodes=np.asarray([r["n_nodes"] for r in rows], dtype=np.int64),
            n_beams=np.asarray([r["n_beams"] for r in rows], dtype=np.int64),
            disp_sq_sum=np.asarray([r["disp_sq_sum"] for r in rows], dtype=np.float64),
            disp_abs_sum=np.asarray([r["disp_abs_sum"] for r in rows], dtype=np.float64),
            force_sq_sum=np.asarray([r["force_sq_sum"] for r in rows], dtype=np.float64),
            force_abs_sum=np.asarray([r["force_abs_sum"] for r in rows], dtype=np.float64),
        )
        # independent recomputation from exported rows
        z = np.load(ev_path, allow_pickle=False)
        std = data.train_std()
        d_mse = z["disp_sq_sum"] / z["n_nodes"][:, None]
        f_mse = z["force_sq_sum"] / z["n_beams"][:, None]
        comp_d = float(np.mean(d_mse / (std["y_disp"] ** 2)))
        comp_f = float(np.mean(f_mse / (std["y_force"] ** 2)))
        rec = 0.5 * (comp_d + comp_f)
        if abs(rec - float(res["selection_metric"])) > 1e-9:
            raise RuntimeError(f"evidence recompute mismatch {role} seed {seed}")
        evidence[role] = {"path": str(ev_path), "sha256": paths.sha256_file(ev_path),
                          "n_samples": len(rows), "n_graphs_disp": res["metrics"]["disp"]["n_graphs"],
                          "n_graphs_force": res["metrics"]["force"]["n_graphs"],
                          "recomputed_selection": rec}
    total = float(np.mean([per_slice[r]["selection_metric"] for r in paths.VAL_ROLES])) \
        if set(per_slice) == set(paths.VAL_ROLES) else \
        float(np.mean([per_slice[r]["selection_metric"] for r in per_slice]))
    return {
        "instance": binding, "seed": seed,
        "per_slice_selection": {r: float(per_slice[r]["selection_metric"]) for r in per_slice},
        "per_slice_metrics": {r: per_slice[r]["metrics"] for r in per_slice},
        "three_slice_total": total,
        "evidence": evidence,
        "elapsed_sec": time.time() - t0,
    }


def build_roles(data, val_rehearsal: bool, dataset_factory=None,
                max_samples=None):
    if val_rehearsal:
        base = data.val_slices()
        return {r: data_mod.RoleData(r, base[r].dataset) for r in paths.VAL_ROLES}
    factory = dataset_factory or (lambda root, topo, role: V3Dataset(root, "T3", [role],
                                                                      allow_benchmark=True))
    roles = {}
    for role in paths.BENCHMARK_ROLES:
        ds = factory(paths.PROCESSED, "T3", role)
        if len(ds) != paths.BENCHMARK_COUNTS[role]:
            raise RuntimeError(f"benchmark {role} count {len(ds)} != {paths.BENCHMARK_COUNTS[role]}")
        roles[role] = data_mod.RoleData(role, ds)
    return roles


def run_rehearsal_instances(out: Path, model: str, cid: str, data, roles,
                            entries, master, device, max_samples: int,
                            selection_sha: str | None = None):
    """Explicit rehearsal path for smoke/fixture artifacts; never formal."""
    out = Path(out)
    if out.exists():
        raise RuntimeError(f"refusing to overwrite: {out}")
    evidence_dir = out.parent / (out.stem + "_evidence")
    instances = []
    for d, man in entries:
        ident = man.get("identity", {})
        if ident.get("mode") == "formal":
            raise RuntimeError("rehearsal accepts only smoke/fixture identities")
        seed = int(ident.get("seed", -1))
        instances.append(_eval_one_instance(
            data, roles, model, Path(d), man, master, cid, seed,
            device, max_samples, evidence_dir, out.stem))
    totals = [x["three_slice_total"] for x in instances]
    mean = float(np.mean(totals))
    sd = float(np.std(totals, ddof=1)) if len(totals) > 1 else None
    role_keys = list(instances[0]["per_slice_selection"].keys())
    per_slice_mean = {r: float(np.mean([x["per_slice_selection"][r] for x in instances]))
                      for r in role_keys}
    per_slice_sd = {r: (float(np.std([x["per_slice_selection"][r] for x in instances], ddof=1))
                         if len(instances) > 1 else None) for r in role_keys}
    rec = {"schema": "r2-round2-benchmark-eval-v1",
           "mode": "val_rehearsal_fixture", "fixture": True,
           "model": model, "selected_config_id": cid,
           "selection_sha256": selection_sha,
           "device_requested": str(device), "device_actual": str(device) if model == "deeponet" else "cpu",
           "roles": role_keys, "counts": {r: len(b.dataset) for r, b in roles.items()},
           "instances": instances,
           "model_mean_three_slice": mean, "model_sd_three_slice": sd,
           "per_slice_mean": per_slice_mean, "per_slice_sd": per_slice_sd,
           "no_selection_on_test": True,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(out, rec)
    return rec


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
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    sel = paths.read_json(args.selection)
    if sel.get("status") != "FROZEN" or sel.get("model") != args.model:
        raise SystemExit("selection not frozen/for model")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "loader_sha256", "data_spec_sha256"):
        if sel.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
            raise SystemExit(f"selection data identity mismatch {k}")
    if sel.get("code_sha256") != paths.code_identity():
        raise SystemExit("selection code identity changed")
    master = cfg_mod.load_master(args.config)
    cid = sel["selected_config_id"]
    resolved = cfg_mod.resolve(master, args.model, cid)
    if sel.get("selected_config_sha256") != cfg_mod.config_hash(resolved):
        raise SystemExit("selection config hash mismatch")
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    model = args.model
    seeds = (20261117,) if model == "histgb" else (20261117, 20261118, 20261119)
    runs = {}
    for seed in seeds:
        d, man = _find_run(Path(args.runs_root), model, cid, seed)
        if man["identity"].get("config_sha256") != cfg_mod.config_hash(resolved):
            raise SystemExit("run config hash mismatch")
        runs[seed] = (d, man)
    src_dir, src_man = runs[20261117]
    if paths.sha256_file(src_dir / "run_manifest.json") != sel.get("selected_run_manifest_sha256"):
        raise SystemExit("selection source manifest mismatch")
    src_ck = (src_dir / "checkpoints/best.pt" if model == "deeponet"
              else src_dir / "checkpoints/tree_model.pkl")
    if paths.sha256_file(src_ck) != sel.get("selected_checkpoint_sha256"):
        raise SystemExit("selection source checkpoint mismatch")
    roles = build_roles(data, args.val_rehearsal)
    out = Path(args.out)
    evidence_dir = out.parent / (out.stem + "_evidence")
    instances = []
    for seed in seeds:
        d, man = runs[seed]
        inst = _eval_one_instance(
            data, roles, model, d, man, master, cid, seed,
            device, args.max_samples, evidence_dir, out.stem)
        instances.append(inst)
    totals = [x["three_slice_total"] for x in instances]
    mean = float(np.mean(totals))
    sd = float(np.std(totals, ddof=1)) if len(totals) > 1 else None
    role_keys = list(instances[0]["per_slice_selection"].keys())
    per_slice_mean = {r: float(np.mean([x["per_slice_selection"][r] for x in instances]))
                      for r in role_keys}
    per_slice_sd = {r: (float(np.std([x["per_slice_selection"][r] for x in instances], ddof=1))
                         if len(instances) > 1 else None)
                    for r in per_slice_mean}
    rec = {"schema": "r2-round2-benchmark-eval-v1",
           "mode": "val_rehearsal" if args.val_rehearsal else "benchmark",
           "model": model, "selected_config_id": cid,
           "selection_sha256": paths.sha256_file(Path(args.selection)),
           "device_requested": str(device), "device_actual": str(device) if model == "deeponet" else "cpu",
           "roles": list(roles), "counts": {r: len(b.dataset) for r, b in roles.items()},
           "instances": instances,
           "model_mean_three_slice": mean, "model_sd_three_slice": sd,
           "per_slice_mean": per_slice_mean, "per_slice_sd": per_slice_sd,
           "no_selection_on_test": True,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(out, rec)
    print(json.dumps({"mode": rec["mode"], "model": model,
                      "roles": list(roles), "instances": len(instances),
                      "mean": mean, "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
