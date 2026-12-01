#!/usr/bin/env python
"""Portable, resumable T3 final-evaluation entry (v2).

Modes
-----
``val_rehearsal``
    Uses only design_val/load_val/joint_val with a small fixed prefix.  It
    exercises the same checkpoint recovery, three-slice evaluation, NPZ export,
    independent recomputation and summary logic as the final test.  It cannot
    construct test/blocked datasets.

``final_test``
    Requires BOTH ``--execute-final-test`` and a non-empty
    ``--authorization-note``.  It evaluates the frozen manifest once; it does
    not select or alter a model from test results.

The output root is atomically claimed and never overwritten.  A resume is
allowed only with the same manifest, code bundle, data hashes and checkpoint
hashes; completed runs are skipped, failed runs require ``--retry-failed``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha_raw(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def canonical_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, obj: Any) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


class RSSPeak:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self.peak = None
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        try:
            import psutil
            proc = psutil.Process()
            while not self._stop.is_set():
                rss = proc.memory_info().rss / 1024 / 1024
                self.peak = rss if self.peak is None else max(self.peak, rss)
                self._stop.wait(self.interval)
        except Exception:
            pass

    def __enter__(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "remote_jobs/three_topology_fe_v2/manifests/final_eval_t3_36_v2.json")
    ap.add_argument("--mode", choices=["val_rehearsal", "final_test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--rehearsal-per-slice", type=int, default=2)
    ap.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--execute-final-test", action="store_true")
    ap.add_argument("--authorization-note", default="")
    ap.add_argument("--checkpoint-source", choices=["auto", "server", "local"], default="auto")
    ap.add_argument("--project-root", default=os.environ.get("PROJECT_ROOT", str(ROOT)))
    ap.add_argument("--package-root", default=os.environ.get("PACKAGE_ROOT", ""))
    ap.add_argument("--processed-root", default=os.environ.get("PROCESSED_ROOT", ""))
    ap.add_argument("--formal-output-root", default=os.environ.get("THREE_TOPO_FORMAL_OUTPUT_ROOT", ""))
    return ap.parse_args()


def guard(args: argparse.Namespace) -> Optional[int]:
    if args.mode != "final_test":
        return None
    if not args.execute_final_test or not args.authorization_note.strip():
        print("REFUSED: final_test requires --execute-final-test and a non-empty --authorization-note.")
        print("Use --mode val_rehearsal for the val-only dry run; no test/blocked data is read there.")
        return 2
    return None


def resolve_roots(args: argparse.Namespace, manifest: Dict[str, Any]) -> Dict[str, Path]:
    def pick(value: str, key: str) -> Path:
        return Path(value).resolve() if value else Path(
            manifest["roots_contract"][key]["default_local"]).resolve()
    return {
        "project_root": Path(args.project_root).resolve(),
        "package_root": pick(args.package_root, "package_root"),
        "processed_root": pick(args.processed_root, "processed_root"),
        "formal_output_root": pick(args.formal_output_root, "formal_output_root"),
    }


def resolve_file(root: Path, rel: str) -> Path:
    return (root / Path(rel.replace("\\", "/"))).resolve()


def file_digest(path: Path, mode: str) -> str:
    if mode == "raw_bytes":
        return sha_raw(path)
    if mode == "sha256_lf":
        return sha_lf(path)
    raise ValueError(f"unknown hash_mode: {mode!r}")


def verify_frozen_inputs(manifest: Dict[str, Any], roots: Dict[str, Path],
                         project_root: Path) -> None:
    stored = manifest.get("manifest_sha256")
    calc = canonical_hash({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    if stored != calc:
        raise RuntimeError(f"manifest hash mismatch: stored={stored} calc={calc}")
    for key, rec in manifest["data_contract"]["files"].items():
        p = resolve_file(roots[rec["root"]], rec["relpath"])
        if not p.is_file():
            raise RuntimeError(f"frozen data file missing: {key}: {p}")
        mode = rec.get("hash_mode")
        try:
            digest = file_digest(p, mode)
        except ValueError as exc:
            raise RuntimeError(f"frozen data hash_mode rejected: {key}: {exc}") from exc
        if digest != rec.get("sha256"):
            raise RuntimeError(f"frozen data hash mismatch: {key}: mode={mode}: {p}")
    bundle = manifest["code_bundle"]
    if bundle.get("hash_mode") != "sha256_lf":
        raise RuntimeError(f"code bundle hash_mode rejected: {bundle.get('hash_mode')!r}")
    for rec in bundle["files"]:
        p = resolve_file(project_root, rec["relpath"])
        mode = rec.get("hash_mode")
        if mode != "sha256_lf":
            raise RuntimeError(f"frozen code hash_mode rejected: {rec['relpath']}: {mode!r}")
        if not p.is_file() or sha_lf(p) != rec.get("sha256_lf"):
            raise RuntimeError(f"frozen code hash mismatch: {rec['relpath']}")
    got = hashlib.sha256("".join(
        f"{r['relpath']}\0{r['sha256_lf']}\n" for r in bundle["files"]).encode()).hexdigest()
    if got != bundle["sha256_lf"]:
        raise RuntimeError("code bundle hash mismatch")


def claim_output(path: Path, manifest: Dict[str, Any], contract: Dict[str, Any],
                 resume: bool) -> Path:
    contract_path = path / "run_contract.json"
    if path.exists():
        if not resume:
            raise RuntimeError(f"output root already exists; refusing to overwrite: {path}")
        if not contract_path.is_file():
            raise RuntimeError(f"resume refused: missing {contract_path}")
        old = json.loads(contract_path.read_text(encoding="utf-8"))
        if old.get("contract") != contract:
            raise RuntimeError("resume refused: manifest/code/data/checkpoint contract differs")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir(parents=False, exist_ok=False)
    write_json(contract_path, {"schema": "fe-v2-t3-final-eval-contract-v1",
                               "created_utc": datetime.now(timezone.utc).isoformat(),
                               "contract": contract})
    return path


def check_checkpoint(ck: Dict[str, Any], run: Dict[str, Any], manifest: Dict[str, Any]) -> None:
    ident = ck.get("identity", {})
    core = run.get("identity_core", {})
    checks = {
        "model_name": ident.get("model_name") == run["model"],
        "seed": int(ident.get("seed", -1)) == int(run["seed"]),
        "topology": ident.get("fold_id") == manifest["topology"],
        "protocol": ident.get("protocol_sha256") == core.get("protocol_sha256"),
        "stats": ident.get("stats_sha256") == core.get("stats_sha256"),
        "samples": ident.get("samples_jsonl_sha256") == core.get("samples_jsonl_sha256"),
        "ledger": ident.get("role_ledger_sha256") == core.get("role_ledger_sha256"),
        "split": ident.get("split_manifest_sha256") == core.get("split_manifest_sha256"),
        "schema": ident.get("feature_schema_sha256") == core.get("feature_schema_sha256"),
        "config": ident.get("model_config_sha256") == core.get("model_config_sha256"),
    }
    if "q_mode" in core:
        checks["q_mode"] = ident.get("q_mode") == core.get("q_mode")
    if "membership_mode" in core:
        checks["membership_mode"] = ident.get("membership_mode") == core.get("membership_mode")
    if not all(checks.values()):
        raise RuntimeError("identity check failed: " + ",".join(
            k for k, v in checks.items() if not v))


def preflight_all_checkpoints(manifest: Dict[str, Any], cp_root: Path,
                              cp_key: str) -> None:
    """Load every frozen checkpoint before any dataset is constructed."""
    import torch
    from src.train.three_topology_v2 import registry
    for i, run in enumerate(manifest["runs"], 1):
        ckpt = resolve_file(cp_root, run[cp_key])
        if not ckpt.is_file():
            raise RuntimeError(f"checkpoint missing: {run['label']}/{run['seed']}: {ckpt}")
        if sha_raw(ckpt) != run["checkpoint_sha256"]:
            raise RuntimeError(f"checkpoint sha256 mismatch: {run['label']}/{run['seed']}")
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        check_checkpoint(ck, run, manifest)
        cfg = (ck.get("config", {}).get("models", {}) or {}).get(run["model"])
        if not isinstance(cfg, dict):
            raise RuntimeError(f"model config missing: {run['label']}/{run['seed']}")
        model = registry.build_gradient_model(run["model"], cfg)
        model.load_state_dict(ck["model_state"])
        del model
        print(f"[preflight {i:02d}/{len(manifest['runs'])}] {run['label']}/{run['seed']} OK",
              flush=True)


def slice_selection_from_metrics(sm: Dict[str, Any]) -> float:
    vals = []
    for task in ("disp", "force"):
        comps = sm[task]["components"]
        vals.extend(float(c["graph_equal_norm_mse"]) for c in comps)
    if len(vals) != 18:
        raise RuntimeError(f"expected 18 components, got {len(vals)}")
    if not all(v == v and abs(v) != float("inf") for v in vals):
        raise RuntimeError("non-finite component metric")
    return 0.5 * (sum(float(c["graph_equal_norm_mse"]) for c in sm["disp"]["components"]) / 6.0
                  + sum(float(c["graph_equal_norm_mse"]) for c in sm["force"]["components"]) / 12.0)


def recompute_npz(npz_path: Path, ds, stats: Dict[str, Any]) -> Dict[str, Any]:
    import numpy as np
    from src.data.three_topology_v2 import stats as stats_mod
    with np.load(npz_path, allow_pickle=False) as z:
        ids = [str(x) for x in z["sample_id"].tolist()]
        node_ptr = z["node_ptr"]; beam_ptr = z["beam_ptr"]
        pred_disp = z["pred_disp"]; pred_force = z["pred_force"]
    if ids != list(ds.sample_ids):
        raise RuntimeError("prediction sample order differs from dataset order")
    if pred_disp.shape[1] != 6 or pred_force.shape[1] != 12:
        raise RuntimeError("prediction component shape is not 6/12")
    std_d = np.asarray([float(c["effective_std"]) for c in stats["columns"]["y_disp"]])
    std_f = np.asarray([float(c["effective_std"]) for c in stats["columns"]["y_force"]])
    gd = []; gf = []
    for i in range(len(ids)):
        data = ds[i]
        td = stats_mod.inverse_transform_disp(data["mesh_node"].y_disp, stats).cpu().numpy()
        tf = stats_mod.inverse_transform_force(data["beam_element"].y_force, stats).cpu().numpy()
        pd = pred_disp[node_ptr[i]:node_ptr[i + 1]]
        pf = pred_force[beam_ptr[i]:beam_ptr[i + 1]]
        if pd.shape != td.shape or pf.shape != tf.shape:
            raise RuntimeError(f"entity count/shape mismatch at sample {i}")
        gd.append(((pd - td) ** 2).mean(axis=0) / (std_d ** 2))
        gf.append(((pf - tf) ** 2).mean(axis=0) / (std_f ** 2))
    gd = np.stack(gd); gf = np.stack(gf)
    disp_mean = gd.mean(axis=0); force_mean = gf.mean(axis=0)
    return {
        "selection": float(0.5 * (disp_mean.mean() + force_mean.mean())),
        "disp": disp_mean.tolist(),
        "force": force_mean.tolist(),
        "n_samples": len(ids),
    }


def main() -> int:
    args = parse_args()
    g = guard(args)
    if g is not None:
        return g

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    roots = resolve_roots(args, manifest)
    project = roots["project_root"]
    # Set roots before importing src.data.three_topology_fe_v2.paths; that
    # module snapshots the environment at import time.
    os.environ["THREE_TOPO_PACKAGE_ROOT"] = str(roots["package_root"])
    os.environ["THREE_TOPO_PROCESSED_ROOT"] = str(roots["processed_root"])
    verify_frozen_inputs(manifest, roots, project)

    import numpy as np
    import torch
    from src.data.three_topology_fe_v2.index import load_index
    from src.data.three_topology_fe_v2 import protocol
    from src.data.three_topology_fe_v2.dataset import FeV2Dataset
    from src.data.three_topology_fe_v2.evaluation import MultiSliceEvaluator
    from src.data.three_topology_fe_v2.predictions import write_predictions_npz
    from src.data.three_topology_fe_v2.shared_cache import SharedCache
    from src.data.three_topology_fe_v2 import stats as stats_mod
    from src.train.three_topology_v2 import engine, registry

    source = args.checkpoint_source
    if source == "auto":
        first = manifest["runs"][0]
        source = "server" if (roots["formal_output_root"] / first["checkpoint_relpath"]).is_file() \
            else "local"
    cp_root = roots["formal_output_root"] if source == "server" else project
    cp_key = "checkpoint_relpath" if source == "server" else "local_checkpoint_relpath"

    contract = {
        "mode": args.mode,
        "manifest_sha256": manifest["manifest_sha256"],
        "code_bundle_sha256": manifest["code_bundle"]["sha256_lf"],
        "data_sha256": {k: v["sha256"] for k, v in manifest["data_contract"]["files"].items()},
        "checkpoint_sha256": {f"{r['label']}/{r['seed']}": r["checkpoint_sha256"]
                              for r in manifest["runs"]},
        "expected_runs": manifest["expected_runs"],
        "checkpoint_source": source,
    }
    # Claim first so a duplicate invocation is refused before any checkpoint
    # load.  Model recovery must still finish before any dataset is constructed.
    out = claim_output(args.out.resolve(), manifest, contract, args.resume)
    history = out / "history.jsonl"
    try:
        preflight_all_checkpoints(manifest, cp_root, cp_key)
    except Exception as exc:  # noqa: BLE001
        write_json(out / "status.json", {
            "schema": "fe-v2-t3-final-eval-status-v1",
            "state": "failed_before_data",
            "mode": args.mode,
            "expected_runs": manifest["expected_runs"],
            "done_runs": 0,
            "failed_runs": ["preflight"],
            "missing_runs": [],
            "error": f"{type(exc).__name__}: {exc}",
            "test_data_read": False,
            "test_used_for_model_selection": False,
        })
        raise

    idx = load_index(verify_index_hash=True)
    prot = json.loads(Path(manifest["data_contract"]["files"]["protocol"] and
                           resolve_file(roots[manifest["data_contract"]["files"]["protocol"]["root"]],
                                        manifest["data_contract"]["files"]["protocol"]["relpath"])
                           ).read_text(encoding="utf-8"))
    st = stats_mod.load_stats(resolve_file(
        roots[manifest["data_contract"]["files"]["stats"]["root"]],
        manifest["data_contract"]["files"]["stats"]["relpath"]))
    shared = SharedCache(idx, manifest["topology"], verify=True)

    if args.mode == "val_rehearsal":
        slices = {}
        for name, pname in (("design_val", "A"), ("load_val", "B"), ("joint_val", "C")):
            ids = protocol.ids_for(idx, prot, manifest["topology"], pname, "val")
            ids = sorted(ids)[:int(args.rehearsal_per_slice)]
            if len(ids) != int(args.rehearsal_per_slice):
                raise RuntimeError(f"{name}: insufficient val samples")
            slices[name] = FeV2Dataset(idx, ids, st, dtype=torch.float32,
                                       normalize=True, use_shared=True,
                                       shared=shared, topology=manifest["topology"])
        expected_slice_names = ["design_val", "load_val", "joint_val"]
        evaluation_set = "VAL_REHEARSAL"
    else:
        slices = {}
        for name, rec in manifest["test_slices"]["slices"].items():
            ids = protocol.ids_for(idx, prot, manifest["topology"], rec["protocol_name"], "test")
            if len(ids) != rec["n_samples"]:
                raise RuntimeError(f"{name}: {len(ids)} != {rec['n_samples']}")
            if hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest() != rec["sample_ids_sha256"]:
                raise RuntimeError(f"{name}: test ID hash mismatch")
            slices[name] = FeV2Dataset(idx, ids, st, dtype=torch.float32,
                                       normalize=True, use_shared=True,
                                       shared=shared, topology=manifest["topology"])
        expected_slice_names = ["design_test", "load_test", "joint_test"]
        evaluation_set = "FINAL_TEST"

    evaluator = MultiSliceEvaluator(list(slices.items()), st, max_batches=None,
                                    predictions_format="npz")
    device = engine.resolve_device(args.device)
    write_json(out / "status.json", {
        "schema": "fe-v2-t3-final-eval-status-v1",
        "state": "running", "mode": args.mode, "evaluation_set": evaluation_set,
        "manifest_sha256": manifest["manifest_sha256"],
        "checkpoint_source": source, "started_utc": datetime.now(timezone.utc).isoformat(),
        "expected_runs": manifest["expected_runs"],
    })

    run_rows = []
    component_rows = []
    slice_rows = []
    failures = []

    for i, run in enumerate(manifest["runs"], 1):
        key = f"{i:02d}_{run['label']}_s{run['seed']}"
        rd = out / "runs" / key
        state_path = rd / "state.json"
        if rd.exists() and state_path.is_file():
            old = json.loads(state_path.read_text(encoding="utf-8"))
            if old.get("state") == "done":
                req = [rd / "metrics.json", rd / "components.csv"]
                if args.save_predictions:
                    req += [rd / f"predictions_{s}.npz" for s in expected_slice_names]
                if all(p.is_file() for p in req):
                    append_jsonl(history, {"time": datetime.now(timezone.utc).isoformat(),
                                           "run": key, "event": "skip_done"})
                    row = old.get("row", {})
                    run_rows.append(row)
                    with (rd / "components.csv").open("r", encoding="utf-8", newline="") as fh:
                        component_rows.extend(list(csv.DictReader(fh)))
                    metrics = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
                    for s in expected_slice_names:
                        slice_rows.append({
                            "run": key, "label": run["label"], "model": run["model"],
                            "seed": run["seed"], "role": run["role"], "slice": s,
                            "selection_metric": metrics["slice_selection"].get(s),
                            "n_samples": len(slices[s]), "component_count": 18,
                            "recompute_ok": bool(metrics.get("slice_recompute", {}).get(s, {}).get("selection") is not None),
                        })
                    continue
                failures.append({"run": key, "error": "done state but required outputs missing"})
                continue
            if old.get("state") in ("failed", "running"):
                if not args.retry_failed:
                    failures.append({"run": key, "error": f"previous state={old.get('state')}; use --retry-failed"})
                    continue
                append_jsonl(history, {"time": datetime.now(timezone.utc).isoformat(),
                                       "run": key, "event": "retry",
                                       "previous": old.get("state")})
        rd.mkdir(parents=True, exist_ok=True)
        write_json(state_path, {"state": "running", "started_utc": datetime.now(timezone.utc).isoformat()})

        ckpt = resolve_file(cp_root, run[cp_key])
        try:
            if sha_raw(ckpt) != run["checkpoint_sha256"]:
                raise RuntimeError("checkpoint sha256 mismatch")
            t0 = time.perf_counter()
            ck = torch.load(ckpt, map_location="cpu", weights_only=False)
            check_checkpoint(ck, run, manifest)
            model_cfg = (ck.get("config", {}).get("models", {}) or {}).get(run["model"])
            if not isinstance(model_cfg, dict):
                raise RuntimeError("model config missing in checkpoint")
            model = registry.build_gradient_model(run["model"], model_cfg)
            model.load_state_dict(ck["model_state"])
            model.to(device)
            model.eval()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            load_sec = time.perf_counter() - t0

            with RSSPeak() as rss:
                t1 = time.perf_counter()
                ev = evaluator(model, int(args.batch_size), device,
                               collect_predictions=bool(args.save_predictions), timing=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                eval_sec = time.perf_counter() - t1
                peak_gpu = (torch.cuda.max_memory_allocated(device) / 1024 / 1024
                            if device.type == "cuda" else None)
            comp_rows_this = []
            recomputed = {}
            export_sec = 0.0
            recompute_sec = 0.0
            for s in expected_slice_names:
                sm = ev["slice_metrics"].get(s)
                if not sm:
                    raise RuntimeError(f"missing slice metrics: {s}")
                dcomps = sm["disp"]["components"]; fcomps = sm["force"]["components"]
                if len(dcomps) != 6 or len(fcomps) != 12:
                    raise RuntimeError(f"{s}: expected 6+12 components, got {len(dcomps)}+{len(fcomps)}")
                for task, comps in (("disp", dcomps), ("force", fcomps)):
                    for c in comps:
                        comp_rows_this.append({
                            "run": key, "label": run["label"], "model": run["model"],
                            "seed": run["seed"], "slice": s, "task": task,
                            "component": c["component"], "unit": c["unit"],
                            "mae": c["mae"], "rmse": c["rmse"],
                            "norm_mae_by_train_std": c["norm_mae_by_train_std"],
                            "graph_equal_norm_mse": c["graph_equal_norm_mse"],
                        })
                calc_slice = slice_selection_from_metrics(sm)
                if abs(calc_slice - float(ev["slice_selection"][s])) > 1e-10:
                    raise RuntimeError(f"{s}: component selection mismatch")
                if args.save_predictions:
                    npz = rd / f"predictions_{s}.npz"
                    per_slice = evaluator.last_per_slice[s]["exported"]
                    t_export0 = time.perf_counter()
                    meta = write_predictions_npz(
                        npz, per_slice,
                        checkpoint_source=f"{evaluation_set}:{run['checkpoint_sha256']}",
                        slice_name=s)
                    meta["mode"] = evaluation_set
                    meta["sample_ids_sha256"] = hashlib.sha256(
                        "\n".join(sorted(map(str, [r["sample_id"] for r in per_slice]))).encode()).hexdigest()
                    meta["checkpoint_sha256"] = run["checkpoint_sha256"]
                    meta["n_components"] = 18
                    meta["entity_order"] = "mesh_node then beam_element per sample"
                    npz.with_suffix(".meta.json").write_text(
                        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                    export_sec += time.perf_counter() - t_export0
                    t_rec0 = time.perf_counter()
                    rec = recompute_npz(npz, slices[s], st)
                    recompute_sec += time.perf_counter() - t_rec0
                    if abs(rec["selection"] - float(ev["slice_selection"][s])) > 1e-10:
                        raise RuntimeError(f"{s}: NPZ recomputation mismatch")
                    for task, arr, comps in (("disp", rec["disp"], dcomps),
                                             ("force", rec["force"], fcomps)):
                        for cval, c in zip(arr, comps):
                            if abs(float(cval) - float(c["graph_equal_norm_mse"])) > 1e-12:
                                raise RuntimeError(f"{s}/{task}/{c['component']}: component mismatch")
                    recomputed[s] = {"selection": rec["selection"], "n_samples": rec["n_samples"]}
                else:
                    recomputed[s] = {"selection": None, "n_samples": len(slices[s])}
                slice_rows.append({
                    "run": key, "label": run["label"], "model": run["model"],
                    "seed": run["seed"], "role": run["role"], "slice": s,
                    "selection_metric": ev["slice_selection"][s],
                    "n_samples": len(slices[s]),
                    "component_count": 18,
                    "recompute_ok": bool(recomputed[s]["selection"] is not None),
                })
            total_calc = sum(float(ev["slice_selection"][s]) for s in expected_slice_names) / 3.0
            if abs(total_calc - float(ev["selection_metric"])) > 1e-10:
                raise RuntimeError("three-slice equal-mean selection mismatch")
            metrics = {
                "schema": "fe-v2-t3-final-eval-run-v2",
                "mode": args.mode, "evaluation_set": evaluation_set,
                "run": key, "label": run["label"], "model": run["model"],
                "seed": run["seed"], "role": run["role"],
                "checkpoint": str(ckpt), "checkpoint_sha256": run["checkpoint_sha256"],
                "params": run.get("params"),
                "selection_metric": ev["selection_metric"],
                "slice_selection": ev["slice_selection"],
                "slice_recompute": recomputed,
                "component_count": 18,
                "cost": {
                    "load_sec": load_sec,
                    "eval_e2e_sec": eval_sec,
                    "forward_sec": (ev.get("timing") or {}).get("forward_sec"),
                    "data_sec": (ev.get("timing") or {}).get("data_sec"),
                    "export_sec": export_sec,
                    "recompute_sec": recompute_sec,
                    "peak_rss_eval_mb": rss.peak,
                    "peak_gpu_eval_mb": peak_gpu,
                },
            }
            write_json(rd / "metrics.json", metrics)
            with (rd / "components.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(comp_rows_this[0]))
                w.writeheader(); w.writerows(comp_rows_this)
            component_rows.extend(comp_rows_this)
            row = {"run": key, "label": run["label"], "model": run["model"],
                   "seed": run["seed"], "role": run["role"], "state": "done",
                   "selection_metric": ev["selection_metric"],
                   "design": ev["slice_selection"].get(expected_slice_names[0]),
                   "load": ev["slice_selection"].get(expected_slice_names[1]),
                   "joint": ev["slice_selection"].get(expected_slice_names[2]),
                   "load_sec": load_sec, "eval_e2e_sec": eval_sec,
                   "forward_sec": metrics["cost"]["forward_sec"],
                   "data_sec": metrics["cost"]["data_sec"],
                   "peak_rss_eval_mb": rss.peak, "peak_gpu_eval_mb": peak_gpu}
            run_rows.append(row)
            write_json(state_path, {"state": "done", "completed_utc": datetime.now(timezone.utc).isoformat(),
                                    "row": row})
            print(f"[{i:02d}/{len(manifest['runs'])}] {run['label']} seed={run['seed']} "
                  f"selection={ev['selection_metric']:.6f} e2e={eval_sec:.1f}s", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            err = {"state": "failed", "failed_utc": datetime.now(timezone.utc).isoformat(),
                   "error": f"{type(exc).__name__}: {exc}",
                   "traceback": traceback.format_exc()}
            write_json(state_path, err)
            append_jsonl(history, {"time": datetime.now(timezone.utc).isoformat(),
                                   "run": key, "event": "failed", "error": err["error"]})
            failures.append({"run": key, "error": err["error"]})
            print(f"[{i:02d}/{len(manifest['runs'])}] FAILED {run['label']}/{run['seed']}: {err['error']}",
                  flush=True)

    # Summary is descriptive only; no model ranking/selection.
    def write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader(); w.writerows(rows)

    write_csv(out / "runs.csv", run_rows, [
        "run", "label", "model", "seed", "role", "state", "selection_metric",
        "design", "load", "joint", "load_sec", "eval_e2e_sec", "forward_sec",
        "data_sec", "peak_rss_eval_mb", "peak_gpu_eval_mb"])
    write_csv(out / "slices.csv", slice_rows, [
        "run", "label", "model", "seed", "role", "slice", "selection_metric",
        "n_samples", "component_count", "recompute_ok"])
    if component_rows:
        write_csv(out / "components.csv", component_rows, list(component_rows[0]))

    # Descriptive seed summary; not a model-selection/ranking table.
    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for r in run_rows:
        if r.get("state") == "done":
            by_label.setdefault(r["label"], []).append(r)
    summary_rows = []
    for label, rs in by_label.items():
        def mean(key):
            vals = [float(x[key]) for x in rs if x.get(key) is not None]
            return sum(vals) / len(vals) if vals else None
        def sd(key):
            vals = [float(x[key]) for x in rs if x.get(key) is not None]
            if len(vals) < 2:
                return None
            m = sum(vals) / len(vals)
            return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        summary_rows.append({
            "label": label, "model": rs[0]["model"], "role": rs[0]["role"],
            "n_seeds_done": len(rs),
            "selection_mean": mean("selection_metric"), "selection_sd": sd("selection_metric"),
            "design_mean": mean("design"), "design_sd": sd("design"),
            "load_mean": mean("load"), "load_sd": sd("load"),
            "joint_mean": mean("joint"), "joint_sd": sd("joint"),
        })
    write_csv(out / "summary.csv", summary_rows, [
        "label", "model", "role", "n_seeds_done", "selection_mean", "selection_sd",
        "design_mean", "design_sd", "load_mean", "load_sd", "joint_mean", "joint_sd"])

    done_keys = {r["run"] for r in run_rows}
    expected = int(manifest["expected_runs"])
    failed_runs = [f["run"] for f in failures]
    missing = [f"{i:02d}_{r['label']}_s{r['seed']}" for i, r in enumerate(manifest["runs"], 1)
               if f"{i:02d}_{r['label']}_s{r['seed']}" not in done_keys
               and f"{i:02d}_{r['label']}_s{r['seed']}" not in failed_runs]
    overall = len(done_keys) == expected and not failures and not missing
    status = {
        "schema": "fe-v2-t3-final-eval-status-v1",
        "state": "complete" if overall else "incomplete",
        "mode": args.mode, "evaluation_set": evaluation_set,
        "manifest_sha256": manifest["manifest_sha256"],
        "code_bundle_sha256": manifest["code_bundle"]["sha256_lf"],
        "checkpoint_source": source,
        "expected_runs": expected, "done_runs": len(done_keys),
        "failed_runs": failed_runs, "missing_runs": missing,
        "test_used_for_model_selection": False,
        "test_data_read": args.mode == "final_test",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(out / "status.json", status)
    if args.mode == "final_test":
        write_json(out / "authorization.json", {
            "authorization_note": args.authorization_note,
            "executed_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": manifest["manifest_sha256"],
            "eval_code_sha256_lf": sha_lf(Path(__file__)),
            "test_used_for_model_selection": False,
        })
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
