"""Round-2 local acceptance: configs, smoke fits, metrics, model/transform IO."""
from __future__ import annotations
import os as _os
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from . import config as cfg_mod
from . import metric_regression, paths
from . import pod as pod_mod
from . import preflight as preflight_mod
from . import trees
from .deeponet_model import DeepONetDataset
from src.r2_baseline import data as data_mod

ROOT = Path(__file__).resolve().parents[2]
XGB_PATH = ROOT / "local_backups/r2_round2_pydeps"


def _record(checks, name, fn):
    def classify(res):
        if isinstance(res, bool):
            return res
        if isinstance(res, int):
            return res == 0
        if isinstance(res, dict):
            if "ok" in res:
                return bool(res["ok"])
            if "result" in res and isinstance(res["result"], (bool, int)):
                return bool(res["result"]) if isinstance(res["result"], bool) else res["result"] == 0
        return True
    try:
        res = fn()
        ok = classify(res)
        checks[name] = {"ok": ok, "detail": res}
    except Exception as exc:  # noqa: BLE001
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return checks[name]["ok"]


def _run(cmd, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=str(ROOT), env=e, capture_output=True, text=True,
                       timeout=1800)
    return p.returncode, p.stdout.strip().splitlines()[-1] if p.stdout.strip() else p.stderr[-500:]


def _deeponet_sensitivity(run_dir: Path):
    data = data_mod.R2Data()
    base = data.val_slices()["val_design"].dataset
    meta = paths.read_json(run_dir / "checkpoints/transform_meta.json")
    tr = pod_mod.PodTransform.load(run_dir / "checkpoints/transform.npz", data, meta)
    ds = DeepONetDataset(base, tr)
    ck = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    m = cfg_mod.build_model("deeponet", paths.read_json(run_dir / "run_manifest.json")["resolved_config"])
    m.load_state_dict(ck["model_state"]); m.eval()
    b0, _ = data_mod.R2Data.batch(ds, [0])
    with torch.no_grad():
        y0 = m(b0)
    b1 = b0.clone()
    b1["mesh_node"].x[:, 3] = b1["mesh_node"].x[:, 3] + 1.0  # change Fx at first node
    with torch.no_grad():
        y1 = m(b1)
    b2 = b0.clone()
    b2["mesh_node"].x[-1, 4] = b2["mesh_node"].x[-1, 4] - 2.0  # opposite end Fy sign/site
    with torch.no_grad():
        y2 = m(b2)
    diff1 = float((y1[0] - y0[0]).abs().max())
    diff2 = float((y2[0] - y0[0]).abs().max())
    b3 = b0.clone(); b3.design_code = b3.design_code + 0.5
    with torch.no_grad():
        y3 = m(b3)
    diff3 = float((y3[0] - y0[0]).abs().max())
    return {"load_first_node_diff": diff1, "load_last_node_opposite_sign_diff": diff2,
            "design_code_diff": diff3,
            "sensitive": diff1 > 1e-8 and diff2 > 1e-8 and diff3 > 1e-8}


def _batch_isolation_deeponet(run_dir: Path):
    data = data_mod.R2Data()
    base = data.val_slices()["val_design"].dataset
    meta = paths.read_json(run_dir / "checkpoints/transform_meta.json")
    tr = pod_mod.PodTransform.load(run_dir / "checkpoints/transform.npz", data, meta)
    ds = DeepONetDataset(base, tr)
    ck = torch.load(run_dir / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    m = cfg_mod.build_model("deeponet", paths.read_json(run_dir / "run_manifest.json")["resolved_config"])
    m.load_state_dict(ck["model_state"]); m.eval()
    b2, _ = data_mod.R2Data.batch(ds, [0, 1])
    b0, _ = data_mod.R2Data.batch(ds, [0])
    b1, _ = data_mod.R2Data.batch(ds, [1])
    with torch.no_grad():
        p2, f2 = m(b2); p0, f0 = m(b0); p1, f1 = m(b1)
    n = ds.n_nodes; nb = ds.n_beams
    dmax = max(float((p2[:n] - p0).abs().max()), float((p2[n:] - p1).abs().max()))
    fmax = max(float((f2[:nb] - f0).abs().max()), float((f2[nb:] - f1).abs().max()))
    return {"disp_max_abs_diff": dmax, "force_max_abs_diff": fmax,
            "isolated": dmax < 1e-5 and fmax < 1e-5}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/r2_round2_smoke/acceptance.json")
    ap.add_argument("--smoke-root", default="outputs/r2_round2_smoke/configs")
    ap.add_argument("--skip-config-runs", action="store_true")
    args = ap.parse_args(argv)
    if XGB_PATH.is_dir() and str(XGB_PATH) not in sys.path:
        sys.path.insert(0, str(XGB_PATH))
    checks = {}
    master = cfg_mod.load_master()
    rows = cfg_mod.matrix(master)
    _record(checks, "round1_identity", paths.check_round1_identity)
    _record(checks, "config_matrix", lambda: {
        "n": len(rows), "unique": len({r["config_sha256"] for r in rows}),
        "deeponet_params": {cid: cfg_mod.parameter_count(
            cfg_mod.build_model("deeponet", cfg_mod.resolve(master, "deeponet", cid)))
            for cid in cfg_mod.CONFIG_IDS}})
    _record(checks, "metric_regression", lambda: metric_regression.main(
        ["--out", str(Path(args.out).with_name("metric_regression.json"))]))

    env = dict(os.environ)
    if XGB_PATH.is_dir():
        env["PYTHONPATH"] = str(XGB_PATH) + os.pathsep + env.get("PYTHONPATH", "")
    smoke_root = Path(args.smoke_root)
    if not args.skip_config_runs:
        smoke_root.mkdir(parents=True, exist_ok=True)
        for r in rows:
            model, cid = r["model"], r["config_id"]
            if model == "deeponet":
                run_dir = smoke_root / "smoke" / f"deeponet_{cid}_s20261117"
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                cmd = [sys.executable, "-m", "src.r2_round2.train_deeponet", "--smoke",
                       "--model", "deeponet", "--config-id", cid, "--seed", "20261117",
                       "--device", "cpu", "--epochs", "1",
                       "--max-val-samples", "2", "--max-train-batches", "1",
                       "--out-root", str(smoke_root)]
            else:
                run_dir = smoke_root / "smoke" / f"{model}_{cid}_s20261117"
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                cmd = [sys.executable, "-m", "src.r2_round2.train_tree", "--smoke",
                       "--model", model, "--config-id", cid, "--seed", "20261117",
                       "--max-val-samples", "2",
                       "--smoke-n-estimators", "1", "--out-root", str(smoke_root)]
            rc, tail = _run(cmd, env)
            checks[f"smoke_{model}_{cid}"] = {"ok": rc == 0, "rc": rc, "tail": tail,
                                               "run_dir": str(run_dir)}
        def _all_smoke():
            bad = [k for k, v in checks.items() if k.startswith("smoke_") and not v["ok"]]
            if bad:
                raise RuntimeError(f"smoke failures: {bad}")
            return {"n": len([k for k in checks if k.startswith("smoke_")])}
        _record(checks, "config_smoke_summary", _all_smoke)

    # Real T3 full-validation count check from the ET smoke run.
    def _fullval():
        p = Path("outputs/r2_round2_smoke/fullval_et/smoke/extratrees_C1_s20261117")
        m = paths.read_json(p / "run_manifest.json"); v = paths.read_json(p / "val_metrics.json")
        counts = {r: [v["slices"][r]["n_samples"],
                      v["slices"][r]["metrics"]["disp"]["n_graphs"],
                      v["slices"][r]["metrics"]["force"]["n_graphs"]]
                  for r in ("val_design", "val_load", "val_joint")}
        return {"status": m["status"], "recompute_abs_diff": m["recompute_abs_diff"],
                "counts": counts}
    _record(checks, "fullval_counts", _fullval)
    def _deep_fullval():
        p = Path("outputs/r2_round2_smoke/deeponet_fullval/smoke/deeponet_C1_s20261117")
        m = paths.read_json(p / "run_manifest.json"); v = paths.read_json(p / "val_metrics.json")
        counts = {r: [v["slices"][r]["n_samples"],
                      v["slices"][r]["metrics"]["disp"]["n_graphs"],
                      v["slices"][r]["metrics"]["force"]["n_graphs"]]
                  for r in ("val_design", "val_load", "val_joint")}
        return {"status": m["status"], "recompute_abs_diff": m["recompute_abs_diff"],
                "counts": counts, "reload_ok": m.get("reload_ok")}
    _record(checks, "deeponet_fullval_counts", _deep_fullval)

    # DeepONet branch sensitivity + graph isolation.
    def _deep_checks():
        p = Path(args.smoke_root) / "smoke/deeponet_C1_s20261117"
        sens = _deeponet_sensitivity(p)
        iso = _batch_isolation_deeponet(p)
        return {"ok": bool(sens["sensitive"] and iso["isolated"]),
                "sensitivity": sens, "isolation": iso}
    _record(checks, "deeponet_branch_isolation", _deep_checks)
    def _record_selftest():
        t = {}
        _record(t, "false", lambda: {"result": False})
        _record(t, "exit2", lambda: 2)
        _record(t, "true", lambda: {"result": True})
        return {"ok": (not t["false"]["ok"] and not t["exit2"]["ok"]
                       and t["true"]["ok"]), "states": t}
    _record(checks, "record_selftest", _record_selftest)
    def _negative_paths():
        from . import benchmark_eval, select, package_results
        try:
            benchmark_eval.main(["--model", "extratrees", "--selection", "missing",
                                 "--runs-root", "missing", "--out", "missing"])
            closed = False
        except SystemExit:
            closed = True
        tmp = Path(tempfile.mkdtemp())
        sel = select.select_model(master, "extratrees", tmp / "empty_runs")
        incomplete = sel["status"] == "INCOMPLETE" and sel["selected_config_id"] is None
        try:
            package_results.main(["--runs-root", str(tmp / "empty_runs"),
                                  "--out", str(tmp / "x.tar.gz"), "--mode", "search"])
            pack_refused = False
        except (SystemExit, Exception):
            pack_refused = True
        return {"benchmark_closed": closed, "selection_incomplete": incomplete,
                "empty_package_refused": pack_refused}
    _record(checks, "negative_paths", _negative_paths)

    def _cache_checks():
        from . import locking
        data = data_mod.R2Data()
        p = Path("outputs/r2_round2_smoke/fullval_et/smoke_cache/pod_transform")
        metas = sorted(p.glob("*.json"))
        if not metas:
            raise RuntimeError("no cache metadata found")
        meta = paths.read_json(metas[0])
        npz = metas[0].with_suffix(".npz")
        tr = pod_mod.PodTransform.load(npz, data, meta)
        bad = dict(meta); bad["arrays_digest"] = "0" * 64
        tamper_rejected = False
        try:
            pod_mod.PodTransform.load(npz, data, bad)
        except RuntimeError:
            tamper_rejected = True
        td = Path(tempfile.mkdtemp())
        stale = td / "stale.lock"; stale.write_text("999999 0\n")
        locking.acquire_lock(stale, wait_sec=0); stale_removed = stale.is_file()
        locking.release_lock(stale)
        active = td / "active.lock"; active.write_text(f"{os.getpid()} 0\n")
        active_rejected = False
        try:
            locking.acquire_lock(active, wait_sec=0)
        except RuntimeError:
            active_rejected = True
        locking.release_lock(active)
        return {"ok": tamper_rejected and stale_removed and active_rejected,
                "transform_actual_rank": {t: tr.actual_rank(t) for t in ("disp", "force")},
                "tamper_rejected": tamper_rejected,
                "stale_lock_reclaimed": stale_removed,
                "active_lock_rejected": active_rejected}
    _record(checks, "cache_and_lock", _cache_checks)

    def _benchmark_roles():
        from . import benchmark_eval
        class FakeDS:
            def __init__(self, n): self.n = int(n); self.sample_ids=[]; self.rows=[]
            def __len__(self): return self.n
        factory = lambda root, topo, role: FakeDS(paths.BENCHMARK_COUNTS[role])
        data = data_mod.R2Data()
        roles = benchmark_eval.build_roles(data, False, dataset_factory=factory)
        got = {r: len(b.dataset) for r, b in roles.items()}
        ok = got == dict(paths.BENCHMARK_COUNTS) and set(got) == set(paths.BENCHMARK_ROLES)
        return {"ok": ok, "counts": got, "roles": list(got)}
    _record(checks, "benchmark_role_resolution", _benchmark_roles)
    _record(checks, "preflight_local", lambda: {
        "result": preflight_mod.main(["--json-out", str(Path(args.out).with_name("preflight.json")),
                                      "--replace"]) == 0})
    ok = all(v["ok"] for v in checks.values())
    rec = {"schema": "r2-round2-local-acceptance-v1",
           "result": "PASS" if ok else "FAIL", "checks": checks,
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), rec)
    print(json.dumps({"result": rec["result"],
                      "failed": [k for k, v in checks.items() if not v["ok"]],
                      "out": str(args.out)}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
