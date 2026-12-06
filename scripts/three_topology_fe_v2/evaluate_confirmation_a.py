#!/usr/bin/env python
"""Evaluation entry for frozen A confirmation cells (18 checkpoints).

Modes are mutually exclusive: ``--drill-dev-val`` uses only old dev_val;
``--execute-confirmation`` is required for A scoring and requires --root.
Default refuses both. No training, model selection, or cross-split pooling.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

MODEL_ROOT = Path(__file__).resolve().parents[2]
S1_ROOT = MODEL_ROOT.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(HERE))

from src.data.three_topology_fe_v2 import index as index_mod, paths, protocol, schema, stats as stats_mod  # noqa: E402
from src.data.three_topology_fe_v2.dataset import FeV2Dataset  # noqa: E402
from src.data.three_topology_fe_v2.shared_cache import SharedCache  # noqa: E402
from src.data.three_topology_v2 import stats as stats_v2  # noqa: E402
from src.train.three_topology_v2 import engine, registry  # noqa: E402
from confirmation_a_adapter import ConfirmationA  # noqa: E402

DISP = ["dx", "dy", "dz", "rx", "ry", "rz"]
FORCE = ["I_Fx", "I_Fy", "I_Fz", "I_Mx", "I_My", "I_Mz",
         "J_Fx", "J_Fy", "J_Fz", "J_Mx", "J_My", "J_Mz"]
UNITS = {c: "m" for c in DISP}
UNITS.update({c: "rad" for c in DISP[3:]})
UNITS.update({c: ("N*m" if "_M" in c else "N") for c in FORCE})
PROTO_PATHS = {
    "split1": paths.PROCESSED_ROOT / "dev_v2_split1/protocol.json",
    "split2_rotated": paths.PROCESSED_ROOT / "dev_v2_split2_rotated/protocol.json",
}
STATS_PATHS = {
    "split1": paths.PROCESSED_ROOT / "dev_v2_split1/stats/topology3.json",
    "split2_rotated": paths.PROCESSED_ROOT / "dev_v2_split2_rotated/stats/topology3.json",
}
CONTRACT_DEFAULT = HERE / "confirmation_eval_contract.json"
ARTIFACT_NAMES = ("run_manifest.json", "predictions.npz", "errors.csv",
                  "metrics.json", "cost.json", "drill_check.json")


def sha(p: Path) -> str:
    """Raw byte SHA for data/stat/checkpoint artifacts."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_lf(p: Path) -> str:
    """Git-style LF-normalised SHA for text/code/config tracked as text."""
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def jload(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        handle = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            k.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class RunLock:
    """Exclusive per-run lock; stale locks are removable only by resume/retry."""

    def __init__(self, out: Path, events: Path):
        self.path = Path(out) / ".run.lock"
        self.events = Path(events)
        self.held = False

    def _event(self, state, **extra):
        row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "run": str(self.path.parent.name), "state": state,
               "pid": os.getpid(), **extra}
        self.events.parent.mkdir(parents=True, exist_ok=True)
        with self.events.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def acquire(self, allow_stale: bool):
        payload = {"pid": os.getpid(), "host": os.uname().nodename if hasattr(os, "uname") else "",
                   "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                old = jload(self.path)
            except Exception:  # noqa: BLE001
                old = {}
            pid = int(old.get("pid", -1))
            if _pid_alive(pid):
                raise RuntimeError(f"run lock is held by active pid {pid}: {self.path}")
            if not allow_stale:
                raise RuntimeError(f"stale run lock exists (resume/retry required): {self.path}")
            self.path.unlink(missing_ok=True)
            self._event("stale_removed", stale_pid=pid)
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, json.dumps(payload).encode())
        finally:
            os.close(fd)
        self.held = True
        self._event("acquired")

    def release(self):
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False
            self._event("released")


def write_artifacts_sha(out: Path):
    files = {}
    for name in ARTIFACT_NAMES:
        p = Path(out) / name
        if not p.is_file():
            raise RuntimeError(f"missing artifact {p}")
        files[name] = sha(p)
    atomic_json(Path(out) / "artifacts_sha256.json",
                {"algorithm": "sha256_raw", "files": files,
                 "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def atomic_json(p: Path, obj):
    p = Path(p); tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def component_metrics(pred_disp, pred_force, td, tf, stats):
    std_d = np.asarray([c["effective_std"] for c in stats["columns"]["y_disp"]], float)
    std_f = np.asarray([c["effective_std"] for c in stats["columns"]["y_force"]], float)
    de = pred_disp - td; fe = pred_force - tf
    nd = (de ** 2).mean(axis=0) / std_d ** 2
    nf = (fe ** 2).mean(axis=0) / std_f ** 2
    md = np.abs(de).mean(axis=0); rd = np.sqrt((de ** 2).mean(axis=0))
    mf = np.abs(fe).mean(axis=0); rf = np.sqrt((fe ** 2).mean(axis=0))
    return {
        "selection": 0.5 * (float(nd.mean()) + float(nf.mean())),
        "disp": {c: {"norm_mse": float(nd[i]), "mae": float(md[i]),
                     "rmse": float(rd[i]), "unit": UNITS[c]} for i, c in enumerate(DISP)},
        "force": {c: {"norm_mse": float(nf[i]), "mae": float(mf[i]),
                      "rmse": float(rf[i]), "unit": UNITS[c]} for i, c in enumerate(FORCE)},
        "n_nodes": int(len(td)), "n_beams": int(len(tf)),
    }


def aggregate(records):
    if not records:
        return None
    out = {"n_samples": len(records),
           "selection": float(np.mean([r["selection"] for r in records])),
           "disp": {}, "force": {}}
    for task, names in (("disp", DISP), ("force", FORCE)):
        for c in names:
            vals = [r[task][c] for r in records]
            out[task][c] = {
                "norm_mse": float(np.mean([v["norm_mse"] for v in vals])),
                "mae": float(np.mean([v["mae"] for v in vals])),
                "rmse": float(np.sqrt(np.mean([v["rmse"] ** 2 for v in vals]))),
                "unit": vals[0]["unit"],
            }
    return out


def assert_finite(obj, path="metrics"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float) and not np.isfinite(obj):
        raise RuntimeError(f"non-finite value at {path}")


class ConfirmationDataset:
    def __init__(self, a, stats):
        self.a = a; self.stats = stats
        self.sample_ids = [s["sample_id"] for s in a.samples]

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, i):
        return self.a.graph(self.sample_ids[i], self.stats, normalize=True)


def resolve_path(row, field):
    p = Path(row[field])
    if not p.is_absolute() and not p.exists():
        alt = S1_ROOT / p
        if alt.exists():
            p = alt
    return p


def load_contract(path):
    c = jload(path)
    required = {"schema_lf", "stats", "protocols", "a_manifest", "a_index_sha256",
                "n_samples", "coverage", "strata", "checkpoints",
                "whitelist_sha256", "evaluator_sha256_lf", "adapter_sha256_lf",
                "code_files_lf", "code_tree_sha256"}
    missing = required - set(c)
    if missing:
        raise RuntimeError(f"contract missing {sorted(missing)}")
    if c["n_samples"] != 576:
        raise RuntimeError("contract n_samples != 576")
    return c


def contract_checkpoint_map(contract):
    out = {}
    for x in contract["checkpoints"]:
        if not isinstance(x, dict) or not {"split", "model", "seed", "sha256"} <= set(x):
            raise RuntimeError("contract checkpoints must be {split,model,seed,sha256} objects")
        key = (x["split"], x["model"], str(x["seed"]))
        if key in out:
            raise RuntimeError(f"duplicate contract checkpoint {key}")
        out[key] = x["sha256"]
    expected = {(s, m, str(seed)) for s in ("split1", "split2_rotated")
                for m in ("hgt_global", "hgt_ctx_entity", "v3_load_region")
                for seed in ("20261117", "20261118", "20261119")}
    if set(out) != expected:
        raise RuntimeError("contract checkpoint matrix is not the frozen 3x2x3")
    return out


def validate_code(contract):
    if sha_lf(Path(__file__).resolve()) != contract["evaluator_sha256_lf"]:
        raise RuntimeError("evaluator LF SHA does not match contract")
    adapter = HERE / "confirmation_a_adapter.py"
    if sha_lf(adapter) != contract["adapter_sha256_lf"]:
        raise RuntimeError("adapter LF SHA does not match contract")
    for rel, expected in contract["code_files_lf"].items():
        p = MODEL_ROOT / rel
        if not p.is_file() or sha_lf(p) != expected:
            raise RuntimeError(f"code dependency LF SHA mismatch: {rel}")
    from server_ops.three_topology_fe_v2 import _batch_manifest as bm
    tree = bm.code_hash()
    if tree != contract["code_tree_sha256"]:
        raise RuntimeError(f"code tree hash {tree} != contract {contract['code_tree_sha256']}")
    return {"code_tree_sha256": tree, "files": len(contract["code_files_lf"])}


def validate_schema(contract):
    sp = paths.FEATURE_SCHEMA
    lf = sha_lf(sp)
    if lf != contract["schema_lf"]:
        raise RuntimeError(f"schema LF hash {lf} != contract {contract['schema_lf']}")
    s = jload(sp)
    dims = s.get("encoded_dims", {})
    if (int(dims.get("mesh_node", -1)), int(dims.get("beam_element", -1)),
            int(dims.get("plate_element", -1))) != (15, 18, 9):
        raise RuntimeError(f"schema dims {dims} != 15/18/9")
    if len(s["raw_view"]["mesh_node"]["columns"]) != 15:
        raise RuntimeError("schema mesh columns != 15")
    return {"path": str(sp), "lf_sha256": lf, "encoded_dims": dims}


def validate_rows(rows, contract):
    if not rows:
        raise RuntimeError("empty checkpoint whitelist")
    ids = [(r["split"], r["model"], str(r["seed"])) for r in rows]
    if len(rows) != 18 or len(set(ids)) != 18:
        raise RuntimeError(f"checkpoint whitelist must be 18 unique, got {len(rows)}/{len(set(ids))}")
    expected = {(s, m, str(seed)) for s in ("split1", "split2_rotated")
                for m in ("hgt_global", "hgt_ctx_entity", "v3_load_region")
                for seed in ("20261117", "20261118", "20261119")}
    if set(ids) != expected:
        raise RuntimeError("checkpoint matrix is not the frozen 3x2x3")
    cmap = contract_checkpoint_map(contract)
    for r in rows:
        key = (r["split"], r["model"], str(r["seed"]))
        if r.get("sha256") != cmap[key]:
            raise RuntimeError(f"whitelist SHA != contract mapping for {key}")
    return True


def check_checkpoint_identity(ck, row, stats_i):
    ident = ck.get("identity") or {}
    for k in ("model_name", "seed", "stats_sha256", "model_config_sha256"):
        if ident.get(k) in (None, ""):
            raise RuntimeError(f"checkpoint identity missing {k}")
    if ident["model_name"] != row["model"]:
        raise RuntimeError("checkpoint model identity mismatch")
    if str(ident["seed"]) != str(row["seed"]):
        raise RuntimeError("checkpoint seed identity mismatch")
    if ident["stats_sha256"] != stats_i["_file_sha256"]:
        raise RuntimeError("checkpoint stats identity mismatch")
    return ident


def verify_complete(out: Path, expected_ids=None, check_status=True):
    for f in (*ARTIFACT_NAMES, "artifacts_sha256.json", "status.json"):
        if not (out / f).is_file():
            return False
    if check_status:
        st = jload(out / "status.json")
        if st.get("state") != "COMPLETE":
            return False
    man = jload(out / "artifacts_sha256.json")
    if man.get("algorithm") != "sha256_raw" or set(man.get("files") or {}) != set(ARTIFACT_NAMES):
        return False
    for f, expected in man["files"].items():
        if sha(out / f) != expected:
            return False
    with np.load(out / "predictions.npz") as z:
        ids = [str(x) for x in z["sample_id"]]
        if expected_ids is not None and ids != expected_ids:
            return False
        if not (np.isfinite(z["pred_disp"]).all() and np.isfinite(z["pred_force"]).all()):
            return False
    return True


def build_model(row, device):
    t0 = time.time()
    ck = torch.load(row["_path"], map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    model = row["model"]; seed = int(row["seed"])
    mc = schema.task_model_cfg(model, cfg, "topology3", seed)
    m = registry.build_gradient_model(model, mc).to(device)
    m.load_state_dict(ck["model_state"], strict=True); m.eval()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return m, ck, time.time() - t0


def add_meta(records, prot, a_meta):
    groups = prot["groups"]
    role = {x: "train" for x in groups["D_train"]}
    role.update({x: "val" for x in groups["D_val"]})
    role.update({x: "test" for x in groups["D_test"]})
    for r in records:
        s = a_meta.get(r["sample_id"], {}) if a_meta else {}
        did = s.get("design_id")
        r["stratum"] = role.get(did, "unknown")
        r["coverage"] = s.get("coverage", "dev_val")
        r["category"] = s.get("category", "dev_val")
        r["field_id"] = s.get("load_field_id", "")
        r["coverage_stratum"] = f"{r['coverage']}|{r['stratum']}"


def summary_by(records, key):
    g = defaultdict(list)
    for r in records:
        g[r.get(key) or "unknown"].append(r)
    return {k: aggregate(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whitelist", type=Path, required=True)
    ap.add_argument("--contract", type=Path, default=CONTRACT_DEFAULT)
    ap.add_argument("--path-field", choices=["server_path", "local_review_path"], default="server_path")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drill-dev-val", action="store_true")
    ap.add_argument("--execute-confirmation", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--samples-per-slice", type=int, default=2)
    ap.add_argument("--only", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()
    if args.drill_dev_val and args.execute_confirmation:
        print("REFUSED: --drill-dev-val and --execute-confirmation are mutually exclusive", file=sys.stderr); return 4
    if not args.drill_dev_val and not args.execute_confirmation:
        print("REFUSED: pass exactly one of --drill-dev-val or --execute-confirmation", file=sys.stderr); return 4
    if args.execute_confirmation and not args.root:
        print("REFUSED: --execute-confirmation requires --root", file=sys.stderr); return 4
    if args.only is not None and not args.only.strip():
        print("REFUSED: empty --only", file=sys.stderr); return 4
    contract = load_contract(args.contract)
    try:
        code_info = validate_code(contract)
    except Exception as exc:
        print(f"REFUSED: {exc}", file=sys.stderr); return 4
    schema_info = validate_schema(contract)
    if sha(args.whitelist) != contract["whitelist_sha256"]:
        print("REFUSED: whitelist SHA does not match contract", file=sys.stderr); return 4
    rows = jload(args.whitelist)
    try:
        validate_rows(rows, contract)
    except Exception as exc:
        print(f"REFUSED: {exc}", file=sys.stderr); return 4
    # All checkpoint SHA checks happen before any A response read.
    for r in rows:
        p = resolve_path(r, args.path_field)
        if not p.is_file(): raise RuntimeError(f"missing checkpoint {p}")
        h = sha(p)
        if h != r["sha256"]: raise RuntimeError(f"checkpoint SHA mismatch {p}")
        r["_path"] = p; r["_sha"] = h
    if args.only:
        parts = args.only.split(":")
        if len(parts) != 3 or not all(parts):
            print("REFUSED: --only must be split:model:seed", file=sys.stderr); return 4
        s, m, seed = parts
        rows = [r for r in rows if (r["split"], r["model"], str(r["seed"])) == (s, m, seed)]
        if not rows:
            print("REFUSED: --only matched no frozen checkpoint", file=sys.stderr); return 4
    device = torch.device(args.device)
    idx = index_mod.load_index(paths.PACKAGE_ROOT)
    prot = {k: jload(v) for k, v in PROTO_PATHS.items()}
    stats = {k: stats_mod.load_stats(v) for k, v in STATS_PATHS.items()}
    for k in ("split1", "split2_rotated"):
        if sha(PROTO_PATHS[k]) != contract["protocols"][k]:
            raise RuntimeError(f"protocol SHA mismatch {k}")
        if stats[k]["_file_sha256"] != contract["stats"][k]:
            raise RuntimeError(f"stats SHA mismatch {k}")
    a = None; a_expected_ids = None; a_meta = None
    if args.execute_confirmation:
        a_index = Path(args.root) / "manifests/a_samples.jsonl"
        if not a_index.is_file() or sha(a_index) != contract["a_index_sha256"]:
            raise RuntimeError("A index raw SHA mismatch")
        if sha(Path(args.root) / "dataset_manifest.json") != contract["a_manifest"]:
            raise RuntimeError("A manifest SHA mismatch")
        a = ConfirmationA(args.root)
        a_expected_ids = [s["sample_id"] for s in a.samples]
        if len(a_expected_ids) != 576 or len(set(a_expected_ids)) != 576:
            raise RuntimeError("A sample IDs are not 576 unique")
        from collections import Counter
        cov = Counter(s["coverage"] for s in a.samples)
        if dict(cov) != contract["coverage"]:
            raise RuntimeError(f"A coverage counts {dict(cov)} != contract")
        for split in ("split1", "split2_rotated"):
            role = {x: "train" for x in prot[split]["groups"]["D_train"]}
            role.update({x: "val" for x in prot[split]["groups"]["D_val"]})
            role.update({x: "test" for x in prot[split]["groups"]["D_test"]})
            c = Counter(role[s["design_id"]] for s in a.samples)
            if dict(c) != contract["strata"]:
                raise RuntimeError(f"A strata {split} {dict(c)} != contract")
        a_meta = {s["sample_id"]: s for s in a.samples}
    split_ds = {}
    if args.drill_dev_val:
        for split in ("split1", "split2_rotated"):
            sh = SharedCache(idx, "topology3", verify=False)
            ids = []
            for code in ("A", "B", "C"):
                ids += protocol.ids_for(idx, prot[split], "topology3", code, "val")[:args.samples_per_slice]
            split_ds[split] = FeV2Dataset(idx, ids, stats[split], dtype=torch.float32,
                                          normalize=True, use_shared=True, shared=sh, topology="topology3")
    mode = "confirmation_A" if args.execute_confirmation else "drill_dev_val"
    lock_events = args.out / "lock_events.jsonl"
    try:
        for i, row in enumerate(rows):
            key = f"{row['split']}__{row['model']}__{row['seed']}"
            out = args.out / key
            expected_ids = a_expected_ids if args.execute_confirmation else None
            existing = out.exists()
            if existing:
                if not (args.resume or args.retry_failed):
                    print("REFUSED existing run", out, file=sys.stderr); return 3
            else:
                out.mkdir(parents=True, exist_ok=False)
            lock = RunLock(out, lock_events)
            try:
                lock.acquire(allow_stale=bool(args.resume or args.retry_failed))
            except Exception as exc:
                print(f"REFUSED run lock: {exc}", file=sys.stderr); return 3
            try:
                if existing and (args.resume or args.retry_failed):
                    man_path = out / "run_manifest.json"
                    if not man_path.is_file():
                        print("REFUSED existing run without manifest", out, file=sys.stderr); return 3
                    man = jload(man_path)
                    if man.get("mode") != mode:
                        print("REFUSED mode mismatch", out, file=sys.stderr); return 3
                    if man.get("contract") != contract:
                        print("REFUSED contract mismatch", out, file=sys.stderr); return 3
                    if (man.get("checkpoint_sha256") != row["_sha"] or man.get("model") != row["model"]
                            or man.get("split") != row["split"] or str(man.get("seed")) != str(row["seed"])):
                        print("REFUSED identity mismatch", out, file=sys.stderr); return 3
                    st = jload(out / "status.json") if (out / "status.json").is_file() else {}
                    if st.get("state") == "COMPLETE" and verify_complete(out, expected_ids):
                        print("SKIP complete verified", key); continue
                    if st.get("state") == "COMPLETE" and not args.retry_failed:
                        print("REFUSED complete but artifacts invalid; use --retry-failed", out, file=sys.stderr); return 3
                atomic_json(out / "run_manifest.json", {
                    "mode": mode, "contract": contract, "checkpoint_sha256": row["_sha"],
                    "checkpoint_path": str(row["_path"]), "model": row["model"],
                    "split": row["split"], "seed": row["seed"], "whitelist_index": i,
                    "code_tree_sha256": code_info["code_tree_sha256"],
                    "sample_ids_sha256": hashlib.sha256(json.dumps(expected_ids or []).encode()).hexdigest(),
                    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                atomic_json(out / "status.json", {"state": "RUNNING",
                                                  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                t_total0 = time.time()
                try:
                    model, ck, load_sec = build_model(row, device)
                    st_i = stats[row["split"]]
                    check_checkpoint_identity(ck, row, st_i)
                    if args.execute_confirmation:
                        ds = ConfirmationDataset(a, st_i)
                        if ds.sample_ids != expected_ids:
                            raise RuntimeError("dataset sample order != A index")
                        label_loader = lambda sid: a.raw(sid)
                        meta = a_meta
                    else:
                        ds = split_ds[row["split"]]
                        label_loader = lambda sid: split_ds[row["split"]].raw(sid)
                        meta = None
                    t_fwd0 = time.time()
                    exp = engine.validate(model, ds, st_i, 4, device, collect_predictions=True, timing=True)
                    if device.type == "cuda": torch.cuda.synchronize()
                    eval_e2e_sec = time.time() - t_fwd0
                    timing = exp.get("timing") or {}
                    if "data_sec" not in timing or "forward_sec" not in timing:
                        raise RuntimeError("engine timing missing data_sec/forward_sec")
                    data_sec = float(timing["data_sec"]); forward_sec = float(timing["forward_sec"])
                    recs = exp["exported"]
                    if args.drill_dev_val:
                        recs = recs[:args.samples_per_slice * 3]
                    records = []; errors = []; preds = []
                    for r in recs:
                        sid = r["sample_id"]; raw = label_loader(sid)
                        pd = np.asarray(r["pred_disp"], float); pf = np.asarray(r["pred_force"], float)
                        if not (np.isfinite(pd).all() and np.isfinite(pf).all()):
                            raise RuntimeError("non-finite prediction")
                        m = component_metrics(pd, pf, np.asarray(raw["node_y"], float),
                                              np.asarray(raw["beam_y"], float), st_i)
                        m["sample_id"] = sid; records.append(m)
                        preds.append((sid, np.asarray(raw["node_ids"]), np.asarray(raw["beam_ids"]), pd, pf))
                        for task, names in (("disp", DISP), ("force", FORCE)):
                            for c in names:
                                errors.append({"sample_id": sid, "task": task, "component": c,
                                               "unit": UNITS[c], "norm_mse": m[task][c]["norm_mse"],
                                               "mae": m[task][c]["mae"], "rmse": m[task][c]["rmse"],
                                               "sample_selection": m["selection"]})
                    add_meta(records, prot[row["split"]], meta)
                    if args.execute_confirmation:
                        if [x["sample_id"] for x in records] != expected_ids:
                            raise RuntimeError("prediction sample IDs != A index")
                        from collections import Counter
                        cc = Counter(x["coverage"] for x in records)
                        if dict(cc) != contract["coverage"]:
                            raise RuntimeError(f"prediction coverage {dict(cc)} != contract")
                        for split in ("split1", "split2_rotated"):
                            role = {x: "train" for x in prot[split]["groups"]["D_train"]}
                            role.update({x: "val" for x in prot[split]["groups"]["D_val"]})
                            role.update({x: "test" for x in prot[split]["groups"]["D_test"]})
                            c = Counter(role[a_meta[sid]["design_id"]] for sid in expected_ids)
                            if dict(c) != contract["strata"]:
                                raise RuntimeError(f"prediction strata {split} {dict(c)} != contract")
                    overall = aggregate(records)
                    if abs(overall["selection"] - exp["selection_metric"]) > 1e-8:
                        raise RuntimeError(f"recompute selection diff {overall['selection']-exp['selection_metric']}")
                    assert_finite(overall)
                    drill_check = {"recomputed_selection": overall["selection"],
                                   "reported_selection": exp.get("selection_metric"),
                                   "selection_abs_diff": abs(overall["selection"] - exp.get("selection_metric", float("nan")))}
                    if args.drill_dev_val:
                        b, _ = engine._batch_from(ds, [0], device)
                        with torch.no_grad():
                            pdn, pfn = model(b)
                        pd_inv = stats_v2.inverse_transform_disp(pdn, st_i).cpu().numpy()
                        pf_inv = stats_v2.inverse_transform_force(pfn, st_i).cpu().numpy()
                        first = exp["exported"][0]
                        drill_check["inverse_disp_max_abs"] = float(np.abs(pd_inv - np.asarray(first["pred_disp"])).max())
                        drill_check["inverse_force_max_abs"] = float(np.abs(pf_inv - np.asarray(first["pred_force"])).max())
                    atomic_json(out / "drill_check.json", drill_check)
                    t_exp0 = time.time()
                    npz = out / "predictions.tmp.npz"
                    node_ptr = np.zeros(len(preds) + 1, dtype=np.int64); beam_ptr = np.zeros(len(preds) + 1, dtype=np.int64)
                    for j, (_, nid, bid, pd, pf) in enumerate(preds):
                        node_ptr[j + 1] = node_ptr[j] + len(nid); beam_ptr[j + 1] = beam_ptr[j] + len(bid)
                    np.savez_compressed(
                        npz, sample_id=np.asarray([x[0] for x in preds]),
                        node_ptr=node_ptr, beam_ptr=beam_ptr,
                        node_id=np.concatenate([x[1] for x in preds]),
                        beam_id=np.concatenate([x[2] for x in preds]),
                        pred_disp=np.concatenate([x[3] for x in preds]),
                        pred_force=np.concatenate([x[4] for x in preds]),
                        disp_columns=np.asarray(DISP), force_columns=np.asarray(FORCE),
                        disp_units=np.asarray([UNITS[c] for c in DISP]),
                        force_units=np.asarray([UNITS[c] for c in FORCE]),
                        mode=np.asarray(mode), source=np.asarray(str(row["_path"])),
                        checkpoint_sha256=np.asarray(row["_sha"]))
                    os.replace(npz, out / "predictions.npz")
                    err_tmp = out / "errors.tmp.csv"
                    with err_tmp.open("w", newline="", encoding="utf-8") as fh:
                        w = csv.DictWriter(fh, fieldnames=list(errors[0])); w.writeheader(); w.writerows(errors)
                    os.replace(err_tmp, out / "errors.csv")
                    export_sec = time.time() - t_exp0
                    metrics = {"overall": overall,
                               "primary_in_envelope": aggregate([r for r in records if r["coverage"] == "in-envelope"]),
                               "by_coverage": summary_by(records, "coverage"),
                               "by_stratum": summary_by(records, "stratum"),
                               "by_coverage_stratum": summary_by(records, "coverage_stratum"),
                               "by_category": summary_by(records, "category"),
                               "by_family": summary_by(records, "category"),
                               "by_field": summary_by(records, "field_id"), "n_samples": len(records)}
                    assert_finite(metrics)
                    atomic_json(out / "metrics.json", metrics)
                    atomic_json(out / "cost.json", {
                        "n_samples": len(records), "device": str(device),
                        "data_sec": data_sec, "forward_sec": forward_sec,
                        "eval_e2e_sec": eval_e2e_sec, "load_sec": load_sec,
                        "export_sec": export_sec, "total_sec": time.time() - t_total0,
                        "params": sum(int(p.numel()) for p in model.parameters()),
                        "model": row["model"], "split": row["split"], "seed": row["seed"]})
                    atomic_json(out / "run_manifest.json", {
                        "mode": mode, "contract": contract, "checkpoint_sha256": row["_sha"],
                        "checkpoint_path": str(row["_path"]), "model": row["model"],
                        "split": row["split"], "seed": row["seed"], "whitelist_index": i,
                        "code_tree_sha256": code_info["code_tree_sha256"],
                        "sample_ids_sha256": hashlib.sha256(json.dumps([x["sample_id"] for x in records]).encode()).hexdigest(),
                        "stats_sha256": st_i["_file_sha256"], "schema": schema_info,
                        "checkpoint_identity": ck.get("identity"), "data_mode": mode})
                    write_artifacts_sha(out)
                    if not verify_complete(out, expected_ids, check_status=False):
                        raise RuntimeError("post-run artifact verification failed")
                    atomic_json(out / "status.json", {"state": "COMPLETE",
                                                      "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                      "n_samples": len(records)})
                    print("OK", key, len(records), overall["selection"])
                except Exception:
                    atomic_json(out / "status.json", {"state": "FAILED", "traceback": traceback.format_exc()})
                    raise
            finally:
                lock.release()
    finally:
        if a: a.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
