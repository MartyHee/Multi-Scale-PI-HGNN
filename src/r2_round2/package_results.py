"""Round-2 result packaging with explicit batch expectation."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths
from src.r2_baseline import verify_package as verify_mod


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _read(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _expected(mode: str, selection_dir: Path | None):
    if mode == "search":
        return [f"r2_search_{m}_{c}_s20261117"
                for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS]
    if mode == "seed":
        if selection_dir is None:
            raise RuntimeError("seed/full requires --selection-dir")
        tasks = []
        for model in ("extratrees", "xgboost", "deeponet"):
            sp = selection_dir / f"{model}.json"
            if not sp.is_file():
                raise RuntimeError(f"missing selection {sp}")
            sel = _read(sp)
            if sel.get("status") != "FROZEN":
                raise RuntimeError(f"{model} selection not FROZEN")
            cid = sel["selected_config_id"]
            for seed in (20261118, 20261119):
                tasks.append(f"r2_seed_{model}_{cid}_s{seed}")
        return sorted(tasks)
    if mode == "full":
        return sorted(_expected("search", None) + _expected("seed", selection_dir))
    if mode == "diagnostic":
        return []
    raise RuntimeError(mode)


def _validate(root: Path, task_id: str, master, mode: str, selection_dir, allow_fixture=False):
    d = root / task_id
    mp = d / "run_manifest.json"
    if not mp.is_file():
        raise RuntimeError(f"missing run {task_id}")
    m = _read(mp); ident = m.get("identity", {})
    if (m.get("fixture") or ident.get("fixture")) and not allow_fixture:
        raise RuntimeError(f"{task_id} fixture identity is not packable as formal")
    if m.get("status") != "COMPLETE" or ident.get("mode") != "formal":
        raise RuntimeError(f"{task_id} not formal COMPLETE")
    if ident.get("task_id") != task_id:
        raise RuntimeError(f"{task_id} task_id mismatch")
    model, cid, seed = ident.get("model"), ident.get("config_id"), ident.get("seed")
    r = cfg_mod.resolve(master, model, cid)
    if ident.get("config_sha256") != cfg_mod.config_hash(r):
        raise RuntimeError(f"{task_id} config hash mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "data_spec_sha256", "loader_sha256"):
        if ident.get(k) != paths.EXPECTED[k]:
            raise RuntimeError(f"{task_id} {k} mismatch")
    if ident.get("code_sha256") != paths.code_identity():
        raise RuntimeError(f"{task_id} code identity changed")
    for name in ("val_metrics.json", "val_errors.npz"):
        if not (d / name).is_file():
            raise RuntimeError(f"{task_id} missing {name}")
    ck = m.get("checkpoint_sha256", {})
    if model == "deeponet":
        for key, fn in (("best", "checkpoints/best.pt"), ("last", "checkpoints/last.pt")):
            p = d / fn
            if not p.is_file() or ck.get(key) != _sha(p):
                raise RuntimeError(f"{task_id} checkpoint {key} mismatch")
        for fn in ("checkpoints/transform.npz", "checkpoints/transform_meta.json",
                   "train_log.csv"):
            if not (d / fn).is_file():
                raise RuntimeError(f"{task_id} missing {fn}")
        if ck.get("transform") != _sha(d / "checkpoints/transform.npz"):
            raise RuntimeError(f"{task_id} transform SHA mismatch")
        for key, fn in (("transform_meta_sha256", "checkpoints/transform_meta.json"),
                        ("train_log_sha256", "train_log.csv"),
                        ("val_metrics_sha256", "val_metrics.json"),
                        ("val_evidence_sha256", "val_errors.npz")):
            if m.get(key) != _sha(d / fn):
                raise RuntimeError(f"{task_id} {key} mismatch")
        ck_sha = ck["best"]
    else:
        p = d / "checkpoints/tree_model.pkl"
        t = d / "checkpoints/transform.npz"
        if not p.is_file() or not t.is_file():
            raise RuntimeError(f"{task_id} missing tree model/transform")
        if ck.get("tree_model") != _sha(p) or ck.get("transform") != _sha(t):
            raise RuntimeError(f"{task_id} tree checkpoint SHA mismatch")
        if not m.get("reload_ok"):
            raise RuntimeError(f"{task_id} reload_ok false")
        if m.get("transform_meta_sha256") != _sha(d / "checkpoints/transform_meta.json"):
            raise RuntimeError(f"{task_id} transform meta SHA mismatch")
        ck_sha = ck["tree_model"]
    if mode in ("seed", "full") and selection_dir is not None and task_id.startswith("r2_seed_"):
        sel = _read(selection_dir / f"{model}.json")
        if sel.get("status") != "FROZEN" or sel.get("selected_config_id") != cid:
            raise RuntimeError(f"{task_id} not selected config")
    return {"task_id": task_id, "status": "COMPLETE", "model": model,
            "config_id": cid, "seed": seed, "run_dir": str(d),
            "run_manifest_sha256": _sha(mp), "checkpoint_sha256": ck_sha}


def build(root: Path, mode: str, selection_dir, allow_fixture=False):
    master = cfg_mod.load_master()
    if mode == "diagnostic":
        runs = []
        for mp in sorted(root.rglob("run_manifest.json")):
            m = _read(mp); runs.append({"task_id": m.get("identity", {}).get("task_id"),
                                        "status": m.get("status"), "run_dir": str(mp.parent)})
        expected = []
    else:
        expected = _expected(mode, selection_dir)
        seen = {}
        for mp in sorted(root.rglob("run_manifest.json")):
            m = _read(mp); tid = m.get("identity", {}).get("task_id")
            if tid:
                seen.setdefault(tid, []).append(str(mp.parent))
        dup = {k: v for k, v in seen.items() if len(v) > 1}
        if dup:
            raise RuntimeError(f"duplicate task identities: {sorted(dup)}")
        runs = [_validate(root, t, master, mode, selection_dir, allow_fixture=allow_fixture) for t in expected]
    files = []
    for r in runs:
        d = Path(r["run_dir"])
        for name in ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                     "train_log.csv"):
            p = d / name
            if p.is_file():
                files.append((p, p.relative_to(root).as_posix()))
        for name in ("best.pt", "last.pt", "tree_model.pkl", "transform.npz",
                     "transform_meta.json"):
            p = d / "checkpoints" / name
            if p.is_file():
                files.append((p, p.relative_to(root).as_posix()))
    if selection_dir is not None:
        for p in sorted(selection_dir.glob("*.json")):
            files.append((p, f"selection/{p.name}"))
    return {"mode": mode, "expected_tasks": expected, "runs": runs}, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=("search", "seed", "full", "diagnostic"))
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.runs_root); out = Path(args.out)
    if out.exists() and not args.replace:
        raise SystemExit(f"output exists: {out}")
    summ, files = build(root, args.mode, Path(args.selection_dir) if args.selection_dir else None, allow_fixture=args.allow_fixture)
    if not files:
        raise SystemExit("no files")
    man = {
        "schema": "r2-results-package-v1", "mode": args.mode,
        "complete": args.mode != "diagnostic",
        "fixture": bool(args.allow_fixture),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs_root": root.as_posix(), "expected_tasks": summ["expected_tasks"],
        "runs": summ["runs"], "n_files": len(files),
        "files": [{"path": rel, "bytes": p.stat().st_size, "sha256": _sha(p)}
                  for p, rel in files],
    }
    tmp = out.with_name(out.name + ".tmp"); out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp, "w:gz") as tf:
        payload = json.dumps(man, ensure_ascii=False, indent=2).encode("utf-8")
        info = tarfile.TarInfo("PACKAGE_MANIFEST.json"); info.size = len(payload)
        info.mtime = int(time.time()); tf.addfile(info, io.BytesIO(payload))
        for p, rel in files:
            tf.add(p, arcname=rel, recursive=False)
    res = verify_mod.verify(tmp)
    if res["status"] != "PASS":
        raise SystemExit(f"package verify failed: {res}")
    # S5 capacity gate using actual measured temp package size (never a default 0).
    resident_env = os.environ.get("R2_S5_RESIDENT_BYTES")
    if resident_env:
        resident = int(resident_env)
        tmp_bytes = tmp.stat().st_size
        if resident <= 0 or tmp_bytes <= 0:
            raise SystemExit("S5 capacity requires measured resident and temp package")
        if resident > 16 * 1024 ** 3 or tmp_bytes > 8 * 1024 ** 3:
            raise SystemExit(f"S5 capacity stop: resident={resident} temp={tmp_bytes}")
    os.replace(tmp, out)
    paths.write_json_atomic(Path(str(out) + ".expected.json"), {
        "schema": "r2-package-expectation-v1", "mode": args.mode,
        "expected_tasks": summ["expected_tasks"],
        "complete": args.mode != "diagnostic"})
    print(json.dumps({"status": "PASS", "mode": args.mode, "out": str(out),
                      "n_files": len(files), "sha256": _sha(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
