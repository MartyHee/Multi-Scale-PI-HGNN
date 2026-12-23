"""Package round-6 train/val runs and selections; refuse overwrite."""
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
from . import select as select_mod
from . import verify_package as verify_mod


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _read(p: Path):
    return paths.read_json(Path(p))


def _expected(mode: str, selection_dir):
    if mode == "search":
        return [f"r6_search_{m}_{c}_s20261117"
                for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS]
    if mode in ("seed", "full"):
        if selection_dir is None:
            raise RuntimeError("seed/full requires --selection-dir")
        tasks = []
        for model in cfg_mod.MODELS:
            sp = Path(selection_dir) / f"{model}.json"
            if not sp.is_file():
                raise RuntimeError(f"missing selection {sp}")
            sel = _read(sp)
            if sel.get("status") != "FROZEN" or sel.get("model") != model:
                raise RuntimeError(f"{model} selection not FROZEN")
            cid = sel["selected_config_id"]
            for seed in paths.SEED_SEEDS:
                tasks.append(f"r6_seed_{model}_{cid}_s{seed}")
        return sorted((_expected("search", None) if mode == "full" else []) + tasks)
    raise RuntimeError(mode)


def _validate_run(root, task_id, master, mode, selection_dir, allow_fixture=False):
    run_dir = Path(root) / task_id
    mp = run_dir / "run_manifest.json"
    if not mp.is_file():
        raise RuntimeError(f"missing run {task_id}")
    m = _read(mp)
    ident = m.get("identity", {})
    model, cid, seed = ident.get("model"), ident.get("config_id"), int(ident.get("seed", -1))
    if ident.get("task_id") != task_id:
        raise RuntimeError(f"{task_id} task_id mismatch")
    m2 = dict(m)
    if model not in cfg_mod.MODELS or cid not in paths.CONFIG_IDS:
        raise RuntimeError(f"{task_id} model/config invalid")
    run = {"path": mp, "manifest": m2, "sha256": _sha(mp)}
    expected = select_mod._expected_identity()
    v = select_mod._validate(master, model, cid, run, expected,
                             allow_fixture=allow_fixture)
    if not v["ok"]:
        raise RuntimeError(f"{task_id} validation failed: {v.get('reason')}")
    if mode in ("seed", "full") and task_id.startswith("r6_seed_"):
        sp = Path(selection_dir) / f"{model}.json"
        info = select_mod.validate_selection(sp, master, model, Path(root),
                                             allow_fixture=allow_fixture)
        sel = info["selection"]
        if sel.get("selected_config_id") != cid:
            raise RuntimeError(f"{task_id} not selected config")
        if sel.get("selected_run_manifest_sha256") != _sha(
                Path(info["runs"][cid]) / "run_manifest.json"):
            raise RuntimeError("selection source manifest mismatch")
        if sel.get("selected_checkpoint_sha256") != _sha(
                Path(info["runs"][cid]) / "checkpoints/best.pt"):
            raise RuntimeError("selection source checkpoint mismatch")
    return {
        "task_id": task_id, "status": "COMPLETE", "model": model,
        "config_id": cid, "seed": seed, "run_dir": str(run_dir),
        "run_manifest_sha256": _sha(mp),
        "checkpoint_sha256": v["checkpoint_sha256"],
        "val_metrics_sha256": v["val_metrics_sha256"],
        "val_evidence_sha256": v["val_evidence_sha256"],
        "original_status": "COMPLETE", "original_reload_ok": True,
        "fixture": bool(m.get("fixture") or ident.get("fixture")),
    }


def build(root: Path, mode: str, selection_dir, allow_fixture=False):
    master = cfg_mod.load_master()
    expected = _expected(mode, selection_dir)
    seen = {}
    for mp in sorted(Path(root).rglob("run_manifest.json")):
        m = _read(mp)
        tid = m.get("identity", {}).get("task_id")
        if tid:
            seen.setdefault(tid, []).append(str(mp.parent))
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    if dup:
        raise RuntimeError(f"duplicate task identities: {sorted(dup)}")
    runs = [_validate_run(root, t, master, mode, selection_dir,
                          allow_fixture=allow_fixture) for t in expected]
    files = []
    for r in runs:
        d = Path(r["run_dir"])
        for name in ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                     "train_log.csv"):
            p = d / name
            if p.is_file():
                files.append((p, p.relative_to(root).as_posix()))
        for name in ("best.pt", "last.pt"):
            p = d / "checkpoints" / name
            if p.is_file():
                files.append((p, p.relative_to(root).as_posix()))
    if selection_dir is not None:
        for model in cfg_mod.MODELS:
            sp = Path(selection_dir) / f"{model}.json"
            if sp.is_file():
                sel = _read(sp)
                if bool(sel.get("fixture")) != bool(allow_fixture):
                    raise RuntimeError(f"selection fixture mismatch {model}")
                if mode in ("seed", "full"):
                    files.append((sp, f"selection/{model}.json"))
    return {"mode": mode, "expected_tasks": expected, "runs": runs}, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=("search", "seed", "full"))
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.runs_root)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"output exists: {out}")
    summ, files = build(root, args.mode,
                        Path(args.selection_dir) if args.selection_dir else None,
                        allow_fixture=args.allow_fixture)
    if not files:
        raise SystemExit("no files")
    man = {
        "schema": "r2-round6-package-v1",
        "mode": args.mode, "complete": True,
        "fixture": bool(args.allow_fixture),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_sha256": paths.code_identity(),
        "expected_tasks": summ["expected_tasks"], "runs": summ["runs"],
        "n_files": len(files),
        "files": [{"path": rel, "bytes": p.stat().st_size, "sha256": _sha(p)}
                  for p, rel in files],
    }
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp, "w:gz") as tf:
        payload = json.dumps(man, ensure_ascii=False, indent=2).encode("utf-8")
        info = tarfile.TarInfo("PACKAGE_MANIFEST.json")
        info.size = len(payload); info.mtime = int(time.time())
        tf.addfile(info, io.BytesIO(payload))
        for p, rel in files:
            tf.add(p, arcname=rel, recursive=False)
    expected = {"schema": "r2-round6-package-expectation-v1",
                "mode": args.mode, "expected_tasks": summ["expected_tasks"],
                "complete": True, "fixture": bool(args.allow_fixture)}
    res = verify_mod.verify_tar(tmp, expected)
    if res["status"] != "PASS":
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"package verify failed: {res.get('problems')}")
    os.replace(tmp, out)
    paths.write_json_atomic(Path(str(out) + ".expected.json"), expected)
    paths.write_json_atomic(Path(str(out) + ".verify.json"), res)
    print(json.dumps({"status": "PASS", "mode": args.mode, "out": str(out),
                      "n_files": len(files), "sha256": _sha(out)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
