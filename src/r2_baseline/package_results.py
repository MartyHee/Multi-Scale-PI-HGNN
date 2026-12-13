"""Build a verified result archive with an explicit batch expectation.

A complete package must match an externally specified batch: every expected
task present exactly once, formal status COMPLETE, required evidence and
checkpoints present, and hashes consistent.  Partial/failed diagnostics are
allowed only in ``diagnostic`` mode and are never labelled complete.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Dict, List

from . import config as cfg_mod
from . import paths

NEURAL_SEARCH = [f"r2_search_{m}_{c}_s20261117"
                 for m in cfg_mod.NEURAL_MODELS for c in cfg_mod.CONFIG_IDS]
RIDGE_SEARCH = [f"r2_search_ridge_pod_{c}" for c in cfg_mod.CONFIG_IDS]


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _expected_tasks(mode: str, selection_dir: Path | None) -> List[str]:
    if mode == "first":
        return ["r2_search_mlp_C1_s20261117"]
    if mode == "search":
        return sorted(NEURAL_SEARCH + RIDGE_SEARCH)
    if mode == "seed":
        if selection_dir is None:
            raise RuntimeError("seed package requires --selection-dir")
        tasks = []
        for model in cfg_mod.NEURAL_MODELS:
            sel = _read(selection_dir / f"{model}.json")
            if sel.get("status") != "FROZEN":
                raise RuntimeError(f"{model} selection is not FROZEN")
            cid = sel["selected_config_id"]
            for seed in (20261118, 20261119):
                tasks.append(f"r2_seed_{model}_{cid}_s{seed}")
        return sorted(tasks)
    if mode == "full":
        return sorted(NEURAL_SEARCH + RIDGE_SEARCH + _expected_tasks("seed", selection_dir))
    if mode == "diagnostic":
        return []
    raise RuntimeError(f"unknown package mode {mode}")


def _validate_run(root: Path, task_id: str, master, mode: str,
                  selection_dir: Path | None) -> dict:
    run_dir = root / task_id
    man_path = run_dir / "run_manifest.json"
    if not man_path.is_file():
        raise RuntimeError(f"missing run manifest: {task_id}")
    man = _read(man_path)
    ident = man.get("identity", {})
    if man.get("status") != "COMPLETE":
        raise RuntimeError(f"{task_id} status is {man.get('status')}")
    if ident.get("mode") != "formal" or ident.get("task_id") != task_id:
        raise RuntimeError(f"{task_id} is not a formal matching run")
    model = ident.get("model")
    cid = ident.get("config_id")
    seed = ident.get("seed")
    if model in cfg_mod.NEURAL_MODELS:
        resolved = cfg_mod.resolve_neural(master, model, cid)
        if ident.get("config_sha256") != cfg_mod.config_hash(resolved):
            raise RuntimeError(f"{task_id} config hash mismatch")
        if int(seed) not in (20261117, 20261118, 20261119):
            raise RuntimeError(f"{task_id} invalid seed")
        ck = run_dir / "checkpoints/best.pt"
        last = run_dir / "checkpoints/last.pt"
        if not ck.is_file() or not last.is_file():
            raise RuntimeError(f"{task_id} missing best/last checkpoint")
        ck_rec = man.get("checkpoint_sha256", {})
        if ck_rec.get("best") != _sha_file(ck) or ck_rec.get("last") != _sha_file(last):
            raise RuntimeError(f"{task_id} checkpoint SHA mismatch")
    elif model == "ridge_pod":
        resolved = cfg_mod.resolve_ridge(master, cid)
        if ident.get("config_sha256") != cfg_mod.config_hash(resolved):
            raise RuntimeError(f"{task_id} config hash mismatch")
        ck = run_dir / "checkpoints/ridge_pod.npz"
        if not ck.is_file() or man.get("checkpoint_sha256") != _sha_file(ck):
            raise RuntimeError(f"{task_id} ridge bundle missing/SHA mismatch")
    else:
        raise RuntimeError(f"{task_id} unknown model")
    for name in ("val_metrics.json", "val_errors.npz"):
        if not (run_dir / name).is_file():
            raise RuntimeError(f"{task_id} missing {name}")
    for key in ("dataset_manifest_sha256", "t3_stats_sha256",
                "data_spec_sha256", "loader_sha256"):
        if ident.get(key) != paths.EXPECTED[key]:
            raise RuntimeError(f"{task_id} {key} mismatch")
    if mode in ("seed", "full") and selection_dir is not None \
            and task_id.startswith("r2_seed_") and model in cfg_mod.NEURAL_MODELS:
        sel_path = selection_dir / f"{model}.json"
        if not sel_path.is_file():
            raise RuntimeError(f"missing selection for {model}")
        sel = _read(sel_path)
        if sel.get("status") != "FROZEN" or sel.get("selected_config_id") != cid:
            raise RuntimeError(f"{task_id} not the frozen selected config")
    return {"task_id": task_id, "status": man.get("status"),
            "model": model, "config_id": cid, "seed": seed,
            "run_dir": str(run_dir), "run_manifest_sha256": _sha_file(man_path),
            "checkpoint_sha256": man.get("checkpoint_sha256")}


def _collect_files(run_dir: Path) -> List[Path]:
    files = []
    for name in ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                 "train_log.csv"):
        p = run_dir / name
        if p.is_file():
            files.append(p)
    for name in ("best.pt", "last.pt", "ridge_pod.npz"):
        p = run_dir / "checkpoints" / name
        if p.is_file():
            files.append(p)
    return files


def build(root: Path, mode: str, selection_dir: Path | None) -> tuple[dict, list]:
    master = cfg_mod.load_master()
    if mode == "diagnostic":
        expected = []
        runs = []
        for man_path in sorted(root.rglob("run_manifest.json")):
            man = _read(man_path)
            runs.append({"task_id": man.get("identity", {}).get("task_id"),
                         "status": man.get("status"),
                         "run_dir": str(man_path.parent)})
    else:
        expected = _expected_tasks(mode, selection_dir)
        if not expected:
            raise RuntimeError("empty expected task list")
        seen = {}
        for p in sorted(root.rglob("run_manifest.json")):
            m = _read(p)
            tid = m.get("identity", {}).get("task_id")
            if tid:
                seen.setdefault(tid, []).append(str(p.parent))
        dup = {k: v for k, v in seen.items() if len(v) > 1}
        if dup:
            raise RuntimeError(f"duplicate task identities in runs root: {sorted(dup)}")
        runs = [_validate_run(root, t, master, mode, selection_dir) for t in expected]
        ids = [r["task_id"] for r in runs]
        if len(ids) != len(set(ids)):
            raise RuntimeError("duplicate task identity in package")
    files = []
    for r in runs:
        run_dir = Path(r["run_dir"])
        for p in _collect_files(run_dir):
            files.append((p, p.relative_to(root).as_posix()))
    if selection_dir is not None:
        for p in sorted(selection_dir.glob("*.json")):
            files.append((p, f"selection/{p.name}"))
    return {"mode": mode, "expected_tasks": expected, "runs": runs}, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True,
                    choices=("first", "search", "seed", "full", "diagnostic"))
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.runs_root)
    out = Path(args.out)
    if out.exists() and not args.replace:
        raise SystemExit(f"output exists; refusing to overwrite: {out}")
    summary, files = build(root, args.mode, Path(args.selection_dir) if args.selection_dir else None)
    if not files:
        raise SystemExit("no result files found")
    manifest = {
        "schema": "r2-results-package-v1",
        "mode": args.mode,
        "complete": args.mode != "diagnostic",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs_root": root.as_posix(),
        "expected_tasks": summary["expected_tasks"],
        "runs": summary["runs"],
        "n_files": len(files),
        "files": [{"path": rel, "bytes": p.stat().st_size, "sha256": _sha_file(p)}
                  for p, rel in files],
    }
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp, "w:gz") as tf:
        payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
        info = tarfile.TarInfo("PACKAGE_MANIFEST.json")
        info.size = len(payload)
        info.mtime = int(time.time())
        tf.addfile(info, io.BytesIO(payload))
        for p, rel in files:
            tf.add(p, arcname=rel, recursive=False)
    from .verify_package import verify
    result = verify(tmp)
    if result["status"] != "PASS":
        raise SystemExit(f"temporary package failed verification: {result}")
    os.replace(tmp, out)
    paths.write_json_atomic(Path(str(out) + ".expected.json"), {
        "schema": "r2-package-expectation-v1",
        "mode": args.mode,
        "expected_tasks": summary["expected_tasks"],
        "complete": args.mode != "diagnostic",
    })
    print(json.dumps({"status": "PASS", "mode": args.mode,
                      "out": str(out), "n_files": len(files),
                      "sha256": _sha_file(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
