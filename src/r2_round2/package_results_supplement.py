"""Package round-2 results including reload-supplement records and failure evidence.

Tree runs keep the original package_results validator (delegated).  DeepONet
runs are qualified through the shared eligibility entry; supplemented runs
archive their original FAILED_ACCEPTANCE manifest, original evidence, record
sidecar and tool identity.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

from . import config as cfg_mod
from . import package_results as orig_package
from . import paths
from . import supplement_common as sc
from . import supplement_eligibility as elig


def _sha(p: Path) -> str:
    return orig_package._sha(p)


def _read(p: Path):
    return orig_package._read(p)


def _expected(mode: str, selection_dir: Path | None):
    if mode == "search":
        return [f"r2_search_{m}_{c}_s20261117"
                for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS]
    if mode in ("seed", "full"):
        if selection_dir is None:
            raise RuntimeError("seed/full requires --selection-dir")
        tasks = []
        for model in ("extratrees", "xgboost", "deeponet"):
            sp = selection_dir / f"{model}.json"
            if not sp.is_file():
                raise RuntimeError(f"missing selection {sp}")
            sel = _read(sp)
            if model == "deeponet":
                if sel.get("status") != sc.SELECTION_FROZEN_SUPPLEMENT:
                    raise RuntimeError("deeponet selection is not FROZEN_SUPPLEMENT v2")
            else:
                if sel.get("status") != "FROZEN":
                    raise RuntimeError(f"{model} selection not FROZEN")
            cid = sel["selected_config_id"]
            for seed in (20261118, 20261119):
                tasks.append(f"r2_seed_{model}_{cid}_s{seed}")
        return sorted((_expected("search", None) if mode == "full" else []) + tasks)
    raise RuntimeError(mode)


_TASK_RE = re.compile(r"^r2_(search|seed)_(extratrees|xgboost|histgb|deeponet)_(C[1-4])_s(2026111[789])$")


def _parse_task(task_id):
    m = _TASK_RE.match(task_id)
    if not m:
        raise RuntimeError(f"invalid task id {task_id}")
    stage, model, cid, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
    if stage == "search" and seed != 20261117:
        raise RuntimeError(f"search task seed mismatch {task_id}")
    if stage == "seed" and seed not in (20261118, 20261119):
        raise RuntimeError(f"seed task seed mismatch {task_id}")
    return stage, model, cid, seed


def _validate_run(root: Path, task_id: str, master, mode: str, selection_dir,
                  supplement_root: Path, ctx, deep_sel: dict | None,
                  allow_fixture=False):
    stage, model, cid, seed = _parse_task(task_id)
    d = root / task_id
    mp = d / "run_manifest.json"
    if not mp.is_file():
        raise RuntimeError(f"missing run {task_id}")
    if model != "deeponet":
        m = _read(mp)
        is_fix = bool(m.get("fixture") or m.get("identity", {}).get("fixture"))
        if bool(is_fix) != bool(allow_fixture):
            raise RuntimeError(f"{task_id} fixture flag mismatch")
        v = orig_package._validate(root, task_id, master, mode, selection_dir,
                                   allow_fixture=allow_fixture)
        v = dict(v)
        v.update({"original_status": "COMPLETE", "original_reload_ok": True,
                  "eligibility": sc.ELIG_ORIGINAL_COMPLETE,
                  "supplement_record": None, "reload_record": None,
                  "complete_review_record": None,
                  "original_state_evidence": {
                      "manifest_status": "COMPLETE",
                      "manifest_reload_ok": True,
                      "val_metrics_reload_ok": True,
                      "run_manifest_sha256": v["run_manifest_sha256"],
                      "checkpoint_sha256": v["checkpoint_sha256"]}})
        return v
    m = _read(mp)
    ident = m.get("identity", {})
    if ident.get("task_id") != task_id:
        raise RuntimeError(f"{task_id} task_id mismatch")
    if ident.get("stage") != stage or int(ident.get("seed", -1)) != seed:
        raise RuntimeError(f"{task_id} stage/seed mismatch")
    res = elig.validate_eligible_run(d, master, "deeponet", cid, seed, stage,
                                     Path(supplement_root), ctx=ctx,
                                     allow_fixture=allow_fixture)
    core = res["core"]
    sup = res["supplement"]
    review = res.get("complete_review")
    rec_info = res.get("record")
    if mode in ("seed", "full") and stage == "seed":
        if deep_sel is None:
            raise RuntimeError("deeponet seed package requires validated selection")
        if deep_sel["selected_config_id"] != cid:
            raise RuntimeError(f"{task_id} not selected config")
    rec_entry = None
    if rec_info is not None:
        rec_entry = {
            "relpath": rec_info["record_relpath"],
            "path": f"supplement/records/{rec_info['record_relpath']}",
            "sha256": rec_info["record_sha256"],
            "sidecar_sha256": rec_info["sidecar_sha256"],
            "tool_version": rec_info["tool_version"],
            "tool_sha256": rec_info["tool_sha256"],
            "review_kind": rec_info["review_kind"],
            "original_status": rec_info["original_status"],
            "original_reload_ok": bool(rec_info["original_reload_ok"]),
        }
    sup_entry = rec_entry if res["eligibility"] == sc.ELIG_SUPPLEMENTED else None
    review_entry = (rec_entry if res["eligibility"] == sc.ELIG_COMPLETE_REVIEWED
                    else None)
    return {
        "task_id": task_id,
        "status": "SUPPLEMENTED" if res["eligibility"] == sc.ELIG_SUPPLEMENTED else "COMPLETE",
        "original_status": core["original_status"],
        "original_reload_ok": bool(core["original_reload_ok"]),
        "eligibility": res["eligibility"],
        "model": "deeponet", "config_id": cid, "seed": seed,
        "run_dir": str(d),
        "run_manifest_sha256": core["manifest_sha256"],
        "checkpoint_sha256": core["checkpoint_sha256"]["best"],
        "val_metrics_sha256": core["val_metrics_sha256"],
        "val_evidence_sha256": core["val_evidence_sha256"],
        "reload_record": rec_entry,
        "supplement_record": sup_entry,
        "complete_review_record": review_entry,
        "original_state_evidence": {
            "manifest_status": core["original_status"],
            "manifest_reload_ok": bool(core["original_reload_ok"]),
            "val_metrics_reload_ok": core["val_metrics"].get("reload_ok"),
            "recompute_abs_diff": core["recompute_abs_diff"],
            "run_manifest_sha256": core["manifest_sha256"],
            "val_metrics_sha256": core["val_metrics_sha256"],
            "val_evidence_sha256": core["val_evidence_sha256"],
        },
    }


def build(root: Path, mode: str, selection_dir, supplement_root, allow_fixture=False):
    master = cfg_mod.load_master()
    ctx = elig.prepare_context()
    expected = _expected(mode, selection_dir)
    seen = {}
    for mp in sorted(Path(root).rglob("run_manifest.json")):
        m = _read(mp); tid = m.get("identity", {}).get("task_id")
        if tid:
            seen.setdefault(tid, []).append(str(mp.parent))
    dup = {k: v for k, v in seen.items() if len(v) > 1}
    if dup:
        raise RuntimeError(f"duplicate task identities: {sorted(dup)}")
    deep_sel = None
    if mode in ("seed", "full") and selection_dir is not None:
        present_sel = {p.name for p in Path(selection_dir).glob("*.json")}
        if mode == "full":
            req = {"extratrees.json", "xgboost.json", "histgb.json", "deeponet.json"}
            if present_sel != req:
                raise RuntimeError(
                    f"full package requires exactly the four selection files; "
                    f"missing={sorted(req - present_sel)} extra={sorted(present_sel - req)}")
        sp = selection_dir / "deeponet.json"
        deep_sel = elig.validate_selection_v2(
            sp, master, Path(root), Path(supplement_root), model="deeponet",
            ctx=ctx, allow_fixture=allow_fixture)
    runs = []
    for t in expected:
        runs.append(_validate_run(root, t, master, mode, selection_dir,
                                  Path(supplement_root), ctx, deep_sel,
                                  allow_fixture=allow_fixture))
    files = []
    supplement_any = False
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
        rec = r.get("reload_record")
        if rec is not None:
            supplement_any = True
            rdir = Path(supplement_root) / r["task_id"]
            for fn in ("record.json", "record.sha256"):
                p = rdir / fn
                if not p.is_file():
                    raise RuntimeError(f"missing reload record file {p}")
                files.append((p, f"supplement/records/{r['task_id']}/{fn}"))
    if selection_dir is not None:
        for p in sorted(Path(selection_dir).glob("*.json")):
            sel = _read(p)
            if not isinstance(sel.get("fixture"), bool) \
                    or sel["fixture"] != bool(allow_fixture):
                raise RuntimeError(f"selection fixture flag mismatch: {p.name}")
            files.append((p, f"selection/{p.name}"))
    return {"mode": mode, "expected_tasks": expected, "runs": runs,
            "supplement_any": supplement_any}, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", required=True, choices=("search", "seed", "full"))
    ap.add_argument("--selection-dir", default=None)
    ap.add_argument("--supplement-root", required=True)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    root = Path(args.runs_root); out = Path(args.out)
    if out.exists() and not args.replace:
        raise SystemExit(f"output exists: {out}")
    summ, files = build(root, args.mode,
                        Path(args.selection_dir) if args.selection_dir else None,
                        Path(args.supplement_root), allow_fixture=args.allow_fixture)
    if not files:
        raise SystemExit("no files")
    tmpdir = Path(tempfile.mkdtemp(prefix="r2_pkg_supp_"))
    try:
        tool = sc.tool_identity()
        tool_path = tmpdir / "tool_manifest.json"
        paths.write_json_atomic(tool_path, tool)
        files = list(files) + [(tool_path, "supplement/tool_manifest.json")]
        man = {
            "schema": sc.PACKAGE_SCHEMA, "mode": args.mode,
            "complete": True,
            "fixture": bool(args.allow_fixture),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runs_root": root.as_posix(), "expected_tasks": summ["expected_tasks"],
            "runs": summ["runs"],
            "supplement_tool": sc.tool_summary(),
            "n_files": len(files),
            "files": [{"path": rel, "bytes": p.stat().st_size, "sha256": _sha(p)}
                      for p, rel in files],
        }
        tmp = out.with_name(out.name + ".tmp")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tmp, "w:gz") as tf:
            payload = json.dumps(man, ensure_ascii=False, indent=2).encode("utf-8")
            info = tarfile.TarInfo("PACKAGE_MANIFEST.json"); info.size = len(payload)
            info.mtime = int(time.time()); tf.addfile(info, io.BytesIO(payload))
            for p, rel in files:
                tf.add(p, arcname=rel, recursive=False)
        from . import verify_results_supplement as verify_reload
        expected = {
            "schema": "r2-package-expectation-v1", "mode": args.mode,
            "expected_tasks": summ["expected_tasks"], "complete": True,
            "fixture": bool(args.allow_fixture),
            "package_schema": sc.PACKAGE_SCHEMA}
        res = verify_reload.verify_tar(tmp, expected)
        if res["status"] != "PASS":
            raise SystemExit(f"package verify failed: {res.get('problems')}")
        resident_env = os.environ.get("R2_S5_RESIDENT_BYTES")
        if resident_env:
            resident = int(resident_env)
            tmp_bytes = tmp.stat().st_size
            if resident <= 0 or tmp_bytes <= 0:
                raise SystemExit("S5 capacity requires measured resident and temp package")
            if resident > 16 * 1024 ** 3 or tmp_bytes > 8 * 1024 ** 3:
                raise SystemExit(f"S5 capacity stop: resident={resident} temp={tmp_bytes}")
        os.replace(tmp, out)
        paths.write_json_atomic(Path(str(out) + ".expected.json"), expected)
        paths.write_json_atomic(Path(str(out) + ".verify.json"), res)
        print(json.dumps({"status": "PASS", "mode": args.mode, "out": str(out),
                          "n_files": len(files), "sha256": _sha(out),
                          "supplement_any": summ["supplement_any"]},
                         ensure_ascii=False))
        return 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
