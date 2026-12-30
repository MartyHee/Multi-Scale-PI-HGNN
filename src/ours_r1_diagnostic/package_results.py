"""Strict, atomic packaging of formal P-batch outputs (full / instances / fixture test)."""
from __future__ import annotations
import argparse, hashlib, io, json, os, shutil, tarfile, time, uuid
from pathlib import Path

from . import paths, data as data_mod, integrity


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _publish_atomic(temp_to_final):
    """Publish all temp files without overwriting any existing final path.

    Uses hard links when available (atomic, no overwrite), else exclusive-create
    byte copies. On any failure removes only files created by this call.
    """
    for _, final in temp_to_final:
        if os.path.lexists(final):
            raise FileExistsError(f"refusing to overwrite existing package file: {final}")
    created = []
    try:
        for tmp, final in temp_to_final:
            try:
                os.link(tmp, final)
                created.append(final)
            except FileExistsError:
                raise
            except OSError:
                with open(final, "xb") as out, open(tmp, "rb") as inp:
                    while True:
                        chunk = inp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                    out.flush()
                    os.fsync(out.fileno())
                created.append(final)
    except Exception:
        for f in created:
            try:
                os.unlink(f)
            except OSError:
                pass
        raise
    finally:
        for tmp, _ in temp_to_final:
            try:
                if os.path.exists(tmp):
                    os.unlink(tmp)
            except OSError:
                pass


def _collect_full_members(out_root, canonical_summary, *, allow_test_fixture=False):
    out_root = Path(out_root)
    members = {}
    run_dirs = {}; summaries = {}; reports = {}
    run_files = list(integrity.REQUIRED_BUSINESS) + (
        [integrity.TEST_FIXTURE_MARKER] if allow_test_fixture else [])
    for inst in paths.INSTANCES:
        tid = paths.TASK_PREFIX + inst["instance_id"]
        rd = out_root / "runs" / tid
        probs, info = integrity.validate_run_dir(
            rd, inst, canonical_summary=canonical_summary, allow_test_fixture=allow_test_fixture)
        if probs:
            raise RuntimeError(f"run validation failed {tid}: {probs[:5]}")
        run_dirs[inst["instance_id"]] = rd
        summaries[inst["instance_id"]] = paths.read_json(rd / "increment_summary.json")
        reports[inst["instance_id"]] = paths.read_json(rd / "run_report.json")
        for fn in run_files:
            members[f"{tid}/{fn}"] = (rd / fn).read_bytes()
    agg_dir = out_root / "aggregate"
    agg_probs = integrity.validate_aggregate_dir(
        agg_dir, run_dirs=run_dirs, summaries=summaries, reports=reports,
        canonical_summary=canonical_summary, allow_test_fixture=allow_test_fixture)
    if agg_probs:
        raise RuntimeError(f"aggregate validation failed: {agg_probs[:5]}")
    agg_files = list(integrity.AGGREGATE_FILES) + (
        [integrity.TEST_FIXTURE_MARKER] if allow_test_fixture else [])
    for fn in agg_files:
        members[f"aggregate/{fn}"] = (agg_dir / fn).read_bytes()
    if allow_test_fixture:
        marker = json.dumps({
            "schema": "ours-study1-p-test-fixture-v1", "fixture": True,
            "synthetic": True, "smoke": False,
            "note": "Explicit synthetic control-flow fixture package; not formal results."},
            indent=2, sort_keys=True).encode("utf-8") + b"\n"
        members["TEST_FIXTURE.json"] = marker
    return members, out_root


def _collect_instances_members(out_root, canonical_summary):
    out_root = Path(out_root)
    members = {}
    for inst in paths.INSTANCES:
        tid = paths.TASK_PREFIX + inst["instance_id"]
        rd = out_root / "runs" / tid
        probs, info = integrity.validate_run_dir(rd, inst, canonical_summary=canonical_summary)
        if probs:
            raise RuntimeError(f"run validation failed {tid}: {probs[:5]}")
        for fn in integrity.REQUIRED_BUSINESS:
            members[f"{tid}/{fn}"] = (rd / fn).read_bytes()
    return members, out_root


def _collect_fixture_members(fixture_root):
    fixture_root = Path(fixture_root)
    marker = fixture_root / "FIXTURE.json"
    if not marker.is_file():
        raise RuntimeError("fixture package requires FIXTURE.json")
    obj = paths.read_json(marker)
    if obj.get("fixture") is not True or obj.get("smoke") not in (True, False):
        raise RuntimeError("fixture marker must set fixture=true")
    members = {}
    for p in sorted(fixture_root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and not p.name.endswith(".tmp"):
            rel = p.relative_to(fixture_root).as_posix()
            members[rel] = p.read_bytes()
    if "FIXTURE.json" not in members:
        raise RuntimeError("fixture marker missing from members")
    return members, fixture_root


def package_results(out_root, out_tar, *, mode="full"):
    out_tar = Path(out_tar)
    side = out_tar.with_name(out_tar.name + ".sha256")
    expected_p = out_tar.with_name(out_tar.name + ".expected.json")
    for p in (out_tar, side, expected_p):
        if os.path.lexists(p):
            raise SystemExit(f"refusing to overwrite existing package output: {p}")
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    if mode not in ("full", "instances", "fixture", "test_fixture"):
        raise ValueError(mode)
    canonical_summary = data_mod.validate_development_data(verify_array_files=True) \
        if mode in ("full", "test_fixture") else data_mod.validate_development_data(verify_array_files=False)
    if mode == "full":
        members, _ = _collect_full_members(out_root, canonical_summary, allow_test_fixture=False)
        fixture_flag = False; smoke_flag = False
    elif mode == "test_fixture":
        members, _ = _collect_full_members(out_root, canonical_summary, allow_test_fixture=True)
        fixture_flag = True; smoke_flag = False
    elif mode == "instances":
        members, _ = _collect_instances_members(out_root, canonical_summary)
        fixture_flag = False; smoke_flag = False
    else:
        members, _ = _collect_fixture_members(out_root)
        fixture_flag = True
        marker = json.loads(members["FIXTURE.json"])
        smoke_flag = bool(marker.get("smoke", False))
    expected_tasks = [t["task_id"] for t in preflight_tasks()]
    file_entries = []
    for rel in sorted(members):
        raw = members[rel]
        file_entries.append({"path": rel, "bytes": len(raw), "sha256": _sha_bytes(raw)})
    man = {
        "schema": "ours-study1-p-package-v1", "mode": mode,
        "complete": True, "fixture": fixture_flag, "smoke": smoke_flag,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_identity_sha256": paths.code_identity_sha(),
        "expected_tasks": expected_tasks,
        "package_filename": out_tar.name,
        "aggregate_included": mode in ("full", "test_fixture"),
        "test_fixture": mode == "test_fixture",
        "n_files": len(file_entries), "files": file_entries,
    }
    if mode in ("full", "test_fixture"):
        marker = [integrity.TEST_FIXTURE_MARKER] if mode == "test_fixture" else []
        man["required_members"] = {
            "runs": {tid: list(integrity.REQUIRED_BUSINESS) + marker for tid in expected_tasks},
            "aggregate": list(integrity.AGGREGATE_FILES) + marker,
            "package_marker": marker,
        }
    elif mode == "instances":
        man["required_members"] = {
            "runs": {tid: list(integrity.REQUIRED_BUSINESS) for tid in expected_tasks},
            "aggregate": [],
        }
    man_raw = (json.dumps(man, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    token = uuid.uuid4().hex[:10]
    tmp_tar = out_tar.with_name(f".{out_tar.name}.tmp{os.getpid()}_{token}.tar.gz")
    tmp_sha = out_tar.with_name(f".{out_tar.name}.tmp{os.getpid()}_{token}.sha256")
    tmp_exp = out_tar.with_name(f".{out_tar.name}.tmp{os.getpid()}_{token}.expected.json")
    created_tmp = [tmp_tar, tmp_sha, tmp_exp]
    try:
        with tarfile.open(tmp_tar, "w:gz") as tf:
            ti = tarfile.TarInfo("PACKAGE_MANIFEST.json"); ti.size = len(man_raw); ti.mtime = 0
            tf.addfile(ti, io.BytesIO(man_raw))
            for rel in sorted(members):
                raw = members[rel]
                ti = tarfile.TarInfo(rel); ti.size = len(raw); ti.mtime = 0
                tf.addfile(ti, io.BytesIO(raw))
        # Verify temp package content independently before publication.
        from . import verify_package as vp
        tmp_sha_val = paths.sha256_file(tmp_tar)
        vres = vp.verify_package(tmp_tar, expected_sha=tmp_sha_val, mode=mode,
                                 check_adjacent=False, require_final_name=out_tar.name)
        if vres.get("result") != "PASS":
            raise RuntimeError(f"temp package verification failed: {vres.get('problems', [])[:5]}")
        expected_doc = {
            "schema": "ours-study1-p-package-expectation-v1", "mode": mode,
            "complete": True, "fixture": fixture_flag, "smoke": smoke_flag,
            "expected_tasks": expected_tasks, "n_files": len(file_entries),
            "package_filename": out_tar.name, "package_sha256": tmp_sha_val,
        }
        tmp_sha.write_bytes(f"{tmp_sha_val}  {out_tar.name}\n".encode("utf-8"))
        tmp_exp.write_bytes((json.dumps(expected_doc, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        _publish_atomic([(tmp_tar, out_tar), (tmp_sha, side), (tmp_exp, expected_p)])
    finally:
        for t in created_tmp:
            try:
                if os.path.exists(t):
                    os.unlink(t)
            except OSError:
                pass
    final_sha = paths.sha256_file(out_tar)
    print(json.dumps({"package": str(out_tar), "sha256": final_sha, "mode": mode,
                      "n_files": len(file_entries), "sidecar": str(side),
                      "expected": str(expected_p)}, ensure_ascii=False))
    return 0


def preflight_tasks():
    from . import preflight as pf
    return pf._expected_batch_tasks()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(paths.ROUND_ROOT))
    ap.add_argument("--out-tar", required=True)
    ap.add_argument("--mode", choices=("full", "instances", "fixture"), default="full")
    args = ap.parse_args(argv)
    return package_results(args.out_root, args.out_tar, mode=args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
