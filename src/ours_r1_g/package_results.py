"""G results archive: code-defined member set, temp verification, atomic publish with sidecars."""
from __future__ import annotations
import argparse, hashlib, io, json, os, shutil, tarfile, tempfile, time
from pathlib import Path
from . import paths, integrity, g0_reference, make_tasks, aggregate as agg_mod

AGG_FILES = ("aggregate_report.json", "variant_task_overall.csv", "increment_scopes.csv",
             "increment_components.csv", "ry_analysis.csv", "validation.json", "SHA256SUMS.txt")
G0_FILES = ("G0_REFERENCE.json", "G0_REFERENCE.npz")


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def package_mode_to_internal(mode):
    return agg_mod.internal_mode_for_package(mode)


def required_member_declaration(allow_test_fixture):
    """Code-defined required member declaration (never trust a package's own claim)."""
    marker = paths.TEST_FIXTURE_MARKER
    tasks = [t["task_id"] for t in make_tasks.initial_tasks()]
    return {
        "runs": {t: list(integrity.TRAIN_EVIDENCE_FILES) + ([marker] if allow_test_fixture else [])
                 for t in tasks},
        "diagnostics": {t: list(integrity.DIAG_ARTIFACTS) + [integrity.DIAG_COMPLETE, "artifacts.json"] +
                        ([marker] if allow_test_fixture else []) for t in tasks},
        "aggregate": list(AGG_FILES) + ([marker] if allow_test_fixture else []),
        "g0_reference": list(G0_FILES),
        "package_marker": [marker] if allow_test_fixture else [],
    }


def expected_member_paths(allow_test_fixture):
    decl = required_member_declaration(allow_test_fixture)
    out = set(decl["g0_reference"]) | set(decl["package_marker"])
    for t, files in decl["runs"].items():
        out.update(f"runs/{t}/{fn}" for fn in files)
    for t, files in decl["diagnostics"].items():
        out.update(f"diagnostics/{t}/{fn}" for fn in files)
    out.update(f"aggregate/{fn}" for fn in decl["aggregate"])
    return out


def _collect(out_root, summary, *, allow_test_fixture=False, g0_record=None):
    out_root = Path(out_root)
    members = {}
    expected_tasks = [t["task_id"] for t in make_tasks.initial_tasks()]
    for t in make_tasks.initial_tasks():
        tid = t["task_id"]
        tr = out_root / "runs" / tid
        di = out_root / "diagnostics" / tid
        if not tr.is_dir() or not di.is_dir():
            raise RuntimeError(f"missing training/diagnostic dir for {tid}")
        if allow_test_fixture:
            for d in (tr, di):
                mp = d / paths.TEST_FIXTURE_MARKER
                if not mp.is_file() or paths.read_json(mp).get("fixture") is not True:
                    raise RuntimeError(f"missing test fixture marker in {d}")
        for fn in integrity.TRAIN_EVIDENCE_FILES:
            p = tr / fn
            if not p.is_file():
                raise RuntimeError(f"missing training member {tid}/{fn}")
            members[f"runs/{tid}/{fn}"] = p.read_bytes()
        if allow_test_fixture:
            members[f"runs/{tid}/{paths.TEST_FIXTURE_MARKER}"] = (tr / paths.TEST_FIXTURE_MARKER).read_bytes()
        for fn in list(integrity.DIAG_ARTIFACTS) + [integrity.DIAG_COMPLETE, "artifacts.json"]:
            p = di / fn
            if not p.is_file():
                raise RuntimeError(f"missing diagnostic member {tid}/{fn}")
            members[f"diagnostics/{tid}/{fn}"] = p.read_bytes()
        if allow_test_fixture:
            members[f"diagnostics/{tid}/{paths.TEST_FIXTURE_MARKER}"] = (di / paths.TEST_FIXTURE_MARKER).read_bytes()
    agg = out_root / "aggregate"
    if not agg.is_dir():
        raise RuntimeError("missing aggregate directory")
    for fn in AGG_FILES:
        p = agg / fn
        if not p.is_file():
            raise RuntimeError(f"missing aggregate file {fn}")
        members[f"aggregate/{fn}"] = p.read_bytes()
    if allow_test_fixture:
        mp = agg / paths.TEST_FIXTURE_MARKER
        if not mp.is_file():
            raise RuntimeError("missing aggregate TEST_FIXTURE marker")
        members[f"aggregate/{paths.TEST_FIXTURE_MARKER}"] = mp.read_bytes()
    if g0_record is None:
        if allow_test_fixture:
            raise RuntimeError("test fixture packaging requires explicit synthetic G0 record")
        g0_record = g0_reference.unified_g0_record(summary)
    else:
        if not allow_test_fixture or not g0_record.get("test_fixture") or not g0_record.get("fixture"):
            raise RuntimeError("G0 override only for explicit test fixture")
    import numpy as np
    arrays = g0_record["arrays"]
    canon = g0_reference.canonical_arrays_digest(arrays)
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    source = g0_record.get("source", {})
    if not allow_test_fixture:
        source = {k: source.get(k) for k in ("R5_archive_sha256", "P_archive_sha256",
                                             "R5_member", "P_member")}
    g0_meta = {
        "schema": "ours-study1-g-g0-reference-v1", "variant_id": "G0",
        "seed": paths.INITIAL_SEED, "fixture": bool(allow_test_fixture),
        "test_fixture": bool(allow_test_fixture),
        "source": source,
        "raw_validation": g0_record.get("raw_validation"),
        "roles_p0": g0_record.get("roles_p0"),
        "canonical_arrays_sha256": canon,
        "timing": g0_record.get("timing"),
        "arrays_file": "G0_REFERENCE.npz", "arrays_sha256": _sha_bytes(buf.getvalue()),
        "arrays_bytes": len(buf.getvalue()),
        "G0_values": None if allow_test_fixture else paths.G0_P0_RECORD,
        "verification_scope": ("test_fixture_synthetic" if allow_test_fixture else
                               "online_R5_P_package_and_canonical_digest_verified"),
    }
    members["G0_REFERENCE.npz"] = buf.getvalue()
    members["G0_REFERENCE.json"] = (json.dumps(g0_meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    if allow_test_fixture:
        members[paths.TEST_FIXTURE_MARKER] = (json.dumps({
            "schema": "ours-study1-g-test-fixture-v1", "fixture": True, "synthetic": True,
            "smoke": False, "note": "Explicit synthetic G package fixture; not formal results."},
            ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    expected = expected_member_paths(allow_test_fixture)
    if set(members) != expected:
        raise RuntimeError(f"collected member set differs from code-defined required members: "
                           f"missing={sorted(expected-set(members))[:5]} extra={sorted(set(members)-expected)[:5]}")
    files = [{"path": k, "sha256": _sha_bytes(v), "bytes": len(v)} for k, v in sorted(members.items())]
    return members, files, expected_tasks


def _tar_bytes(members, manifest):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name in sorted(members):
            ti = tarfile.TarInfo(name); data = members[name]
            ti.size = len(data); ti.mode = 0o644; ti.mtime = 0
            tf.addfile(ti, io.BytesIO(data))
        mb = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ti = tarfile.TarInfo("PACKAGE_MANIFEST.json"); ti.size = len(mb); ti.mode = 0o644; ti.mtime = 0
        tf.addfile(ti, io.BytesIO(mb))
    return buf.getvalue()


def _publish_atomic(items):
    created = []
    try:
        for tmp, final in items:
            if os.path.lexists(final):
                raise FileExistsError(f"refusing to overwrite existing output: {final}")
            try:
                os.link(tmp, final)
            except OSError:
                fd = os.open(final, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(Path(tmp).read_bytes())
            created.append(final)
        for tmp, _ in items:
            try:
                if os.path.lexists(tmp):
                    os.unlink(tmp)
            except Exception:
                pass
    except BaseException:
        for f in created:
            try:
                if os.path.lexists(f):
                    os.unlink(f)
            except Exception:
                pass
        for tmp, _ in items:
            try:
                if os.path.lexists(tmp):
                    os.unlink(tmp)
            except Exception:
                pass
        raise


def package_results(out_root, out_path, mode="full", *, summary=None, g0_record=None):
    if mode not in ("full", "test_fixture"):
        raise ValueError(f"unsupported package mode {mode}")
    allow = mode == "test_fixture"
    internal = package_mode_to_internal(mode)
    out_path = Path(out_path)
    summary = summary or __import__("src.ours_r1_g.data", fromlist=["validate_data"]).validate_data()
    members, files, expected_tasks = _collect(out_root, summary, allow_test_fixture=allow,
                                              g0_record=g0_record)
    declaration = required_member_declaration(allow)
    manifest = {
        "schema": paths.SCHEMA_PACKAGE, "mode": mode, "internal_mode": internal,
        "fixture": bool(allow), "smoke": False, "test_fixture": bool(allow),
        "complete": True, "code_identity_sha256": paths.code_identity_sha(),
        "batch_id": paths.BATCH_ID, "seed": paths.INITIAL_SEED,
        "expected_tasks": expected_tasks, "expected_variants": list(paths.TRAIN_VARIANTS),
        "n_files": len(files), "files": files,
        "package_filename": out_path.name,
        "required_members": declaration,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = _tar_bytes(members, manifest)
    pkg_sha = _sha_bytes(payload)
    sidecar_text = f"{pkg_sha}  {out_path.name}\n"
    expected = {
        "schema": "ours-study1-g-package-expectation-v1", "package_filename": out_path.name,
        "package_sha256": pkg_sha, "package_bytes": len(payload),
        "sidecar_filename": out_path.name + ".sha256", "sidecar_text": sidecar_text,
        "mode": mode, "internal_mode": internal,
        "fixture": bool(allow), "smoke": False, "test_fixture": bool(allow),
        "n_files": len(files), "expected_tasks": expected_tasks,
        "code_identity_sha256": paths.code_identity_sha(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_path, out_path.with_name(out_path.name + ".sha256"),
              out_path.with_name(out_path.name + ".expected.json")):
        if os.path.lexists(p):
            raise FileExistsError(f"refusing to overwrite existing package output: {p}")
    tmpdir = Path(tempfile.mkdtemp(prefix=".g_pkg_", dir=str(out_path.parent)))
    try:
        tmp_pkg = tmpdir / out_path.name
        tmp_side = tmpdir / (out_path.name + ".sha256")
        tmp_exp = tmpdir / (out_path.name + ".expected.json")
        tmp_pkg.write_bytes(payload)
        tmp_side.write_text(sidecar_text, encoding="utf-8")
        tmp_exp.write_text(json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        from . import verify_package as vp
        res = vp.verify_package(tmp_pkg, pkg_sha, mode=mode, check_adjacent=False, summary=summary)
        if res.get("result") != "PASS":
            raise RuntimeError(f"temp package verification failed: {res.get('problems', [])[:5]}")
        _publish_atomic([(tmp_pkg, out_path), (tmp_side, out_path.with_name(out_path.name + ".sha256")),
                         (tmp_exp, out_path.with_name(out_path.name + ".expected.json"))])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return {"package": str(out_path), "sha256": pkg_sha, "mode": mode,
            "n_files": len(files), "sidecar": str(out_path.with_name(out_path.name + ".sha256")),
            "expected": str(out_path.with_name(out_path.name + ".expected.json"))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--mode", choices=("full",), default="full")
    args = ap.parse_args(argv)
    res = package_results(args.out_root, args.package, mode=args.mode)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
