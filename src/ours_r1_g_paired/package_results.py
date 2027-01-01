"""Paired G results archive: 12-instance context, code-defined members, temp verify, atomic publish."""
from __future__ import annotations
import argparse, hashlib, io, json, os, shutil, tarfile, tempfile, time
from pathlib import Path
import numpy as np

from . import paths, integrity, g0_reference, make_tasks, aggregate as agg_mod

AGG_FILES = ("aggregate_report.json", "validation.json", "variant_seed_overall.csv",
             "paired_contrasts.csv", "paired_summary.csv", "increment_scopes.csv",
             "increment_components.csv", "ry_analysis.csv", "design_focus.csv",
             "family_focus.csv", "raw_group_focus.csv", "load_sensitivity.csv", "SHA256SUMS.txt")
G0_EXTRA = ("json", "npz", "val_errors.npz")
INITIAL_FILES = ("meta.json", "arrays.npz", "val_errors.npz")


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def package_mode_to_internal(mode):
    return agg_mod.internal_mode_for_package(mode)


def required_member_declaration(allow_test_fixture):
    marker = paths.TEST_FIXTURE_MARKER
    tasks = [t["task_id"] for t in make_tasks.all_tasks()]
    decl = {
        "runs": {t: list(integrity.TRAIN_EVIDENCE_FILES) + ([marker] if allow_test_fixture else [])
                 for t in tasks},
        "diagnostics": {t: list(integrity.DIAG_ARTIFACTS) + [integrity.DIAG_COMPLETE, "artifacts.json"] +
                        ([marker] if allow_test_fixture else []) for t in tasks},
        "aggregate": list(AGG_FILES) + ([marker] if allow_test_fixture else []),
        "g0_references": {f"G0_REFERENCES/G0_REFERENCE_s{s}.{ext}" for s in paths.ALL_SEEDS for ext in G0_EXTRA},
        "initial_seed": {f"INITIAL_SEED/{v}/{fn}" for v in paths.TRAIN_VARIANTS for fn in INITIAL_FILES},
        "package_marker": [marker] if allow_test_fixture else [],
    }
    return {k: (sorted(v) if isinstance(v, set) else v) for k, v in decl.items()}


def expected_member_paths(allow_test_fixture):
    decl = required_member_declaration(allow_test_fixture)
    out = set(decl["g0_references"]) | set(decl["initial_seed"]) | set(decl["package_marker"])
    for t, files in decl["runs"].items():
        out.update(f"runs/{t}/{fn}" for fn in files)
    for t, files in decl["diagnostics"].items():
        out.update(f"diagnostics/{t}/{fn}" for fn in files)
    out.update(f"aggregate/{fn}" for fn in decl["aggregate"])
    return out


def _npz_bytes(arrays):
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _raw_val_errors_bytes(seed, variant, rec, allow):
    if allow:
        return _npz_bytes(rec["val_errors"])
    import tarfile
    if variant == "G0":
        ref = paths.G0_SEED_REFERENCE[int(seed)]
        with tarfile.open(paths.ROUND5_ARCHIVE, "r:gz") as tf:
            return tf.extractfile(f"{ref['r5_task_id']}/val_errors.npz").read()
    tid = f"study1g_{variant}_s{paths.INITIAL_SEED}"
    with tarfile.open(paths.INITIAL_SCREEN_PACKAGE, "r:gz") as tf:
        return tf.extractfile(f"runs/{tid}/val_errors.npz").read()


def _record_meta(rec, arrays_bytes, ve_bytes, allow):
    arrays = rec["arrays"]
    canon = g0_reference.canonical_arrays_digest(arrays)
    source = rec.get("source", {})
    if not allow:
        if rec["variant_id"] == "G0":
            source = {k: source.get(k) for k in ("R5_archive_sha256", "P_archive_sha256", "R5_member", "P_member")}
        else:
            source = {k: source.get(k) for k in (
                "initial_screen_package", "initial_screen_package_sha256",
                "initial_screen_code_identity", "initial_screen_sync_manifest_sha256",
                "training_manifest_sha256", "val_metrics_sha256",
                "diagnostic_report_sha256", "increment_npz_sha256")}
    return {
        "schema": ("ours-study1-g-paired-g0-reference-v1" if rec["variant_id"] == "G0"
                   else "ours-study1-g-paired-initial-record-v1"),
        "variant_id": rec["variant_id"], "seed": int(rec["seed"]),
        "fixture": bool(allow), "test_fixture": bool(allow),
        "source": source,
        "raw_validation": rec.get("raw_validation"),
        "roles_p0": rec.get("roles_p0"),
        "canonical_arrays_sha256": canon,
        "timing": rec.get("timing"),
        "arrays_sha256": _sha_bytes(arrays_bytes), "arrays_bytes": len(arrays_bytes),
        "val_errors_sha256": _sha_bytes(ve_bytes), "val_errors_bytes": len(ve_bytes),
        "G0_values": (None if allow else paths.G0_SEED_REFERENCE[int(rec["seed"])]["p0"])
                      if rec["variant_id"] == "G0" else None,
        "verification_scope": ("test_fixture_synthetic" if allow else
                               ("online_R5_P_frozen_seed_verified" if rec["variant_id"] == "G0"
                                else "verified_initial_screen_repack1_package")),
    }


def _collect(out_root, summary, *, allow_test_fixture=False, g0_records=None, seed17_records=None):
    out_root = Path(out_root)
    members = {}
    tasks = make_tasks.all_tasks()
    for t in tasks:
        tid = t["task_id"]
        tr = out_root / "runs" / tid; di = out_root / "diagnostics" / tid
        if not tr.is_dir() or not di.is_dir():
            raise RuntimeError(f"missing paired run/diagnostic dir for {tid}")
        if allow_test_fixture:
            for d in (tr, di):
                mp = d / paths.TEST_FIXTURE_MARKER
                if not mp.is_file() or paths.read_json(mp).get("fixture") is not True:
                    raise RuntimeError(f"missing paired fixture marker in {d}")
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
    if not allow_test_fixture and (g0_records is not None or seed17_records is not None):
        raise RuntimeError("test fixture override records not allowed in full package mode")
    records = agg_mod.collect_records(out_root, summary, allow_test_fixture=allow_test_fixture,
                                      g0_records=g0_records, seed17_records=seed17_records)
    moments = __import__("src.ours_r1_g_paired.data", fromlist=["stats_moments"]) if False else None
    from . import data as gdata
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    for seed in paths.ALL_SEEDS:
        rec = records[(seed, "G0")]
        probs = agg_mod._validate_g0_record_for_aggregate(rec, allow_test_fixture, moments, summary["field_meta"])
        if probs:
            raise RuntimeError(f"G0 record invalid in packaging seed {seed}: {probs[:4]}")
        if not allow_test_fixture and rec.get("val_errors") is not None:
            if _sha_bytes(_npz_bytes(rec["val_errors"])) != _sha_bytes(_npz_bytes(rec["val_errors"])):
                pass
        arr_b = _npz_bytes(rec["arrays"])
        ve_b = _raw_val_errors_bytes(seed, "G0", rec, allow_test_fixture)
        meta = _record_meta(rec, arr_b, ve_b, allow_test_fixture)
        members[f"G0_REFERENCES/G0_REFERENCE_s{seed}.json"] = (json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        members[f"G0_REFERENCES/G0_REFERENCE_s{seed}.npz"] = arr_b
        members[f"G0_REFERENCES/G0_REFERENCE_s{seed}.val_errors.npz"] = ve_b
    for v in paths.TRAIN_VARIANTS:
        rec = records[(paths.INITIAL_SEED, v)]
        probs = agg_mod._validate_seed17_record(rec, allow_test_fixture, moments, summary["field_meta"])
        if probs:
            raise RuntimeError(f"initial seed17 record invalid in packaging {v}: {probs[:4]}")
        arr_b = _npz_bytes(rec["arrays"])
        ve_b = _raw_val_errors_bytes(paths.INITIAL_SEED, v, rec, allow_test_fixture)
        meta = _record_meta(rec, arr_b, ve_b, allow_test_fixture)
        members[f"INITIAL_SEED/{v}/meta.json"] = (json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        members[f"INITIAL_SEED/{v}/arrays.npz"] = arr_b
        members[f"INITIAL_SEED/{v}/val_errors.npz"] = ve_b
    if allow_test_fixture:
        members[paths.TEST_FIXTURE_MARKER] = (json.dumps({
            "schema": "ours-study1-g-paired-test-fixture-v1", "fixture": True, "synthetic": True,
            "smoke": False, "note": "Explicit synthetic paired G package fixture; not formal results."},
            ensure_ascii=False, indent=2) + "\n").encode()
    expected = expected_member_paths(allow_test_fixture)
    if set(members) != expected:
        raise RuntimeError(f"collected member set != required: missing={sorted(expected-set(members))[:5]} extra={sorted(set(members)-expected)[:5]}")
    files = [{"path": k, "sha256": _sha_bytes(v), "bytes": len(v)} for k, v in sorted(members.items())]
    return members, files, [t["task_id"] for t in tasks]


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
                if os.path.lexists(tmp): os.unlink(tmp)
            except Exception: pass
    except BaseException:
        for f in created:
            try:
                if os.path.lexists(f): os.unlink(f)
            except Exception: pass
        for tmp, _ in items:
            try:
                if os.path.lexists(tmp): os.unlink(tmp)
            except Exception: pass
        raise


def package_results(out_root, out_path, mode="full", *, summary=None, g0_records=None, seed17_records=None):
    if mode not in ("full", "test_fixture"):
        raise ValueError(f"unsupported package mode {mode}")
    allow = mode == "test_fixture"
    internal = package_mode_to_internal(mode)
    out_path = Path(out_path)
    from . import data as gdata
    summary = summary or gdata.validate_data()
    members, files, expected_tasks = _collect(out_root, summary, allow_test_fixture=allow,
                                              g0_records=g0_records, seed17_records=seed17_records)
    declaration = required_member_declaration(allow)
    manifest = {
        "schema": "ours-study1-g-paired-package-v1", "mode": mode, "internal_mode": internal,
        "fixture": bool(allow), "smoke": False, "test_fixture": bool(allow),
        "complete": True, "code_identity_sha256": paths.code_identity_sha(),
        "batch_id": paths.BATCH_ID, "paired_seeds": list(paths.PAIRED_SEEDS),
        "g0_seeds": list(paths.ALL_SEEDS), "initial_seed": paths.INITIAL_SEED,
        "expected_tasks": expected_tasks, "expected_variants": list(paths.TRAIN_VARIANTS),
        "n_files": len(files), "files": files,
        "package_filename": out_path.name, "required_members": declaration,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = _tar_bytes(members, manifest)
    pkg_sha = _sha_bytes(payload)
    sidecar_text = f"{pkg_sha}  {out_path.name}\n"
    expected = {
        "schema": "ours-study1-g-paired-package-expectation-v1", "package_filename": out_path.name,
        "package_sha256": pkg_sha, "package_bytes": len(payload),
        "sidecar_filename": out_path.name + ".sha256", "sidecar_text": sidecar_text,
        "mode": mode, "internal_mode": internal, "fixture": bool(allow),
        "smoke": False, "test_fixture": bool(allow), "n_files": len(files),
        "expected_tasks": expected_tasks, "code_identity_sha256": paths.code_identity_sha(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_path, out_path.with_name(out_path.name + ".sha256"),
              out_path.with_name(out_path.name + ".expected.json")):
        if os.path.lexists(p):
            raise FileExistsError(f"refusing to overwrite existing package output: {p}")
    tmpdir = Path(tempfile.mkdtemp(prefix=".g_pair_pkg_", dir=str(out_path.parent)))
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
            raise RuntimeError(f"temp paired package verification failed: {res.get('problems', [])[:5]}")
        _publish_atomic([(tmp_pkg, out_path), (tmp_side, out_path.with_name(out_path.name + ".sha256")),
                         (tmp_exp, out_path.with_name(out_path.name + ".expected.json"))])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    return {"package": str(out_path), "sha256": pkg_sha, "mode": mode,
            "n_files": len(files), "expected_tasks": expected_tasks}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--package", required=True)
    ap.add_argument("--mode", default="full", choices=("full",))
    args = ap.parse_args(argv)
    res = package_results(args.out_root, args.package, mode=args.mode)
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
