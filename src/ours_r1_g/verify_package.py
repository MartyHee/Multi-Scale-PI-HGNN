"""Offline verification of G results archive (full formal or explicit test_fixture mode)."""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, tarfile, tempfile
from pathlib import Path
import numpy as np

from . import paths, data as gdata, metrics as gmetrics, integrity, aggregate as agg_mod
from . import make_tasks, package_results as pkg_mod


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _safe_extract(pkg, dest):
    seen = set()
    with tarfile.open(pkg, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                raise RuntimeError(f"non-regular archive member: {m.name}")
            if m.name.startswith("/") or ".." in Path(m.name).parts or m.name in seen:
                raise RuntimeError(f"unsafe/duplicate archive member: {m.name}")
            seen.add(m.name)
            if m.size > 2_000_000_000:
                raise RuntimeError(f"oversized member {m.name}")
            raw = tf.extractfile(m).read()
            if len(raw) != m.size:
                raise RuntimeError(f"truncated member {m.name}")
            p = dest / m.name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
    return seen


def _g0_from_embedded(extracted, summary, allow):
    probs = []
    meta = paths.read_json(extracted / "G0_REFERENCE.json")
    npz_p = extracted / "G0_REFERENCE.npz"
    if meta.get("schema") != "ours-study1-g-g0-reference-v1" or meta.get("variant_id") != "G0" or \
            meta.get("seed") != paths.INITIAL_SEED:
        probs.append("G0 reference metadata identity mismatch")
    if meta.get("fixture") is not bool(allow) or meta.get("test_fixture") is not bool(allow):
        probs.append("G0 reference fixture flags mismatch")
    if meta.get("arrays_sha256") != paths.sha256_file(npz_p) or \
            int(meta.get("arrays_bytes", -1)) != npz_p.stat().st_size:
        probs.append("G0 arrays binding mismatch")
    try:
        z = dict(np.load(npz_p, allow_pickle=False))
    except Exception as exc:
        return probs + [f"G0 arrays unreadable: {exc}"], None
    probs.extend(gmetrics.validate_arrays(z))
    if probs:
        return probs, None
    if len(z["fields"]) != 95 or len(z["train_designs"]) != 49 or len(z["val_designs"]) != 5 or \
            np.asarray(z["inc_mse"]).shape != (95, 5, 18):
        probs.append("G0 arrays shape/count mismatch")
    canon = agg_mod.g0_reference.canonical_arrays_digest(z)
    if meta.get("canonical_arrays_sha256") != canon:
        probs.append("G0 metadata canonical arrays digest mismatch")
    if allow:
        if meta.get("source", {}).get("synthetic_test_fixture") is not True:
            probs.append("test fixture G0 source flag missing")
    else:
        if canon != paths.G0_ARRAYS_SHA256:
            probs.append("G0 arrays canonical digest != frozen G0 digest")
        src = meta.get("source", {})
        if src != {"R5_archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
                   "P_archive_sha256": paths.P_ARCHIVE_SHA256,
                   "R5_member": paths.G0_TASK_ID, "P_member": paths.P_RUN_ID}:
            probs.append("G0 source archive identity mismatch")
        rv = meta.get("raw_validation", {})
        if abs(float(rv.get("selection_metric", "nan")) - paths.G0_EVAL_SELECTION) > 1e-15 or \
                rv.get("slices") != paths.G0_SLICE_SELECTION or \
                rv.get("n_params") != paths.G0_N_PARAMS or rv.get("best_epoch") != paths.G0_BEST_EPOCH:
            probs.append("G0 raw validation reference mismatch")
        if meta.get("roles_p0") != {r: paths.G0_P0_RECORD[k] for r, k in (
                ("train", "train"), ("val_design", "val_design"),
                ("val_load", "val_load"), ("val_joint", "val_joint"))}:
            probs.append("G0 roles_p0 reference mismatch")
        if meta.get("G0_values") != paths.G0_P0_RECORD:
            probs.append("G0 P0 reference constants mismatch")
    timing = meta.get("timing")
    if not isinstance(timing, dict):
        probs.append("G0 timing evidence missing")
    else:
        for k in ("training_elapsed_sec", "diagnostic_elapsed_sec"):
            if not _fin(timing.get(k)) or float(timing[k]) < 0:
                probs.append(f"G0 timing {k} missing/invalid")
        if not isinstance(timing.get("timing_missing_fields"), list) or \
                not isinstance(timing.get("timing_sources"), dict):
            probs.append("G0 timing source/missing_fields missing")
        if not allow and timing.get("training_elapsed_source") != "R5 train_log.csv epoch_sec sum":
            probs.append("G0 training timing source mismatch")
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    internal_mode = "test_fixture" if allow else "formal"
    gs = gmetrics.build_summary(z, summary["field_meta"], moments, mode=internal_mode,
                                fixture=bool(allow), test_fixture=bool(allow))
    if not allow:
        if meta.get("verified") is False:
            probs.append("G0 reference marked unverified")
        if abs(gs["overall"]["selection_metric_inc_norm_mse"] - paths.G0_P0_RECORD["inc_equal"]) > 1e-12:
            probs.append("G0 recomputed P0 increment mismatch")
    rec = {
        "variant_id": "G0", "seed": paths.INITIAL_SEED, "mode": internal_mode,
        "fixture": bool(allow), "test_fixture": bool(allow),
        "source": meta.get("source"), "raw_validation": meta.get("raw_validation"),
        "roles_p0": meta.get("roles_p0"), "arrays": z, "summary": gs,
        "canonical_arrays_sha256": canon, "timing": timing, "verified": True,
    }
    return probs, rec


def verify_package(package, expected_sha256=None, *, mode="full", check_adjacent=True,
                   summary=None, expected_path=None):
    package = Path(package)
    problems = []
    res = {"schema": "ours-study1-g-offline-verify-v1", "result": "FAIL", "problems": problems,
           "package": str(package), "sha256": None, "mode": mode,
           "fixture": mode == "test_fixture", "test_fixture": mode == "test_fixture",
           "smoke": False, "host_checked": False, "gpu_required": False}
    if mode not in ("full", "test_fixture"):
        problems.append(f"unsupported verify mode {mode}")
        return res
    allow = mode == "test_fixture"
    internal = agg_mod.internal_mode_for_package(mode)
    res["internal_mode"] = internal
    if not package.is_file():
        problems.append("package missing"); return res
    sha = paths.sha256_file(package)
    res["sha256"] = sha
    if expected_sha256 is not None and sha != expected_sha256:
        problems.append("package sha256 mismatch")
    if check_adjacent:
        side = package.with_name(package.name + ".sha256")
        expp = Path(expected_path) if expected_path else package.with_name(package.name + ".expected.json")
        if not side.is_file() or side.read_text(encoding="utf-8").strip().split() != [sha, package.name]:
            problems.append("adjacent .sha256 sidecar mismatch/missing")
        if not expp.is_file():
            problems.append("adjacent .expected.json missing")
        else:
            exp = paths.read_json(expp)
            if exp.get("schema") != "ours-study1-g-package-expectation-v1" or \
                    exp.get("package_filename") != package.name or exp.get("package_sha256") != sha or \
                    int(exp.get("package_bytes", -1)) != package.stat().st_size or \
                    exp.get("mode") != mode or exp.get("internal_mode") != internal or \
                    exp.get("fixture") is not bool(allow) or \
                    exp.get("test_fixture") is not bool(allow) or exp.get("smoke") is not False:
                problems.append("adjacent .expected.json content mismatch")
    if problems:
        return res
    tmp = Path(tempfile.mkdtemp(prefix="g_verify_"))
    new_agg = None
    try:
        try:
            names = _safe_extract(package, tmp)
        except Exception as exc:
            problems.append(f"archive extraction failed: {exc}"); return res
        if "PACKAGE_MANIFEST.json" not in names:
            problems.append("PACKAGE_MANIFEST.json missing"); return res
        man = paths.read_json(tmp / "PACKAGE_MANIFEST.json")
        if man.get("schema") != paths.SCHEMA_PACKAGE or man.get("complete") is not True or \
                man.get("mode") != mode or man.get("internal_mode") != internal or \
                man.get("fixture") is not bool(allow) or man.get("test_fixture") is not bool(allow) or \
                man.get("smoke") is not False:
            problems.append("package manifest schema/mode/fixture mismatch")
        if man.get("code_identity_sha256") != paths.code_identity_sha():
            problems.append("package code identity mismatch")
        exp_tasks = [t["task_id"] for t in make_tasks.initial_tasks()]
        if man.get("expected_tasks") != exp_tasks or man.get("expected_variants") != list(paths.TRAIN_VARIANTS) or \
                man.get("batch_id") != paths.BATCH_ID or man.get("seed") != paths.INITIAL_SEED:
            problems.append("package expected task/variant/batch identity mismatch")
        # Code-defined required member declaration must match manifest declaration and files exactly.
        code_decl = pkg_mod.required_member_declaration(allow)
        if man.get("required_members") != code_decl:
            problems.append("package manifest required_members != code-defined declaration")
        expected_files = pkg_mod.expected_member_paths(allow)
        expected_archive_names = expected_files | {"PACKAGE_MANIFEST.json"}
        if names != expected_archive_names:
            problems.append(f"archive member set mismatch missing={sorted(expected_archive_names-names)[:5]} "
                            f"extra={sorted(names-expected_archive_names)[:5]}")
        files = man.get("files", [])
        listed = {}
        for e in files:
            pth = e.get("path")
            if not isinstance(pth, str) or pth in listed:
                problems.append(f"invalid/duplicate manifest path {pth}"); continue
            listed[pth] = e
        if set(listed) != expected_files:
            problems.append(f"manifest files set != code-defined expected set")
        if len(files) != int(man.get("n_files", -1)) or len(files) != len(expected_files):
            problems.append("manifest n_files mismatch")
        for pth, e in listed.items():
            p = tmp / pth
            if not p.is_file() or paths.sha256_file(p) != e.get("sha256") or \
                    p.stat().st_size != int(e.get("bytes", -1)):
                problems.append(f"member hash/size mismatch {pth}")
                break
        res["n_files"] = len(files)
        res["expected_n_files"] = len(expected_files)
        if problems:
            return res
        summary = summary or gdata.validate_data()
        tasks = make_tasks.initial_tasks()
        for t in tasks:
            tid = t["task_id"]
            probs, _ = integrity.validate_training_run(
                tmp / "runs" / tid, t, canonical_summary=summary,
                allow_test_fixture=allow, require_completion=True, check_receipt=True)
            problems.extend([f"training {tid}: {x}" for x in probs[:4]])
            probs2, _ = integrity.validate_diagnostic_dir(
                tmp / "diagnostics" / tid, t, tmp / "runs" / tid,
                canonical_summary=summary, allow_test_fixture=allow, require_completion=True)
            problems.extend([f"diagnostic {tid}: {x}" for x in probs2[:4]])
        g0_probs, g0_rec = _g0_from_embedded(tmp, summary, allow)
        problems.extend(g0_probs[:6])
        if problems:
            return res
        agg_dir = tmp / "aggregate"
        exp_agg_files = set(code_decl["aggregate"])
        agg_files = set(p.name for p in agg_dir.iterdir() if p.is_file())
        if agg_files != exp_agg_files:
            problems.append("embedded aggregate file set mismatch")
        sums = (agg_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        seen_sum = {}
        for line in sums:
            if not line.strip():
                continue
            h, rel = line.split(maxsplit=1); seen_sum[rel.strip()] = h
        other = sorted(agg_files - {"SHA256SUMS.txt"})
        if set(seen_sum) != set(other):
            problems.append("embedded aggregate SHA256SUMS member set mismatch")
        for rel in other:
            if paths.sha256_file(agg_dir / rel) != seen_sum.get(rel):
                problems.append(f"embedded aggregate SHA mismatch {rel}")
        embedded_rep = paths.read_json(agg_dir / "aggregate_report.json")
        embedded_val = paths.read_json(agg_dir / "validation.json")
        if embedded_rep.get("mode") != internal or embedded_rep.get("package_mode") != mode or \
                embedded_rep.get("fixture") is not bool(allow) or \
                embedded_rep.get("test_fixture") is not bool(allow):
            problems.append("embedded aggregate report mode/fixture mismatch")
        if embedded_val.get("ok") is not True or embedded_val.get("mode") != internal or \
                embedded_val.get("package_mode") != mode or \
                embedded_val.get("variants") != list(paths.ALL_VARIANTS) or \
                embedded_val.get("seed") != paths.INITIAL_SEED or \
                embedded_val.get("code_identity_sha256") != paths.code_identity_sha():
            problems.append("embedded aggregate validation.json mismatch")
        # Recompute aggregate from verified package members using internal pure entry.
        new_agg = Path(tempfile.mkdtemp(prefix="g_verify_agg_"))
        shutil.rmtree(new_agg)
        try:
            rep = agg_mod._aggregate_verified_package(
                tmp, new_agg, summary, g0_rec, allow_test_fixture=allow)
            for fn in ("variant_task_overall.csv", "increment_scopes.csv",
                       "increment_components.csv", "ry_analysis.csv"):
                if paths.sha256_file(new_agg / fn) != paths.sha256_file(agg_dir / fn):
                    problems.append(f"embedded aggregate table mismatch {fn}")
            for k in ("overall", "scope_counts", "rows", "delta_definition",
                      "relative_increase_definition", "ry_focus"):
                if embedded_rep.get(k) != rep.get(k):
                    problems.append(f"embedded aggregate report mismatch {k}")
            if embedded_rep.get("mode") != rep.get("mode") or \
                    embedded_rep.get("package_mode") != rep.get("package_mode"):
                problems.append("embedded aggregate report mode mismatch")
        except Exception as exc:
            problems.append(f"embedded aggregate recompute failed: {exc}")
    finally:
        if new_agg is not None:
            shutil.rmtree(new_agg, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
    res["result"] = "PASS" if not problems else "FAIL"
    res["problems"] = problems
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--mode", choices=("full",), default="full")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    res = verify_package(args.package, args.expected_sha256, mode=args.mode)
    if args.json_out:
        paths.write_json_atomic(args.json_out, res)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
