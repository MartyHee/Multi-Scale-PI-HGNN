"""Offline verification of paired G results archive (12 instances, cross-host path independent)."""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, tarfile, tempfile
from pathlib import Path
import numpy as np

from . import paths, data as gdata, metrics as gmetrics, integrity, aggregate as agg_mod
from . import make_tasks, package_results as pkg_mod, g0_reference, timing as gtiming


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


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
            p = dest / m.name; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(raw)
    return seen


def _load_npz(path):
    return dict(np.load(path, allow_pickle=False))


def _reconstruct_context(extracted, summary, allow):
    probs = []
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    field_meta = summary["field_meta"]
    mode = "test_fixture" if allow else "formal"
    records = {}
    for seed in paths.ALL_SEEDS:
        mp = extracted / f"G0_REFERENCES/G0_REFERENCE_s{seed}.json"
        zp = extracted / f"G0_REFERENCES/G0_REFERENCE_s{seed}.npz"
        vp = extracted / f"G0_REFERENCES/G0_REFERENCE_s{seed}.val_errors.npz"
        if not mp.is_file() or not zp.is_file() or not vp.is_file():
            probs.append(f"G0 context missing seed {seed}"); continue
        meta = paths.read_json(mp)
        if meta.get("schema") != "ours-study1-g-paired-g0-reference-v1" or meta.get("variant_id") != "G0" or \
                meta.get("seed") != seed or meta.get("fixture") is not bool(allow) or \
                meta.get("test_fixture") is not bool(allow):
            probs.append(f"G0 meta identity mismatch seed {seed}")
        if meta.get("arrays_sha256") != paths.sha256_file(zp) or int(meta.get("arrays_bytes", -1)) != zp.stat().st_size:
            probs.append(f"G0 arrays binding mismatch seed {seed}")
        if meta.get("val_errors_sha256") != paths.sha256_file(vp) or int(meta.get("val_errors_bytes", -1)) != vp.stat().st_size:
            probs.append(f"G0 val_errors binding mismatch seed {seed}")
        try:
            arrays = _load_npz(zp); val_errors = _load_npz(vp)
        except Exception as exc:
            probs.append(f"G0 context unreadable seed {seed}: {exc}"); continue
        probs.extend(f"G0 arrays seed {seed}: {x}" for x in gmetrics.validate_arrays(arrays))
        canon = g0_reference.canonical_arrays_digest(arrays)
        if canon != meta.get("canonical_arrays_sha256"):
            probs.append(f"G0 canonical claim mismatch seed {seed}")
        summary_rec = gmetrics.build_summary(arrays, field_meta, moments, mode=mode,
                                             fixture=bool(allow), test_fixture=bool(allow))
        rec = {
            "variant_id": "G0", "seed": seed, "mode": mode,
            "fixture": bool(allow), "test_fixture": bool(allow),
            "source_kind": "frozen_g0_r5_p" if not allow else "frozen_g0_test_fixture",
            "source": meta.get("source", {}),
            "raw_validation": meta.get("raw_validation"),
            "roles_p0": meta.get("roles_p0"),
            "arrays": arrays, "summary": summary_rec,
            "canonical_arrays_sha256": canon,
            "timing": meta.get("timing"),
            "val_errors": val_errors,
            "verified": True,
        }
        if not allow:
            ref = paths.G0_SEED_REFERENCE[seed]
            if canon != ref["canonical_arrays_sha256"]:
                probs.append(f"G0 canonical frozen mismatch seed {seed}")
            if meta.get("G0_values") != ref["p0"]:
                probs.append(f"G0_values mismatch seed {seed}")
            if meta.get("val_errors_sha256") != ref["val_errors_sha256"]:
                probs.append(f"G0 frozen val_errors sha mismatch seed {seed}")
            tp = gtiming.validate_g0_timing(meta.get("timing"), expected={
                "training_elapsed_sec": ref["training_elapsed_sec"],
                "diagnostic_elapsed_sec": ref["diagnostic_elapsed_sec"],
                "diagnostic_peak_allocated_mb": ref["diagnostic_peak_allocated_mb"],
                "diagnostic_peak_reserved_mb": ref["diagnostic_peak_reserved_mb"]})
            probs.extend(f"G0 timing seed {seed}: {x}" for x in tp)
        gprobs = agg_mod._validate_g0_record_for_aggregate(rec, allow, moments, field_meta)
        probs.extend(f"G0 record seed {seed}: {x}" for x in gprobs)
        records[(seed, "G0")] = rec
    s17 = {}
    for v in paths.TRAIN_VARIANTS:
        mp = extracted / f"INITIAL_SEED/{v}/meta.json"
        ap = extracted / f"INITIAL_SEED/{v}/arrays.npz"
        vp = extracted / f"INITIAL_SEED/{v}/val_errors.npz"
        if not mp.is_file() or not ap.is_file() or not vp.is_file():
            probs.append(f"initial seed17 context missing {v}"); continue
        meta = paths.read_json(mp)
        if meta.get("schema") != "ours-study1-g-paired-initial-record-v1" or meta.get("variant_id") != v or \
                meta.get("seed") != paths.INITIAL_SEED or meta.get("fixture") is not bool(allow) or \
                meta.get("test_fixture") is not bool(allow):
            probs.append(f"initial meta identity mismatch {v}")
        if meta.get("arrays_sha256") != paths.sha256_file(ap) or int(meta.get("arrays_bytes", -1)) != ap.stat().st_size:
            probs.append(f"initial arrays binding mismatch {v}")
        if meta.get("val_errors_sha256") != paths.sha256_file(vp) or int(meta.get("val_errors_bytes", -1)) != vp.stat().st_size:
            probs.append(f"initial val_errors binding mismatch {v}")
        arrays = _load_npz(ap); val_errors = _load_npz(vp)
        probs.extend(f"initial arrays {v}: {x}" for x in gmetrics.validate_arrays(arrays))
        canon = g0_reference.canonical_arrays_digest(arrays)
        if canon != meta.get("canonical_arrays_sha256"):
            probs.append(f"initial canonical claim mismatch {v}")
        if not allow:
            ref = paths.INITIAL_SCREEN_REFERENCE[v]
            if canon != ref["canonical"]:
                probs.append(f"initial canonical frozen mismatch {v}")
            if meta.get("val_errors_sha256") != ref["val_errors_sha256"]:
                probs.append(f"initial val_errors frozen hash mismatch {v}")
        summary_rec = gmetrics.build_summary(arrays, field_meta, moments, mode=mode,
                                             fixture=bool(allow), test_fixture=bool(allow))
        rec = {
            "variant_id": v, "seed": paths.INITIAL_SEED, "mode": mode,
            "fixture": bool(allow), "test_fixture": bool(allow),
            "source_kind": "initial_screen_repack1" if not allow else "initial_screen_test_fixture",
            "source": meta.get("source", {}),
            "raw_validation": meta.get("raw_validation"),
            "roles_p0": meta.get("roles_p0"),
            "arrays": arrays, "summary": summary_rec,
            "canonical_arrays_sha256": canon, "timing": meta.get("timing"),
            "val_errors": val_errors,
        }
        iprobs = agg_mod._validate_seed17_record(rec, allow, moments, field_meta)
        probs.extend(f"initial record {v}: {x}" for x in iprobs)
        records[(paths.INITIAL_SEED, v)] = rec
    # paired six runs/diagnostics validated and converted
    for t in make_tasks.all_tasks():
        tid = t["task_id"]
        tr = extracted / "runs" / tid; di = extracted / "diagnostics" / tid
        tp, _ = integrity.validate_training_run(tr, t, canonical_summary=summary, allow_test_fixture=allow,
                                                require_completion=True, check_receipt=True)
        probs.extend(f"training {tid}: {x}" for x in tp[:4])
        dp, _ = integrity.validate_diagnostic_dir(di, t, tr, canonical_summary=summary,
                                                  allow_test_fixture=allow, require_completion=True)
        probs.extend(f"diagnostic {tid}: {x}" for x in dp[:4])
        if not tp and not dp:
            try:
                rec = agg_mod._record_from_paired_runs(extracted, t, summary, allow)
                records[(int(t["seed"]), t["variant_id"])] = rec
            except Exception as exc:
                probs.append(f"paired record invalid {tid}: {exc}")
    return probs, records


def verify_package(package, expected_sha256=None, *, mode="full", check_adjacent=True,
                   summary=None, expected_path=None):
    package = Path(package)
    problems = []
    res = {"schema": "ours-study1-g-paired-offline-verify-v1", "result": "FAIL",
           "problems": problems, "package": str(package), "sha256": None, "mode": mode,
           "fixture": mode == "test_fixture", "test_fixture": mode == "test_fixture",
           "smoke": False, "host_checked": False, "gpu_required": False}
    if mode not in ("full", "test_fixture"):
        problems.append(f"unsupported verify mode {mode}"); return res
    allow = mode == "test_fixture"
    internal = agg_mod.internal_mode_for_package(mode)
    res["internal_mode"] = internal
    if not package.is_file():
        problems.append("package missing"); return res
    sha = paths.sha256_file(package); res["sha256"] = sha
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
            if exp.get("schema") != "ours-study1-g-paired-package-expectation-v1" or \
                    exp.get("package_filename") != package.name or exp.get("package_sha256") != sha or \
                    int(exp.get("package_bytes", -1)) != package.stat().st_size or \
                    exp.get("mode") != mode or exp.get("internal_mode") != internal or \
                    exp.get("fixture") is not bool(allow) or exp.get("test_fixture") is not bool(allow) or \
                    exp.get("smoke") is not False:
                problems.append("adjacent .expected.json content mismatch")
    if problems:
        return res
    tmp = Path(tempfile.mkdtemp(prefix="g_pair_verify_"))
    try:
        try:
            names = _safe_extract(package, tmp)
        except Exception as exc:
            problems.append(f"archive extraction failed: {exc}"); return res
        if "PACKAGE_MANIFEST.json" not in names:
            problems.append("PACKAGE_MANIFEST.json missing"); return res
        man = paths.read_json(tmp / "PACKAGE_MANIFEST.json")
        if man.get("schema") != "ours-study1-g-paired-package-v1" or man.get("complete") is not True or \
                man.get("mode") != mode or man.get("internal_mode") != internal or \
                man.get("fixture") is not bool(allow) or man.get("test_fixture") is not bool(allow) or \
                man.get("smoke") is not False:
            problems.append("package manifest schema/mode/fixture mismatch")
        if man.get("code_identity_sha256") != paths.code_identity_sha():
            problems.append("package code identity mismatch")
        exp_tasks = [t["task_id"] for t in make_tasks.all_tasks()]
        if man.get("expected_tasks") != exp_tasks or man.get("expected_variants") != list(paths.TRAIN_VARIANTS) or \
                man.get("batch_id") != paths.BATCH_ID or man.get("paired_seeds") != list(paths.PAIRED_SEEDS) or \
                man.get("g0_seeds") != list(paths.ALL_SEEDS) or man.get("initial_seed") != paths.INITIAL_SEED:
            problems.append("package expected task/variant/batch/seed identity mismatch")
        code_decl = pkg_mod.required_member_declaration(allow)
        if man.get("required_members") != code_decl:
            problems.append("package manifest required_members != code-defined declaration")
        expected_files = pkg_mod.expected_member_paths(allow)
        expected_archive_names = expected_files | {"PACKAGE_MANIFEST.json"}
        if names != expected_archive_names:
            problems.append(f"archive member set mismatch missing={sorted(expected_archive_names-names)[:5]} extra={sorted(names-expected_archive_names)[:5]}")
        files = man.get("files", []); listed = {}
        for e in files:
            pth = e.get("path")
            if not isinstance(pth, str) or pth in listed:
                problems.append(f"invalid/duplicate manifest path {pth}"); continue
            listed[pth] = e
        if set(listed) != expected_files:
            problems.append("manifest files set != code-defined expected set")
        if len(files) != int(man.get("n_files", -1)) or len(files) != len(expected_files):
            problems.append("manifest n_files mismatch")
        for pth, e in listed.items():
            p = tmp / pth
            if not p.is_file() or paths.sha256_file(p) != e.get("sha256") or p.stat().st_size != int(e.get("bytes", -1)):
                problems.append(f"member hash/size mismatch {pth}"); break
        res["n_files"] = len(files); res["expected_n_files"] = len(expected_files)
        if problems:
            return res
        summary = summary or gdata.validate_data()
        cprobs, records = _reconstruct_context(tmp, summary, allow)
        problems.extend(cprobs[:12])
        if problems:
            return res
        recomputed = Path(tempfile.mkdtemp(prefix="g_pair_reagg_"))
        try:
            try:
                agg_mod.aggregate(tmp, recomputed / "aggregate", summary, allow_test_fixture=allow,
                                  _records=records)
            except Exception as exc:
                problems.append(f"aggregate recomputation failed: {exc}")
                return res
            for fn in pkg_mod.AGG_FILES:
                if fn == "SHA256SUMS.txt":
                    continue
                a = (tmp / "aggregate" / fn).read_bytes()
                b = (recomputed / "aggregate" / fn).read_bytes()
                if fn.endswith(".csv"):
                    if a != b:
                        problems.append(f"embedded aggregate table differs from recomputation: {fn}")
                elif fn == "aggregate_report.json":
                    ra = paths.read_json(tmp / "aggregate" / fn); rb = paths.read_json(recomputed / "aggregate" / fn)
                    ra.pop("created_utc", None); rb.pop("created_utc", None)
                    if ra != rb:
                        problems.append("embedded aggregate_report differs from recomputation")
                else:
                    if paths.read_json(tmp / "aggregate" / fn) != paths.read_json(recomputed / "aggregate" / fn):
                        problems.append(f"embedded aggregate {fn} differs from recomputation")
            if not allow:
                if records[(paths.INITIAL_SEED, "G0")]["timing"].get("timing_sources", {}).get("training") not in gtiming.TRAINING_SOURCES_ALLOWED:
                    problems.append("G0 timing_sources training invalid")
                res["g0_timing_seeds_validated"] = list(paths.ALL_SEEDS)
        finally:
            shutil.rmtree(recomputed, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    res["problems"] = problems[:30]
    res["result"] = "PASS" if not problems else "FAIL"
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--mode", default="full", choices=("full",))
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    res = verify_package(args.package, args.expected_sha256, mode=args.mode, check_adjacent=True)
    if args.json_out:
        paths.write_json_atomic(args.json_out, res)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
