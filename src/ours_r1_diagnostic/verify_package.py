"""Offline strict verification of P-batch packages (full / instances / fixture)."""
from __future__ import annotations
import argparse, hashlib, io, json, os, shutil, tarfile, tempfile
from pathlib import Path

from . import paths, data as data_mod, integrity


def _expected_member_set(mode, task_ids):
    if mode == "fixture":
        return None
    out = {"PACKAGE_MANIFEST.json"}
    run_files = list(integrity.REQUIRED_BUSINESS) + (
        [integrity.TEST_FIXTURE_MARKER] if mode == "test_fixture" else [])
    for tid in task_ids:
        for fn in run_files:
            out.add(f"{tid}/{fn}")
    if mode in ("full", "test_fixture"):
        agg_files = list(integrity.AGGREGATE_FILES) + (
            [integrity.TEST_FIXTURE_MARKER] if mode == "test_fixture" else [])
        for fn in agg_files:
            out.add(f"aggregate/{fn}")
    if mode == "test_fixture":
        out.add(integrity.TEST_FIXTURE_MARKER)
    return out


def verify_package(tar_path, expected_sha=None, mode="full", *, check_adjacent=True,
                   require_final_name=None):
    tar_path = Path(tar_path)
    problems = []
    if not tar_path.is_file():
        raise RuntimeError(f"package missing: {tar_path}")
    sha = paths.sha256_file(tar_path)
    if expected_sha and sha != expected_sha:
        problems.append("external expected SHA256 mismatch")
    if check_adjacent:
        side = tar_path.with_name(tar_path.name + ".sha256")
        if not side.is_file():
            problems.append("adjacent .sha256 sidecar missing")
        else:
            tok = side.read_text(encoding="utf-8").strip().split()
            if len(tok) != 2 or tok[0] != sha or tok[1] != tar_path.name:
                problems.append("adjacent .sha256 sidecar mismatch/filename")
        exp_p = tar_path.with_name(tar_path.name + ".expected.json")
        if not exp_p.is_file():
            problems.append("adjacent .expected.json missing")
        else:
            try:
                eo = json.loads(exp_p.read_bytes())
                if eo.get("schema") != "ours-study1-p-package-expectation-v1" or \
                        eo.get("mode") != mode or eo.get("complete") is not True or \
                        eo.get("package_sha256") != sha or \
                        eo.get("package_filename") != tar_path.name:
                    problems.append("adjacent .expected.json content mismatch")
            except Exception as exc:  # noqa: BLE001
                problems.append(f"adjacent .expected.json unreadable: {exc}")
    members = {}
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    problems.append(f"non-file member {m.name}"); continue
                p = Path(m.name)
                if p.is_absolute() or ".." in p.parts or "\\" in m.name:
                    problems.append(f"unsafe path {m.name}"); continue
                if m.name in members:
                    problems.append(f"duplicate member {m.name}"); continue
                fh = tf.extractfile(m)
                if fh is None:
                    problems.append(f"unreadable member {m.name}"); continue
                members[m.name] = fh.read()
    except Exception as exc:  # noqa: BLE001
        return {"schema": "ours-study1-p-offline-verify-v1", "result": "FAIL",
                "problems": problems + [f"tar read failed: {exc}"], "package": str(tar_path),
                "sha256": sha, "mode": mode, "n_files": 0}
    if "PACKAGE_MANIFEST.json" not in members:
        return {"schema": "ours-study1-p-offline-verify-v1", "result": "FAIL",
                "problems": problems + ["PACKAGE_MANIFEST.json missing"],
                "package": str(tar_path), "sha256": sha, "mode": mode, "n_files": 0}
    man = json.loads(members["PACKAGE_MANIFEST.json"])
    tasks = __import__("src.ours_r1_diagnostic.preflight", fromlist=["_expected_batch_tasks"])._expected_batch_tasks()
    task_ids = [t["task_id"] for t in tasks]
    if man.get("schema") != "ours-study1-p-package-v1" or man.get("complete") is not True:
        problems.append("package manifest schema/complete invalid")
    if man.get("mode") != mode:
        problems.append(f"package mode {man.get('mode')!r} != requested {mode!r}")
    if require_final_name and man.get("package_filename") != require_final_name:
        problems.append("package_filename mismatch")
    if mode == "fixture":
        if man.get("fixture") is not True or man.get("smoke") not in (True, False):
            problems.append("fixture package identity invalid")
        if "FIXTURE.json" not in members:
            problems.append("FIXTURE.json missing from fixture package")
        else:
            fo = json.loads(members["FIXTURE.json"])
            if fo.get("fixture") is not True:
                problems.append("FIXTURE.json fixture flag not true")
        if man.get("code_identity_sha256") != paths.code_identity_sha():
            problems.append("fixture package code identity mismatch")
        if man.get("n_files") != len(man.get("files", [])):
            problems.append("fixture manifest n_files mismatch")
        listed = {}
        for ent in man.get("files", []):
            rel = str(ent.get("path", ""))
            if rel in listed:
                problems.append(f"fixture manifest duplicate {rel}"); continue
            listed[rel] = ent
        if set(listed) != set(members) - {"PACKAGE_MANIFEST.json"}:
            problems.append("fixture manifest files differ from members")
        for rel, ent in listed.items():
            if rel not in members:
                problems.append(f"fixture missing member {rel}"); continue
            raw = members[rel]
            if len(raw) != int(ent.get("bytes", -1)) or hashlib.sha256(raw).hexdigest() != ent.get("sha256"):
                problems.append(f"fixture member hash/size mismatch {rel}")
    else:
        allow_test_fixture = mode == "test_fixture"
        if mode not in ("full", "instances", "test_fixture"):
            problems.append(f"unsupported package verification mode {mode!r}")
        if man.get("fixture") is not bool(allow_test_fixture) or man.get("smoke") is not False or \
                man.get("test_fixture") is not bool(allow_test_fixture):
            problems.append("package fixture/smoke/test_fixture flag invalid")
        if allow_test_fixture:
            if "TEST_FIXTURE.json" not in members:
                problems.append("package TEST_FIXTURE.json marker missing")
            else:
                mo = json.loads(members["TEST_FIXTURE.json"])
                if mo.get("fixture") is not True or mo.get("synthetic") is not True or \
                        mo.get("smoke") is not False:
                    problems.append("package TEST_FIXTURE.json invalid")
        if man.get("code_identity_sha256") != paths.code_identity_sha():
            problems.append("package code identity mismatch")
        if man.get("expected_tasks") != task_ids:
            problems.append("package expected_tasks mismatch")
        if list(man.get("expected_tasks", [])) != task_ids:
            problems.append("package expected task order mismatch")
        if mode in ("full", "test_fixture") and man.get("aggregate_included") is not True:
            problems.append("full package must include aggregate")
        if mode == "instances" and man.get("aggregate_included") is not False:
            problems.append("instances package flag mismatch")
        expected_set = _expected_member_set(mode, task_ids)
        if set(members) != expected_set:
            problems.append(f"package member set mismatch missing={sorted(expected_set-set(members))[:5]} "
                            f"extra={sorted(set(members)-expected_set)[:5]}")
        if man.get("n_files") != len(man.get("files", [])):
            problems.append("manifest n_files mismatch")
        listed = {}
        for ent in man.get("files", []):
            rel = str(ent.get("path", ""))
            if rel in listed:
                problems.append(f"manifest duplicate file {rel}"); continue
            listed[rel] = ent
        if set(listed) != set(members) - {"PACKAGE_MANIFEST.json"}:
            problems.append("manifest files differ from actual members")
        for rel, ent in listed.items():
            if rel not in members:
                problems.append(f"missing member {rel}"); continue
            raw = members[rel]
            if len(raw) != int(ent.get("bytes", -1)) or hashlib.sha256(raw).hexdigest() != ent.get("sha256"):
                problems.append(f"member hash/size mismatch {rel}")
        # Extract ONLY the expected member set into a private temp dir for validation.
        tmp = Path(tempfile.mkdtemp(prefix="ours_p_pkg_verify_"))
        run_results = {}
        try:
            if set(members) == expected_set:
                canonical = data_mod.validate_development_data(verify_array_files=True)
                run_files = list(integrity.REQUIRED_BUSINESS) + (
                    [integrity.TEST_FIXTURE_MARKER] if allow_test_fixture else [])
                for inst in paths.INSTANCES:
                    tid = paths.TASK_PREFIX + inst["instance_id"]
                    rd = tmp / "runs" / tid
                    rd.mkdir(parents=True)
                    for fn in run_files:
                        (rd / fn).write_bytes(members[f"{tid}/{fn}"])
                    probs, info = integrity.validate_run_dir(
                        rd, inst, canonical_summary=canonical, check_receipt=True,
                        allow_test_fixture=allow_test_fixture)
                    if probs:
                        problems.extend(f"run {tid}: {x}" for x in probs[:8])
                    run_results[inst["instance_id"]] = {"run_dir": rd, "info": info}
                if mode in ("full", "test_fixture"):
                    agg_dir = tmp / "aggregate"
                    agg_dir.mkdir()
                    agg_files = list(integrity.AGGREGATE_FILES) + (
                        [integrity.TEST_FIXTURE_MARKER] if allow_test_fixture else [])
                    for fn in agg_files:
                        (agg_dir / fn).write_bytes(members[f"aggregate/{fn}"])
                    summaries = {iid: paths.read_json(r["run_dir"] / "increment_summary.json")
                                 for iid, r in run_results.items()}
                    reports = {iid: paths.read_json(r["run_dir"] / "run_report.json")
                               for iid, r in run_results.items()}
                    run_dirs = {iid: r["run_dir"] for iid, r in run_results.items()}
                    agg_probs = integrity.validate_aggregate_dir(
                        agg_dir, run_dirs=run_dirs, summaries=summaries, reports=reports,
                        canonical_summary=canonical, allow_test_fixture=allow_test_fixture)
                    problems.extend(f"aggregate: {x}" for x in agg_probs[:8])
                    rep = paths.read_json(agg_dir / "aggregate_report.json")
                    val = paths.read_json(agg_dir / "validation.json")
                    for inst in paths.INSTANCES:
                        iid = inst["instance_id"]
                        info = run_results[iid]["info"]
                        if info and rep.get("instances", {}).get(iid, {}).get("business_files") != info["business_files"]:
                            problems.append(f"aggregate report business_files mismatch {iid}")
                        if info and val.get("instances", {}).get(iid, {}).get("business_files") != info["business_files"]:
                            problems.append(f"aggregate validation business_files mismatch {iid}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    res = {
        "schema": "ours-study1-p-offline-verify-v1",
        "result": "PASS" if not problems else "FAIL",
        "problems": problems[:30], "package": str(tar_path), "sha256": sha,
        "mode": mode, "fixture": mode in ("fixture", "test_fixture"),
        "n_files": len(members) - 1,
        "expected_n_files": None if mode == "fixture" else len(_expected_member_set(mode, task_ids)) - 1,
        "host_checked": False, "gpu_required": False,
    }
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True)
    ap.add_argument("--expected-sha256", default=None)
    ap.add_argument("--mode", choices=("full", "instances", "fixture"), default="full")
    ap.add_argument("--no-adjacent-check", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    res = verify_package(args.package, args.expected_sha256, args.mode,
                         check_adjacent=not args.no_adjacent_check)
    if args.json_out:
        paths.write_json_atomic(args.json_out, res)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
