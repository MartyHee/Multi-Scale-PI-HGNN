"""Shared task state transitions, candidate finalization and atomic publication."""
from __future__ import annotations
import hashlib, json, os, shutil, time, traceback, uuid
from pathlib import Path

from . import paths, integrity

STAGING_DIR = ".staging"
STATE_DIR = ".run_states"
FAILED_DIR = "failed_runs"
TEST_MARKER = integrity.TEST_FIXTURE_MARKER


class CandidateValidationError(RuntimeError):
    def __init__(self, problems, stage="VALIDATION"):
        self.problems = list(problems)
        self.stage = stage
        super().__init__("; ".join(str(x) for x in self.problems[:8]))


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _state_path(out_root, tid):
    return Path(out_root) / STATE_DIR / f"{tid}.json"


def state_history(out_root, tid):
    p = _state_path(out_root, tid)
    return paths.read_json(p).get("transitions", []) if p.is_file() else []


def record_state(out_root, tid, state, detail=None):
    p = _state_path(out_root, tid)
    hist = state_history(out_root, tid)
    hist.append({"state": state, "utc": _now(), "detail": detail})
    paths.write_json_atomic(p, {"task_id": tid, "transitions": hist})
    return hist


def create_staging_dir(out_root, tid, *, test_fixture=False):
    out_root = Path(out_root)
    final = out_root / "runs" / tid
    if os.path.lexists(final):
        raise FileExistsError(f"refusing to overwrite existing output directory: {final}")
    sroot = out_root / STAGING_DIR
    sroot.mkdir(parents=True, exist_ok=True)
    st = sroot / f"{tid}.{os.getpid()}.{uuid.uuid4().hex[:10]}"
    st.mkdir(parents=False, exist_ok=False)
    try:
        record_state(out_root, tid, "RUNNING", {
            "staging": st.name, "test_fixture": bool(test_fixture)})
    except BaseException as exc:
        archive_failed(out_root, tid, st, _failure_record(tid, "STATE_WRITE", exc, staging=st))
        raise
    return st


def _failure_record(tid, stage, error, problems=None, staging=None):
    rec = {
        "schema": "ours-study1-p-failure-v1", "task_id": tid,
        "stage": stage, "utc": _now(),
        "error_type": type(error).__name__ if error is not None else "ValidationError",
        "message": str(error) if error is not None else "",
        "problems": list(problems or []),
    }
    if error is not None:
        rec["traceback"] = traceback.format_exc()[-4000:]
    if staging is not None:
        rec["staging"] = str(staging)
    return rec


def archive_failed(out_root, tid, src_dir, failure):
    """Preserve a failed staging/final directory outside runs/<task_id>."""
    out_root = Path(out_root)
    src_dir = Path(src_dir)
    target = out_root / FAILED_DIR / f"{tid}.{failure.get('stage','FAILED')}.{uuid.uuid4().hex[:10]}"
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        if src_dir.exists():
            fpath = src_dir / "FAILURE.json"
            paths.write_json_atomic(fpath, failure)
            os.rename(src_dir, target)
        else:
            target.mkdir(parents=True, exist_ok=False)
            paths.write_json_atomic(target / "FAILURE.json", failure)
        record_state(out_root, tid, "FAILED", {
            "stage": failure.get("stage"), "error_type": failure.get("error_type"),
            "message": failure.get("message", "")[:500],
            "problems": failure.get("problems", [])[:10],
            "failed_dir": target.name})
        return target
    except Exception:
        # Never mask the original failure with cleanup errors.
        try:
            record_state(out_root, tid, "FAILED", {
                "stage": failure.get("stage"), "error_type": failure.get("error_type"),
                "message": failure.get("message", "")[:500],
                "problems": failure.get("problems", [])[:10],
                "cleanup_error": traceback.format_exc()[-500:]})
        except Exception:
            pass
        return None


def finalize_candidate(staging_dir, task, preflight_bytes, task_bytes, result,
                       canonical_summary, *, test_fixture=False):
    """Write common task/receipt/run_report/artifacts/TASK_COMPLETE files.

    TASK_COMPLETE.json is written last; writing happens only in the private
    staging directory.  For test fixtures an explicit TEST_FIXTURE.json marker
    and test_fixture identity are carried through all files.
    """
    staging_dir = Path(staging_dir)
    tid = task["task_id"]
    inst_id = task["instance_id"]
    preflight_sha = hashlib.sha256(preflight_bytes).hexdigest()
    task_sha = hashlib.sha256(task_bytes).hexdigest()
    for fn, raw in (("preflight_receipt.json", preflight_bytes), ("task.json", task_bytes)):
        p = staging_dir / fn
        if p.exists() and p.read_bytes() != raw:
            raise RuntimeError(f"staged {fn} differs from provided bytes")
        p.write_bytes(raw)
    if test_fixture:
        paths.write_json_atomic(staging_dir / TEST_MARKER, {
            "schema": "ours-study1-p-test-fixture-v1", "fixture": True,
            "synthetic": True, "smoke": False, "task_id": tid,
            "note": "Explicit synthetic control-flow fixture; not model inference or formal results."})
    res = dict(result)
    # External artifacts.json / TASK_COMPLETE.json are authoritative; never keep
    # preliminary inline artifacts (whose run_report hash predates this write).
    res.pop("artifacts", None)
    res["task_file_sha256"] = task_sha
    res["preflight_receipt_sha256"] = preflight_sha
    res["code_identity_sha256"] = paths.code_identity_sha()
    res["portable_data_identity"] = canonical_summary["portable_data_identity"]
    res["portable_data_identity_sha256"] = canonical_summary["portable_data_identity_sha256"]
    res["validation_summary_sha256"] = canonical_summary["portable_data_identity_sha256"]
    if test_fixture:
        res["mode"] = "test_fixture"; res["fixture"] = True; res["smoke"] = False
        res["test_fixture"] = True
    else:
        res["mode"] = "formal"; res["fixture"] = False; res["smoke"] = False
        res["test_fixture"] = False
    paths.write_json_atomic(staging_dir / "run_report.json", res)
    artifact_files = list(integrity.ARTIFACT_FILES) + ([TEST_MARKER] if test_fixture else [])
    artifacts = {}
    for fn in artifact_files:
        p = staging_dir / fn
        artifacts[fn] = {"sha256": paths.sha256_file(p), "bytes": p.stat().st_size}
    paths.write_json_atomic(staging_dir / "artifacts.json", {
        "schema": "ours-study1-p-artifacts-v1", "task_id": tid, "instance_id": inst_id,
        "mode": res["mode"], "smoke": False, "fixture": bool(test_fixture),
        "test_fixture": bool(test_fixture),
        "artifacts": artifacts, "code_identity_sha256": paths.code_identity_sha()})
    complete_artifacts = dict(artifacts)
    complete_artifacts["artifacts.json"] = {
        "sha256": paths.sha256_file(staging_dir / "artifacts.json"),
        "bytes": (staging_dir / "artifacts.json").stat().st_size}
    meta = paths.EXPECTED_INSTANCE_META[inst_id]
    complete = {
        "schema": "ours-study1-p-task-complete-v1",
        "task_id": tid, "instance_id": inst_id, "status": "COMPLETE",
        "mode": res["mode"], "fixture": bool(test_fixture), "smoke": False,
        "test_fixture": bool(test_fixture),
        "family": task["family"], "seed": task["seed"], "archive": task["archive"],
        "model_key": task["model_key"], "config_id": task["config_id"],
        "run_task_id": task["run_task_id"], "config_sha256": meta["config_sha256"],
        "n_params": meta["n_params"], "code_identity_sha256": paths.code_identity_sha(),
        "task_file_sha256": task_sha, "preflight_receipt_sha256": preflight_sha,
        "checkpoint_best_sha256": meta["checkpoint_best_sha256"],
        "archive_sha256": paths.ARCHIVES[task["archive"]]["sha256"],
        "artifacts": complete_artifacts,
        "finished_utc": _now(),
    }
    paths.write_json_atomic(staging_dir / "TASK_COMPLETE.json", complete)
    out_root = staging_dir.parent.parent if staging_dir.parent.name == STAGING_DIR else staging_dir.parent
    try:
        record_state(out_root, tid, "CANDIDATE_WRITTEN", {
            "staging": staging_dir.name, "test_fixture": bool(test_fixture),
            "complete_sha256": paths.sha256_file(staging_dir / "TASK_COMPLETE.json")})
    except BaseException as exc:
        archive_failed(out_root, tid, staging_dir,
                       _failure_record(tid, "STATE_WRITE", exc, staging=staging_dir))
        raise
    return complete


def default_validator(staging_dir, instance, canonical_summary, *, test_fixture=False):
    return integrity.validate_run_dir(staging_dir, instance, canonical_summary=canonical_summary,
                                      allow_test_fixture=test_fixture)


def _after_commit_state(out_root, tid, state, detail, warnings):
    """Auxiliary state history write after the atomic commit point.

    The final run directory (renamed atomically after full validation) is the
    sole commit record; its TASK_COMPLETE.json and external artifacts.json are
    cross-machine authoritative.  A state-log write failure here is reported
    as a warning and must never turn an already committed task into a failure
    or trigger rollback/archival of the published directory.
    """
    try:
        record_state(out_root, tid, state, detail)
    except BaseException as exc:  # noqa: BLE001
        warnings.append({
            "stage": state, "error_type": type(exc).__name__,
            "message": str(exc), "committed": True,
        })


def publish_candidate(out_root, tid, staging_dir, instance, canonical_summary, *,
                      test_fixture=False, validate_fn=None):
    """Validate private candidate, atomically publish, then write auxiliary states.

    Unique commit point: os.rename(staging_dir, runs/<tid>) after all required
    validation has passed in the private staging directory.  Nothing that can
    overturn success runs after that rename.  PUBLISHED/COMPLETE state-history
    writes are auxiliary notices; if one fails it is returned in
    ``auxiliary_warnings`` while the task remains committed and skip-eligible.
    """
    out_root = Path(out_root); staging_dir = Path(staging_dir)
    validate_fn = validate_fn or default_validator
    try:
        record_state(out_root, tid, "VALIDATING", {"staging": staging_dir.name})
    except BaseException as exc:
        archive_failed(out_root, tid, staging_dir,
                       _failure_record(tid, "STATE_WRITE", exc, staging=staging_dir))
        raise
    try:
        probs, info = validate_fn(staging_dir, instance, canonical_summary,
                                  test_fixture=test_fixture)
    except BaseException as exc:
        failure = _failure_record(tid, "VALIDATION_EXCEPTION", exc, staging=staging_dir)
        archive_failed(out_root, tid, staging_dir, failure)
        raise
    if probs or not info or not info.get("ok"):
        failure = _failure_record(tid, "VALIDATION_FAILED", None,
                                  problems=(probs or ["validator returned no ok info"]),
                                  staging=staging_dir)
        archive_failed(out_root, tid, staging_dir, failure)
        raise CandidateValidationError(probs or ["validator returned no ok info"], "VALIDATION_FAILED")
    final = out_root / "runs" / tid
    if os.path.lexists(final):
        failure = _failure_record(tid, "PUBLISH_TARGET_EXISTS", FileExistsError(str(final)),
                                  problems=["refusing to overwrite existing final directory"],
                                  staging=staging_dir)
        archive_failed(out_root, tid, staging_dir, failure)
        raise FileExistsError(f"refusing to overwrite existing output directory: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(staging_dir, final)  # unique atomic commit point
    except BaseException as exc:
        failure = _failure_record(tid, "PUBLISH", exc, staging=staging_dir)
        archive_failed(out_root, tid, staging_dir, failure)
        raise
    # From here on the task is committed; only auxiliary state notices remain.
    warnings = []
    _after_commit_state(out_root, tid, "PUBLISHED", {"final": str(final)}, warnings)
    _after_commit_state(out_root, tid, "COMPLETE", {
        "final": str(final), "test_fixture": bool(test_fixture),
        "complete_sha256": paths.sha256_file(final / "TASK_COMPLETE.json")}, warnings)
    try:
        transitions = state_history(out_root, tid)
    except Exception:  # state log is auxiliary only; never fail a committed task on it
        transitions = []
    return {"final": str(final), "validation": info,
            "commit_point": "atomic_rename_after_staging_validation",
            "committed": True, "auxiliary_warnings": warnings,
            "transitions": transitions}


def inspect_task_status(out_root, tid):
    """Shared read-only status for monitor/launcher diagnostics.

    Completion is determined by the A commit point content marker, never by
    directory existence alone: public runs/<tid> must contain a valid
    TASK_COMPLETE status and no residual INCOMPLETE/TASK_FAILED markers.
    Real staging, state history and preserved failed archives are consulted so
    running/validating/failed tasks are never reported as PENDING and retries
    after failure are visible as new RUNNING work while old archives remain.
    """
    out_root = Path(out_root)
    rd = out_root / "runs" / tid
    final_exists = rd.is_dir()
    residual_fail = (rd / "INCOMPLETE").exists() or (rd / "TASK_FAILED.json").exists()
    complete_ok = False
    if final_exists and (rd / "TASK_COMPLETE.json").is_file() and not residual_fail:
        try:
            comp = paths.read_json(rd / "TASK_COMPLETE.json")
            complete_ok = (isinstance(comp, dict) and comp.get("status") == "COMPLETE" and
                           all((rd / f).is_file() for f in integrity.REQUIRED_BUSINESS))
        except Exception:
            complete_ok = False
    staging_root = out_root / STAGING_DIR
    staging_dirs = sorted(p.name for p in staging_root.glob(tid + ".*") if p.is_dir()) \
        if staging_root.is_dir() else []
    failed_root = out_root / FAILED_DIR
    failed_dirs = sorted(p.name for p in failed_root.glob(tid + ".*") if p.is_dir()) \
        if failed_root.is_dir() else []
    try:
        hist = state_history(out_root, tid)
    except Exception:
        hist = []
    states = [x.get("state") for x in hist if isinstance(x, dict)]
    last = states[-1] if states else None
    if complete_ok:
        status = "COMPLETE"
    elif final_exists:
        # Any public final directory that is not a valid committed result must
        # never be treated as pending/complete.
        status = "FAILED"
    elif staging_dirs:
        if last in ("VALIDATING", "CANDIDATE_WRITTEN"):
            status = "VALIDATING"
        else:
            status = "RUNNING"
    elif failed_dirs or last == "FAILED":
        status = "FAILED"
    elif states:
        # History without staging/final/archive means an interrupted pre-commit
        # attempt or inconsistent state log; do not report PENDING.
        status = "FAILED"
    else:
        status = "PENDING"
    if final_exists:
        size_root = rd
    elif staging_dirs:
        size_root = staging_root / staging_dirs[-1]
    else:
        size_root = None
    size = sum(p.stat().st_size for p in size_root.rglob("*") if p.is_file()) \
        if size_root is not None and size_root.is_dir() else 0
    return {
        "task_id": tid, "status": status, "complete": bool(complete_ok),
        "final_exists": bool(final_exists), "residual_fail_marker": bool(residual_fail),
        "staging_dirs": staging_dirs, "failed_archives": failed_dirs,
        "history": states, "last_state": last, "size_bytes": int(size),
    }

def validate_complete_for_skip(final_dir, instance, canonical_summary, *, test_fixture=False):
    return integrity.validate_run_dir(final_dir, instance, canonical_summary=canonical_summary,
                                      allow_test_fixture=test_fixture)
