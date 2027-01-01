"""Shared G0 timing serializer/readback for paired packages (R5/P frozen sources)."""
from __future__ import annotations
import math

R5_TRAINING_SOURCE = "R5 train_log.csv epoch_sec sum (all epochs)"
R5_TRAINING_SOURCE_LEGACY = "R5 train_log.csv epoch_sec sum"
P_DIAGNOSTIC_SOURCE = "P run_report.elapsed_sec"
TRAINING_SOURCES_ALLOWED = (R5_TRAINING_SOURCE, R5_TRAINING_SOURCE_LEGACY)
DIAGNOSTIC_SOURCES_ALLOWED = (P_DIAGNOSTIC_SOURCE,)
CORE_NUMERIC_FIELDS = (
    "training_elapsed_sec", "diagnostic_elapsed_sec",
    "training_peak_allocated_mb", "training_peak_reserved_mb",
    "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb",
)
STANDARD_FIELDS = (
    "training_elapsed_sec", "training_elapsed_wall_sec_total",
    "training_peak_allocated_mb", "training_peak_reserved_mb",
    "diagnostic_elapsed_sec", "diagnostic_elapsed_wall_sec_total",
    "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb",
)


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def serialize_g0_timing(r5_elapsed_sec, p_diag_elapsed_sec, p_peak_alloc_0_7=None,
                        p_peak_reserved=None):
    if not _fin(r5_elapsed_sec) or float(r5_elapsed_sec) < 0:
        raise ValueError("R5 training elapsed invalid")
    if not _fin(p_diag_elapsed_sec) or float(p_diag_elapsed_sec) < 0:
        raise ValueError("P diagnostic elapsed invalid")
    out = {
        "training_elapsed_sec": round(float(r5_elapsed_sec), 4),
        "training_elapsed_source": R5_TRAINING_SOURCE,
        "diagnostic_elapsed_sec": round(float(p_diag_elapsed_sec), 4),
        "diagnostic_elapsed_source": P_DIAGNOSTIC_SOURCE,
        "training_peak_allocated_mb": None,
        "training_peak_reserved_mb": None,
        "diagnostic_peak_allocated_mb": (None if p_peak_alloc_0_7 is None
                                         else round(float(p_peak_alloc_0_7), 4)),
        "diagnostic_peak_reserved_mb": (None if p_peak_reserved is None
                                        else round(float(p_peak_reserved), 4)),
        "training_elapsed_wall_sec_total": None,
        "diagnostic_elapsed_wall_sec_total": None,
        "timing_sources": {"training": R5_TRAINING_SOURCE, "diagnostic": P_DIAGNOSTIC_SOURCE},
    }
    out["missing_fields"] = [k for k in CORE_NUMERIC_FIELDS if out.get(k) is None]
    out["timing_missing_fields"] = [k for k in STANDARD_FIELDS if out.get(k) is None]
    return out


def _norm_source(s):
    if s == R5_TRAINING_SOURCE_LEGACY:
        return R5_TRAINING_SOURCE
    return s


def validate_g0_timing(timing, *, expected=None, allow_legacy_alias=True):
    """Validate serialized G0 timing fields; returns list of problems.

    Used both by package writer/reader and offline verification for all three frozen seeds.
    Missing values must remain null/absent and be declared, never filled with defaults.
    """
    probs = []
    if not isinstance(timing, dict):
        return ["G0 timing evidence missing/not dict"]
    for k in ("training_elapsed_sec", "diagnostic_elapsed_sec"):
        if not _fin(timing.get(k)) or float(timing[k]) < 0:
            probs.append(f"G0 timing {k} missing/invalid")
    for k in ("training_peak_allocated_mb", "training_peak_reserved_mb"):
        if timing.get(k) is not None:
            probs.append(f"G0 historical {k} must stay null")
    for k in ("diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb"):
        v = timing.get(k)
        if v is not None and (not _fin(v) or float(v) < 0):
            probs.append(f"G0 timing {k} invalid")
    for k in ("training_elapsed_wall_sec_total", "diagnostic_elapsed_wall_sec_total"):
        v = timing.get(k)
        if v is not None and (not _fin(v) or float(v) < 0):
            probs.append(f"G0 timing {k} invalid")
    ts = timing.get("timing_sources")
    if not isinstance(ts, dict) or set(ts) != {"training", "diagnostic"}:
        probs.append("G0 timing_sources missing/invalid")
    else:
        tr_s, dg_s = ts.get("training"), ts.get("diagnostic")
        allowed_tr = TRAINING_SOURCES_ALLOWED if allow_legacy_alias else (R5_TRAINING_SOURCE,)
        if tr_s not in allowed_tr:
            probs.append(f"G0 timing_sources.training unsupported: {tr_s!r}")
        if dg_s not in DIAGNOSTIC_SOURCES_ALLOWED:
            probs.append(f"G0 timing_sources.diagnostic unsupported: {dg_s!r}")
        tr_i, dg_i = timing.get("training_elapsed_source"), timing.get("diagnostic_elapsed_source")
        if tr_i not in allowed_tr:
            probs.append(f"G0 training_elapsed_source unsupported: {tr_i!r}")
        if dg_i not in DIAGNOSTIC_SOURCES_ALLOWED:
            probs.append(f"G0 diagnostic_elapsed_source unsupported: {dg_i!r}")
        if tr_i in allowed_tr and tr_s in allowed_tr and _norm_source(tr_i) != _norm_source(tr_s):
            probs.append("G0 training source string differs from timing_sources.training")
        if dg_i in DIAGNOSTIC_SOURCES_ALLOWED and dg_s in DIAGNOSTIC_SOURCES_ALLOWED and dg_i != dg_s:
            probs.append("G0 diagnostic source string differs from timing_sources.diagnostic")
    mf = timing.get("timing_missing_fields")
    if not isinstance(mf, list) or not all(isinstance(x, str) for x in mf):
        probs.append("G0 timing_missing_fields missing/invalid")
    else:
        calc = [k for k in STANDARD_FIELDS if timing.get(k) is None]
        if mf != calc:
            probs.append(f"G0 timing_missing_fields mismatch: {mf} != {calc}")
    legacy_missing = timing.get("missing_fields")
    if not isinstance(legacy_missing, list) or not all(isinstance(x, str) for x in legacy_missing):
        probs.append("G0 missing_fields missing/invalid")
    else:
        exp_legacy = [k for k in CORE_NUMERIC_FIELDS if timing.get(k) is None]
        if legacy_missing != exp_legacy:
            probs.append(f"G0 missing_fields mismatch: {legacy_missing} != {exp_legacy}")
    if expected:
        for k in ("training_elapsed_sec", "diagnostic_elapsed_sec",
                  "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb"):
            if k in expected and expected[k] is not None:
                if not _fin(timing.get(k)) or abs(float(timing[k]) - float(expected[k])) > 1e-9:
                    probs.append(f"G0 timing {k} value mismatch: {timing.get(k)!r} != {expected[k]!r}")
    return probs
