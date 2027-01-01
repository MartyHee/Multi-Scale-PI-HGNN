"""Paired-seed G aggregate: 12 instances (G0-G3 x 3 seeds), paired contrasts/statistics and focus tables."""
from __future__ import annotations
import argparse, csv, hashlib, io, json, math, os, shutil, tarfile, tempfile, time
from pathlib import Path
import numpy as np

from . import paths, config, data as gdata, metrics as gmetrics, integrity, g0_reference
from . import make_tasks, initial_screen, timing as gtiming
from src.r2_baseline import data as data_mod

INTERNAL_MODE_TO_PACKAGE_MODE = {"formal": "full", "test_fixture": "test_fixture"}
PACKAGE_MODE_TO_INTERNAL_MODE = {v: k for k, v in INTERNAL_MODE_TO_PACKAGE_MODE.items()}


def internal_mode_for_package(package_mode):
    if package_mode not in PACKAGE_MODE_TO_INTERNAL_MODE:
        raise ValueError(f"unsupported package mode {package_mode!r}")
    return PACKAGE_MODE_TO_INTERNAL_MODE[package_mode]


def package_mode_for_internal(internal_mode):
    if internal_mode not in INTERNAL_MODE_TO_PACKAGE_MODE:
        raise ValueError(f"unsupported internal mode {internal_mode!r}")
    return INTERNAL_MODE_TO_PACKAGE_MODE[internal_mode]


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()
NORM_RATIO_EPS = 1e-18
NORM_RATIO_EPS_REASON = "abs(denominator) <= 1e-18 (normalized MSE scale; derived ratio blanked; raw scores unchanged)"
LOAD_WEIGHT_DISP = 1.0 / 12.0
LOAD_WEIGHT_FORCE = 1.0 / 24.0


def _strict_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _strict_int(v):
    return type(v) is int


def _strict_close(v, expected, tol):
    return _strict_num(v) and abs(float(v) - float(expected)) <= tol


def _strict_map_values(d, ref, tol, keys):
    if not isinstance(d, dict) or set(d) != set(keys):
        return False
    return all(_strict_close(d.get(k), ref[k], tol) for k in keys)


def _timing_seed17_problems(timing, expected):
    probs = []
    keys = set(expected)
    if not isinstance(timing, dict) or set(timing) != keys:
        return ["seed17 timing keys mismatch"]
    for k in ("training_elapsed_sec_epochs", "training_elapsed_wall_sec_total",
              "training_peak_allocated_mb", "training_peak_reserved_mb",
              "diagnostic_elapsed_sec", "diagnostic_elapsed_wall_sec_total",
              "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb"):
        if not _strict_close(timing.get(k), expected[k], 1e-6):
            probs.append(f"seed17 timing {k} mismatch/invalid")
    if timing.get("timing_sources") != expected["timing_sources"]:
        probs.append("seed17 timing_sources mismatch")
    mf = timing.get("timing_missing_fields")
    if mf != expected["timing_missing_fields"]:
        probs.append("seed17 timing_missing_fields mismatch")
    return probs


def _raw_validation_strict_problems(raw, ref, variant):
    probs = []
    keys = {"selection_metric", "slices", "comprehensive", "best_epoch", "n_params", "source"}
    if not isinstance(raw, dict) or set(raw) != keys:
        return [f"{variant} raw_validation keys mismatch"]
    if not _strict_close(raw.get("selection_metric"), ref["selection"], 1e-15):
        probs.append(f"{variant} raw_validation selection_metric mismatch/invalid")
    if not _strict_close(raw.get("comprehensive"), raw.get("selection_metric"), 1e-15):
        probs.append(f"{variant} raw_validation comprehensive != selection_metric")
    if not isinstance(raw.get("slices"), dict) or set(raw["slices"]) != set(paths.VAL_ROLES) or \
            not all(_strict_close(raw["slices"].get(r), ref["slices"][r], 1e-15) for r in paths.VAL_ROLES):
        probs.append(f"{variant} raw_validation slices mismatch/invalid")
    if not _strict_int(raw.get("best_epoch")) or raw.get("best_epoch") != ref["best_epoch"]:
        probs.append(f"{variant} raw_validation best_epoch mismatch/invalid")
    if not _strict_int(raw.get("n_params")) or raw.get("n_params") != ref["n_params"]:
        probs.append(f"{variant} raw_validation n_params mismatch/invalid")
    if raw.get("source") != ref["raw_source"]:
        probs.append(f"{variant} raw_validation source string mismatch")
    return probs


def component_contribution_values(delta_c, weight, net_delta, *, eps=NORM_RATIO_EPS):
    """Return weighted delta and signed net share with fixed near-zero blank rule."""
    weighted = float(delta_c) * float(weight)
    if abs(float(net_delta)) <= eps:
        return {"weighted_delta": weighted, "net_share": "",
                "net_share_blank_reason": NORM_RATIO_EPS_REASON}
    return {"weighted_delta": weighted, "net_share": weighted / float(net_delta),
            "net_share_blank_reason": ""}


def build_load_group_rows(seed, variant_id, role, field_scores_variant, field_scores_g0,
                          fields_meta, group_kind, *, eps=NORM_RATIO_EPS):
    """Production load/kinship contribution rows computed from per-field raw scores.

    Fixed near-zero rule: derived ratios are blanked if |denominator| <= 1e-18 in normalized
    MSE sum units (same scale as the original near-zero energy threshold); raw scores and
    original scoring tolerances are unchanged. Signed shares may be negative or exceed 1.
    """
    if set(field_scores_variant) != set(field_scores_g0) or len(field_scores_variant) != 13:
        raise RuntimeError("load contribution requires identical 13 field score keys")
    fields_all = sorted(field_scores_variant)
    for f in fields_all:
        if f not in fields_meta:
            raise RuntimeError(f"load field missing from T3.csv mapping: {f}")
    groups = {}
    if group_kind == "field":
        for f in fields_all:
            groups[f] = [f]
    elif group_kind == "kinship":
        for f in fields_all:
            groups.setdefault(fields_meta[f]["pattern_group_id"], []).append(f)
        groups = {k: sorted(v) for k, v in sorted(groups.items())}
        if len(groups) != 7 or sorted(f for v in groups.values() for f in v) != fields_all:
            raise RuntimeError("kinship group mapping must partition 13 loads into 7 groups")
    elif group_kind == "design":
        for f in fields_all:
            groups[f] = [f]
    else:
        raise ValueError(f"unsupported load group kind {group_kind}")
    delta = {f: float(field_scores_variant[f]) - float(field_scores_g0[f]) for f in fields_all}
    net = math.fsum(delta[f] for f in fields_all)
    rows = []
    for group_name in sorted(groups):
        inside = sorted(groups[group_name])
        outside = sorted(f for f in fields_all if f not in set(inside))
        group_sum = math.fsum(delta[f] for f in inside)
        group_mean = group_sum / len(inside)
        if abs(net) <= eps:
            share = ""; share_reason = NORM_RATIO_EPS_REASON
        else:
            share = group_sum / net; share_reason = ""
        rem_sum = math.fsum(delta[f] for f in outside) if outside else None
        rem_mean = (rem_sum / len(outside)) if outside else ""
        base_rem = math.fsum(float(field_scores_g0[f]) for f in outside) if outside else 0.0
        if outside and abs(base_rem) > eps:
            rel = rem_sum / base_rem; rel_reason = ""
        else:
            rel = ""; rel_reason = NORM_RATIO_EPS_REASON if outside else "no remaining fields outside left-out group"
        rows.append({
            "seed": int(seed), "variant_id": variant_id, "role": role,
            "group_type": group_kind, "left_out_group": group_name,
            "fields_in_group": ";".join(inside), "member_count": len(inside),
            "group_delta_vs_G0": group_mean,
            "group_share_of_total_delta": share,
            "group_share_blank_reason": share_reason,
            "leave_out_remaining_mean_delta": rem_mean,
            "leave_out_remaining_relative_delta": rel,
            "leave_out_relative_blank_reason": rel_reason,
            "remaining_groups": ";".join(sorted(k for k in groups if k != group_name)),
            "total_delta_sum": net,
            "g0_remaining_sum": base_rem if outside else "",
            "near_zero_threshold_norm_mse": eps,
            "ratio_rule": "derived ratios only; blank if |denominator| <= threshold in normalized MSE sum units",
        })
    return rows


def _validate_load_role_samples(val_errors, role):
    ids = [str(x) for x in val_errors[f"{role}_sample_ids"]]
    expected_per = 49 if role == "val_load" else 5
    expected_n = 637 if role == "val_load" else 65
    if len(ids) != expected_n:
        raise RuntimeError(f"{role} sample count {len(ids)} != {expected_n}")
    counts = {}
    for sid in ids:
        parts = sid.split("|")
        if len(parts) != 2:
            raise RuntimeError(f"bad {role} sample_id {sid}")
        counts[parts[1]] = counts.get(parts[1], 0) + 1
    if len(counts) != 13 or any(c != expected_per for c in counts.values()):
        raise RuntimeError(f"{role} load partition must have 13 loads x {expected_per} designs")
    return sorted(counts)



def _vals_from_npz_bytes(b):
    with np.load(io.BytesIO(b), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _tar_member(tf, name):
    return tf.extractfile(tf.getmember(name)).read()


def load_val_errors_prod(seed, variant):
    seed = int(seed)
    if variant == "G0":
        ref = paths.G0_SEED_REFERENCE[seed]
        with tarfile.open(paths.ROUND5_ARCHIVE, "r:gz") as tf:
            b = _tar_member(tf, f"{ref['r5_task_id']}/val_errors.npz")
        return _vals_from_npz_bytes(b)
    if seed == paths.INITIAL_SEED:
        tid = f"study1g_{variant}_s{seed}"
        with tarfile.open(paths.INITIAL_SCREEN_PACKAGE, "r:gz") as tf:
            b = _tar_member(tf, f"runs/{tid}/val_errors.npz")
        return _vals_from_npz_bytes(b)
    tid = paths.paired_task_id(variant, seed)
    p = paths.G_OUT / "runs" / tid / "val_errors.npz"
    if not p.is_file():
        raise FileNotFoundError(p)
    return dict(np.load(p, allow_pickle=False))


def _record_from_paired_runs(root, task, summary, allow_test_fixture):
    tid = task["task_id"]; variant = task["variant_id"]; seed = int(task["seed"])
    tr_dir = Path(root) / "runs" / tid
    diag_dir = Path(root) / "diagnostics" / tid
    probs, tinfo = integrity.validate_training_run(
        tr_dir, task, canonical_summary=summary, allow_test_fixture=allow_test_fixture,
        require_completion=True, check_receipt=True)
    if probs:
        raise RuntimeError(f"paired training invalid {tid}: {probs[:5]}")
    probs2, dinfo = integrity.validate_diagnostic_dir(
        diag_dir, task, tr_dir, canonical_summary=summary, allow_test_fixture=allow_test_fixture,
        require_completion=True)
    if probs2:
        raise RuntimeError(f"paired diagnostic invalid {tid}: {probs2[:5]}")
    tm = paths.read_json(tr_dir / "run_manifest.json")
    vm = paths.read_json(tr_dir / "val_metrics.json")
    rep = paths.read_json(diag_dir / "diagnostic_report.json")
    z = dict(np.load(diag_dir / "increment_graph_metrics.npz", allow_pickle=False))
    summary_inc = paths.read_json(diag_dir / "increment_summary.json")
    raw = {
        "selection_metric": float(vm["selection_metric"]),
        "slices": {r: float(vm["slice_selection"][r]) for r in paths.VAL_ROLES},
        "comprehensive": float(vm["selection_metric"]),
        "best_epoch": int(vm["best_epoch"]), "n_params": int(vm["n_params"]),
        "source": f"training val_metrics {tid}",
    }
    timing = {
        "training_elapsed_sec_epochs": tm.get("elapsed_sec_epochs_total"),
        "training_elapsed_wall_sec_total": tm.get("elapsed_wall_sec_total"),
        "training_peak_allocated_mb": tm.get("peak_allocated_mb"),
        "training_peak_reserved_mb": tm.get("peak_reserved_mb"),
        "diagnostic_elapsed_sec": rep.get("elapsed_sec_evaluation"),
        "diagnostic_elapsed_wall_sec_total": rep.get("elapsed_sec_total"),
        "diagnostic_peak_allocated_mb": rep.get("peak_allocated_mb"),
        "diagnostic_peak_reserved_mb": rep.get("peak_reserved_mb"),
        "timing_sources": {"training": "run_manifest.json timing fields",
                           "diagnostic": "diagnostic_report.json timing fields"},
    }
    timing["timing_missing_fields"] = [k for k in (
        "training_elapsed_sec_epochs", "training_elapsed_wall_sec_total",
        "training_peak_allocated_mb", "training_peak_reserved_mb",
        "diagnostic_elapsed_sec", "diagnostic_elapsed_wall_sec_total",
        "diagnostic_peak_allocated_mb", "diagnostic_peak_reserved_mb") if timing.get(k) is None]
    roles_p0 = {r: float(rep["roles"][r]["selection_metric"]) for r in paths.ALL_ROLES}
    val_err = dict(np.load(tr_dir / "val_errors.npz", allow_pickle=False))
    return {
        "variant_id": variant, "seed": seed, "mode": rep.get("mode"),
        "fixture": rep.get("fixture", False), "test_fixture": rep.get("test_fixture", False),
        "source_kind": "paired_run",
        "source": {"training_run": f"runs/{tid}", "diagnostic": f"diagnostics/{tid}",
                   "training_manifest_sha256": tinfo["run_manifest_sha256"],
                   "val_metrics_sha256": tinfo["val_metrics_sha256"],
                   "diagnostic_report_sha256": paths.sha256_file(diag_dir / "diagnostic_report.json"),
                   "increment_npz_sha256": paths.sha256_file(diag_dir / "increment_graph_metrics.npz")},
        "raw_validation": raw, "roles_p0": roles_p0,
        "arrays": z, "summary": summary_inc, "diagnostic_report": rep,
        "timing": timing, "val_errors": val_err,
    }


def _validate_g0_record_for_aggregate(rec, allow_test_fixture, moments, field_meta):
    probs = []
    if not isinstance(rec, dict) or rec.get("variant_id") != "G0" or \
            not _strict_int(rec.get("seed")) or int(rec["seed"]) not in paths.ALL_SEEDS:
        return ["G0 record identity invalid"]
    seed = int(rec["seed"]); ref = paths.G0_SEED_REFERENCE[seed]
    if bool(rec.get("fixture")) is not bool(allow_test_fixture) or \
            bool(rec.get("test_fixture")) is not bool(allow_test_fixture):
        return [f"G0 record fixture identity mismatch seed {seed}"]
    arrays = rec.get("arrays")
    if not isinstance(arrays, dict):
        return [f"G0 record arrays missing seed {seed}"]
    probs.extend(gmetrics.validate_arrays(arrays))
    if probs:
        return probs
    canon = g0_reference.canonical_arrays_digest(arrays)
    if allow_test_fixture:
        if rec.get("source", {}).get("synthetic_test_fixture") is not True:
            probs.append(f"test fixture G0 record missing synthetic source flag seed {seed}")
        if rec.get("canonical_arrays_sha256") != canon:
            probs.append(f"test fixture G0 canonical claim mismatch seed {seed}")
    else:
        if canon != ref["canonical_arrays_sha256"]:
            probs.append(f"G0 arrays canonical digest mismatch seed {seed}")
        if rec.get("canonical_arrays_sha256") != ref["canonical_arrays_sha256"]:
            probs.append(f"G0 record canonical arrays digest claim mismatch seed {seed}")
        exp_src = {"R5_archive_sha256": paths.ROUND5_ARCHIVE_SHA256,
                   "P_archive_sha256": paths.P_ARCHIVE_SHA256,
                   "R5_member": ref["r5_task_id"], "P_member": ref["p_task_id"]}
        if rec.get("source") != exp_src:
            probs.append(f"G0 source archive identity mismatch seed {seed}")
        rv_ref = {"selection": ref["selection"], "slices": ref["slice_selection"],
                  "best_epoch": ref["best_epoch"], "n_params": paths.G0_N_PARAMS,
                  "raw_source": "R5 val_metrics.json"}
        probs.extend(f"G0 seed {seed} {x}" for x in _raw_validation_strict_problems(
            rec.get("raw_validation"), rv_ref, "G0"))
        if not _strict_map_values(rec.get("roles_p0"), ref["roles_p0"], 1e-15, paths.ALL_ROLES):
            probs.append(f"G0 roles_p0 reference mismatch seed {seed}")
        tp = gtiming.validate_g0_timing(rec.get("timing"), expected={
            "training_elapsed_sec": ref["training_elapsed_sec"],
            "diagnostic_elapsed_sec": ref["diagnostic_elapsed_sec"],
            "diagnostic_peak_allocated_mb": ref["diagnostic_peak_allocated_mb"],
            "diagnostic_peak_reserved_mb": ref["diagnostic_peak_reserved_mb"]})
        probs.extend(f"G0 timing seed {seed}: {x}" for x in tp)
    recomputed = gmetrics.build_summary(arrays, field_meta, moments,
                                        mode="test_fixture" if allow_test_fixture else "formal",
                                        fixture=bool(allow_test_fixture),
                                        test_fixture=bool(allow_test_fixture))
    if rec.get("summary") != recomputed:
        probs.append(f"G0 record summary inconsistent with arrays seed {seed}")
    if not allow_test_fixture:
        gs = recomputed
        if not _strict_close(gs["overall"]["selection_metric_inc_norm_mse"], ref["p0"]["inc_equal"], 1e-12) or \
                not _strict_close(gs["overall"]["disp"]["mean_inc_norm_mse"], ref["p0"]["inc_disp"], 1e-12) or \
                not _strict_close(gs["overall"]["force"]["mean_inc_norm_mse"], ref["p0"]["inc_force"], 1e-12):
            probs.append(f"G0 P0 increment reference mismatch seed {seed}")
    return probs

def _validate_seed17_record(rec, allow_test_fixture, moments, field_meta):
    probs = []
    v = rec.get("variant_id"); seed = rec.get("seed")
    if v not in paths.TRAIN_VARIANTS or not _strict_int(seed) or seed != paths.INITIAL_SEED:
        return ["initial seed17 record identity invalid"]
    if bool(rec.get("fixture")) is not bool(allow_test_fixture) or \
            bool(rec.get("test_fixture")) is not bool(allow_test_fixture):
        return [f"initial seed17 fixture identity mismatch {v}"]
    arrays = rec.get("arrays")
    probs.extend(gmetrics.validate_arrays(arrays))
    if probs:
        return probs
    canon = g0_reference.canonical_arrays_digest(arrays)
    ref = paths.INITIAL_SCREEN_REFERENCE[v]
    if allow_test_fixture:
        if not isinstance(rec.get("source"), dict) or rec["source"].get("synthetic_test_fixture") is not True:
            probs.append(f"test fixture initial record missing synthetic flag {v}")
    else:
        if not isinstance(rec.get("canonical_arrays_sha256"), str) or rec.get("canonical_arrays_sha256") != ref["canonical"]:
            probs.append(f"initial seed17 canonical claim mismatch {v}")
        if canon != ref["canonical"]:
            probs.append(f"initial seed17 arrays canonical digest mismatch {v}")
        if rec.get("source") != ref["source"]:
            probs.append(f"initial seed17 source identity mismatch {v}")
        rv_ref = {"selection": ref["selection"], "slices": ref["slices"],
                  "best_epoch": ref["best_epoch"], "n_params": ref["n_params"],
                  "raw_source": ref["raw_source"]}
        probs.extend(f"initial seed17 {v} {x}" for x in _raw_validation_strict_problems(
            rec.get("raw_validation"), rv_ref, v))
        if not _strict_map_values(rec.get("roles_p0"), ref["roles_p0"], 1e-15, paths.ALL_ROLES):
            probs.append(f"initial seed17 roles_p0 mismatch {v}")
        probs.extend(f"initial seed17 {v} {x}" for x in _timing_seed17_problems(
            rec.get("timing"), ref["timing"]))
    recomputed = gmetrics.build_summary(arrays, field_meta, moments,
                                        mode="test_fixture" if allow_test_fixture else "formal",
                                        fixture=bool(allow_test_fixture),
                                        test_fixture=bool(allow_test_fixture))
    if rec.get("summary") != recomputed:
        probs.append(f"initial seed17 summary inconsistent {v}")
    return probs

def collect_records(out_root, summary, *, allow_test_fixture=False, g0_records=None, seed17_records=None):
    if allow_test_fixture:
        if not g0_records or not seed17_records:
            raise RuntimeError("test_fixture aggregate requires explicit synthetic G0 and seed17 record maps")
        g0s = {int(k): g0_records[k] for k in g0_records}
        if set(g0s) != set(paths.ALL_SEEDS):
            raise RuntimeError("test_fixture G0 records must cover seeds 20261117/18/19")
        s17 = dict(seed17_records)
        if set(s17) != set(paths.TRAIN_VARIANTS):
            raise RuntimeError("test_fixture seed17 records must cover G1/G2/G3")
        paired = {}
        for t in make_tasks.all_tasks():
            paired[(int(t["seed"]), t["variant_id"])] = _record_from_paired_runs(
                out_root, t, summary, allow_test_fixture=True)
    else:
        if g0_records is not None or seed17_records is not None:
            raise RuntimeError("explicit G0/seed17 records only allowed in test_fixture mode")
        g0s = g0_reference.all_g0_records(summary)
        for seed, rec in g0s.items():
            rec["source_kind"] = "frozen_g0_r5_p"
            rec["val_errors"] = load_val_errors_prod(seed, "G0")
        s17 = initial_screen.load_seed17_records(summary)
        for v, rec in s17.items():
            rec["val_errors"] = load_val_errors_prod(paths.INITIAL_SEED, v)
        paired = {}
        for t in make_tasks.all_tasks():
            paired[(int(t["seed"]), t["variant_id"])] = _record_from_paired_runs(
                out_root, t, summary, allow_test_fixture=False)
    records = {}
    for seed in paths.ALL_SEEDS:
        g0rec = dict(g0s[seed]); g0rec.setdefault("val_errors", None)
        records[(seed, "G0")] = g0rec
        for v in paths.TRAIN_VARIANTS:
            if seed == paths.INITIAL_SEED:
                rec = dict(s17[v])
            else:
                rec = paired[(seed, v)]
            records[(seed, v)] = rec
    return records


def _scope_block(rec, scope_type, group):
    s = rec["summary"]
    if scope_type == "overall":
        return s["overall"]
    if scope_type == "design":
        return s["by_design"][group]
    if scope_type == "load_group":
        return s["by_load_group"][group]["summary"]
    if scope_type == "load_family":
        return s["by_load_family"][group]["summary"]
    raise ValueError(scope_type)


def _component_lookup(block, component):
    for task in ("disp", "force"):
        for c in block[task]["components"]:
            if c["component"] == component:
                return c
    raise KeyError(component)


def _ry_row(variant_id, seed, group, n_designs, block, g0_ry=None):
    ry = _component_lookup(block, "ry"); rz = _component_lookup(block, "rz")
    other5 = [c for c in block["disp"]["components"] if c["component"] != "ry"]
    row = {
        "variant_id": variant_id, "seed": int(seed), "design_group": group, "n_designs": int(n_designs),
        "ry_inc_norm_mse": float(ry["inc_norm_mse"]),
        "ry_truth_change_energy": float(ry["truth_change_norm_mse"]),
        "ry_pred_change_energy": float(ry["pred_change_norm_mse"]),
        "ry_zero_control": float(ry["zero_increment_control_norm_mse"]),
        "ry_amplitude_ratio_sqrt_A_over_B": ("" if ry["amplitude_ratio_sqrt_A_over_B"] is None
                                             else float(ry["amplitude_ratio_sqrt_A_over_B"])),
        "ry_direction_cosine_A_B_E": ("" if ry["direction_cosine_A_B_E"] is None
                                      else float(ry["direction_cosine_A_B_E"])),
        "ry_inc_over_zero_control": ("" if ry["zero_increment_control_norm_mse"] <= gmetrics.NEAR_ZERO_NORM_MSE
                                     else float(ry["inc_norm_mse"] / ry["zero_increment_control_norm_mse"])),
        "rz_inc_norm_mse": float(rz["inc_norm_mse"]),
        "rz_truth_change_energy": float(rz["truth_change_norm_mse"]),
        "rz_zero_control": float(rz["zero_increment_control_norm_mse"]),
        "rz_inc_over_zero_control": ("" if rz["zero_increment_control_norm_mse"] <= gmetrics.NEAR_ZERO_NORM_MSE
                                      else float(rz["inc_norm_mse"] / rz["zero_increment_control_norm_mse"])),
        "other_five_disp_components_inc_mean": float(np.mean([c["inc_norm_mse"] for c in other5])),
        "disp6_components": json.dumps({c["component"]: float(c["inc_norm_mse"]) for c in block["disp"]["components"]}, sort_keys=True),
    }
    if g0_ry is not None:
        row["ry_delta_vs_G0"] = float(ry["inc_norm_mse"] - float(g0_ry))
        row["ry_relative_increase_vs_G0"] = ((float(ry["inc_norm_mse"]) - float(g0_ry)) / float(g0_ry) if float(g0_ry) > 0 else "")
    else:
        row["ry_delta_vs_G0"] = 0.0; row["ry_relative_increase_vs_G0"] = 0.0
    return row


def _raw_scores_by_group(val_errors, role, group_kind, fields_meta, scale):
    ids = [str(x) for x in val_errors[f"{role}_sample_ids"]]
    nn = val_errors[f"{role}_n_nodes"]; nb = val_errors[f"{role}_n_beams"]
    dsq = val_errors[f"{role}_disp_sq_sum"]; fsq = val_errors[f"{role}_force_sq_sum"]
    y = np.column_stack([dsq / nn[:, None], fsq / nb[:, None]]) / (scale ** 2)
    eq = 0.5 * (y[:, :6].mean(axis=1) + y[:, 6:].mean(axis=1))
    groups = {}
    for i, sid in enumerate(ids):
        parts = sid.split("|")
        field = parts[-1]; design = parts[0]
        if group_kind == "design":
            key = design
        elif group_kind == "field":
            key = field
        elif group_kind == "kinship":
            key = fields_meta[field]["pattern_group_id"]
        else:
            key = field
        groups.setdefault(key, []).append(float(eq[i]))
    return {k: float(np.mean(v)) for k, v in sorted(groups.items())}


def _paired_summary(contrasts, metric_names):
    rows = []
    groups = [("initial_seed_20261117", (20261117,)),
              ("paired_seeds_20261118_20261119", (20261118, 20261119)),
              ("all_three_seeds", (20261117, 20261118, 20261119))]
    for v in paths.TRAIN_VARIANTS:
        for gname, seeds in groups:
            for metric in metric_names:
                vals = [float(contrasts[(s, v)][metric]) for s in seeds]
                n = len(vals); mean = float(np.mean(vals))
                sd = float(np.std(vals, ddof=1)) if n >= 2 else None
                pos = sum(1 for x in vals if x > 0); neg = sum(1 for x in vals if x < 0); zer = n - pos - neg
                rows.append({
                    "variant_id": v, "group_definition": gname,
                    "seeds": ";".join(str(s) for s in seeds), "n_seeds": n,
                    "metric": metric, "mean_delta": mean,
                    "sample_sd_ddof1": "" if sd is None else sd,
                    "direction_positive_count": pos, "direction_negative_count": neg,
                    "direction_zero_count": zer, "all_same_direction": bool(pos == n or neg == n),
                    "negative_result": bool(mean <= 0.0),
                })
    return rows


def aggregate(out_root, out_dir, summary=None, *, allow_test_fixture=False, g0_records=None,
              seed17_records=None, _records=None):
    out_root = Path(out_root); out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"aggregate directory exists: {out_dir}")
    if not allow_test_fixture and (g0_records is not None or seed17_records is not None):
        raise RuntimeError("explicit G0/seed17 records only allowed in test_fixture mode")
    summary = summary or gdata.validate_data()
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    field_meta = summary["field_meta"]
    records = _records if _records is not None else collect_records(
        out_root, summary, allow_test_fixture=allow_test_fixture,
        g0_records=g0_records, seed17_records=seed17_records)
    mode = "test_fixture" if allow_test_fixture else "formal"
    validation = {}
    for seed in paths.ALL_SEEDS:
        gp = _validate_g0_record_for_aggregate(records[(seed, "G0")], allow_test_fixture, moments, field_meta)
        if gp:
            raise RuntimeError(f"G0 record invalid seed {seed}: {gp[:5]}")
        validation[f"G0_{seed}"] = "ok"
        keys = {(seed, v): records[(seed, v)] for v in paths.TRAIN_VARIANTS}
        arrays0 = records[(seed, "G0")]["arrays"]
        for v in paths.TRAIN_VARIANTS:
            rec = keys[(seed, v)]
            if seed == paths.INITIAL_SEED:
                vp = _validate_seed17_record(rec, allow_test_fixture, moments, field_meta)
                if vp:
                    raise RuntimeError(f"seed17 {v} record invalid: {vp[:5]}")
            elif seed in paths.PAIRED_SEEDS:
                expected_fixture = bool(allow_test_fixture)
                if bool(rec.get("fixture")) is not expected_fixture or bool(rec.get("test_fixture")) is not expected_fixture:
                    raise RuntimeError(f"paired record fixture mismatch {seed}/{v}")
            a = rec["arrays"]
            fields = [str(x) for x in arrays0["fields"]]
            if [str(x) for x in a["fields"]] != fields or \
                    [str(x) for x in a["train_designs"]] != [str(x) for x in arrays0["train_designs"]] or \
                    [str(x) for x in a["val_designs"]] != [str(x) for x in arrays0["val_designs"]]:
                raise RuntimeError(f"arrays field/design order differs at {seed}/{v}")
            if not np.allclose(a["truth_change_energy"], arrays0["truth_change_energy"], atol=1e-12, rtol=0) or \
                    not np.allclose(a["zero_control"], arrays0["zero_control"], atol=1e-12, rtol=0):
                raise RuntimeError(f"truth/zero control differs at {seed}/{v}")
            validation[f"{seed}_{v}"] = "ok"
    # raw fields metadata for focus
    fields_meta = {}
    with (paths.T3 / "fields/T3.csv").open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            fields_meta[row["field_id"]] = row
    std = data_mod.R2Data().train_std()
    scale = np.concatenate([np.asarray(std["y_disp"], dtype=np.float64),
                            np.asarray(std["y_force"], dtype=np.float64)])
    arrays0 = records[(paths.INITIAL_SEED, "G0")]["arrays"]
    val_designs = [str(x) for x in arrays0["val_designs"]]
    fields = [str(x) for x in arrays0["fields"]]
    scopes = [("overall", "ALL")] + [("design", d) for d in val_designs] + \
             [("load_group", g) for g in sorted(records[(paths.INITIAL_SEED, "G0")]["summary"]["by_load_group"])] + \
             [("load_family", g) for g in sorted(records[(paths.INITIAL_SEED, "G0")]["summary"]["by_load_family"])]
    overall_rows = []; scope_rows = []; comp_rows = []; contrasts = {}; contrast_rows = []
    comp_recon = {}; comp_net_delta = {}; load_sens = []; load_partition_report = {}
    for seed in paths.ALL_SEEDS:
        g0 = records[(seed, "G0")]
        for v in paths.ALL_VARIANTS:
            rec = records[(seed, v)]
            raw = rec["raw_validation"]; roles_p0 = rec["roles_p0"]; sm = rec["summary"]
            inc_d = float(sm["overall"]["disp"]["mean_inc_norm_mse"])
            inc_f = float(sm["overall"]["force"]["mean_inc_norm_mse"])
            inc_e = float(sm["overall"]["selection_metric_inc_norm_mse"])
            g0sm = g0["summary"]; g0inc_d = float(g0sm["overall"]["disp"]["mean_inc_norm_mse"])
            g0inc_f = float(g0sm["overall"]["force"]["mean_inc_norm_mse"])
            g0inc_e = float(g0sm["overall"]["selection_metric_inc_norm_mse"])
            g0_sel = float(g0["raw_validation"]["selection_metric"])
            sel = float(raw["selection_metric"])
            timing = rec.get("timing", {})
            if v == "G0":
                t_norm = {
                    "training_elapsed_sec_epochs": timing.get("training_elapsed_sec_epochs", timing.get("training_elapsed_sec")),
                    "training_elapsed_wall_sec_total": timing.get("training_elapsed_wall_sec_total"),
                    "training_peak_allocated_mb": timing.get("training_peak_allocated_mb"),
                    "training_peak_reserved_mb": timing.get("training_peak_reserved_mb"),
                    "diagnostic_elapsed_sec": timing.get("diagnostic_elapsed_sec"),
                    "diagnostic_elapsed_wall_sec_total": timing.get("diagnostic_elapsed_wall_sec_total"),
                    "diagnostic_peak_allocated_mb": timing.get("diagnostic_peak_allocated_mb"),
                    "diagnostic_peak_reserved_mb": timing.get("diagnostic_peak_reserved_mb"),
                }
                timing = {**t_norm, "timing_missing_fields": [k for k, val in t_norm.items() if val is None],
                          "timing_sources": timing.get("timing_sources", {}),
                          "training_elapsed_source": timing.get("training_elapsed_source"),
                          "diagnostic_elapsed_source": timing.get("diagnostic_elapsed_source")}
            src_json = json.dumps(rec.get("source", {}), sort_keys=True)
            overall_rows.append({
                "seed": seed, "variant_id": v, "variant": paths.VARIANT_META[v]["variant"],
                "source_kind": rec.get("source_kind", "paired_run"),
                "n_params": int(raw["n_params"]), "best_epoch": int(raw["best_epoch"]),
                "raw_val_train": float(roles_p0["train"]),
                "raw_val_design": float(raw["slices"]["val_design"]),
                "raw_val_load": float(raw["slices"]["val_load"]),
                "raw_val_joint": float(raw["slices"]["val_joint"]),
                "raw_val_comprehensive": sel,
                "raw_val_delta_vs_G0": sel - g0_sel,
                "raw_val_relative_change_vs_G0": (sel - g0_sel) / g0_sel if g0_sel else "",
                "diag_p0_train": float(roles_p0["train"]),
                "diag_p0_val_design": float(roles_p0["val_design"]),
                "diag_p0_val_load": float(roles_p0["val_load"]),
                "diag_p0_val_joint": float(roles_p0["val_joint"]),
                "inc_disp_norm_mse": inc_d, "inc_force_norm_mse": inc_f, "inc_equal_norm_mse": inc_e,
                "inc_equal_delta_vs_G0": inc_e - g0inc_e,
                "inc_equal_relative_increase_vs_G0": (inc_e - g0inc_e) / g0inc_e if g0inc_e else "",
                "inc_disp_delta_vs_G0": inc_d - g0inc_d, "inc_force_delta_vs_G0": inc_f - g0inc_f,
                "truth_energy_equal": float(sm["overall"]["selection_metric_truth_energy_norm_mse"]),
                "zero_control_equal": float(sm["overall"]["selection_metric_zero_control_norm_mse"]),
                "training_elapsed_sec_epochs": "" if timing.get("training_elapsed_sec_epochs") is None else timing["training_elapsed_sec_epochs"],
                "training_elapsed_wall_sec_total": "" if timing.get("training_elapsed_wall_sec_total") is None else timing["training_elapsed_wall_sec_total"],
                "training_peak_allocated_mb": "" if timing.get("training_peak_allocated_mb") is None else timing["training_peak_allocated_mb"],
                "training_peak_reserved_mb": "" if timing.get("training_peak_reserved_mb") is None else timing["training_peak_reserved_mb"],
                "diagnostic_elapsed_sec": "" if timing.get("diagnostic_elapsed_sec") is None else timing["diagnostic_elapsed_sec"],
                "diagnostic_elapsed_wall_sec_total": "" if timing.get("diagnostic_elapsed_wall_sec_total") is None else timing["diagnostic_elapsed_wall_sec_total"],
                "diagnostic_peak_allocated_mb": "" if timing.get("diagnostic_peak_allocated_mb") is None else timing["diagnostic_peak_allocated_mb"],
                "diagnostic_peak_reserved_mb": "" if timing.get("diagnostic_peak_reserved_mb") is None else timing["diagnostic_peak_reserved_mb"],
                "timing_missing_fields": ";".join(timing.get("timing_missing_fields", [])),
                "timing_sources": json.dumps(timing.get("timing_sources", {}), sort_keys=True),
                "training_elapsed_source": timing.get("training_elapsed_source", ""),
                "diagnostic_elapsed_source": timing.get("diagnostic_elapsed_source", ""),
                "source": src_json,
                "fixture": bool(rec.get("fixture", False)), "test_fixture": bool(rec.get("test_fixture", False)),
            })
            contr = {
                "seed": seed, "variant_id": v,
                "inc_equal_delta": inc_e - g0inc_e,
                "inc_equal_relative_delta": (inc_e - g0inc_e) / g0inc_e if g0inc_e else "",
                "inc_disp_delta": inc_d - g0inc_d,
                "inc_force_delta": inc_f - g0inc_f,
                "raw_val_comprehensive_delta": sel - g0_sel,
                "raw_val_design_delta": float(raw["slices"]["val_design"] - g0["raw_validation"]["slices"]["val_design"]),
                "raw_val_load_delta": float(raw["slices"]["val_load"] - g0["raw_validation"]["slices"]["val_load"]),
                "raw_val_joint_delta": float(raw["slices"]["val_joint"] - g0["raw_validation"]["slices"]["val_joint"]),
            }
            contrasts[(seed, v)] = contr
            contrast_rows.append(contr)
            g0_blocks = {st + "::" + grp: _scope_block(g0, st, grp) for st, grp in scopes}
            for st, grp in scopes:
                block = _scope_block(rec, st, grp); g0b = g0_blocks[st + "::" + grp]
                scope_rows.append({
                    "seed": seed, "variant_id": v, "variant": paths.VARIANT_META[v]["variant"],
                    "scope": st, "group": grp, "n_graphs": int(block["disp"]["n_graphs"]),
                    "inc_disp_norm_mse": float(block["disp"]["mean_inc_norm_mse"]),
                    "inc_force_norm_mse": float(block["force"]["mean_inc_norm_mse"]),
                    "inc_equal_norm_mse": float(block["selection_metric_inc_norm_mse"]),
                    "delta_inc_equal_vs_G0": float(block["selection_metric_inc_norm_mse"] - g0b["selection_metric_inc_norm_mse"]),
                    "relative_increase_inc_equal_vs_G0": (float((block["selection_metric_inc_norm_mse"] - g0b["selection_metric_inc_norm_mse"]) / g0b["selection_metric_inc_norm_mse"]) if g0b["selection_metric_inc_norm_mse"] > 0 else ""),
                    "truth_energy_equal": float(block["selection_metric_truth_energy_norm_mse"]),
                    "zero_control_equal": float(block["selection_metric_zero_control_norm_mse"]),
                })
                net_delta = float(block["selection_metric_inc_norm_mse"] - g0b["selection_metric_inc_norm_mse"])
                recon_key = (seed, v, st, grp)
                comp_recon[recon_key] = []
                comp_net_delta[recon_key] = net_delta
                for task in ("disp", "force"):
                    weight = LOAD_WEIGHT_DISP if task == "disp" else LOAD_WEIGHT_FORCE
                    for c in block[task]["components"]:
                        g0c = _component_lookup(g0b, c["component"])
                        delta_c = float(c["inc_norm_mse"] - g0c["inc_norm_mse"])
                        contrib = component_contribution_values(delta_c, weight, net_delta)
                        weighted_delta = contrib["weighted_delta"]
                        net_share = contrib["net_share"]
                        share_reason = contrib["net_share_blank_reason"]
                        comp_recon[recon_key].append(weighted_delta)
                        comp_rows.append({
                            "seed": seed, "variant_id": v, "variant": paths.VARIANT_META[v]["variant"],
                            "scope": st, "group": grp, "task": task, "component": c["component"], "unit": c["unit"],
                            "n_graphs": int(c["n_graphs"]),
                            "inc_norm_mse": float(c["inc_norm_mse"]),
                            "truth_change_norm_mse": float(c["truth_change_norm_mse"]),
                            "truth_change_phys_mse": float(c["truth_change_phys_mse"]),
                            "inc_phys_mse": float(c["inc_phys_mse"]),
                            "pred_change_norm_mse": float(c["pred_change_norm_mse"]),
                            "zero_increment_control_norm_mse": float(c["zero_increment_control_norm_mse"]),
                            "ratio_inc_over_truth_energy": "" if c["ratio_inc_over_truth_energy"] is None else float(c["ratio_inc_over_truth_energy"]),
                            "amplitude_ratio_sqrt_A_over_B": "" if c["amplitude_ratio_sqrt_A_over_B"] is None else float(c["amplitude_ratio_sqrt_A_over_B"]),
                            "direction_cosine_A_B_E": "" if c["direction_cosine_A_B_E"] is None else float(c["direction_cosine_A_B_E"]),
                            "delta_vs_G0_inc_norm_mse": delta_c,
                            "relative_increase_vs_G0": (float(delta_c / g0c["inc_norm_mse"]) if g0c["inc_norm_mse"] > 0 else ""),
                            "component_weight": weight,
                            "net_delta_inc_equal_vs_G0": net_delta,
                            "weighted_delta": weighted_delta,
                            "net_share": net_share,
                            "net_share_blank_reason": share_reason,
                            "near_zero_threshold_norm_mse": NORM_RATIO_EPS,
                        })
    # ry analysis
    ry_rows = []
    other_idx = [i for i, d in enumerate(val_designs) if d not in ("T3-R3-C04", "T3-R3-C12")]
    for seed in paths.ALL_SEEDS:
        g0 = records[(seed, "G0")]
        for v in paths.ALL_VARIANTS:
            rec = records[(seed, v)]
            for d in val_designs:
                g0d = _component_lookup(g0["summary"]["by_design"][d], "ry")["inc_norm_mse"]
                ry_rows.append(_ry_row(v, seed, d, 1, rec["summary"]["by_design"][d], g0d))
            g0_ry_all = _component_lookup(g0["summary"]["overall"], "ry")["inc_norm_mse"]
            ry_rows.append(_ry_row(v, seed, "all", 5, rec["summary"]["overall"], g0_ry_all))
            # other three design combined
            a = rec["arrays"]; g0a = g0["arrays"]
            def other_block(arr):
                inc = arr["inc_mse"][:, other_idx, :]; truth = arr["truth_change_energy"][:, other_idx, :]
                pred = arr["pred_change_energy"][:, other_idx, :]; zero = arr["zero_control"][:, other_idx, :]
                return {"disp": gmetrics._component_block(inc[:, :, :6], truth[:, :, :6], pred[:, :, :6], zero[:, :, :6], moments["disp_scale"], paths.DISP_COMPONENTS, paths.DISP_UNITS, list(range(len(arr["fields"]))), list(range(len(other_idx)))),
                        "force": gmetrics._component_block(inc[:, :, 6:], truth[:, :, 6:], pred[:, :, 6:], zero[:, :, 6:], moments["force_scale"], paths.FORCE_COMPONENTS, paths.FORCE_UNITS, list(range(len(arr["fields"]))), list(range(len(other_idx))))}
            ob = other_block(a); g0ob = other_block(g0a)
            ob["selection_metric_inc_norm_mse"] = 0.5 * (ob["disp"]["mean_inc_norm_mse"] + ob["force"]["mean_inc_norm_mse"])
            g0ob["selection_metric_inc_norm_mse"] = 0.5 * (g0ob["disp"]["mean_inc_norm_mse"] + g0ob["force"]["mean_inc_norm_mse"])
            ry_rows.append(_ry_row(v, seed, "other_three", 3, ob, _component_lookup(g0ob, "ry")["inc_norm_mse"]))
    # focus tables
    design_focus = []; family_focus = []; raw_group_rows = []; load_sens = []
    for seed in paths.ALL_SEEDS:
        g0 = records[(seed, "G0")]
        load_partition_report[str(seed)] = {}
        for v in paths.ALL_VARIANTS:
            rec = records[(seed, v)]
            for d in val_designs:
                design_focus.append({"seed": seed, "variant_id": v, "design": d,
                                     "inc_equal_norm_mse": float(rec["summary"]["by_design"][d]["selection_metric_inc_norm_mse"]),
                                     "delta_vs_G0": float(rec["summary"]["by_design"][d]["selection_metric_inc_norm_mse"] - g0["summary"]["by_design"][d]["selection_metric_inc_norm_mse"])})
            for fam in sorted(rec["summary"]["by_load_family"]):
                b = rec["summary"]["by_load_family"][fam]["summary"]
                g0b = g0["summary"]["by_load_family"][fam]["summary"]
                family_focus.append({"seed": seed, "variant_id": v, "family": fam,
                                     "inc_equal_norm_mse": float(b["selection_metric_inc_norm_mse"]),
                                     "inc_disp_norm_mse": float(b["disp"]["mean_inc_norm_mse"]),
                                     "inc_force_norm_mse": float(b["force"]["mean_inc_norm_mse"]),
                                     "delta_vs_G0": float(b["selection_metric_inc_norm_mse"] - g0b["selection_metric_inc_norm_mse"])})
            for role in ("val_design", "val_load", "val_joint"):
                kinds = ("design",) if role == "val_design" else ("field", "kinship")
                for kind in kinds:
                    sc = _raw_scores_by_group(rec["val_errors"], role, kind, fields_meta, scale)
                    g0sc = _raw_scores_by_group(g0["val_errors"], role, kind, fields_meta, scale)
                    for g, val in sc.items():
                        raw_group_rows.append({"seed": seed, "variant_id": v, "role": role,
                                               "group_type": kind, "group": g, "raw_selection": val,
                                               "g0_raw_selection": g0sc.get(g, ""),
                                               "delta_vs_G0": val - g0sc[g] if g in g0sc else ""})
    # load contribution/leave-one-out computed from per-field raw scores for val_load/val_joint
    load_raw_field = {}
    for seed in paths.ALL_SEEDS:
        g0 = records[(seed, "G0")]
        for v in paths.ALL_VARIANTS:
            rec = records[(seed, v)]
            for role in ("val_load", "val_joint"):
                fields_rec = _validate_load_role_samples(rec["val_errors"], role)
                fields_g0 = _validate_load_role_samples(g0["val_errors"], role)
                if fields_rec != fields_g0 or len(fields_rec) != 13:
                    raise RuntimeError(f"load field set mismatch {seed}/{v}/{role}")
                fs_rec = _raw_scores_by_group(rec["val_errors"], role, "field", fields_meta, scale)
                fs_g0 = _raw_scores_by_group(g0["val_errors"], role, "field", fields_meta, scale)
                if sorted(fs_rec) != fields_rec or sorted(fs_g0) != fields_g0:
                    raise RuntimeError(f"load field score keys mismatch {seed}/{v}/{role}")
                load_raw_field[(seed, v, role)] = fs_rec
                load_partition_report[str(seed)].setdefault(v, {})[role] = {
                    "sample_count": len(rec["val_errors"][f"{role}_sample_ids"]),
                    "n_fields": len(fields_rec),
                    "fields": fields_rec,
                    "kinship_groups": len({fields_meta[f]["pattern_group_id"] for f in fields_rec}),
                    "per_field_samples": 49 if role == "val_load" else 5,
                }
                if v != "G0":
                    for kind in ("field", "kinship"):
                        rows = build_load_group_rows(seed, v, role, fs_rec, fs_g0,
                                                     fields_meta, kind)
                        load_sens.extend(rows)
    # component contribution reconstruction validation (18 weighted deltas -> IncEqual delta)
    comp_max_diff = 0.0
    for key, vals in comp_recon.items():
        if len(vals) != 18:
            raise RuntimeError(f"component reconstruction expects 18 components: {key} has {len(vals)}")
        if len([1 for r in comp_rows if (r["seed"], r["variant_id"], r["scope"], r["group"]) == key]) != 18:
            raise RuntimeError(f"component row coverage mismatch {key}")
        diff = abs(math.fsum(vals) - comp_net_delta[key])
        comp_max_diff = max(comp_max_diff, diff)
        if diff > 1e-12:
            raise RuntimeError(f"component weighted_delta sum != scope IncEqual delta at {key}: {diff}")
    if comp_max_diff > 1e-12:
        raise RuntimeError("component reconstruction tolerance exceeded")
    paired_summary = _paired_summary(contrasts, [
        "inc_equal_delta", "inc_disp_delta", "inc_force_delta",
        "raw_val_comprehensive_delta", "raw_val_design_delta",
        "raw_val_load_delta", "raw_val_joint_delta"])
    # write outputs atomically
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_dir.with_name(f".{out_dir.name}.tmp_{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    def write_csv(name, rows):
        with (tmp / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    write_csv("variant_seed_overall.csv", overall_rows)
    write_csv("paired_contrasts.csv", contrast_rows)
    write_csv("paired_summary.csv", paired_summary)
    write_csv("increment_scopes.csv", scope_rows)
    write_csv("increment_components.csv", comp_rows)
    write_csv("ry_analysis.csv", ry_rows)
    write_csv("design_focus.csv", design_focus)
    write_csv("family_focus.csv", family_focus)
    write_csv("raw_group_focus.csv", raw_group_rows)
    write_csv("load_sensitivity.csv", load_sens)
    g0_ver = {}
    for s in paths.ALL_SEEDS:
        r0 = records[(s, "G0")]
        g0_ver[str(s)] = {
            "verified": bool(r0.get("verified", True)),
            "seed": s,
            "source": r0.get("source", {}),
            "canonical_arrays_sha256": r0.get("canonical_arrays_sha256"),
            "timing": r0.get("timing", {}),
        }
    init_ver = {}
    if not allow_test_fixture:
        for v in paths.TRAIN_VARIANTS:
            src = records[(paths.INITIAL_SEED, v)].get("source", {})
            init_ver[v] = {"initial_screen_package_sha256": src.get("initial_screen_package_sha256"),
                           "initial_screen_code_identity": src.get("initial_screen_code_identity"),
                           "canonical_arrays_sha256": paths.INITIAL_SCREEN_REFERENCE[v]["canonical"]}
    report = {
        "schema": "ours-study1-g-paired-aggregate-v1", "mode": mode,
        "package_mode": package_mode_for_internal(mode),
        "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
        "batch_id": paths.BATCH_ID, "seeds": list(paths.ALL_SEEDS),
        "paired_seeds": list(paths.PAIRED_SEEDS),
        "initial_seed": paths.INITIAL_SEED,
        "variants": {v: {**paths.VARIANT_META[v], "config_sha256": config.config_hash(v)} for v in paths.ALL_VARIANTS},
        "G0_verification": g0_ver,
        "initial_screen_seed17": init_ver,
        "paired_definition": "per-seed Gk-G0; paired mean and sample SD (ddof=1) across seeds; seed17 discovery separate from seeds18/19 repeatability; no mixing of loads as independent seeds",
        "derived_ratio_policy": {"near_zero_threshold_norm_mse": NORM_RATIO_EPS,
                                 "unit": "normalized MSE sum/difference scale",
                                 "applies_to": "derived ratios only (load share/relative, component net_share); raw scores and original scoring tolerances unchanged",
                                 "reason": NORM_RATIO_EPS_REASON},
        "load_partition_validation": load_partition_report,
        "component_reconstruction": {"checked_scopes": len(comp_recon), "components_per_scope": 18,
                                     "max_abs_diff": comp_max_diff, "tolerance": 1e-12, "ok": True},
        "rows": {"variant_seed_overall": len(overall_rows), "paired_contrasts": len(contrast_rows),
                 "paired_summary": len(paired_summary), "increment_scopes": len(scope_rows),
                 "increment_components": len(comp_rows), "ry_analysis": len(ry_rows),
                 "design_focus": len(design_focus), "family_focus": len(family_focus),
                 "raw_group_focus": len(raw_group_rows), "load_sensitivity": len(load_sens)},
        "scope_counts": {"overall": 1, "design": len(val_designs),
                         "load_group": len(records[(paths.INITIAL_SEED, "G0")]["summary"]["by_load_group"]),
                         "load_family": len(records[(paths.INITIAL_SEED, "G0")]["summary"]["by_load_family"])},
        "warnings": ["single seed 20261117 is discovery/screening only; paired seeds 20261118/20261119 reported separately and combined for n=3 descriptive statistics; no causal/significance claim"],
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(tmp / "aggregate_report.json", report)
    validation_obj = {
        "schema": "ours-study1-g-paired-aggregate-validation-v1", "ok": True,
        "mode": mode, "package_mode": package_mode_for_internal(mode),
        "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
        "seeds": list(paths.ALL_SEEDS), "variants": list(paths.ALL_VARIANTS),
        "per_instance_checks": validation, "rows": report["rows"],
        "component_reconstruction": report["component_reconstruction"],
        "near_zero_threshold_norm_mse": NORM_RATIO_EPS,
        "code_identity_sha256": paths.code_identity_sha(),
    }
    paths.write_json_atomic(tmp / "validation.json", validation_obj)
    if allow_test_fixture:
        paths.write_json_atomic(tmp / paths.TEST_FIXTURE_MARKER, {
            "schema": "ours-study1-g-paired-test-fixture-v1", "fixture": True,
            "synthetic": True, "smoke": False,
            "note": "Explicit synthetic paired G aggregate fixture; not formal results."})
    files = sorted(p.name for p in tmp.iterdir() if p.is_file())
    (tmp / "SHA256SUMS.txt").write_text("\n".join(f"{paths.sha256_file(tmp / n)}  {n}" for n in files) + "\n", encoding="utf-8")
    os.replace(tmp, out_dir)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    rep = aggregate(args.out_root, args.out_dir)
    print(json.dumps({"schema": rep["schema"], "rows": rep["rows"], "out": args.out_dir}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
