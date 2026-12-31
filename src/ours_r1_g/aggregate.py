"""G batch aggregate: G1-G3 vs frozen G0 P0 reference, increment scopes, Ry/Rz focus.

Mode contract (explicit, shared with package_results/verify_package):
  internal aggregate/training/diagnostic mode "formal"       <-> package mode "full"
  internal mode "test_fixture"                              <-> package mode "test_fixture"
Public formal aggregate() never accepts an arbitrary external G0 override; the
offline verifier uses the internal _aggregate_verified_package() only after
strict package member/G0 validation.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, tempfile, time
from pathlib import Path
import numpy as np

from . import paths, config, data as gdata, metrics as gmetrics, integrity, g0_reference, make_tasks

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


def _record_from_runs(root, variant, task, summary, allow_test_fixture):
    tid = task["task_id"]
    tr_dir = root / "runs" / tid
    diag_dir = root / "diagnostics" / tid
    probs, tinfo = integrity.validate_training_run(
        tr_dir, task, canonical_summary=summary, allow_test_fixture=allow_test_fixture,
        require_completion=True, check_receipt=True)
    if probs:
        raise RuntimeError(f"training run invalid {variant}: {probs[:5]}")
    probs2, dinfo = integrity.validate_diagnostic_dir(
        diag_dir, task, tr_dir, canonical_summary=summary, allow_test_fixture=allow_test_fixture)
    if probs2:
        raise RuntimeError(f"diagnostic invalid {variant}: {probs2[:5]}")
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
    return {
        "variant_id": variant, "seed": int(task["seed"]), "mode": rep.get("mode"),
        "fixture": rep.get("fixture", False), "test_fixture": rep.get("test_fixture", False),
        "source": {"training_run": str(tr_dir), "diagnostic": str(diag_dir),
                   "training_manifest_sha256": tinfo["run_manifest_sha256"],
                   "val_metrics_sha256": tinfo["val_metrics_sha256"],
                   "diagnostic_report_sha256": paths.sha256_file(diag_dir / "diagnostic_report.json"),
                   "increment_npz_sha256": paths.sha256_file(diag_dir / "increment_graph_metrics.npz")},
        "raw_validation": raw, "roles_p0": roles_p0,
        "arrays": z, "summary": summary_inc, "diagnostic_report": rep,
        "timing": timing,
    }


def _scope_block(variant_record, scope_type, group):
    summary = variant_record["summary"]
    if scope_type == "overall":
        return summary["overall"]
    if scope_type == "design":
        return summary["by_design"][group]
    if scope_type == "load_group":
        return summary["by_load_group"][group]["summary"]
    if scope_type == "load_family":
        return summary["by_load_family"][group]["summary"]
    raise ValueError(scope_type)


def _component_lookup(block, component):
    for task in ("disp", "force"):
        for c in block[task]["components"]:
            if c["component"] == component:
                return c
    raise KeyError(component)


def _ry_row(variant_id, seed, group, n_designs, block, g0_ry=None):
    ry = _component_lookup(block, "ry")
    rz = _component_lookup(block, "rz")
    other5 = [c for c in block["disp"]["components"] if c["component"] != "ry"]
    other5_inc = float(np.mean([c["inc_norm_mse"] for c in other5]))
    ry_inc = float(ry["inc_norm_mse"])
    row = {
        "variant_id": variant_id, "seed": int(seed), "design_group": group,
        "n_designs": int(n_designs),
        "ry_inc_norm_mse": ry_inc,
        "ry_truth_change_energy": float(ry["truth_change_norm_mse"]),
        "ry_pred_change_energy": float(ry["pred_change_norm_mse"]),
        "ry_zero_control": float(ry["zero_increment_control_norm_mse"]),
        "ry_amplitude_ratio_sqrt_A_over_B": ("" if ry["amplitude_ratio_sqrt_A_over_B"] is None
                                             else float(ry["amplitude_ratio_sqrt_A_over_B"])),
        "ry_direction_cosine_A_B_E": ("" if ry["direction_cosine_A_B_E"] is None
                                      else float(ry["direction_cosine_A_B_E"])),
        "rz_inc_norm_mse": float(rz["inc_norm_mse"]),
        "rz_truth_change_energy": float(rz["truth_change_norm_mse"]),
        "rz_zero_control": float(rz["zero_increment_control_norm_mse"]),
        "rz_inc_over_zero_control": (float(rz["inc_norm_mse"] / rz["zero_increment_control_norm_mse"])
                                      if rz["zero_increment_control_norm_mse"] > gmetrics.NEAR_ZERO_NORM_MSE else ""),
        "other_five_disp_components_inc_mean": other5_inc,
        "disp6_components": {c["component"]: float(c["inc_norm_mse"]) for c in block["disp"]["components"]},
    }
    if g0_ry is not None:
        row["ry_delta_vs_G0"] = ry_inc - float(g0_ry)
        row["ry_relative_increase_vs_G0"] = ((ry_inc - float(g0_ry)) / float(g0_ry)
                                             if float(g0_ry) > 0 else "")
    else:
        row["ry_delta_vs_G0"] = 0.0
        row["ry_relative_increase_vs_G0"] = 0.0
    return row


def _other_design_block_arrays(arrays, design_indices):
    cols = list(design_indices)
    inc = arrays["inc_mse"][:, cols, :]
    truth = arrays["truth_change_energy"][:, cols, :]
    pred = arrays["pred_change_energy"][:, cols, :]
    zero = arrays["zero_control"][:, cols, :]
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    def block_for(k0, k1, scale, names, units):
        return gmetrics._component_block(inc[:, :, k0:k1], truth[:, :, k0:k1],
                                          pred[:, :, k0:k1], zero[:, :, k0:k1],
                                          scale, names, units,
                                          list(range(len(arrays["fields"]))), list(range(len(cols))))
    return {"disp": block_for(0, 6, moments["disp_scale"], paths.DISP_COMPONENTS, paths.DISP_UNITS),
            "force": block_for(6, 18, moments["force_scale"], paths.FORCE_COMPONENTS, paths.FORCE_UNITS)}


def _validate_g0_record_for_aggregate(g0_record, allow_test_fixture, moments, field_meta):
    probs = []
    if not isinstance(g0_record, dict) or g0_record.get("variant_id") != "G0" or \
            g0_record.get("seed") != paths.INITIAL_SEED:
        return ["G0 record identity invalid"]
    if bool(g0_record.get("fixture")) is not bool(allow_test_fixture) or \
            bool(g0_record.get("test_fixture")) is not bool(allow_test_fixture):
        return ["G0 record fixture identity mismatch"]
    arrays = g0_record.get("arrays")
    if not isinstance(arrays, dict):
        return ["G0 record arrays missing"]
    probs.extend(gmetrics.validate_arrays(arrays))
    if probs:
        return probs
    if not allow_test_fixture:
        canon = g0_reference.canonical_arrays_digest(arrays)
        if canon != paths.G0_ARRAYS_SHA256:
            probs.append("G0 arrays canonical digest mismatch")
        if g0_record.get("canonical_arrays_sha256") != paths.G0_ARRAYS_SHA256:
            probs.append("G0 record canonical arrays digest claim mismatch")
        src = g0_record.get("source", {})
        if src.get("R5_archive_sha256") != paths.ROUND5_ARCHIVE_SHA256 or \
                src.get("P_archive_sha256") != paths.P_ARCHIVE_SHA256 or \
                src.get("R5_member") != paths.G0_TASK_ID or src.get("P_member") != paths.P_RUN_ID:
            probs.append("G0 source archive identity mismatch")
        rv = g0_record.get("raw_validation", {})
        if abs(float(rv.get("selection_metric", "nan")) - paths.G0_EVAL_SELECTION) > 1e-15 or \
                rv.get("slices") != paths.G0_SLICE_SELECTION or \
                rv.get("n_params") != paths.G0_N_PARAMS or rv.get("best_epoch") != paths.G0_BEST_EPOCH:
            probs.append("G0 raw validation reference mismatch")
        if g0_record.get("roles_p0") != {r: paths.G0_P0_RECORD[k] for r, k in (
                ("train", "train"), ("val_design", "val_design"),
                ("val_load", "val_load"), ("val_joint", "val_joint"))}:
            probs.append("G0 roles_p0 reference mismatch")
        summary = gmetrics.build_summary(arrays, field_meta, moments, mode="formal")
        if abs(summary["overall"]["selection_metric_inc_norm_mse"] - paths.G0_P0_RECORD["inc_equal"]) > 1e-12:
            probs.append("G0 P0 increment reference mismatch")
    else:
        if g0_record.get("source", {}).get("synthetic_test_fixture") is not True:
            probs.append("test fixture G0 record missing explicit synthetic source flag")
        if not g0_record.get("fixture") or not g0_record.get("test_fixture"):
            probs.append("test fixture G0 record missing fixture flags")
    recomputed = gmetrics.build_summary(arrays, field_meta, moments,
                                        mode="test_fixture" if allow_test_fixture else "formal",
                                        fixture=bool(allow_test_fixture),
                                        test_fixture=bool(allow_test_fixture))
    if g0_record.get("summary") != recomputed:
        probs.append("G0 record summary inconsistent with arrays")
    return probs


def _aggregate_core(out_root, out_dir, summary, records, *, allow_test_fixture, mode):
    out_root = Path(out_root); out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"aggregate directory exists: {out_dir}")
    if mode not in INTERNAL_MODE_TO_PACKAGE_MODE or \
            (mode == "test_fixture") != bool(allow_test_fixture):
        raise RuntimeError("aggregate mode/test_fixture mismatch")
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    fields = [str(x) for x in records["G0"]["arrays"]["fields"]]
    train_designs = [str(x) for x in records["G0"]["arrays"]["train_designs"]]
    val_designs = [str(x) for x in records["G0"]["arrays"]["val_designs"]]
    for v in paths.TRAIN_VARIANTS:
        a = records[v]["arrays"]
        if [str(x) for x in a["fields"]] != fields or [str(x) for x in a["train_designs"]] != train_designs or \
                [str(x) for x in a["val_designs"]] != val_designs:
            raise RuntimeError(f"G variant arrays field/design order differs from G0 at {v}")
        if not np.allclose(a["truth_change_energy"], records["G0"]["arrays"]["truth_change_energy"], atol=1e-12, rtol=0):
            raise RuntimeError(f"G variant truth change energy differs from G0 at {v}")
        if not np.allclose(a["zero_control"], records["G0"]["arrays"]["zero_control"], atol=1e-12, rtol=0):
            raise RuntimeError(f"G variant zero control differs from G0 at {v}")
    scopes = [("overall", "ALL")]
    for d in val_designs:
        scopes.append(("design", d))
    for g in sorted(records["G0"]["summary"]["by_load_group"]):
        scopes.append(("load_group", g))
    for g in sorted(records["G0"]["summary"]["by_load_family"]):
        scopes.append(("load_family", g))
    variant_overall_rows = []; scope_rows = []; comp_rows = []
    g0_overall = records["G0"]["summary"]["overall"]
    for v in paths.ALL_VARIANTS:
        rec = records[v]
        raw = rec["raw_validation"]; roles_p0 = rec["roles_p0"]
        sel = float(raw["selection_metric"])
        g0_sel = float(records["G0"]["raw_validation"]["selection_metric"])
        inc_d = float(rec["summary"]["overall"]["disp"]["mean_inc_norm_mse"])
        inc_f = float(rec["summary"]["overall"]["force"]["mean_inc_norm_mse"])
        inc_e = float(rec["summary"]["overall"]["selection_metric_inc_norm_mse"])
        g0_inc_d = float(g0_overall["disp"]["mean_inc_norm_mse"])
        g0_inc_f = float(g0_overall["force"]["mean_inc_norm_mse"])
        g0_inc_e = float(g0_overall["selection_metric_inc_norm_mse"])
        timing = rec.get("timing", {})
        if v == "G0":
            # Historical G0 timing comes from frozen R5 train_log (epoch sum) and
            # P diagnostic report; normalize keys but never fill missing values.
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
            t_missing = [k for k, val in t_norm.items() if val is None]
            timing = {**t_norm, "timing_missing_fields": t_missing}
        variant_overall_rows.append({
            "variant_id": v, "variant": paths.VARIANT_META[v]["variant"], "seed": rec["seed"],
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
            "inc_disp_norm_mse": inc_d, "inc_force_norm_mse": inc_f,
            "inc_equal_norm_mse": inc_e,
            "inc_equal_delta_vs_G0": inc_e - g0_inc_e,
            "inc_equal_relative_increase_vs_G0": (inc_e - g0_inc_e) / g0_inc_e if g0_inc_e else "",
            "inc_disp_delta_vs_G0": inc_d - g0_inc_d,
            "inc_force_delta_vs_G0": inc_f - g0_inc_f,
            "truth_energy_equal": float(rec["summary"]["overall"]["selection_metric_truth_energy_norm_mse"]),
            "zero_control_equal": float(rec["summary"]["overall"]["selection_metric_zero_control_norm_mse"]),
            "training_elapsed_sec_epochs": "" if timing.get("training_elapsed_sec_epochs") is None else timing["training_elapsed_sec_epochs"],
            "training_elapsed_wall_sec_total": "" if timing.get("training_elapsed_wall_sec_total") is None else timing["training_elapsed_wall_sec_total"],
            "training_peak_allocated_mb": "" if timing.get("training_peak_allocated_mb") is None else timing["training_peak_allocated_mb"],
            "training_peak_reserved_mb": "" if timing.get("training_peak_reserved_mb") is None else timing["training_peak_reserved_mb"],
            "diagnostic_elapsed_sec": "" if timing.get("diagnostic_elapsed_sec") is None else timing["diagnostic_elapsed_sec"],
            "diagnostic_elapsed_wall_sec_total": "" if timing.get("diagnostic_elapsed_wall_sec_total") is None else timing["diagnostic_elapsed_wall_sec_total"],
            "diagnostic_peak_allocated_mb": "" if timing.get("diagnostic_peak_allocated_mb") is None else timing["diagnostic_peak_allocated_mb"],
            "diagnostic_peak_reserved_mb": "" if timing.get("diagnostic_peak_reserved_mb") is None else timing["diagnostic_peak_reserved_mb"],
            "timing_missing_fields": ";".join(timing.get("timing_missing_fields", [])),
            "source": json.dumps(({k: rec["source"][k] for k in (
                "training_manifest_sha256", "val_metrics_sha256",
                "diagnostic_report_sha256", "increment_npz_sha256") if k in rec["source"]}
                or {"G0_reference_P0": paths.G0_P0_RECORD}), sort_keys=True),
            "fixture": rec["fixture"], "test_fixture": rec["test_fixture"],
        })
        g0_blocks = {s[0] + "::" + s[1]: _scope_block(records["G0"], s[0], s[1]) for s in scopes}
        for stype, group in scopes:
            block = _scope_block(rec, stype, group)
            g0b = g0_blocks[stype + "::" + group]
            scope_rows.append({
                "variant_id": v, "variant": paths.VARIANT_META[v]["variant"], "seed": rec["seed"],
                "scope": stype, "group": group, "n_graphs": int(block["disp"]["n_graphs"]),
                "inc_disp_norm_mse": float(block["disp"]["mean_inc_norm_mse"]),
                "inc_force_norm_mse": float(block["force"]["mean_inc_norm_mse"]),
                "inc_equal_norm_mse": float(block["selection_metric_inc_norm_mse"]),
                "delta_inc_equal_vs_G0": float(block["selection_metric_inc_norm_mse"] - g0b["selection_metric_inc_norm_mse"]),
                "relative_increase_inc_equal_vs_G0": (
                    float((block["selection_metric_inc_norm_mse"] - g0b["selection_metric_inc_norm_mse"]) /
                          g0b["selection_metric_inc_norm_mse"]) if g0b["selection_metric_inc_norm_mse"] > 0 else ""),
                "truth_energy_equal": float(block["selection_metric_truth_energy_norm_mse"]),
                "zero_control_equal": float(block["selection_metric_zero_control_norm_mse"]),
                "pred_change_energy_equal": float(0.5 * (block["disp"]["mean_pred_change_norm_mse"] +
                                                         block["force"]["mean_pred_change_norm_mse"])),
            })
            for task in ("disp", "force"):
                for c in block[task]["components"]:
                    g0c = _component_lookup(g0b, c["component"])
                    comp_rows.append({
                        "variant_id": v, "variant": paths.VARIANT_META[v]["variant"],
                        "seed": rec["seed"], "scope": stype, "group": group,
                        "task": task, "component": c["component"], "unit": c["unit"],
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
                        "delta_vs_G0_inc_norm_mse": float(c["inc_norm_mse"] - g0c["inc_norm_mse"]),
                        "relative_increase_vs_G0": (float((c["inc_norm_mse"] - g0c["inc_norm_mse"]) / g0c["inc_norm_mse"])
                                                   if g0c["inc_norm_mse"] > 0 else ""),
                    })
    ry_rows = []
    g0_arr = records["G0"]["arrays"]
    other_idx = [i for i, d in enumerate(val_designs) if d not in ("T3-R3-C04", "T3-R3-C12")]
    for v in paths.ALL_VARIANTS:
        rec = records[v]
        g0_ry_all = _component_lookup(records["G0"]["summary"]["overall"], "ry")["inc_norm_mse"]
        for d in val_designs:
            blk = rec["summary"]["by_design"][d]
            g0d = _component_lookup(records["G0"]["summary"]["by_design"][d], "ry")["inc_norm_mse"]
            ry_rows.append(_ry_row(v, rec["seed"], d, 1, blk, g0d))
        blk_other = _other_design_block_arrays(rec["arrays"], other_idx)
        g0_other = gmetrics._component_block(
            g0_arr["inc_mse"][:, other_idx, :], g0_arr["truth_change_energy"][:, other_idx, :],
            g0_arr["pred_change_energy"][:, other_idx, :], g0_arr["zero_control"][:, other_idx, :],
            np.concatenate([moments["disp_scale"], moments["force_scale"]]),
            paths.COMPONENTS18, paths.UNITS18, list(range(len(fields))), list(range(len(other_idx))))
        g0_other_ry = _component_lookup(
            {"disp": {"components": [c for c in g0_other["components"] if c["component"] in paths.DISP_COMPONENTS]},
             "force": {"components": [c for c in g0_other["components"] if c["component"] in paths.FORCE_COMPONENTS]}},
            "ry")["inc_norm_mse"]
        ry_rows.append(_ry_row(v, rec["seed"], "other_three", len(other_idx), blk_other, g0_other_ry))
        ry_rows.append(_ry_row(v, rec["seed"], "all", len(val_designs), rec["summary"]["overall"], g0_ry_all))
    parent = out_dir.parent; parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".aggregate_tmp_", dir=str(parent)))
    try:
        def write_csv(name, rows):
            with (tmp / name).open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
        write_csv("variant_task_overall.csv", variant_overall_rows)
        write_csv("increment_scopes.csv", scope_rows)
        write_csv("increment_components.csv", comp_rows)
        write_csv("ry_analysis.csv", ry_rows)
        overall_by = {r["variant_id"]: r for r in variant_overall_rows}
        ry_summary = {v: {r["design_group"]: r for r in ry_rows if r["variant_id"] == v}
                      for v in paths.ALL_VARIANTS}
        report = {
            "schema": paths.SCHEMA_AGGREGATE, "mode": mode,
            "package_mode": package_mode_for_internal(mode),
            "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
            "seed": paths.INITIAL_SEED, "batch_id": paths.BATCH_ID,
            "delta_definition": "delta = Gk - G0; positive means removal worsens error; relative increase uses G0 denominator",
            "relative_increase_definition": "(Gk - G0) / G0",
            "variants": {v: {**paths.VARIANT_META[v], "config_sha256": config.config_hash(v),
                             "source": records[v]["source"]} for v in paths.ALL_VARIANTS},
            "G0_verification": (records["G0"].get("g0_reference_check") if not allow_test_fixture else
                                {"test_fixture_synthetic_g0": True}),
            "overall": overall_by,
            "ry_focus": ry_summary,
            "scope_counts": {"overall": 1, "design": len(val_designs),
                             "load_group": len(records["G0"]["summary"]["by_load_group"]),
                             "load_family": len(records["G0"]["summary"]["by_load_family"])},
            "rows": {"variant_task_overall": len(variant_overall_rows),
                     "increment_scopes": len(scope_rows),
                     "increment_components": len(comp_rows), "ry_analysis": len(ry_rows)},
            "warnings": ["single seed 20261117 screening only; no significance/causal conclusion",
                         "G0 raw validation uses R5 arithmetic; diagnostic P0 uses P diagnostic arithmetic, compared in own scales"],
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        paths.write_json_atomic(tmp / "aggregate_report.json", report)
        validation = {
            "schema": "ours-study1-g-aggregate-validation-v1", "ok": True,
            "mode": mode, "package_mode": package_mode_for_internal(mode),
            "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
            "variants": list(paths.ALL_VARIANTS), "seed": paths.INITIAL_SEED,
            "field_order_match": True, "truth_energy_match": True, "zero_control_match": True,
            "formula_identity_checked": True,
            "scope_count": 1 + len(val_designs) + len(records["G0"]["summary"]["by_load_group"]) + len(records["G0"]["summary"]["by_load_family"]),
            "rows": report["rows"], "code_identity_sha256": paths.code_identity_sha(),
        }
        paths.write_json_atomic(tmp / "validation.json", validation)
        if allow_test_fixture:
            paths.write_json_atomic(tmp / paths.TEST_FIXTURE_MARKER, {
                "schema": "ours-study1-g-test-fixture-v1", "fixture": True,
                "synthetic": True, "smoke": False,
                "note": "Explicit synthetic G aggregate fixture; not formal results."})
        files = sorted(p.name for p in tmp.iterdir() if p.is_file())
        lines = [f"{paths.sha256_file(tmp / n)}  {n}" for n in files]
        (tmp / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp, out_dir)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return report


def aggregate(out_root, out_dir, summary=None, *, allow_test_fixture=False, g0_record=None):
    """Public online aggregate entry.

    Formal mode refuses arbitrary external G0 override; only test_fixture may
    supply an explicit synthetic test-fixture G0 record.
    """
    out_root = Path(out_root); out_dir = Path(out_dir)
    summary = summary or gdata.validate_data()
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    tasks = {t["variant_id"]: t for t in make_tasks.initial_tasks()}
    if allow_test_fixture:
        if g0_record is None:
            raise RuntimeError("test_fixture aggregate requires explicit synthetic G0 record")
        if not g0_record.get("fixture") or not g0_record.get("test_fixture"):
            raise RuntimeError("override G0 record must carry test fixture identity")
        mode = "test_fixture"
    else:
        if g0_record is not None:
            raise RuntimeError("explicit G0 record override only allowed in test fixture mode")
        mode = "formal"
        g0_record = g0_reference.unified_g0_record(summary)
    records = {"G0": g0_record}
    records["G0"]["timing"] = records["G0"].get("timing", {})
    g0_probs = _validate_g0_record_for_aggregate(g0_record, allow_test_fixture, moments, summary["field_meta"])
    if g0_probs:
        raise RuntimeError("G0 record invalid for aggregate: " + "; ".join(g0_probs[:5]))
    for variant in paths.TRAIN_VARIANTS:
        records[variant] = _record_from_runs(out_root, variant, tasks[variant], summary,
                                             allow_test_fixture)
    return _aggregate_core(out_root, out_dir, summary, records,
                           allow_test_fixture=allow_test_fixture, mode=mode)


def _aggregate_verified_package(out_root, out_dir, summary, g0_record, *, allow_test_fixture):
    """Internal offline verifier entry: G0 record already reconstructed from verified package members."""
    out_root = Path(out_root); out_dir = Path(out_dir)
    summary = summary or gdata.validate_data()
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    mode = "test_fixture" if allow_test_fixture else "formal"
    g0_probs = _validate_g0_record_for_aggregate(g0_record, allow_test_fixture, moments, summary["field_meta"])
    if g0_probs:
        raise RuntimeError("package G0 record invalid: " + "; ".join(g0_probs[:5]))
    tasks = {t["variant_id"]: t for t in make_tasks.initial_tasks()}
    records = {"G0": g0_record}
    records["G0"]["timing"] = records["G0"].get("timing", {})
    for variant in paths.TRAIN_VARIANTS:
        records[variant] = _record_from_runs(out_root, variant, tasks[variant], summary,
                                             allow_test_fixture)
    return _aggregate_core(out_root, out_dir, summary, records,
                           allow_test_fixture=allow_test_fixture, mode=mode)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    rep = aggregate(args.out_root, args.out_dir)
    print(json.dumps({"schema": rep["schema"], "rows": rep["rows"], "out": args.out_dir},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
