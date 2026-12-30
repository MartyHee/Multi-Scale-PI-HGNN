"""Shared production-grade evidence validation for Study-1 P batch.

Used by run completion, launcher skip/resume, aggregation, packaging and
offline package verification.  Production paths reject smoke/fixture,
truncated results, wrong identities and contradictory markers.
"""
from __future__ import annotations
import csv, hashlib, json, math, os
from pathlib import Path
import numpy as np

from . import paths, data as data_mod, preflight as preflight_mod

ROLE_COUNTS = {"train": 4655, "val_design": 475, "val_load": 637, "val_joint": 65}
VAL_ROLES = ("val_design", "val_load", "val_joint")
ALL_ROLES = ("train", "val_design", "val_load", "val_joint")
N_MESH = 4770
N_BEAM = 3477
N_LINKS = 2025
N_SUPPORTS_BY_COMP = {"dx": 2, "dy": 4, "dz": 8}
REQUIRED_BUSINESS = (
    "TASK_COMPLETE.json", "artifacts.json", "run_report.json",
    "increment_summary.json", "increment_graph_metrics.npz",
    "physical_metrics.csv", "design_increment_components.csv",
    "preflight_receipt.json", "task.json",
)
TEST_FIXTURE_MARKER = "TEST_FIXTURE.json"
ARTIFACT_FILES = (
    "run_report.json", "increment_summary.json", "increment_graph_metrics.npz",
    "physical_metrics.csv", "design_increment_components.csv",
    "preflight_receipt.json", "task.json",
)
TASK_COMPLETE_ARTIFACTS = tuple(sorted(ARTIFACT_FILES + ("artifacts.json",)))
AGGREGATE_FILES = (
    "aggregate_report.json", "paired_seed_deltas.csv", "paired_summary.csv",
    "increment_components_all.csv", "instance_task_overall.csv",
    "validation.json", "SHA256SUMS.txt",
)
NPZ_KEYS = (
    "fields", "train_designs", "val_designs", "schemes", "train_counts", "val_counts",
    "disp_inc_mse", "disp_truth_energy", "disp_pred_change_energy", "disp_zero_control",
    "force_inc_mse", "force_truth_energy", "force_pred_change_energy", "force_zero_control",
    "inc_formula_a", "inc_formula_b", "truth_energy_formula", "zero_control_formula",
)


def _is_hex64(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def _fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _close(a, b, rtol=1e-10, atol=1e-12):
    return _fin(a) and _fin(b) and abs(float(a) - float(b)) <= atol + rtol * abs(float(b))


def _expected_task_map():
    return {t["task_id"]: t for t in preflight_mod._expected_batch_tasks()}


def _canonical_summary(canonical=None):
    return canonical or data_mod.validate_development_data(verify_array_files=False)


def _expected_roles_truth_counts(n):
    return {
        "support": {c: mult * n for c, mult in N_SUPPORTS_BY_COMP.items()},
        "support_total": 14 * n,
        "link_trans": {"x": 2025 * n, "y": 2025 * n, "z": 2025 * n, "all": 6075 * n},
        "link_rot": {"x": 2025 * n, "y": 2025 * n, "z": 2025 * n, "all": 6075 * n},
    }


def recompute_increment_summary_from_arrays(arrays, field_meta, *, near_zero=1e-18):
    """Independent recomputation of the incremental summary from NPZ arrays."""
    fields = [str(x) for x in arrays["fields"]]
    val_designs = [str(x) for x in arrays["val_designs"]]
    schemes = [str(x) for x in arrays["schemes"]]
    if schemes != list(paths.SCHEMES):
        raise RuntimeError("scheme order mismatch in NPZ")
    F, D, S = len(fields), len(val_designs), len(schemes)
    stats = paths.read_json(paths.T3 / "stats/train_stats.json")
    dscale = np.asarray(stats["arrays"]["y_disp"]["scale"], dtype=np.float64)
    fscale = np.asarray(stats["arrays"]["y_force"]["scale"], dtype=np.float64)

    def agg(arr, f_idx, d_idx):
        return arr[np.asarray(f_idx)][:, np.asarray(d_idx)].mean(axis=(0, 1))

    def comp_block(inc, energy, pred_e, zero, scale, names, units, f_idx, d_idx, si):
        inc_c = agg(inc[:, :, si, :], f_idx, d_idx)
        en_c = agg(energy, f_idx, d_idx)
        pr_c = agg(pred_e[:, :, si, :], f_idx, d_idx)
        ze_c = agg(zero, f_idx, d_idx)
        comps = []
        for k, (name, unit) in enumerate(zip(names, units)):
            e = float(en_c[k])
            ratio = None; reason = None
            if e > near_zero and np.isfinite(e):
                ratio = float(inc_c[k] / e)
            else:
                reason = f"truth energy <= near-zero threshold {near_zero:g} (or non-finite)"
            comps.append({
                "component": name, "unit": unit,
                "inc_norm_mse": float(inc_c[k]),
                "truth_change_norm_mse": e,
                "truth_change_phys_mse": float(e * scale[k] ** 2),
                "inc_phys_mse": float(inc_c[k] * scale[k] ** 2),
                "pred_change_norm_mse": float(pr_c[k]),
                "zero_increment_control_norm_mse": float(ze_c[k]),
                "ratio_inc_over_truth_energy": ratio,
                "ratio_reason": reason,
                "n_graphs": int(len(f_idx) * len(d_idx)),
                "denominator": "mean over graphs(field x val_design) of entity-mean squared normalized error per component",
            })
        return {
            "components": comps,
            "mean_inc_norm_mse": float(np.mean(inc_c)),
            "mean_truth_change_norm_mse": float(np.mean(en_c)),
            "mean_pred_change_norm_mse": float(np.mean(pr_c)),
            "mean_zero_increment_control_norm_mse": float(np.mean(ze_c)),
            "n_graphs": int(len(f_idx) * len(d_idx)),
        }

    def scope(f_idx, d_idx, si):
        disp = comp_block(arrays["disp_inc_mse"], arrays["disp_truth_energy"],
                          arrays["disp_pred_change_energy"], arrays["disp_zero_control"],
                          dscale, paths.DISP_COMPONENTS, paths.DISP_UNITS, f_idx, d_idx, si)
        force = comp_block(arrays["force_inc_mse"], arrays["force_truth_energy"],
                           arrays["force_pred_change_energy"], arrays["force_zero_control"],
                           fscale, paths.FORCE_COMPONENTS, paths.FORCE_UNITS, f_idx, d_idx, si)
        return {
            "disp": disp, "force": force,
            "selection_metric_inc_norm_mse": 0.5 * (disp["mean_inc_norm_mse"] + force["mean_inc_norm_mse"]),
            "selection_metric_truth_energy_norm_mse": 0.5 * (
                disp["mean_truth_change_norm_mse"] + force["mean_truth_change_norm_mse"]),
            "selection_metric_zero_control_norm_mse": 0.5 * (
                disp["mean_zero_increment_control_norm_mse"] + force["mean_zero_increment_control_norm_mse"]),
        }

    all_f = list(range(F)); all_d = list(range(D))
    out = {
        "overall": {s: scope(all_f, all_d, i) for i, s in enumerate(schemes)},
        "by_design": {did: {s: scope(all_f, [di], i) for i, s in enumerate(schemes)}
                      for di, did in enumerate(val_designs)},
        "by_load_group": {}, "by_load_family": {},
    }
    groups = {}
    fams = {}
    for fi, fid in enumerate(fields):
        meta = field_meta[fid]
        groups.setdefault(meta["pattern_group_id"], []).append(fi)
        fams.setdefault(meta["family"], []).append(fi)
    for g, idx in sorted(groups.items()):
        out["by_load_group"][g] = {
            "fields": [fields[i] for i in idx], "n_fields": len(idx),
            "n_graphs": len(idx) * D,
            "schemes": {s: scope(idx, all_d, i) for i, s in enumerate(schemes)}}
    for g, idx in sorted(fams.items()):
        out["by_load_family"][g] = {
            "fields": [fields[i] for i in idx], "n_fields": len(idx),
            "n_graphs": len(idx) * D,
            "schemes": {s: scope(idx, all_d, i) for i, s in enumerate(schemes)}}
    return out


def validate_increment_arrays_and_summary(npz_path, summary_json, field_meta,
                                          expected_fields, expected_train_designs,
                                          expected_val_designs, *, allow_fixture=False,
                                          mode="formal", allow_test_fixture=False):
    probs = []
    with np.load(npz_path, allow_pickle=False) as z:
        if set(z.files) != set(NPZ_KEYS):
            return [f"NPZ keys differ: missing={sorted(set(NPZ_KEYS)-set(z.files))} extra={sorted(set(z.files)-set(NPZ_KEYS))}"], None
        arrays = {k: np.array(z[k]) for k in NPZ_KEYS}
    fields = [str(x) for x in arrays["fields"]]
    tds = [str(x) for x in arrays["train_designs"]]
    vd = [str(x) for x in arrays["val_designs"]]
    schemes = [str(x) for x in arrays["schemes"]]
    if fields != list(expected_fields): probs.append("NPZ fields/order mismatch")
    if tds != list(expected_train_designs): probs.append("NPZ train_designs/order mismatch")
    if vd != list(expected_val_designs): probs.append("NPZ val_designs/order mismatch")
    if schemes != list(paths.SCHEMES): probs.append("NPZ schemes/order mismatch")
    F, D, S = len(fields), len(vd), len(schemes)
    if mode == "formal":
        if (F, D, S) != (95, 5, 4): probs.append(f"formal NPZ dims F,D,S={F},{D},{S} != 95,5,4")
    expected_shapes = {
        "fields": (F,), "train_designs": (len(tds),), "val_designs": (D,), "schemes": (S,),
        "train_counts": (F,), "val_counts": (F, D),
        "disp_inc_mse": (F, D, S, 6), "disp_truth_energy": (F, D, 6),
        "disp_pred_change_energy": (F, D, S, 6), "disp_zero_control": (F, D, 6),
        "force_inc_mse": (F, D, S, 12), "force_truth_energy": (F, D, 12),
        "force_pred_change_energy": (F, D, S, 12), "force_zero_control": (F, D, 12),
        "inc_formula_a": (F, D, S, 18), "inc_formula_b": (F, D, S, 18),
        "truth_energy_formula": (F, D, 18), "zero_control_formula": (F, D, 18),
    }
    for k, shp in expected_shapes.items():
        if tuple(arrays[k].shape) != shp:
            probs.append(f"NPZ {k} shape {arrays[k].shape} != {shp}")
    if tuple(arrays["train_counts"].tolist()) != (len(tds),) * F:
        probs.append("NPZ train_counts != expected train design count")
    if mode == "formal" and len(tds) != 49: probs.append("formal train design count != 49")
    if not bool((arrays["val_counts"] == 1).all()):
        probs.append("NPZ val_counts must all equal 1")
    for k in ("disp_inc_mse", "disp_truth_energy", "disp_pred_change_energy",
              "disp_zero_control", "force_inc_mse", "force_truth_energy",
              "force_pred_change_energy", "force_zero_control",
              "inc_formula_a", "inc_formula_b", "truth_energy_formula",
              "zero_control_formula"):
        a = np.asarray(arrays[k], dtype=np.float64)
        if not np.isfinite(a).all() or (a < 0).any():
            probs.append(f"NPZ {k} non-finite or negative")
    if probs:
        return probs, None
    if float(np.abs(arrays["inc_formula_a"] - arrays["inc_formula_b"]).max()) > 1e-12:
        probs.append("NPZ two increment formulas differ > 1e-12")
    inc_cat = np.concatenate([arrays["disp_inc_mse"], arrays["force_inc_mse"]], axis=3)
    if float(np.abs(arrays["inc_formula_a"] - inc_cat).max()) > 1e-12 or \
            float(np.abs(arrays["inc_formula_b"] - inc_cat).max()) > 1e-12:
        probs.append("NPZ increment formulas conflict with concatenated 6+12 increment MSE")
    # P0-P3 beam force invariance must extend to force increments and prediction changes.
    base_force_inc = arrays["force_inc_mse"][:, :, 0, :]
    base_force_pred = arrays["force_pred_change_energy"][:, :, 0, :]
    base_force_formula_a = arrays["inc_formula_a"][:, :, 0, 6:]
    base_force_formula_b = arrays["inc_formula_b"][:, :, 0, 6:]
    for si in range(S):
        if float(np.abs(arrays["force_inc_mse"][:, :, si, :] - base_force_inc).max()) > 1e-12 or \
                float(np.abs(arrays["force_pred_change_energy"][:, :, si, :] - base_force_pred).max()) > 1e-12 or \
                float(np.abs(arrays["inc_formula_a"][:, :, si, 6:] - base_force_formula_a).max()) > 1e-12 or \
                float(np.abs(arrays["inc_formula_b"][:, :, si, 6:] - base_force_formula_b).max()) > 1e-12:
            probs.append(f"NPZ beam force increment/prediction changed at scheme {schemes[si]}")
            break
    energy_cat = np.concatenate([arrays["disp_truth_energy"], arrays["force_truth_energy"]], axis=2)
    zero_cat = np.concatenate([arrays["disp_zero_control"], arrays["force_zero_control"]], axis=2)
    if float(np.abs(arrays["truth_energy_formula"] - energy_cat).max()) > 1e-12:
        probs.append("NPZ truth_energy_formula mismatch")
    if float(np.abs(arrays["zero_control_formula"] - zero_cat).max()) > 1e-12:
        probs.append("NPZ zero_control_formula mismatch")
    if float(np.abs(arrays["disp_zero_control"] - arrays["disp_truth_energy"]).max()) > 0 or \
            float(np.abs(arrays["force_zero_control"] - arrays["force_truth_energy"]).max()) > 0:
        probs.append("NPZ zero control != truth energy")
    recomputed = recompute_increment_summary_from_arrays(arrays, field_meta)
    # Compare stored summary blocks
    if summary_json.get("schema") != "ours-study1-p-increment-summary-v1":
        probs.append("increment summary schema mismatch")
    exp_mode = "test_fixture" if allow_test_fixture else mode
    if summary_json.get("mode") != exp_mode or summary_json.get("smoke") is not False or \
            summary_json.get("fixture") is not bool(allow_test_fixture) or \
            summary_json.get("test_fixture") is not bool(allow_test_fixture):
        probs.append("increment summary mode/smoke/fixture identity mismatch")
    if summary_json.get("near_zero_threshold_norm_mse") != 1e-18:
        probs.append("near_zero_threshold_norm_mse changed")
    pairing = summary_json.get("pairing", {})
    if pairing.get("fields") != fields or pairing.get("train_designs") != tds or \
            pairing.get("val_designs") != vd or pairing.get("n_fields") != F or \
            pairing.get("n_train_designs") != len(tds) or pairing.get("n_val_designs") != D or \
            pairing.get("n_val_graphs") != F * D or \
            pairing.get("train_counts_per_field") != [len(tds)] * F or \
            pairing.get("val_counts") != arrays["val_counts"].tolist():
        probs.append("increment summary pairing metadata mismatch")
    if mode == "formal" and pairing.get("pairing_complete") is not True:
        probs.append("formal increment pairing_complete must be true")
    if mode != "formal" and pairing.get("pairing_complete") is not False:
        probs.append("non-formal pairing_complete must be false")
    fc = summary_json.get("formula_checks", {})
    exp_fc = {
        "max_abs_diff_two_increment_formulas": float(np.max(np.abs(arrays["inc_formula_a"] - arrays["inc_formula_b"]))),
        "max_abs_diff_truth_energy_vs_formula": float(np.max(np.abs(arrays["truth_energy_formula"] - energy_cat))),
        "max_abs_diff_zero_control_vs_formula": float(np.max(np.abs(arrays["zero_control_formula"] - zero_cat))),
        "truth_energy_equals_zero_increment_control": True,
    }
    for k, v in exp_fc.items():
        if isinstance(v, bool):
            if fc.get(k) is not v:
                probs.append(f"formula_checks {k} mismatch")
        elif not _close(fc.get(k), v):
            probs.append(f"formula_checks {k} mismatch")
    # Compare all summary scope blocks recursively against recomputation.
    def cmp_block(stored, exp, label):
        if not isinstance(stored, dict):
            probs.append(f"summary {label} missing"); return
        for task in ("disp", "force"):
            sb = stored.get(task, {}); eb = exp[task]
            if not isinstance(sb, dict):
                probs.append(f"summary {label}.{task} missing"); continue
            for k in ("mean_inc_norm_mse", "mean_truth_change_norm_mse",
                      "mean_pred_change_norm_mse", "mean_zero_increment_control_norm_mse"):
                if not _close(sb.get(k), eb[k]):
                    probs.append(f"summary {label}.{task}.{k} mismatch")
            if sb.get("n_graphs") != eb["n_graphs"]:
                probs.append(f"summary {label}.{task}.n_graphs mismatch")
            sc = sb.get("components", []); ec = eb["components"]
            if len(sc) != len(ec):
                probs.append(f"summary {label}.{task} component count mismatch"); continue
            for i, (a, b) in enumerate(zip(sc, ec)):
                for k in ("component", "unit", "n_graphs"):
                    if a.get(k) != b[k]:
                        probs.append(f"summary {label}.{task}[{i}].{k} mismatch")
                for k in ("inc_norm_mse", "truth_change_norm_mse", "truth_change_phys_mse",
                          "inc_phys_mse", "pred_change_norm_mse",
                          "zero_increment_control_norm_mse"):
                    if not _close(a.get(k), b[k]):
                        probs.append(f"summary {label}.{task}[{i}].{k} mismatch")
                ra, rb = a.get("ratio_inc_over_truth_energy"), b["ratio_inc_over_truth_energy"]
                if (ra is None) != (rb is None):
                    probs.append(f"summary {label}.{task}[{i}].ratio null mismatch")
                elif ra is not None and not _close(ra, rb):
                    probs.append(f"summary {label}.{task}[{i}].ratio mismatch")
                if a.get("ratio_reason") != b["ratio_reason"]:
                    probs.append(f"summary {label}.{task}[{i}].ratio_reason mismatch")
        for k in ("selection_metric_inc_norm_mse", "selection_metric_truth_energy_norm_mse",
                  "selection_metric_zero_control_norm_mse"):
            if not _close(stored.get(k), exp[k]):
                probs.append(f"summary {label}.{k} mismatch")
    for s in paths.SCHEMES:
        cmp_block(summary_json.get("overall", {}).get(s), recomputed["overall"][s], f"overall.{s}")
    if set(summary_json.get("by_design", {})) != set(recomputed["by_design"]):
        probs.append("summary by_design keys mismatch")
    else:
        for d in recomputed["by_design"]:
            for s in paths.SCHEMES:
                cmp_block(summary_json["by_design"][d].get(s), recomputed["by_design"][d][s], f"design.{d}.{s}")
    for key in ("by_load_group", "by_load_family"):
        stored_blocks = summary_json.get(key, {})
        if set(stored_blocks) != set(recomputed[key]):
            probs.append(f"summary {key} keys mismatch")
            continue
        for g, eb in recomputed[key].items():
            sb = stored_blocks[g]
            for k in ("fields", "n_fields", "n_graphs"):
                if sb.get(k) != eb[k]:
                    probs.append(f"summary {key}.{g}.{k} mismatch")
            for s in paths.SCHEMES:
                cmp_block(sb.get("schemes", {}).get(s), eb["schemes"][s], f"{key}.{g}.{s}")
    # Expected scope count derived from metadata
    n_scopes = 1 + len(vd) + len(recomputed["by_load_group"]) + len(recomputed["by_load_family"])
    if mode == "formal" and n_scopes != 80:
        probs.append(f"formal scope count {n_scopes} != 80")
    return probs, {"recomputed": recomputed, "n_scopes": n_scopes,
                   "arrays": arrays}


def validate_design_components_csv(csv_path, summary_json, instance, *, mode="formal"):
    probs = []
    expected_cols = ["instance_id", "family", "seed", "scheme", "scope", "group", "task",
                     "component", "unit", "n_graphs", "inc_norm_mse", "truth_change_norm_mse",
                     "inc_phys_mse", "truth_change_phys_mse", "pred_change_norm_mse",
                     "zero_increment_control_norm_mse", "ratio_inc_over_truth_energy",
                     "ratio_reason"]
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != expected_cols:
            return [f"design CSV header mismatch: {reader.fieldnames}"]
        rows = list(reader)
    blocks = [("overall", "ALL", {s: summary_json["overall"][s] for s in paths.SCHEMES})]
    blocks += [("design", d, summary_json["by_design"][d]) for d in sorted(summary_json["by_design"])]
    blocks += [("load_group", g, b["schemes"]) for g, b in sorted(summary_json["by_load_group"].items())]
    blocks += [("load_family", g, b["schemes"]) for g, b in sorted(summary_json["by_load_family"].items())]
    exp_rows = {}
    for scope, group, smap in blocks:
        for s in paths.SCHEMES:
            for task in ("disp", "force"):
                for c in smap[s][task]["components"]:
                    key = (s, scope, group, task, c["component"])
                    if key in exp_rows:
                        probs.append(f"design CSV duplicate expected key {key}")
                    exp_rows[key] = {
                        "family": instance["family"], "seed": str(instance["seed"]),
                        "unit": c["unit"], "n_graphs": int(c["n_graphs"]),
                        "inc_norm_mse": float(c["inc_norm_mse"]),
                        "truth_change_norm_mse": float(c["truth_change_norm_mse"]),
                        "inc_phys_mse": float(c["inc_phys_mse"]),
                        "truth_change_phys_mse": float(c["truth_change_phys_mse"]),
                        "pred_change_norm_mse": float(c["pred_change_norm_mse"]),
                        "zero_increment_control_norm_mse": float(c["zero_increment_control_norm_mse"]),
                        "ratio": c["ratio_inc_over_truth_energy"],
                        "reason": c["ratio_reason"] or "",
                    }
    if len(rows) != len(exp_rows):
        probs.append(f"design CSV row count {len(rows)} != expected {len(exp_rows)}")
    if mode == "formal" and len(rows) != 5760:
        probs.append(f"formal design CSV row count {len(rows)} != 5760")
    seen = set()
    for row in rows:
        key = (row["scheme"], row["scope"], row["group"], row["task"], row["component"])
        if key in seen:
            probs.append(f"design CSV duplicate key {key}"); continue
        seen.add(key)
        if key not in exp_rows:
            probs.append(f"design CSV unexpected key {key}"); continue
        e = exp_rows[key]
        if row["instance_id"] != instance["instance_id"] or row["family"] != e["family"] or \
                row["seed"] != e["seed"] or row["unit"] != e["unit"] or \
                int(row["n_graphs"]) != e["n_graphs"]:
            probs.append(f"design CSV identity/count/unit mismatch {key}")
        for k in ("inc_norm_mse", "truth_change_norm_mse", "inc_phys_mse",
                  "truth_change_phys_mse", "pred_change_norm_mse",
                  "zero_increment_control_norm_mse"):
            try:
                v = float(row[k])
            except Exception:
                probs.append(f"design CSV non-numeric {key}/{k}"); continue
            if not _close(v, e[k], rtol=1e-9, atol=1e-12):
                probs.append(f"design CSV value mismatch {key}/{k}")
        ratio_txt = row["ratio_inc_over_truth_energy"]
        if e["ratio"] is None:
            if ratio_txt != "":
                probs.append(f"design CSV ratio should be empty {key}")
        else:
            if ratio_txt == "" or not _close(float(ratio_txt), e["ratio"], rtol=1e-9, atol=1e-12):
                probs.append(f"design CSV ratio mismatch {key}")
        if row["ratio_reason"] != e["reason"]:
            probs.append(f"design CSV ratio_reason mismatch {key}")
    if seen != set(exp_rows):
        probs.append("design CSV missing keys")
    return probs


def validate_physical_csv(csv_path, report):
    probs = []
    expected_cols = ["role", "scheme", "task", "component", "unit",
                     "graph_equal_norm_mse", "entity_weighted_phys_mae",
                     "entity_weighted_phys_rmse", "n_entities", "n_graphs"]
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != expected_cols:
            return [f"physical CSV header mismatch: {reader.fieldnames}"]
        rows = list(reader)
    exp = {}
    for role in ALL_ROLES:
        rb = report["roles"].get(role, {})
        for scheme in paths.SCHEMES:
            sb = rb.get("schemes", {}).get(scheme, {})
            for task in ("disp", "force"):
                for c in sb.get(task, {}).get("components", []):
                    exp[(role, scheme, task, c["component"])] = c
    if len(rows) != len(exp):
        probs.append(f"physical CSV row count {len(rows)} != {len(exp)}")
    seen = set()
    for row in rows:
        key = (row["role"], row["scheme"], row["task"], row["component"])
        if key in seen:
            probs.append(f"physical CSV duplicate {key}"); continue
        seen.add(key)
        if key not in exp:
            probs.append(f"physical CSV unexpected {key}"); continue
        c = exp[key]
        if row["unit"] != c["unit"]:
            probs.append(f"physical CSV unit mismatch {key}")
        for rk, ck in (("graph_equal_norm_mse", "graph_equal_norm_mse"),
                       ("entity_weighted_phys_mae", "entity_weighted_phys_mae"),
                       ("entity_weighted_phys_rmse", "entity_weighted_phys_rmse")):
            if not _close(float(row[rk]), c[ck], rtol=1e-9, atol=1e-12):
                probs.append(f"physical CSV value mismatch {key}/{rk}")
        if int(row["n_entities"]) != int(c["n_entities"]) or int(row["n_graphs"]) != int(c["n_graphs"]):
            probs.append(f"physical CSV count mismatch {key}")
    if seen != set(exp):
        probs.append("physical CSV missing keys")
    return probs


def validate_original_validation_comparison(cmp, *, role_metrics=None, archived_vm=None):
    """Recompute P0 10-item comparison from fresh/archived under original rules.

    Checks: exact fields/types; abs_diff/tolerance/ok/max recomputed; three
    slices equal weight; disp/force each half; archived values bound to the
    verified historical val_metrics when provided; fresh bound to role metrics.
    """
    probs = []
    exp_keys = {"total"}
    for r in VAL_ROLES:
        exp_keys |= {r, f"{r}_disp", f"{r}_force"}
    if not isinstance(cmp, dict) or cmp.get("ok") is not True or cmp.get("rtol") != 1e-6 or \
            cmp.get("atol") != 1e-9 or type(cmp.get("max_abs_diff")) not in (int, float) or \
            not math.isfinite(float(cmp["max_abs_diff"])) or float(cmp["max_abs_diff"]) < 0:
        probs.append("original_validation_fresh_comparison invalid or skipped")
        return probs
    details = cmp.get("details")
    if not isinstance(details, dict) or set(details) != exp_keys:
        probs.append("original_validation_fresh_comparison must have exactly 10 detail entries")
        return probs
    rtol, atol = 1e-6, 1e-9
    exp_arch = None
    if archived_vm is not None:
        exp_arch = {"total": float(archived_vm["selection_metric"])}
        for role in VAL_ROLES:
            sl = archived_vm["slices"][role]["metrics"]
            exp_arch[role] = float(archived_vm["slice_selection"][role])
            exp_arch[f"{role}_disp"] = float(sl["disp"]["selection_component"])
            exp_arch[f"{role}_force"] = float(sl["force"]["selection_component"])
            if not _close(exp_arch[role], 0.5 * (exp_arch[f"{role}_disp"] + exp_arch[f"{role}_force"])):
                probs.append(f"archived slice/component identity invalid {role}")
        if not _close(exp_arch["total"], float(np.mean([exp_arch[r] for r in VAL_ROLES]))):
            probs.append("archived total != mean slice selection")
    recomp = {}
    mx = 0.0
    for k, v in sorted(details.items()):
        if not isinstance(v, dict):
            probs.append(f"comparison detail malformed {k}"); continue
        need = {"fresh", "archived", "abs_diff", "tolerance", "ok"}
        if set(v) != need:
            probs.append(f"comparison detail keys invalid {k}"); continue
        if type(v["ok"]) is not bool or any(type(v[x]) not in (int, float) or
                                           not math.isfinite(float(v[x]))
                                           for x in ("fresh", "archived", "abs_diff", "tolerance")):
            probs.append(f"comparison detail type/non-finite invalid {k}"); continue
        fresh, arch = float(v["fresh"]), float(v["archived"])
        if exp_arch is not None and not _close(arch, exp_arch[k], rtol=1e-10, atol=1e-12):
            probs.append(f"comparison archived evidence mismatch {k}: {arch} != {exp_arch[k]}")
        diff = abs(fresh - arch)
        tol = atol + rtol * abs(arch)
        ok_computed = bool(diff <= tol)
        if not _close(float(v["abs_diff"]), diff, rtol=0, atol=1e-12):
            probs.append(f"comparison abs_diff not recomputed {k}: {v['abs_diff']} != {diff}")
        if not _close(float(v["tolerance"]), tol, rtol=0, atol=1e-15):
            probs.append(f"comparison tolerance not recomputed {k}: {v['tolerance']} != {tol}")
        if v["ok"] is not ok_computed or not ok_computed:
            probs.append(f"comparison ok/over-tolerance {k}: diff={diff} tol={tol}")
        recomp[k] = {"fresh": fresh, "archived": arch, "abs_diff": diff,
                     "tolerance": tol, "ok": ok_computed}
        mx = max(mx, diff)
    if len(recomp) == 10:
        for role in VAL_ROLES:
            sl = recomp[role]; d = recomp[f"{role}_disp"]; f = recomp[f"{role}_force"]
            if not _close(sl["fresh"], 0.5 * (d["fresh"] + f["fresh"])):
                probs.append(f"fresh role selection != 0.5*(disp+force) {role}")
            if not _close(sl["archived"], 0.5 * (d["archived"] + f["archived"])):
                probs.append(f"archived role selection != 0.5*(disp+force) {role}")
        tot = recomp["total"]
        fresh_mean = float(np.mean([recomp[r]["fresh"] for r in VAL_ROLES]))
        arch_mean = float(np.mean([recomp[r]["archived"] for r in VAL_ROLES]))
        if not _close(tot["fresh"], fresh_mean, rtol=1e-10, atol=1e-12):
            probs.append(f"total.fresh != mean of three slice fresh selections: {tot['fresh']} != {fresh_mean}")
        if not _close(tot["archived"], arch_mean, rtol=1e-10, atol=1e-12):
            probs.append(f"total.archived != mean of three slice archived selections: {tot['archived']} != {arch_mean}")
        if role_metrics is not None:
            for role in VAL_ROLES:
                rm = role_metrics.get(role, {})
                if not _close(recomp[f"{role}_disp"]["fresh"], rm.get("disp_selection_component"),
                              rtol=1e-10, atol=1e-12) or \
                        not _close(recomp[f"{role}_force"]["fresh"], rm.get("force_selection_component"),
                                   rtol=1e-10, atol=1e-12) or \
                        not _close(recomp[role]["fresh"], rm.get("selection_metric"),
                                   rtol=1e-10, atol=1e-12):
                    probs.append(f"fresh comparison not bound to role original metric {role}")
    if not _close(float(cmp["max_abs_diff"]), mx, rtol=0, atol=1e-12):
        probs.append(f"comparison max_abs_diff {cmp['max_abs_diff']} != recomputed {mx}")
    return probs


def validate_role_report(role, block, n_graphs, *, p0_fresh=None, allow_fixture=False):
    probs = []
    if not isinstance(block, dict) or block.get("n_graphs") != n_graphs:
        probs.append(f"role {role} n_graphs mismatch/missing")
        return probs
    tr = block.get("truth_reference", {})
    exp = _expected_roles_truth_counts(n_graphs)
    sup = tr.get("support_fixed_truth", {})
    for c in ("dx", "dy", "dz"):
        v = sup.get(c, {})
        if v.get("n") != exp["support"][c] or v.get("unit") != "m" or \
                not _fin(v.get("rms")) or not _fin(v.get("max_abs")) or \
                float(v.get("rms", -1)) < 0 or float(v.get("max_abs", -1)) < 0:
            probs.append(f"role {role} truth support {c} count/value mismatch")
    if sum(int(sup.get(c, {}).get("n", -1)) for c in ("dx", "dy", "dz")) != exp["support_total"]:
        probs.append(f"role {role} truth support total count mismatch")
    for key, unit in (("link_translation_arm_truth", "m"), ("link_rotation_truth", "rad")):
        b = tr.get(key, {})
        allc = b.get("all_components", {})
        if b.get("unit") != unit or allc.get("n") != exp["link_trans" if "trans" in key else "link_rot"]["all"] or \
                not _fin(allc.get("rms")) or not _fin(allc.get("max_abs")) or \
                float(allc.get("rms", -1)) < 0 or float(allc.get("max_abs", -1)) < 0:
            probs.append(f"role {role} truth {key} count/unit/value mismatch")
        for c in ("x", "y", "z"):
            v = b.get("by_component", {}).get(c, {})
            expn = 2025 * n_graphs
            if v.get("n") != expn or v.get("unit") != unit or not _fin(v.get("rms")) or \
                    not _fin(v.get("max_abs")) or float(v.get("max_abs", -1)) < 0:
                probs.append(f"role {role} truth {key}/{c} mismatch")
    schemes = block.get("schemes", {})
    if set(schemes) != set(paths.SCHEMES):
        probs.append(f"role {role} schemes missing"); return probs
    for s in paths.SCHEMES:
        sb = schemes[s]
        if sb.get("n_graphs") != n_graphs:
            probs.append(f"role {role}/{s} n_graphs mismatch")
        if not _fin(sb.get("selection_metric")) or float(sb["selection_metric"]) < 0:
            probs.append(f"role {role}/{s} selection metric invalid")
        for task, comps, unit_names in (
                ("disp", paths.DISP_COMPONENTS, paths.DISP_UNITS),
                ("force", paths.FORCE_COMPONENTS, paths.FORCE_UNITS)):
            tb = sb.get(task, {})
            if tb.get("n_graphs") != n_graphs or len(tb.get("components", [])) != len(comps):
                probs.append(f"role {role}/{s}/{task} graph/component count mismatch")
                continue
            if not _fin(tb.get("selection_component")) or float(tb["selection_component"]) < 0:
                probs.append(f"role {role}/{s}/{task} selection_component invalid")
            for c, name, un in zip(tb["components"], comps, unit_names):
                if c.get("component") != name or c.get("unit") != un:
                    probs.append(f"role {role}/{s}/{task} component identity mismatch")
                if c.get("n_entities") != (N_MESH if task == "disp" else N_BEAM) * n_graphs or \
                        c.get("n_graphs") != n_graphs:
                    probs.append(f"role {role}/{s}/{task}/{name} entity/graph count mismatch")
                for k in ("graph_equal_norm_mse", "entity_weighted_phys_mse",
                          "entity_weighted_phys_mae", "entity_weighted_phys_rmse"):
                    if not _fin(c.get(k)) or float(c[k]) < 0:
                        probs.append(f"role {role}/{s}/{task}/{name}/{k} invalid")
        for key, unit in (("link_translation_arm_pred", "m"), ("link_rotation_pred", "rad")):
            b = sb.get(key, {})
            allc = b.get("all_components", {})
            expn = 6075 * n_graphs
            if b.get("unit") != unit or allc.get("n") != expn or \
                    not _fin(allc.get("rms")) or not _fin(allc.get("max_abs")) or \
                    float(allc.get("max_abs", -1)) < 0:
                probs.append(f"role {role}/{s} {key} count/unit/value mismatch")
            for c in ("x", "y", "z"):
                v = b.get("by_component", {}).get(c, {})
                if v.get("n") != 2025 * n_graphs or v.get("unit") != unit or \
                        not _fin(v.get("rms")) or not _fin(v.get("max_abs")):
                    probs.append(f"role {role}/{s} {key}/{c} mismatch")
        for key in ("support_fixed_pred", "support_fixed_pred_minus_truth"):
            b = sb.get(key, {})
            for c in ("dx", "dy", "dz"):
                v = b.get(c, {})
                if v.get("n") != exp["support"][c] or v.get("unit") != "m" or \
                        not _fin(v.get("rms")) or not _fin(v.get("max_abs")):
                    probs.append(f"role {role}/{s} {key}/{c} mismatch")
    fi = block.get("force_invariance", {})
    if fi.get("checked") is not True or fi.get("schemes_P1_P2_P3_use_exact_P0_force") is not True or \
            fi.get("max_abs_diff") != 0.0 or fi.get("n_graphs_checked") != n_graphs or \
            fi.get("n_elements_checked") != n_graphs * N_BEAM * 12 * 4:
        probs.append(f"role {role} force invariance not actually verified")
    ov = block.get("original_validation_metric", {})
    if ov.get("n_graphs") != n_graphs or not _fin(ov.get("disp_selection_component")) or \
            not _fin(ov.get("force_selection_component")) or not _fin(ov.get("selection_metric")) or \
            not _close(ov["selection_metric"], 0.5 * (ov["disp_selection_component"] +
                                                      ov["force_selection_component"])):
        probs.append(f"role {role} original validation metric invalid")
    return probs


def validate_run_dir(run_dir, instance, *, canonical_summary=None, allow_fixture=False,
                     check_receipt=True, allow_test_fixture=False):
    """Full run-directory validation shared by production paths.

    Test fixtures are accepted only with allow_test_fixture=True and must carry
    the explicit TEST_FIXTURE.json marker plus mode=test_fixture identities.
    """
    run_dir = Path(run_dir)
    probs = []
    if allow_fixture and not allow_test_fixture:
        return ["allow_fixture without explicit allow_test_fixture is unsupported"], None
    if not run_dir.is_dir():
        return [f"run dir missing: {run_dir}"], None
    if (run_dir / "INCOMPLETE").exists() or (run_dir / "TASK_FAILED.json").exists():
        probs.append("residual INCOMPLETE or TASK_FAILED present")
    required_files = list(REQUIRED_BUSINESS) + ([TEST_FIXTURE_MARKER] if allow_test_fixture else [])
    root_files = {p.name for p in run_dir.iterdir() if p.is_file()}
    extra_root = root_files - set(required_files)
    if extra_root:
        probs.append(f"unexpected root files: {sorted(extra_root)}")
    missing = [f for f in required_files if not (run_dir / f).is_file()]
    if missing:
        return probs + [f"missing required files: {missing}"], None
    if allow_test_fixture:
        marker = paths.read_json(run_dir / TEST_FIXTURE_MARKER)
        if marker.get("fixture") is not True or marker.get("synthetic") is not True or \
                marker.get("smoke") is not False or marker.get("task_id") != paths.TASK_PREFIX + instance["instance_id"]:
            probs.append("TEST_FIXTURE.json marker invalid")
    for p in run_dir.rglob("*"):
        if p.is_file() and p.name.endswith(".tmp"):
            probs.append(f"residual temp file {p.name}")
    if "INCOMPLETE" in root_files:
        probs.append("INCOMPLETE present")
    canonical_summary = _canonical_summary(canonical_summary)
    meta = paths.EXPECTED_INSTANCE_META[instance["instance_id"]]
    task_expected = _expected_task_map()[paths.TASK_PREFIX + instance["instance_id"]]
    task_obj = paths.read_json(run_dir / "task.json")
    probs.extend(preflight_mod.exact_type_value_problems(task_obj, task_expected, "task.json"))
    if task_obj.get("fixture") is not False or task_obj.get("smoke") is not False:
        probs.append("task is fixture/smoke")
    if task_obj.get("fixture") is not False or task_obj.get("smoke") is not False:
        probs.append("task is fixture/smoke")
    task_sha = paths.sha256_file(run_dir / "task.json")
    receipt_path = run_dir / "preflight_receipt.json"
    receipt_sha = paths.sha256_file(receipt_path)
    receipt = paths.read_json(receipt_path)
    if check_receipt:
        rv = preflight_mod._validate_receipt_record(receipt, producing=False, offline=True)
        if rv.get("result") != "PASS":
            probs.extend(f"packaged receipt: {x}" for x in rv.get("problems", [])[:5])
        gpi = receipt.get("checks", {}).get("gpu0_probe", {}).get("detail", {}).get("instances", {})
        if instance["instance_id"] not in gpi:
            probs.append("receipt missing this instance GPU0 probe")
        elif gpi[instance["instance_id"]].get("checkpoint_best_sha256") != meta["checkpoint_best_sha256"]:
            probs.append("receipt checkpoint != expected meta")
    complete = paths.read_json(run_dir / "TASK_COMPLETE.json")
    expected_mode = "test_fixture" if allow_test_fixture else "formal"
    exp_artifact_files = list(ARTIFACT_FILES) + ([TEST_FIXTURE_MARKER] if allow_test_fixture else [])
    exp_tc_artifacts = sorted(exp_artifact_files + ["artifacts.json"])
    exp_ce = {
        "schema": "ours-study1-p-task-complete-v1", "status": "COMPLETE",
        "task_id": task_expected["task_id"], "instance_id": instance["instance_id"],
        "mode": expected_mode, "fixture": bool(allow_test_fixture), "smoke": False,
        "test_fixture": bool(allow_test_fixture),
        "family": instance["family"], "seed": instance["seed"],
        "archive": instance["archive"], "model_key": instance["model_key"],
        "config_id": instance["config_id"], "run_task_id": instance["run_task_id"],
        "config_sha256": meta["config_sha256"], "n_params": meta["n_params"],
        "checkpoint_best_sha256": meta["checkpoint_best_sha256"],
        "archive_sha256": paths.ARCHIVES[instance["archive"]]["sha256"],
        "code_identity_sha256": paths.code_identity_sha(),
        "task_file_sha256": task_sha, "preflight_receipt_sha256": receipt_sha,
    }
    for k, v in exp_ce.items():
        if type(complete.get(k)) is not type(v) or complete.get(k) != v:
            probs.append(f"TASK_COMPLETE field {k} mismatch")
    # artifacts.json and TASK_COMPLETE artifact hash/size binding
    art_obj = paths.read_json(run_dir / "artifacts.json")
    if art_obj.get("schema") != "ours-study1-p-artifacts-v1" or \
            art_obj.get("task_id") != task_expected["task_id"] or \
            art_obj.get("instance_id") != instance["instance_id"] or \
            art_obj.get("smoke") is not False or art_obj.get("fixture") is not bool(allow_test_fixture) or \
            art_obj.get("test_fixture") is not bool(allow_test_fixture) or \
            art_obj.get("mode") != expected_mode or \
            art_obj.get("code_identity_sha256") != paths.code_identity_sha():
        probs.append("artifacts.json identity invalid")
    art_map = art_obj.get("artifacts", {})
    if not isinstance(art_map, dict) or set(art_map) != set(exp_artifact_files):
        probs.append("artifacts.json member set differs from required business files")
    else:
        for fn in exp_artifact_files:
            p = run_dir / fn
            e = art_map[fn]
            if e.get("sha256") != paths.sha256_file(p) or int(e.get("bytes", -1)) != p.stat().st_size:
                probs.append(f"artifacts.json hash/size mismatch {fn}")
    tc_arts = complete.get("artifacts", {})
    if not isinstance(tc_arts, dict) or set(tc_arts) != set(exp_tc_artifacts):
        probs.append("TASK_COMPLETE artifact member set differs from required")
    else:
        for fn, e in tc_arts.items():
            p = run_dir / fn
            if e.get("sha256") != paths.sha256_file(p) or int(e.get("bytes", -1)) != p.stat().st_size:
                probs.append(f"TASK_COMPLETE artifact hash/size mismatch {fn}")
        for fn in exp_artifact_files:
            if tc_arts[fn] != art_map.get(fn):
                probs.append(f"artifact binding differs between artifacts.json and TASK_COMPLETE {fn}")
    # Run report validation
    report = paths.read_json(run_dir / "run_report.json")
    exp_plan = data_mod.formal_plan(canonical_summary)
    for k, v in (("schema", paths.SCHEMA_INSTANCE_REPORT), ("ok", True), ("mode", expected_mode),
                 ("smoke", False), ("fixture", bool(allow_test_fixture)),
                 ("test_fixture", bool(allow_test_fixture)), ("instance", instance),
                 ("plan", exp_plan), ("n_graphs_processed", 5832), ("device", "cuda:0")):
        if type(report.get(k)) is not type(v) or report.get(k) != v:
            probs.append(f"run_report {k} mismatch")
    if "artifacts" in report:
        probs.append("run_report must not embed preliminary/self-referential artifacts; external artifacts.json is authoritative")
    if report.get("task_file_sha256") != task_sha or \
            report.get("preflight_receipt_sha256") != receipt_sha or \
            report.get("code_identity_sha256") != paths.code_identity_sha():
        probs.append("run_report task/receipt/code identity mismatch")
    exp_portable = canonical_summary["portable_data_identity"]
    exp_portable_sha = canonical_summary["portable_data_identity_sha256"]
    if report.get("portable_data_identity") != exp_portable or \
            report.get("portable_data_identity_sha256") != exp_portable_sha or \
            report.get("validation_summary_sha256") != exp_portable_sha:
        probs.append("run_report portable data identity/summary hash mismatch")
    de = report.get("deterministic_eval", {})
    if de.get("deterministic_algorithms") is not True or de.get("warn_only") is not False or \
            de.get("cublas_workspace_config") != ":4096:8":
        probs.append("run_report deterministic eval invalid")
    di = report.get("dataset_info", {})
    for role, n in ROLE_COUNTS.items():
        if di.get(role) != {"n_selected": n, "dataset_n": n}:
            probs.append(f"run_report dataset_info {role} mismatch")
    # Verify exact sample ID order/uniqueness/counts against canonical plan.
    exp_orders = {}
    if exp_plan["mode"] == "formal":
        for role in ALL_ROLES:
            if role == "train":
                rows = data_mod.build_role_plan(role, exp_plan["fields"], exp_plan["train_designs"])
            elif role == "val_design":
                rows = data_mod.build_role_plan(role, exp_plan["fields"], exp_plan["val_design_designs"])
            else:
                rows = data_mod.build_role_plan(role, exp_plan[f"{role}_fields"], exp_plan[f"{role}_designs"])
            ids = [str(e["sample_id"]) for e in rows]
            exp_orders[role] = {
                "n": len(ids), "unique": len(ids) == len(set(ids)),
                "sample_ids_sha256": hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
            }
        if report.get("sample_order") != exp_orders:
            probs.append("run_report sample_order IDs/order/uniqueness/counts mismatch")
    mi = report.get("model_identity", {})
    exp_mi = {
        "ok": True, "instance_id": instance["instance_id"], "task_id": meta["task_id"],
        "family": instance["family"], "display": instance["display"], "seed": instance["seed"],
        "archive": instance["archive"], "model_key": instance["model_key"],
        "config_id": instance["config_id"], "config_sha256": meta["config_sha256"],
        "checkpoint_best_sha256": meta["checkpoint_best_sha256"], "n_params": meta["n_params"],
        "buffer_names": paths.EXPECTED_BUFFER_NAMES[instance["family"]],
        "state_unchanged": True, "rwse_proj_unchanged": True,
    }
    for k, v in exp_mi.items():
        if mi.get(k) != v:
            probs.append(f"model_identity {k} mismatch")
    if not (_is_hex64(mi.get("state_sha256_before")) and mi.get("state_sha256_after") == mi.get("state_sha256_before")):
        probs.append("model state hash before/after invalid")
    if not (_is_hex64(mi.get("rwse_proj_sha256_before")) and
            mi.get("rwse_proj_sha256_after") == mi.get("rwse_proj_sha256_before")):
        probs.append("RWSE projection hash before/after invalid")
    rmi = report.get("run_manifest_identity", {})
    for k, v in (("task_id", meta["task_id"]), ("model", instance["model_key"]),
                 ("config_id", instance["config_id"]), ("seed", instance["seed"]),
                 ("config_sha256", meta["config_sha256"])):
        if rmi.get(k) != v:
            probs.append(f"run_manifest_identity {k} mismatch")
    # Official P0 10-item original validation comparison
    cmp = report.get("original_validation_fresh_comparison")
    try:
        from . import archives as archives_mod
        archived_vm = archives_mod.FrozenArchive(instance["archive"]).member_json(
            f"{instance['run_task_id']}/val_metrics.json")
    except Exception as exc:  # noqa: BLE001
        archived_vm = None
        probs.append(f"cannot load archived val_metrics for P0 binding: {exc}")
    role_ovm = {r: (report.get("roles", {}) or {}).get(r, {}).get(
        "original_validation_metric", {}) for r in VAL_ROLES}
    probs.extend(validate_original_validation_comparison(
        cmp, role_metrics=role_ovm, archived_vm=archived_vm))
    # Roles detailed metrics/counts/truth/force invariance
    roles = report.get("roles", {})
    if set(roles) != set(ALL_ROLES):
        probs.append("run_report roles set mismatch")
    else:
        for role, n in ROLE_COUNTS.items():
            probs.extend(validate_role_report(role, roles[role], n, allow_fixture=allow_fixture))
            ov = roles[role].get("original_validation_metric", {})
            if role in VAL_ROLES and isinstance(cmp, dict) and cmp.get("details"):
                det = cmp.get("details", {})
                for t, key in (("disp", f"{role}_disp"), ("force", f"{role}_force")):
                    if key in det and not _close(det[key].get("fresh"),
                                                 ov.get(f"{t}_selection_component")):
                        probs.append(f"fresh comparison {key} differs from role metric")
                if role in det and not _close(det[role].get("fresh"), ov.get("selection_metric")):
                    probs.append(f"fresh comparison {role} differs from role selection")
        # field_metadata matches canonical for formal
        fm = report.get("field_metadata", {})
        exp_fm = {f: canonical_summary["field_meta"][f] for f in exp_plan["fields"]}
        if fm != exp_fm:
            probs.append("run_report field_metadata mismatch")
    # Increment summary / NPZ / CSVs
    summary = paths.read_json(run_dir / "increment_summary.json")
    inc_probs, inc_info = validate_increment_arrays_and_summary(
        run_dir / "increment_graph_metrics.npz", summary, canonical_summary["field_meta"],
        exp_plan["fields"], exp_plan["train_designs"], exp_plan["val_design_designs"],
        allow_fixture=False, mode="formal", allow_test_fixture=allow_test_fixture)
    probs.extend(inc_probs)
    probs.extend(validate_design_components_csv(
        run_dir / "design_increment_components.csv", summary, instance, mode="formal"))
    probs.extend(validate_physical_csv(run_dir / "physical_metrics.csv", report))
    if report.get("increment") != summary:
        probs.append("run_report increment differs from increment_summary.json")
    info = {
        "ok": not probs, "problems": probs[:8],
        "task_id": task_expected["task_id"], "instance_id": instance["instance_id"],
        "task_file_sha256": task_sha, "preflight_receipt_sha256": receipt_sha,
        "checkpoint_best_sha256": meta["checkpoint_best_sha256"],
        "archive_sha256": paths.ARCHIVES[instance["archive"]]["sha256"],
        "business_files": {fn: {"sha256": paths.sha256_file(run_dir / fn),
                                "bytes": (run_dir / fn).stat().st_size}
                           for fn in REQUIRED_BUSINESS},
        "n_graphs": 5832, "role_counts": dict(ROLE_COUNTS),
        "n_increment_scopes": inc_info["n_scopes"] if inc_info else None,
        "increment_npz_sha256": paths.sha256_file(run_dir / "increment_graph_metrics.npz"),
    }
    return probs, info


def validate_aggregate_dir(agg_dir, *, run_dirs, summaries, reports, canonical_summary=None,
                           allow_test_fixture=False):
    """Validate full aggregate directory against validated run artifacts."""
    agg_dir = Path(agg_dir)
    probs = []
    if not agg_dir.is_dir():
        return ["aggregate dir missing"]
    required_files = list(AGGREGATE_FILES) + ([TEST_FIXTURE_MARKER] if allow_test_fixture else [])
    files = {p.name for p in agg_dir.iterdir() if p.is_file()}
    extra_dirs = [p.name for p in agg_dir.iterdir() if p.is_dir()]
    if extra_dirs:
        probs.append(f"aggregate has unexpected directories {extra_dirs}")
    if files != set(required_files):
        probs.append(f"aggregate files mismatch missing={sorted(set(required_files)-files)} extra={sorted(files-set(required_files))}")
        return probs
    if allow_test_fixture:
        marker = paths.read_json(agg_dir / TEST_FIXTURE_MARKER)
        if marker.get("fixture") is not True or marker.get("synthetic") is not True or \
                marker.get("smoke") is not False:
            probs.append("aggregate TEST_FIXTURE.json marker invalid")
    # SHA256SUMS covers every other aggregate file and nothing else
    sums_entries = {}
    for line in (agg_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        sums_entries[name.strip().lstrip("*")] = h
    exp_sum_files = set(required_files) - {"SHA256SUMS.txt"}
    if set(sums_entries) != exp_sum_files:
        probs.append("aggregate SHA256SUMS member set mismatch")
    else:
        for name, h in sums_entries.items():
            if paths.sha256_file(agg_dir / name) != h:
                probs.append(f"aggregate SHA256SUMS mismatch {name}")
    rep = paths.read_json(agg_dir / "aggregate_report.json")
    exp_mode = "test_fixture" if allow_test_fixture else "formal"
    if rep.get("schema") != paths.SCHEMA_AGGREGATE or rep.get("ok") is not True or \
            rep.get("mode") != exp_mode or rep.get("smoke") is not False or \
            rep.get("fixture") is not bool(allow_test_fixture) or \
            rep.get("test_fixture") is not bool(allow_test_fixture) or \
            rep.get("code_identity_sha256") != paths.code_identity_sha():
        probs.append("aggregate_report identity invalid")
    val = paths.read_json(agg_dir / "validation.json")
    if val.get("schema") != "ours-study1-p-aggregate-validation-v1" or val.get("ok") is not True or \
            val.get("mode") != exp_mode or val.get("fixture") is not bool(allow_test_fixture) or \
            val.get("code_identity_sha256") != paths.code_identity_sha() or \
            set(val.get("instances", {})) != {i["instance_id"] for i in paths.INSTANCES}:
        probs.append("aggregate validation.json invalid")
    # Cross-instance raw NPZ truth/zero alignment (fields/val_designs/schemes
    # order and all truth-energy/zero-control arrays must agree across six runs).
    first_arr = None
    for inst in paths.INSTANCES:
        rd = Path(run_dirs[inst["instance_id"]])
        npath = rd / "increment_graph_metrics.npz"
        if not npath.is_file():
            probs.append(f"run NPZ missing for aggregate cross-check {inst['instance_id']}")
            continue
        with np.load(npath, allow_pickle=False) as z:
            cur = {k: np.array(z[k]) for k in
                   ("fields", "val_designs", "schemes", "disp_truth_energy", "force_truth_energy",
                    "disp_zero_control", "force_zero_control", "truth_energy_formula",
                    "zero_control_formula")}
        if first_arr is None:
            first_arr = cur
        else:
            for k in ("fields", "val_designs", "schemes"):
                if not np.array_equal(cur[k], first_arr[k]):
                    probs.append(f"cross-instance NPZ order/key mismatch {k} {inst['instance_id']}")
            for k in ("disp_truth_energy", "force_truth_energy", "disp_zero_control",
                      "force_zero_control", "truth_energy_formula", "zero_control_formula"):
                if not np.allclose(cur[k], first_arr[k], rtol=0, atol=1e-12, equal_nan=False):
                    probs.append(f"cross-instance truth/zero mismatch {k} {inst['instance_id']}")
    # Recompute expected paired tables from validated instance summaries
    from . import aggregate as agg_mod
    seed_rows, summary_rows, truth = agg_mod.compute_paired_tables(
        summaries, paths.INSTANCE_BY_ID)
    if not truth.get("ok"):
        probs.append("paired truth energy/zero consistency failed")
    if len(summary_rows) != 5760 or len(seed_rows) != 17280:
        probs.append(f"aggregate expected rows 5760/17280 not met: {len(summary_rows)}/{len(seed_rows)}")
    if rep.get("n_paired_summary_rows") != 5760 or rep.get("n_paired_seed_rows") != 17280 or \
            rep.get("n_scopes") != 80:
        probs.append("aggregate_report count fields mismatch")
    if val.get("n_summary_rows") != 5760 or val.get("n_seed_rows") != 17280 or \
            val.get("n_scopes") != 80:
        probs.append("validation.json count fields mismatch")
    if set(rep.get("instances", {})) != {i["instance_id"] for i in paths.INSTANCES}:
        probs.append("aggregate_report instance set mismatch")
    # read CSVs
    def read_csv(name):
        with (agg_dir / name).open("r", encoding="utf-8", newline="") as fh:
            rd = csv.DictReader(fh)
            return rd.fieldnames, list(rd)
    def cmp_rows(name, rows, exp_rows, num_fields):
        cols, got = read_csv(name)
        if cols != list(exp_rows[0].keys()):
            probs.append(f"{name} header mismatch")
            return
        if len(got) != len(exp_rows):
            probs.append(f"{name} row count {len(got)} != {len(exp_rows)}")
        keys = ["scheme", "scope", "group", "task", "component"]
        if "seed" in exp_rows[0]:
            keys = ["seed"] + keys
        seen = set()
        exp_map = {}
        for r in exp_rows:
            k = tuple(str(r[x]) for x in keys)
            exp_map[k] = r
        for row in got:
            k = tuple(row[x] for x in keys)
            if k in seen:
                probs.append(f"{name} duplicate key {k}"); continue
            seen.add(k)
            if k not in exp_map:
                probs.append(f"{name} unexpected key {k}"); continue
            e = exp_map[k]
            for col in e:
                if col in keys:
                    continue
                ev, gv = e[col], row[col]
                if isinstance(ev, str):
                    if gv != ev:
                        probs.append(f"{name} string mismatch {k}/{col}")
                elif isinstance(ev, (int,)) and not isinstance(ev, bool):
                    if int(gv) != ev:
                        probs.append(f"{name} int mismatch {k}/{col}")
                else:
                    if gv == "" or not _close(float(gv), ev, rtol=1e-9, atol=1e-12):
                        probs.append(f"{name} value mismatch {k}/{col}")
        if seen != set(exp_map):
            probs.append(f"{name} missing keys")
    cmp_rows("paired_seed_deltas.csv", None, seed_rows, None)
    cmp_rows("paired_summary.csv", None, summary_rows, None)
    # instance_task_overall.csv
    exp_task = []
    for inst in paths.INSTANCES:
        s = summaries[inst["instance_id"]]["overall"]
        for scheme in paths.SCHEMES:
            for task in ("disp", "force"):
                blk = s[scheme][task]
                exp_task.append({
                    "instance_id": inst["instance_id"], "family": inst["family"],
                    "seed": str(inst["seed"]), "scheme": scheme, "task": task,
                    "inc_norm_mse_mean": str(blk["mean_inc_norm_mse"]),
                    "truth_change_norm_mse_mean": str(blk["mean_truth_change_norm_mse"]),
                    "pred_change_norm_mse_mean": str(blk["mean_pred_change_norm_mse"]),
                    "zero_control_norm_mse_mean": str(blk["mean_zero_increment_control_norm_mse"]),
                })
    with (agg_dir / "instance_task_overall.csv").open("r", encoding="utf-8", newline="") as fh:
        got_task = list(csv.DictReader(fh))
    if len(got_task) != 48:
        probs.append(f"instance_task_overall rows {len(got_task)} != 48")
    else:
        for a, b in zip(got_task, exp_task):
            for k in ("instance_id", "family", "seed", "scheme", "task"):
                if a[k] != b[k]:
                    probs.append(f"instance_task_overall key mismatch {k}")
            for k in ("inc_norm_mse_mean", "truth_change_norm_mse_mean",
                      "pred_change_norm_mse_mean", "zero_control_norm_mse_mean"):
                if not _close(float(a[k]), float(b[k]), rtol=1e-9, atol=1e-12):
                    probs.append(f"instance_task_overall value mismatch {k}")
    # increment_components_all equals concatenation of per-run validated CSVs
    concat = []
    for inst in paths.INSTANCES:
        rd = Path(run_dirs[inst["instance_id"]])
        with (rd / "design_increment_components.csv").open("r", encoding="utf-8", newline="") as fh:
            concat.extend(list(csv.DictReader(fh)))
    with (agg_dir / "increment_components_all.csv").open("r", encoding="utf-8", newline="") as fh:
        got_all = list(csv.DictReader(fh))
    if len(got_all) != 34560:
        probs.append(f"increment_components_all rows {len(got_all)} != 34560")
    if len(got_all) == len(concat):
        for a, b in zip(got_all, concat):
            if a != b:
                probs.append("increment_components_all differs from instance CSVs")
                break
    else:
        probs.append("increment_components_all row count differs from instance CSVs")
    return probs
