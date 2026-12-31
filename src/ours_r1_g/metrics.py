"""G diagnostic metrics: P0 original output metrics and design-increment arrays/summaries."""
from __future__ import annotations
import math
import numpy as np

from . import paths
from src.ours_r1_diagnostic import metrics as pmetrics
from src.ours_r1_diagnostic import data as pdata

NEAR_ZERO_NORM_MSE = 1e-18
SCHEME = "P0"
ErrorAccumulator = pmetrics.ErrorAccumulator
OriginalMetricAccumulator = pmetrics.OriginalMetricAccumulator


class RoleP0Metrics:
    """Per-role P0 original-output metrics with P arithmetic and P diagnostic arithmetic."""
    def __init__(self, moments):
        self.moments = moments
        self.disp_err = ErrorAccumulator(paths.DISP_COMPONENTS, paths.DISP_UNITS,
                                         moments["disp_scale"])
        self.force_err = ErrorAccumulator(paths.FORCE_COMPONENTS, paths.FORCE_UNITS,
                                          moments["force_scale"])
        self.orig_disp = OriginalMetricAccumulator(moments["disp_scale"], moments["disp_mean"])
        self.orig_force = OriginalMetricAccumulator(moments["force_scale"], moments["force_mean"])
        self.n_graphs = 0

    def update(self, pred_disp_norm, pred_force_norm, truth_disp_norm, truth_force_norm):
        pd = np.asarray(pred_disp_norm, dtype=np.float64)
        pf = np.asarray(pred_force_norm, dtype=np.float64)
        yd = np.asarray(truth_disp_norm, dtype=np.float64)
        yf = np.asarray(truth_force_norm, dtype=np.float64)
        if pd.shape != yd.shape or pf.shape != yf.shape or pd.shape != (paths.N_MESH, 6) or \
                pf.shape != (paths.N_BEAM, 12):
            raise RuntimeError(f"unexpected P0 shapes disp={pd.shape}/{yd.shape} force={pf.shape}/{yf.shape}")
        if not (np.isfinite(pd).all() and np.isfinite(pf).all() and
                np.isfinite(yd).all() and np.isfinite(yf).all()):
            raise RuntimeError("non-finite P0 metric input")
        self.disp_err.update(pd - yd)
        self.force_err.update(pf - yf)
        self.orig_disp.update(pd, yd)
        self.orig_force.update(pf, yf)
        self.n_graphs += 1

    def finalize(self):
        disp = self.disp_err.finalize()
        force = self.force_err.finalize()
        od = self.orig_disp.finalize()
        of = self.orig_force.finalize()
        return {
            "n_graphs": int(self.n_graphs),
            "scheme": SCHEME,
            "disp": disp,
            "force": force,
            "selection_metric": 0.5 * (disp["selection_component"] + force["selection_component"]),
            "selection_metric_disp": float(disp["selection_component"]),
            "selection_metric_force": float(force["selection_component"]),
            "original_validation_metric": {
                "disp_selection_component": float(od["selection_component"]),
                "force_selection_component": float(of["selection_component"]),
                "selection_metric": 0.5 * (od["selection_component"] + of["selection_component"]),
                "n_graphs": int(od["n_graphs"]),
                "rule": "round-5 val_metrics arithmetic: float32 inverse, float64 squared error / train effective_std^2, graph-equal component mean",
            },
            "units": {"disp": list(paths.DISP_UNITS), "force": list(paths.FORCE_UNITS)},
            "component_meta": {"disp": list(paths.DISP_COMPONENTS), "force": list(paths.FORCE_COMPONENTS)},
        }


class IncrementP0Accumulator:
    """Per-graph compact P0 design-increment metrics for val_design only."""
    def __init__(self, fields, train_designs, val_designs):
        self.fields = list(fields)
        self.train_designs = list(train_designs)
        self.val_designs = list(val_designs)
        self.field_index = {f: i for i, f in enumerate(self.fields)}
        self.val_design_index = {d: i for i, d in enumerate(self.val_designs)}
        F, D = len(self.fields), len(self.val_designs)
        self.pred_sum = np.zeros((F, paths.N_MESH, 6), dtype=np.float64)
        self.truth_sum = np.zeros((F, paths.N_MESH, 6), dtype=np.float64)
        self.force_pred_sum = np.zeros((F, paths.N_BEAM, 12), dtype=np.float64)
        self.force_truth_sum = np.zeros((F, paths.N_BEAM, 12), dtype=np.float64)
        self.train_counts = np.zeros(F, dtype=np.int64)
        self.val_counts = np.zeros((F, D), dtype=np.int64)
        self.seen_train = set(); self.seen_val = set()
        self.inc = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.truth_energy = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.pred_change = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.zero_control = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.inc_formula_a = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.inc_formula_b = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.ready = False

    @property
    def buffer_bytes(self):
        return int(sum(v.nbytes for v in self.__dict__.values() if isinstance(v, np.ndarray)))

    def update_train(self, field_id, design_id, pred_disp, truth_disp, pred_force, truth_force):
        if design_id not in self.train_designs:
            return
        if (field_id, design_id) in self.seen_train:
            raise RuntimeError(f"duplicate training sample in increment stream: {design_id}|{field_id}")
        vals = [pred_disp, truth_disp, pred_force, truth_force]
        if not all(np.isfinite(np.asarray(v, dtype=np.float64)).all() for v in vals):
            raise RuntimeError(f"non-finite increment input for {design_id}|{field_id}")
        self.seen_train.add((field_id, design_id))
        f = self.field_index[field_id]
        self.pred_sum[f] += np.asarray(pred_disp, dtype=np.float64)
        self.truth_sum[f] += np.asarray(truth_disp, dtype=np.float64)
        self.force_pred_sum[f] += np.asarray(pred_force, dtype=np.float64)
        self.force_truth_sum[f] += np.asarray(truth_force, dtype=np.float64)
        self.train_counts[f] += 1

    def finalize_train(self):
        if (self.train_counts == 0).any():
            raise RuntimeError("some selected fields have zero train designs")
        if len(set(self.train_counts.tolist())) != 1:
            raise RuntimeError("train design counts differ across fields")
        n = int(self.train_counts[0])
        if n != len(self.train_designs):
            raise RuntimeError("train count differs from plan")
        self.pred_mean = self.pred_sum / float(n)
        self.truth_mean = self.truth_sum / float(n)
        self.force_pred_mean = self.force_pred_sum / float(n)
        self.force_truth_mean = self.force_truth_sum / float(n)
        self.ready = True
        self.n_train = n

    def update_val_design(self, field_id, design_id, pred_disp, truth_disp, pred_force, truth_force):
        if not self.ready:
            raise RuntimeError("train means not finalized before val_design")
        if design_id not in self.val_design_index:
            raise RuntimeError(f"val_design design not in plan: {design_id}")
        if (field_id, design_id) in self.seen_val:
            raise RuntimeError(f"duplicate val_design sample in increment stream: {design_id}|{field_id}")
        vals = [pred_disp, truth_disp, pred_force, truth_force]
        if not all(np.isfinite(np.asarray(v, dtype=np.float64)).all() for v in vals):
            raise RuntimeError(f"non-finite val_design increment input for {design_id}|{field_id}")
        self.seen_val.add((field_id, design_id))
        f = self.field_index[field_id]
        d = self.val_design_index[design_id]
        pred = np.asarray(pred_disp, dtype=np.float64)
        truth = np.asarray(truth_disp, dtype=np.float64)
        pf = np.asarray(pred_force, dtype=np.float64)
        yf = np.asarray(truth_force, dtype=np.float64)
        pbar = self.pred_mean[f]; ybar = self.truth_mean[f]
        pfbar = self.force_pred_mean[f]; yfbar = self.force_truth_mean[f]
        ct = truth - ybar; cf = yf - yfbar
        cp = pred - pbar; cpf = pf - pfbar
        inc_d = cp - ct; inc_f = cpf - cf
        energy_d = np.mean(ct * ct, axis=0)
        energy_f = np.mean(cf * cf, axis=0)
        self.inc[f, d, :6] = np.mean(inc_d * inc_d, axis=0)
        self.inc[f, d, 6:] = np.mean(inc_f * inc_f, axis=0)
        self.truth_energy[f, d, :6] = energy_d
        self.truth_energy[f, d, 6:] = energy_f
        self.zero_control[f, d, :6] = energy_d
        self.zero_control[f, d, 6:] = energy_f
        self.pred_change[f, d, :6] = np.mean(cp * cp, axis=0)
        self.pred_change[f, d, 6:] = np.mean(cpf * cpf, axis=0)
        # Formula A: ((p - pbar) - (y - ybar))^2; B: ((p - y) - (pbar - ybar))^2
        eb_d = (pred - truth) - (pbar - ybar)
        eb_f = (pf - yf) - (pfbar - yfbar)
        self.inc_formula_a[f, d, :6] = np.mean(inc_d * inc_d, axis=0)
        self.inc_formula_b[f, d, :6] = np.mean(eb_d * eb_d, axis=0)
        self.inc_formula_a[f, d, 6:] = np.mean(inc_f * inc_f, axis=0)
        self.inc_formula_b[f, d, 6:] = np.mean(eb_f * eb_f, axis=0)
        self.val_counts[f, d] += 1

    def graph_npz_arrays(self):
        arrs = {
            "fields": np.asarray(self.fields),
            "train_designs": np.asarray(self.train_designs),
            "val_designs": np.asarray(self.val_designs),
            "components": np.asarray(paths.COMPONENTS18),
            "units": np.asarray(paths.UNITS18),
            "train_counts": self.train_counts.copy(),
            "val_counts": self.val_counts.copy(),
            "inc_mse": self.inc,
            "truth_change_energy": self.truth_energy,
            "pred_change_energy": self.pred_change,
            "zero_control": self.zero_control,
            "inc_formula_a": self.inc_formula_a,
            "inc_formula_b": self.inc_formula_b,
            # P-compatible split keys for cross-checking against frozen P package
            "disp_inc_mse": self.inc[:, :, :6],
            "force_inc_mse": self.inc[:, :, 6:],
            "disp_truth_energy": self.truth_energy[:, :, :6],
            "force_truth_energy": self.truth_energy[:, :, 6:],
            "disp_pred_change_energy": self.pred_change[:, :, :6],
            "force_pred_change_energy": self.pred_change[:, :, 6:],
            "disp_zero_control": self.zero_control[:, :, :6],
            "force_zero_control": self.zero_control[:, :, 6:],
        }
        validate_arrays(arrs, allow_nan=False)
        return arrs


def validate_arrays(arrs, fields=None, train_designs=None, val_designs=None, allow_nan=False):
    """Strict G increment NPZ validation: exact shapes/order/counts/splits/formulas."""
    probs = []
    need = ("fields", "train_designs", "val_designs", "components", "units",
            "train_counts", "val_counts", "inc_mse", "truth_change_energy",
            "pred_change_energy", "zero_control", "inc_formula_a", "inc_formula_b",
            "disp_inc_mse", "force_inc_mse", "disp_truth_energy", "force_truth_energy",
            "disp_pred_change_energy", "force_pred_change_energy",
            "disp_zero_control", "force_zero_control")
    for k in need:
        if k not in arrs:
            probs.append(f"missing NPZ key {k}")
    if probs:
        return probs
    arr_fields = [str(x) for x in np.asarray(arrs["fields"]).tolist()]
    arr_train_designs = [str(x) for x in np.asarray(arrs["train_designs"]).tolist()]
    arr_val_designs = [str(x) for x in np.asarray(arrs["val_designs"]).tolist()]
    F, DT, D = len(arr_fields), len(arr_train_designs), len(arr_val_designs)
    if np.asarray(arrs["fields"]).ndim != 1 or np.asarray(arrs["train_designs"]).ndim != 1 or \
            np.asarray(arrs["val_designs"]).ndim != 1:
        probs.append("fields/design arrays must be 1-D")
    if len(set(arr_fields)) != F or len(set(arr_train_designs)) != DT or len(set(arr_val_designs)) != D:
        probs.append("duplicate field/design IDs in arrays")
    if set(arr_train_designs) & set(arr_val_designs):
        probs.append("train_designs and val_designs overlap")
    if tuple(str(x) for x in np.asarray(arrs["components"]).tolist()) != paths.COMPONENTS18:
        probs.append("components order/names mismatch")
    if tuple(str(x) for x in np.asarray(arrs["units"]).tolist()) != paths.UNITS18:
        probs.append("units order mismatch")
    if fields is not None and arr_fields != [str(x) for x in fields]:
        probs.append("fields order mismatch")
    if train_designs is not None and arr_train_designs != [str(x) for x in train_designs]:
        probs.append("train_designs order mismatch")
    if val_designs is not None and arr_val_designs != [str(x) for x in val_designs]:
        probs.append("val_designs order mismatch")
    tc = np.asarray(arrs["train_counts"])
    vc = np.asarray(arrs["val_counts"])
    if tc.shape != (F,) or tc.dtype.kind not in ("i", "u"):
        probs.append(f"train_counts shape/dtype invalid {tc.shape}/{tc.dtype}")
    elif (tc != DT).any():
        probs.append("train_counts must equal train_designs length for every field")
    if vc.shape != (F, D) or vc.dtype.kind not in ("i", "u"):
        probs.append(f"val_counts shape/dtype invalid {vc.shape}/{vc.dtype}; expected {(F, D)} integer")
    elif (vc != 1).any():
        probs.append("val_counts must be 1 for every field/design")
    shape = (F, D, 18)
    for k in ("inc_mse", "truth_change_energy", "pred_change_energy", "zero_control",
              "inc_formula_a", "inc_formula_b"):
        a = np.asarray(arrs[k])
        if a.shape != shape:
            probs.append(f"{k} shape {a.shape} != {shape}")
        elif not allow_nan and not np.isfinite(a).all():
            probs.append(f"{k} non-finite")
        elif (a < -1e-15).any():
            probs.append(f"{k} negative")
    splits = {
        "disp_inc_mse": ("inc_mse", slice(0, 6)), "force_inc_mse": ("inc_mse", slice(6, 18)),
        "disp_truth_energy": ("truth_change_energy", slice(0, 6)),
        "force_truth_energy": ("truth_change_energy", slice(6, 18)),
        "disp_pred_change_energy": ("pred_change_energy", slice(0, 6)),
        "force_pred_change_energy": ("pred_change_energy", slice(6, 18)),
        "disp_zero_control": ("zero_control", slice(0, 6)),
        "force_zero_control": ("zero_control", slice(6, 18)),
    }
    if not probs:
        for sk, (mk, sl) in splits.items():
            a = np.asarray(arrs[sk])
            exp_c = 6 if sk.startswith("disp") else 12
            if a.shape != (F, D, exp_c):
                probs.append(f"{sk} shape {a.shape} != {(F, D, exp_c)}")
                continue
            if not np.allclose(a, np.asarray(arrs[mk])[:, :, sl], rtol=0, atol=1e-12, equal_nan=allow_nan):
                probs.append(f"{sk} inconsistent with {mk}")
        if probs:
            return probs
        inc = np.asarray(arrs["inc_mse"], dtype=np.float64)
        truth = np.asarray(arrs["truth_change_energy"], dtype=np.float64)
        zero = np.asarray(arrs["zero_control"], dtype=np.float64)
        pc = np.asarray(arrs["pred_change_energy"], dtype=np.float64)
        fa = np.asarray(arrs["inc_formula_a"], dtype=np.float64)
        fb = np.asarray(arrs["inc_formula_b"], dtype=np.float64)
        if not np.allclose(fa, fb, rtol=0, atol=1e-12):
            probs.append("increment formula A/B mismatch")
        if not np.allclose(zero, truth, rtol=0, atol=1e-12):
            probs.append("zero control != truth change energy")
        if not np.allclose(inc, fa, rtol=0, atol=1e-12):
            probs.append("inc_mse != formula")
        pos = (truth > NEAR_ZERO_NORM_MSE) & (pc > NEAR_ZERO_NORM_MSE)
        if pos.any():
            cos = (pc[pos] + truth[pos] - inc[pos]) / (2.0 * np.sqrt(pc[pos] * truth[pos]))
            if (cos < -1.0 - 1e-9).any() or (cos > 1.0 + 1e-9).any():
                probs.append("energy/cosine identity out of range")
    return probs

def _component_block(inc, truth, pred, zero, scale, names, units, f_idx, d_idx):
    inc_m = np.mean(inc[np.ix_(f_idx, d_idx)], axis=(0, 1))
    truth_m = np.mean(truth[np.ix_(f_idx, d_idx)], axis=(0, 1))
    pred_m = np.mean(pred[np.ix_(f_idx, d_idx)], axis=(0, 1))
    zero_m = np.mean(zero[np.ix_(f_idx, d_idx)], axis=(0, 1))
    comps = []
    for k, (name, unit) in enumerate(zip(names, units)):
        e = float(truth_m[k]); a = float(pred_m[k]); err = float(inc_m[k])
        ratio = err / e if e > NEAR_ZERO_NORM_MSE and math.isfinite(e) else None
        amp = math.sqrt(a / e) if e > NEAR_ZERO_NORM_MSE and a >= 0 else None
        cos = (a + e - err) / (2.0 * math.sqrt(a * e)) if (e > NEAR_ZERO_NORM_MSE and
                                                           a > NEAR_ZERO_NORM_MSE) else None
        comps.append({
            "component": name, "unit": unit,
            "inc_norm_mse": err,
            "truth_change_norm_mse": e,
            "truth_change_phys_mse": float(e * float(scale[k]) ** 2),
            "inc_phys_mse": float(err * float(scale[k]) ** 2),
            "pred_change_norm_mse": a,
            "zero_increment_control_norm_mse": float(zero_m[k]),
            "ratio_inc_over_truth_energy": ratio,
            "amplitude_ratio_sqrt_A_over_B": amp,
            "direction_cosine_A_B_E": cos,
            "ratio_reason": None if ratio is not None else
                f"truth energy <= near-zero threshold {NEAR_ZERO_NORM_MSE:g} (or non-finite)",
            "n_graphs": int(len(f_idx) * len(d_idx)),
            "denominator": "mean over graphs(field x val_design) of entity-mean squared normalized error per component",
        })
    return {
        "components": comps,
        "mean_inc_norm_mse": float(np.mean(inc_m)),
        "mean_truth_change_norm_mse": float(np.mean(truth_m)),
        "mean_pred_change_norm_mse": float(np.mean(pred_m)),
        "mean_zero_increment_control_norm_mse": float(np.mean(zero_m)),
        "n_graphs": int(len(f_idx) * len(d_idx)),
    }


def build_summary(arrays, field_meta, moments, *, mode="formal", fixture=False, test_fixture=False):
    fields = [str(x) for x in arrays["fields"]]
    val_designs = [str(x) for x in arrays["val_designs"]]
    F, D = len(fields), len(val_designs)
    inc = np.asarray(arrays["inc_mse"], dtype=np.float64)
    truth = np.asarray(arrays["truth_change_energy"], dtype=np.float64)
    pred = np.asarray(arrays["pred_change_energy"], dtype=np.float64)
    zero = np.asarray(arrays["zero_control"], dtype=np.float64)
    formula_diff = float(np.max(np.abs(arrays["inc_formula_a"] - arrays["inc_formula_b"])))
    energy_diff = float(np.max(np.abs(truth - arrays["zero_control"])))
    if formula_diff > 1e-12 or energy_diff > 1e-12:
        raise RuntimeError("G increment formula identity failed")

    def scope(f_idx, d_idx):
        disp = _component_block(inc[:, :, :6], truth[:, :, :6], pred[:, :, :6],
                                zero[:, :, :6], moments["disp_scale"], paths.DISP_COMPONENTS,
                                paths.DISP_UNITS, f_idx, d_idx)
        force = _component_block(inc[:, :, 6:], truth[:, :, 6:], pred[:, :, 6:],
                                 zero[:, :, 6:], moments["force_scale"], paths.FORCE_COMPONENTS,
                                 paths.FORCE_UNITS, f_idx, d_idx)
        combined = _component_block(inc, truth, pred, zero,
                                    np.concatenate([moments["disp_scale"], moments["force_scale"]]),
                                    paths.COMPONENTS18, paths.UNITS18, f_idx, d_idx)
        return {
            "disp": disp, "force": force, "combined": combined,
            "selection_metric_inc_norm_mse": 0.5 * (disp["mean_inc_norm_mse"] + force["mean_inc_norm_mse"]),
            "selection_metric_truth_energy_norm_mse": 0.5 * (
                disp["mean_truth_change_norm_mse"] + force["mean_truth_change_norm_mse"]),
            "selection_metric_zero_control_norm_mse": 0.5 * (
                disp["mean_zero_increment_control_norm_mse"] + force["mean_zero_increment_control_norm_mse"]),
        }
    f_all = list(range(F)); d_all = list(range(D))
    out = {
        "schema": paths.SCHEMA_INCREMENT_SUMMARY,
        "mode": mode, "smoke": bool(mode == "smoke"), "fixture": bool(fixture),
        "test_fixture": bool(test_fixture),
        "pairing": {
            "fields": fields, "train_designs": [str(x) for x in arrays["train_designs"]],
            "val_designs": val_designs, "n_fields": F,
            "n_train_designs": int(len(arrays["train_designs"])),
            "n_val_designs": D, "n_val_graphs": int(F * D),
            "train_counts_per_field": [int(x) for x in arrays["train_counts"]],
            "val_counts": np.asarray(arrays["val_counts"]).tolist(),
            "pairing_complete": bool(mode == "formal" and F == 95 and len(arrays["train_designs"]) == 49 and D == 5),
            "rule": "only val_design and its 49x95 train / 5x95 val_design pairing; constant zero-increment predictor equals truth-change energy",
        },
        "near_zero_threshold_norm_mse": NEAR_ZERO_NORM_MSE,
        "formula_checks": {
            "max_abs_diff_two_increment_formulas": formula_diff,
            "max_abs_diff_truth_energy_vs_zero_control": energy_diff,
            "zero_increment_control_equals_truth_energy": True,
        },
        "overall": scope(f_all, d_all),
        "by_design": {d: scope(f_all, [di]) for di, d in enumerate(val_designs)},
        "by_load_group": {}, "by_load_family": {},
    }
    groups = {}
    for fi, fid in enumerate(fields):
        g = field_meta[fid]["pattern_group_id"]
        groups.setdefault(g, []).append(fi)
    for g, idx in sorted(groups.items()):
        out["by_load_group"][g] = {
            "fields": [fields[i] for i in idx], "n_fields": len(idx),
            "n_graphs": len(idx) * D, "summary": scope(idx, d_all)}
    fams = {}
    for fi, fid in enumerate(fields):
        g = field_meta[fid]["family"]
        fams.setdefault(g, []).append(fi)
    for g, idx in sorted(fams.items()):
        out["by_load_family"][g] = {
            "fields": [fields[i] for i in idx], "n_fields": len(idx),
            "n_graphs": len(idx) * D, "summary": scope(idx, d_all)}
    return out


def flatten_summary_rows(summary, variant_id, seed):
    rows = []
    def add(scope_name, group, block):
        for task in ("disp", "force"):
            for c in block[task]["components"]:
                rows.append({
                    "variant_id": variant_id, "seed": int(seed), "scope": scope_name,
                    "group": group, "task": task, "component": c["component"],
                    "unit": c["unit"], "n_graphs": c["n_graphs"],
                    "inc_norm_mse": c["inc_norm_mse"],
                    "truth_change_norm_mse": c["truth_change_norm_mse"],
                    "inc_phys_mse": c["inc_phys_mse"],
                    "truth_change_phys_mse": c["truth_change_phys_mse"],
                    "pred_change_norm_mse": c["pred_change_norm_mse"],
                    "zero_increment_control_norm_mse": c["zero_increment_control_norm_mse"],
                    "ratio_inc_over_truth_energy": "" if c["ratio_inc_over_truth_energy"] is None
                    else c["ratio_inc_over_truth_energy"],
                    "amplitude_ratio_sqrt_A_over_B": "" if c["amplitude_ratio_sqrt_A_over_B"] is None
                    else c["amplitude_ratio_sqrt_A_over_B"],
                    "direction_cosine_A_B_E": "" if c["direction_cosine_A_B_E"] is None
                    else c["direction_cosine_A_B_E"],
                    "ratio_reason": c["ratio_reason"] or "",
                })
    add("overall", "ALL", summary["overall"])
    for d, block in summary["by_design"].items():
        add("design", d, block)
    for g, gb in summary["by_load_group"].items():
        add("load_group", g, gb["summary"])
    for g, gb in summary["by_load_family"].items():
        add("load_family", g, gb["summary"])
    return rows
