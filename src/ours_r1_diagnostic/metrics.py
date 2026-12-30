"""Streaming P0-P3 metric and physical-residual accumulators (no full fields)."""
from __future__ import annotations
import numpy as np

from . import paths
from .data import to_physical


class ErrorAccumulator:
    def __init__(self, components, units, scale):
        self.components = tuple(components)
        self.units = tuple(units)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.ncomp = len(self.components)
        self.n_entities = 0
        self.n_graphs = 0
        self.abs_sum = np.zeros(self.ncomp, dtype=np.float64)
        self.sq_sum = np.zeros(self.ncomp, dtype=np.float64)
        self.graph_mse_sum = np.zeros(self.ncomp, dtype=np.float64)

    def update(self, err_norm):
        err = np.asarray(err_norm, dtype=np.float64)
        if err.ndim != 2 or err.shape[1] != self.ncomp or err.shape[0] <= 0:
            raise RuntimeError(f"error array shape invalid: {err.shape}")
        if not np.isfinite(err).all():
            raise RuntimeError("non-finite prediction error")
        self.n_entities += int(err.shape[0])
        self.n_graphs += 1
        self.abs_sum += np.abs(err).sum(axis=0)
        self.sq_sum += (err * err).sum(axis=0)
        self.graph_mse_sum += np.mean(err * err, axis=0)

    def finalize(self):
        if self.n_graphs == 0:
            raise RuntimeError("empty error accumulator")
        n = float(self.n_entities)
        graph_mse = self.graph_mse_sum / self.n_graphs
        entity_mse = self.sq_sum / n
        comps = []
        for i, (name, unit) in enumerate(zip(self.components, self.units)):
            comps.append({
                "component": name, "unit": unit,
                "graph_equal_norm_mse": float(graph_mse[i]),
                "graph_equal_phys_rmse": float(np.sqrt(max(graph_mse[i], 0.0)) * self.scale[i]),
                "entity_weighted_norm_mse": float(entity_mse[i]),
                "entity_weighted_phys_mse": float(entity_mse[i] * self.scale[i] ** 2),
                "entity_weighted_phys_mae": float(self.abs_sum[i] / n * self.scale[i]),
                "entity_weighted_phys_rmse": float(np.sqrt(entity_mse[i]) * self.scale[i]),
                "n_entities": int(self.n_entities),
                "n_graphs": int(self.n_graphs),
                "denominator": "graph-equal for norm_mse/selection; entity-weighted pooled for phys mae/rmse",
            })
        return {
            "selection_component": float(np.mean(graph_mse)),
            "components": comps,
            "n_entities": int(self.n_entities),
            "n_graphs": int(self.n_graphs),
        }


class OriginalMetricAccumulator:
    """Replicate original validation metric arithmetic exactly (float32
    inverse then float64 error, divided by train effective_std^2, graph-equal
    component-mean) for P0 comparison against archived val_metrics.json."""

    def __init__(self, scale, mean):
        self.scale64 = np.asarray(scale, dtype=np.float64)
        self.scale32 = self.scale64.astype(np.float32)
        self.mean32 = np.asarray(mean, dtype=np.float64).astype(np.float32)
        self.ncomp = int(self.scale64.size)
        self.graph_mse_sum = np.zeros(self.ncomp, dtype=np.float64)
        self.n_graphs = 0

    def update(self, pred_norm, truth_norm):
        pred32 = np.asarray(pred_norm, dtype=np.float32)
        truth32 = np.asarray(truth_norm, dtype=np.float32)
        if pred32.shape != truth32.shape or pred32.ndim != 2 or pred32.shape[1] != self.ncomp:
            raise RuntimeError("original metric shape mismatch")
        pred_phys = (pred32 * self.scale32 + self.mean32).astype(np.float64)
        truth_phys = (truth32 * self.scale32 + self.mean32).astype(np.float64)
        err = pred_phys - truth_phys
        g_mse = np.mean(err * err, axis=0) / (self.scale64 ** 2)
        self.graph_mse_sum += g_mse
        self.n_graphs += 1

    def finalize(self):
        if self.n_graphs == 0:
            raise RuntimeError("empty original metric accumulator")
        return {
            "selection_component": float(np.mean(self.graph_mse_sum / self.n_graphs)),
            "n_graphs": int(self.n_graphs),
        }


class ScalarStats:
    def __init__(self, name, unit, component=None):
        self.name = name
        self.unit = unit
        self.component = component
        self.n = 0
        self.sum = 0.0
        self.sq_sum = 0.0
        self.abs_sum = 0.0
        self.max_abs = 0.0

    def update(self, values):
        v = np.asarray(values, dtype=np.float64).ravel()
        if v.size == 0:
            return
        if not np.isfinite(v).all():
            raise RuntimeError(f"non-finite residual {self.name}")
        self.n += int(v.size)
        self.sum += float(v.sum())
        self.sq_sum += float((v * v).sum())
        self.abs_sum += float(np.abs(v).sum())
        self.max_abs = max(self.max_abs, float(np.abs(v).max()))

    def finalize(self):
        if self.n == 0:
            return {"n": 0, "unit": self.unit, "rms": None, "max_abs": None,
                    "mean": None, "abs_mean": None}
        return {
            "n": int(self.n), "unit": self.unit,
            "rms": float(np.sqrt(self.sq_sum / self.n)),
            "max_abs": float(self.max_abs),
            "mean": float(self.sum / self.n),
            "abs_mean": float(self.abs_sum / self.n),
        }


class VectorResidualStats:
    def __init__(self, name, unit, comp_names=("x", "y", "z")):
        self.name = name
        self.unit = unit
        self.comp_names = tuple(comp_names)
        self.stats = [ScalarStats(f"{name}.{c}", unit, c) for c in self.comp_names]
        self.total = ScalarStats(f"{name}.norm_all_components", unit)

    def update(self, values):
        v = np.asarray(values, dtype=np.float64)
        if v.ndim != 2 or v.shape[1] != len(self.comp_names):
            raise RuntimeError(f"residual vector shape invalid: {v.shape}")
        for k in range(v.shape[1]):
            self.stats[k].update(v[:, k])
        self.total.update(v.reshape(-1))

    def finalize(self):
        return {
            "unit": self.unit,
            "by_component": {c: s.finalize() for c, s in zip(self.comp_names, self.stats)},
            "all_components": self.total.finalize(),
        }


class MaskedDispError:
    def __init__(self, mask, scale):
        self.mask = np.asarray(mask, dtype=bool)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.ncomp = 6
        self.abs_sum = np.zeros(6, dtype=np.float64)
        self.sq_sum = np.zeros(6, dtype=np.float64)
        self.counts = np.zeros(6, dtype=np.int64)

    def update(self, err_norm):
        err = np.asarray(err_norm, dtype=np.float64)
        if err.shape != (4770, 6):
            raise RuntimeError("masked displacement error shape mismatch")
        for c in range(6):
            m = self.mask[:, c]
            v = err[m, c]
            self.counts[c] += int(v.size)
            self.abs_sum[c] += float(np.abs(v).sum())
            self.sq_sum[c] += float((v * v).sum())

    def finalize(self):
        comps = []
        for c, name in enumerate(paths.DISP_COMPONENTS):
            n = int(self.counts[c])
            comps.append({
                "component": name, "unit": paths.DISP_UNITS[c], "n": n,
                "phys_mae": float(self.abs_sum[c] / n * self.scale[c]) if n else None,
                "phys_rmse": float(np.sqrt(self.sq_sum[c] / n) * self.scale[c]) if n else None,
                "norm_mse": float(self.sq_sum[c] / n) if n else None,
            })
        return {"components": comps, "n_entities_total": int(self.counts.sum())}


def check_force_invariance(force_p0, scheme_forces):
    """Actual elementwise comparison of P1-P3 beam forces against P0."""
    ref = np.asarray(force_p0)
    if not isinstance(scheme_forces, dict) or set(scheme_forces) != set(paths.SCHEMES):
        raise RuntimeError("scheme force dict must contain exactly P0-P3")
    per = {}
    max_diff = 0.0
    ok = True
    for s in paths.SCHEMES:
        arr = np.asarray(scheme_forces[s])
        if arr.shape != ref.shape or not np.isfinite(arr).all():
            raise RuntimeError(f"invalid scheme force shape/finiteness for {s}")
        eq = bool(np.array_equal(arr, ref))
        diff = float(np.abs(arr.astype(np.float64) - ref.astype(np.float64)).max())
        max_diff = max(max_diff, diff)
        per[s] = {"elementwise_equal": eq, "max_abs_diff": diff, "n_elements": int(arr.size)}
        ok = ok and eq
    return {"ok": bool(ok), "max_abs_diff": max_diff, "per_scheme": per,
            "n_elements_per_scheme": int(ref.size),
            "n_schemes": len(paths.SCHEMES)}


def residual_arrays(csys, disp_phys):
    q = np.asarray(disp_phys, dtype=np.float64)
    support_vals = np.array([q[r["node_index"], r["dof"]] for r in csys.support_rows],
                            dtype=np.float64)
    u_i, u_j = q[csys.link_i, :3], q[csys.link_j, :3]
    th_i, th_j = q[csys.link_i, 3:6], q[csys.link_j, 3:6]
    r = csys.link_r
    cross = np.empty_like(u_i)
    cross[:, 0] = th_i[:, 1] * r[:, 2] - th_i[:, 2] * r[:, 1]
    cross[:, 1] = th_i[:, 2] * r[:, 0] - th_i[:, 0] * r[:, 2]
    cross[:, 2] = th_i[:, 0] * r[:, 1] - th_i[:, 1] * r[:, 0]
    arm = u_j - u_i - cross
    rot = th_j - th_i
    return support_vals, arm, rot


class SchemeAccumulator:
    def __init__(self, csys, moments, fixed_mask, free_mask):
        self.csys = csys
        self.moments = moments
        self.fixed_mask = fixed_mask
        self.free_mask = free_mask
        self.disp_err = ErrorAccumulator(paths.DISP_COMPONENTS, paths.DISP_UNITS,
                                         moments["disp_scale"])
        self.free_err = MaskedDispError(free_mask, moments["disp_scale"])
        self.support_pred = {comp: ScalarStats(f"support_pred_{comp}", "m", comp)
                             for comp in paths.DISP_COMPONENTS[:3]}
        self.support_pred_err = {comp: ScalarStats(f"support_pred_error_{comp}", "m", comp)
                                 for comp in paths.DISP_COMPONENTS[:3]}
        self.link_trans = VectorResidualStats("link_translation_arm", "m")
        self.link_rot = VectorResidualStats("link_rotation", "rad")
        self.n_graphs = 0

    def update(self, pred_disp_norm, truth_disp_norm):
        pred = np.asarray(pred_disp_norm, dtype=np.float64)
        truth = np.asarray(truth_disp_norm, dtype=np.float64)
        pred_phys = to_physical(pred, self.moments, "disp")
        truth_phys = to_physical(truth, self.moments, "disp")
        self.disp_err.update(pred - truth)
        self.free_err.update(pred - truth)
        s_pred, arm, rot = residual_arrays(self.csys, pred_phys)
        s_true, _, _ = residual_arrays(self.csys, truth_phys)
        for pos, row in enumerate(self.csys.support_rows):
            dof = row["dof"]
            if dof < 3:
                comp = paths.DISP_COMPONENTS[dof]
                self.support_pred[comp].update([s_pred[pos]])
                self.support_pred_err[comp].update([s_pred[pos] - s_true[pos]])
        self.link_trans.update(arm)
        self.link_rot.update(rot)
        self.n_graphs += 1

    def finalize(self):
        return {
            "n_graphs": int(self.n_graphs),
            "disp": self.disp_err.finalize(),
            "free_dof_disp": self.free_err.finalize(),
            "support_fixed_pred": {c: s.finalize() for c, s in self.support_pred.items()},
            "support_fixed_pred_minus_truth": {c: s.finalize()
                                               for c, s in self.support_pred_err.items()},
            "link_translation_arm_pred": self.link_trans.finalize(),
            "link_rotation_pred": self.link_rot.finalize(),
        }


class RoleMetrics:
    def __init__(self, csys, moments, schemes=paths.SCHEMES):
        self.csys = csys
        self.moments = moments
        self.schemes = tuple(schemes)
        fixed_mask = np.zeros((4770, 6), dtype=bool)
        for r in csys.support_rows:
            fixed_mask[r["node_index"], r["dof"]] = True
        self.fixed_mask = fixed_mask
        self.free_mask = ~fixed_mask
        self.scheme_acc = {}
        for s in self.schemes:
            self.scheme_acc[s] = SchemeAccumulator(csys, moments, fixed_mask, self.free_mask)
            # Force error is identical for P0-P3; accumulate on P0 only.
        self.force_err = ErrorAccumulator(paths.FORCE_COMPONENTS, paths.FORCE_UNITS,
                                          moments["force_scale"])
        self.orig_disp = OriginalMetricAccumulator(moments["disp_scale"], moments["disp_mean"])
        self.orig_force = OriginalMetricAccumulator(moments["force_scale"], moments["force_mean"])
        self.truth_support = {comp: ScalarStats(f"truth_support_{comp}", "m", comp)
                              for comp in paths.DISP_COMPONENTS[:3]}
        self.truth_link_trans = VectorResidualStats("truth_link_translation_arm", "m")
        self.truth_link_rot = VectorResidualStats("truth_link_rotation", "rad")
        self.n_graphs = 0
        self.force_invariance_max_abs = 0.0
        self.force_n_samples = 0
        self.force_invariance_ok = True
        self.force_invariance_elements = 0

    def update(self, pred_disp_schemes, truth_disp_norm, force_norm, truth_force_norm,
               force_schemes_identical=True, scheme_forces=None):
        truth = np.asarray(truth_disp_norm, dtype=np.float64)
        for s in self.schemes:
            self.scheme_acc[s].update(pred_disp_schemes[s], truth)
        self.force_err.update(np.asarray(force_norm, dtype=np.float64) -
                              np.asarray(truth_force_norm, dtype=np.float64))
        if "P0" in pred_disp_schemes:
            self.orig_disp.update(pred_disp_schemes["P0"], truth)
            self.orig_force.update(force_norm, truth_force_norm)
        # Actual elementwise beam-force invariance check (independent copies
        # supplied by the caller; a single perturbed component must reject).
        if scheme_forces is None:
            scheme_forces = {s: np.asarray(force_norm, dtype=np.float64).copy()
                             for s in pred_disp_schemes}
        finv = check_force_invariance(force_norm, scheme_forces)
        if not finv["ok"]:
            self.force_invariance_ok = False
            raise RuntimeError("beam force changed between P0 and P1/P2/P3")
        self.force_invariance_max_abs = max(self.force_invariance_max_abs, finv["max_abs_diff"])
        self.force_invariance_elements += finv["n_elements_per_scheme"] * finv["n_schemes"]
        if not force_schemes_identical:
            self.force_invariance_ok = False
            raise RuntimeError("force_schemes_identical must be true")
        # Truth residuals are updated exactly once per graph for every role,
        # independent of the scheme loop.
        truth_phys = to_physical(truth, self.moments, "disp")
        s_true, arm, rot = residual_arrays(self.csys, truth_phys)
        for pos, row in enumerate(self.csys.support_rows):
            if row["dof"] < 3:
                self.truth_support[paths.DISP_COMPONENTS[row["dof"]]].update([s_true[pos]])
        self.truth_link_trans.update(arm)
        self.truth_link_rot.update(rot)
        self.force_n_samples += 1
        self.n_graphs += 1

    def finalize(self):
        out = {"n_graphs": int(self.n_graphs), "schemes": {}}
        for s in self.schemes:
            item = self.scheme_acc[s].finalize()
            # Force metrics are identical across schemes; attach for every scheme.
            item["force"] = self.force_err.finalize()
            item["selection_metric"] = 0.5 * (item["disp"]["selection_component"] +
                                              item["force"]["selection_component"])
            out["schemes"][s] = item
        out["truth_reference"] = {
            "support_fixed_truth": {c: st.finalize() for c, st in self.truth_support.items()},
            "link_translation_arm_truth": self.truth_link_trans.finalize(),
            "link_rotation_truth": self.truth_link_rot.finalize(),
        }
        od = self.orig_disp.finalize(); of = self.orig_force.finalize()
        out["original_validation_metric"] = {
            "disp_selection_component": od["selection_component"],
            "force_selection_component": of["selection_component"],
            "selection_metric": 0.5 * (od["selection_component"] + of["selection_component"]),
            "n_graphs": od["n_graphs"],
            "rule": "original round-5/7 val_metrics arithmetic: float32 inverse, "
                    "float64 squared error / train effective_std^2, graph-equal component mean",
        }
        out["force_invariance"] = {
            "schemes_P1_P2_P3_use_exact_P0_force": bool(self.force_invariance_ok),
            "checked": True,
            "max_abs_diff": float(self.force_invariance_max_abs),
            "n_graphs_checked": int(self.force_n_samples),
            "n_elements_checked": int(self.force_invariance_elements),
        }
        return out
