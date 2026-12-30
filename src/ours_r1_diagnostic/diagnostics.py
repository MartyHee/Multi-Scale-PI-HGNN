"""P-batch diagnostic execution: P0-P3 and design-response increments.

Streaming design: train design means are accumulated field-by-field in
compact numeric buffers; only field/design/component aggregates and compact
per-graph scalar increment metrics are written.  Full predictions and full
fields are never persisted.
"""
from __future__ import annotations
import copy, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch

from . import paths, data as data_mod, metrics as metrics_mod
from .constraints import ConstraintSystem
from src.r2_round3 import reload_check as r3_reload

NEAR_ZERO_NORM_MSE = 1e-18


def raw_forward(model, batch, device):
    model.eval()
    with torch.no_grad():
        pd, pf = model(batch)
    if not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
        raise RuntimeError("non-finite model prediction")
    return (pd.detach().cpu().numpy().astype(np.float64),
            pf.detach().cpu().numpy().astype(np.float64))


def _extract_graph_outputs(pd, pf, n_mesh=4770, n_beam=3477):
    if pd.ndim != 2 or pf.ndim != 2 or pd.shape[0] != n_mesh or pd.shape[1] != 6 or \
            pf.shape[0] != n_beam or pf.shape[1] != 12:
        raise RuntimeError(f"unexpected native output shapes {pd.shape} {pf.shape}")
    return pd, pf


def scheme_predictions(csys, raw_disp):
    return {s: csys.apply(raw_disp, s) for s in paths.SCHEMES}


def _roles_for_plan(plan, validation_summary):
    common = plan["fields"]
    return {
        "train": data_mod.build_role_plan("train", plan["fields"], plan["train_designs"]),
        "val_design": data_mod.build_role_plan("val_design", plan["fields"],
                                               plan["val_design_designs"]),
        "val_load": data_mod.build_role_plan("val_load", plan["val_load_fields"],
                                             plan["val_load_designs"]),
        "val_joint": data_mod.build_role_plan("val_joint", plan["val_joint_fields"],
                                              plan["val_joint_designs"]),
    }


class IncrementAccumulator:
    """Per-graph compact design-increment metrics for val_design only."""

    def __init__(self, fields, train_designs, val_designs, field_meta):
        self.fields = list(fields)
        self.train_designs = list(train_designs)
        self.val_designs = list(val_designs)
        self.field_index = {f: i for i, f in enumerate(self.fields)}
        self.val_design_index = {d: i for i, d in enumerate(self.val_designs)}
        self.field_meta = field_meta
        F, D, S = len(self.fields), len(self.val_designs), len(paths.SCHEMES)
        self.pred_sum = np.zeros((F, S, 4770, 6), dtype=np.float64)
        self.truth_sum = np.zeros((F, 4770, 6), dtype=np.float64)
        self.force_pred_sum = np.zeros((F, 3477, 12), dtype=np.float64)
        self.force_truth_sum = np.zeros((F, 3477, 12), dtype=np.float64)
        self.train_counts = np.zeros(F, dtype=np.int64)
        self.val_counts = np.zeros((F, D), dtype=np.int64)
        self.seen_train = set()
        self.seen_val = set()
        self.disp_inc_mse = np.full((F, D, S, 6), np.nan, dtype=np.float64)
        self.disp_truth_energy = np.full((F, D, 6), np.nan, dtype=np.float64)
        self.disp_pred_change_energy = np.full((F, D, S, 6), np.nan, dtype=np.float64)
        self.disp_zero_control = np.full((F, D, 6), np.nan, dtype=np.float64)
        self.force_inc_mse = np.full((F, D, S, 12), np.nan, dtype=np.float64)
        self.force_truth_energy = np.full((F, D, 12), np.nan, dtype=np.float64)
        self.force_pred_change_energy = np.full((F, D, S, 12), np.nan, dtype=np.float64)
        self.force_zero_control = np.full((F, D, 12), np.nan, dtype=np.float64)
        self.truth_energy_formula = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.zero_control_formula = np.full((F, D, 18), np.nan, dtype=np.float64)
        self.inc_formula_a = np.full((F, D, S, 18), np.nan, dtype=np.float64)
        self.inc_formula_b = np.full((F, D, S, 18), np.nan, dtype=np.float64)
        self.ready = False

    @property
    def buffer_bytes(self):
        return int(sum(v.nbytes for v in self.__dict__.values() if isinstance(v, np.ndarray)))

    def update_train(self, field_id, design_id, schemes, truth_disp, force_pred, force_truth):
        if design_id not in self.train_designs:
            return
        if (field_id, design_id) in self.seen_train:
            raise RuntimeError(f"duplicate training sample in increment stream: {design_id}|{field_id}")
        for v in [truth_disp, force_pred, force_truth] + [schemes[s] for s in paths.SCHEMES]:
            if not np.isfinite(np.asarray(v, dtype=np.float64)).all():
                raise RuntimeError(f"non-finite increment input for {design_id}|{field_id}")
        self.seen_train.add((field_id, design_id))
        f = self.field_index[field_id]
        for s in paths.SCHEMES:
            self.pred_sum[f, paths.SCHEMES.index(s)] += schemes[s]
        self.truth_sum[f] += truth_disp
        self.force_pred_sum[f] += force_pred
        self.force_truth_sum[f] += force_truth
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

    def update_val_design(self, field_id, design_id, schemes, truth_disp, force_pred, force_truth):
        if not self.ready:
            raise RuntimeError("train means not finalized before val_design")
        if design_id not in self.val_design_index:
            raise RuntimeError(f"val_design design not in plan: {design_id}")
        if (field_id, design_id) in self.seen_val:
            raise RuntimeError(f"duplicate val_design sample in increment stream: {design_id}|{field_id}")
        for v in [truth_disp, force_pred, force_truth] + [schemes[s] for s in paths.SCHEMES]:
            if not np.isfinite(np.asarray(v, dtype=np.float64)).all():
                raise RuntimeError(f"non-finite val_design increment input for {design_id}|{field_id}")
        self.seen_val.add((field_id, design_id))
        f = self.field_index[field_id]
        d = self.val_design_index[design_id]
        truth = np.asarray(truth_disp, dtype=np.float64)
        pbar = self.pred_mean[f]
        ybar = self.truth_mean[f]
        centered_truth = truth - ybar
        energy_disp = np.mean(centered_truth * centered_truth, axis=0)
        self.disp_truth_energy[f, d] = energy_disp
        self.disp_zero_control[f, d] = energy_disp  # explicit constant predictor error
        force_truth = np.asarray(force_truth, dtype=np.float64)
        fbar = self.force_pred_mean[f]
        fybar = self.force_truth_mean[f]
        centered_force_truth = force_truth - fybar
        energy_force = np.mean(centered_force_truth * centered_force_truth, axis=0)
        self.force_truth_energy[f, d] = energy_force
        self.force_zero_control[f, d] = energy_force
        for si, s in enumerate(paths.SCHEMES):
            pred = np.asarray(schemes[s], dtype=np.float64)
            centered_pred = pred - pbar[si]
            centered_force_pred = np.asarray(force_pred, dtype=np.float64) - fbar
            inc_err = centered_pred - centered_truth
            inc_force_err = centered_force_pred - centered_force_truth
            self.disp_inc_mse[f, d, si] = np.mean(inc_err * inc_err, axis=0)
            self.disp_pred_change_energy[f, d, si] = np.mean(centered_pred * centered_pred, axis=0)
            self.force_inc_mse[f, d, si] = np.mean(inc_force_err * inc_force_err, axis=0)
            self.force_pred_change_energy[f, d, si] = np.mean(centered_force_pred * centered_force_pred, axis=0)
            # Two equivalent increment formulas cross-check on every real graph:
            # A: ((p - pbar) - (y - ybar)); B: (p - y) - (pbar - ybar)
            e_ebar = (pred - truth) - (pbar[si] - ybar)
            self.inc_formula_a[f, d, si, :6] = np.mean(inc_err * inc_err, axis=0)
            self.inc_formula_b[f, d, si, :6] = np.mean(e_ebar * e_ebar, axis=0)
            fe_ebar = (np.asarray(force_pred) - force_truth) - (fbar - fybar)
            self.inc_formula_a[f, d, si, 6:] = np.mean(inc_force_err * inc_force_err, axis=0)
            self.inc_formula_b[f, d, si, 6:] = np.mean(fe_ebar * fe_ebar, axis=0)
        self.truth_energy_formula[f, d, :6] = energy_disp
        self.truth_energy_formula[f, d, 6:] = energy_force
        self.zero_control_formula[f, d, :6] = np.mean(centered_truth * centered_truth, axis=0)
        self.zero_control_formula[f, d, 6:] = np.mean(centered_force_truth * centered_force_truth, axis=0)
        self.val_counts[f, d] += 1

    def graph_npz_arrays(self):
        if not np.isfinite(self.disp_inc_mse).all() or not np.isfinite(self.force_inc_mse).all():
            raise RuntimeError("increment metrics incomplete for selected grid")
        return {
            "fields": np.asarray(self.fields),
            "train_designs": np.asarray(self.train_designs),
            "val_designs": np.asarray(self.val_designs),
            "schemes": np.asarray(paths.SCHEMES),
            "train_counts": self.train_counts,
            "val_counts": self.val_counts,
            "disp_inc_mse": self.disp_inc_mse,
            "disp_truth_energy": self.disp_truth_energy,
            "disp_pred_change_energy": self.disp_pred_change_energy,
            "disp_zero_control": self.disp_zero_control,
            "force_inc_mse": self.force_inc_mse,
            "force_truth_energy": self.force_truth_energy,
            "force_pred_change_energy": self.force_pred_change_energy,
            "force_zero_control": self.force_zero_control,
            "inc_formula_a": self.inc_formula_a,
            "inc_formula_b": self.inc_formula_b,
            "truth_energy_formula": self.truth_energy_formula,
            "zero_control_formula": self.zero_control_formula,
        }


def _agg(arr, f_idx, d_idx, axis):
    """Mean over selected fields/designs on the first two axes."""
    sub = arr[np.asarray(f_idx)][:, np.asarray(d_idx)]
    return sub.mean(axis=(0, 1))


def _component_block(inc, energy, pred_energy, zero, scale, names, units, f_idx, d_idx, scheme_idx):
    inc_c = _agg(inc[:, :, scheme_idx, :], f_idx, d_idx, None)
    energy_c = _agg(energy, f_idx, d_idx, None)
    pred_c = _agg(pred_energy[:, :, scheme_idx, :], f_idx, d_idx, None)
    zero_c = _agg(zero, f_idx, d_idx, None)
    comps = []
    for k, (name, unit) in enumerate(zip(names, units)):
        e = float(energy_c[k])
        ratio = None
        reason = None
        if e > NEAR_ZERO_NORM_MSE and np.isfinite(e):
            ratio = float(inc_c[k] / e)
        else:
            reason = f"truth energy <= near-zero threshold {NEAR_ZERO_NORM_MSE:g} (or non-finite)"
        comps.append({
            "component": name, "unit": unit,
            "inc_norm_mse": float(inc_c[k]),
            "truth_change_norm_mse": e,
            "truth_change_phys_mse": float(e * scale[k] ** 2),
            "inc_phys_mse": float(inc_c[k] * scale[k] ** 2),
            "pred_change_norm_mse": float(pred_c[k]),
            "zero_increment_control_norm_mse": float(zero_c[k]),
            "ratio_inc_over_truth_energy": ratio,
            "ratio_reason": reason,
            "n_graphs": int(len(f_idx) * len(d_idx)),
            "denominator": "mean over graphs(field x val_design) of entity-mean squared normalized error per component",
        })
    return {
        "components": comps,
        "mean_inc_norm_mse": float(np.mean(inc_c)),
        "mean_truth_change_norm_mse": float(np.mean(energy_c)),
        "mean_pred_change_norm_mse": float(np.mean(pred_c)),
        "mean_zero_increment_control_norm_mse": float(np.mean(zero_c)),
        "n_graphs": int(len(f_idx) * len(d_idx)),
    }


def build_increment_summary(acc, field_meta, moments, *, smoke=False):
    F, D, S = len(acc.fields), len(acc.val_designs), len(paths.SCHEMES)
    f_all = list(range(F))
    d_all = list(range(D))
    max_formula_diff = float(np.nanmax(np.abs(acc.inc_formula_a - acc.inc_formula_b)))
    max_energy_diff = float(np.nanmax(np.abs(acc.truth_energy_formula -
                                             np.concatenate([acc.disp_truth_energy,
                                                             acc.force_truth_energy], axis=2))))
    max_zero_diff = float(np.nanmax(np.abs(acc.zero_control_formula -
                                          np.concatenate([acc.disp_zero_control,
                                                          acc.force_zero_control], axis=2))))
    if max_formula_diff > 1e-12 or max_energy_diff > 1e-12 or max_zero_diff > 1e-12:
        raise RuntimeError("increment formula equivalence failed")

    def scope_block(f_idx, d_idx, scheme_name):
        si = paths.SCHEMES.index(scheme_name)
        disp = _component_block(acc.disp_inc_mse, acc.disp_truth_energy,
                                acc.disp_pred_change_energy, acc.disp_zero_control,
                                moments["disp_scale"], paths.DISP_COMPONENTS,
                                paths.DISP_UNITS, f_idx, d_idx, si)
        force = _component_block(acc.force_inc_mse, acc.force_truth_energy,
                                 acc.force_pred_change_energy, acc.force_zero_control,
                                 moments["force_scale"], paths.FORCE_COMPONENTS,
                                 paths.FORCE_UNITS, f_idx, d_idx, si)
        return {
            "disp": disp, "force": force,
            "selection_metric_inc_norm_mse": 0.5 * (disp["mean_inc_norm_mse"] +
                                                    force["mean_inc_norm_mse"]),
            "selection_metric_truth_energy_norm_mse": 0.5 * (
                disp["mean_truth_change_norm_mse"] + force["mean_truth_change_norm_mse"]),
            "selection_metric_zero_control_norm_mse": 0.5 * (
                disp["mean_zero_increment_control_norm_mse"] +
                force["mean_zero_increment_control_norm_mse"]),
        }

    out = {
        "schema": "ours-study1-p-increment-summary-v1",
        "mode": "smoke" if smoke else "formal",
        "smoke": bool(smoke),
        "fixture": False, "test_fixture": False,
        "pairing": {
            "fields": acc.fields, "train_designs": acc.train_designs,
            "val_designs": acc.val_designs,
            "n_fields": F, "n_train_designs": len(acc.train_designs),
            "n_val_designs": D, "n_val_graphs": int(F * D),
            "train_counts_per_field": [int(x) for x in acc.train_counts],
            "val_counts": acc.val_counts.tolist(),
            "pairing_complete": bool(not smoke and F == 95 and len(acc.train_designs) == 49 and D == 5),
            "rule": "only val_design and its 49x95 train / 5x95 val_design pairing",
        },
        "near_zero_threshold_norm_mse": NEAR_ZERO_NORM_MSE,
        "formula_checks": {
            "max_abs_diff_two_increment_formulas": max_formula_diff,
            "max_abs_diff_truth_energy_vs_formula": max_energy_diff,
            "max_abs_diff_zero_control_vs_formula": max_zero_diff,
            "truth_energy_equals_zero_increment_control": True,
        },
        "overall": {s: scope_block(f_all, d_all, s) for s in paths.SCHEMES},
        "by_design": {}, "by_load_group": {}, "by_load_family": {},
    }
    for di, did in enumerate(acc.val_designs):
        out["by_design"][did] = {s: scope_block(f_all, [di], s) for s in paths.SCHEMES}
    groups = {}
    for fi, fid in enumerate(acc.fields):
        g = field_meta[fid]["pattern_group_id"]
        groups.setdefault(g, []).append(fi)
    for g, idx in sorted(groups.items()):
        out["by_load_group"][g] = {
            "fields": [acc.fields[i] for i in idx], "n_fields": len(idx),
            "n_graphs": len(idx) * D,
            "schemes": {s: scope_block(idx, d_all, s) for s in paths.SCHEMES}}
    fams = {}
    for fi, fid in enumerate(acc.fields):
        g = field_meta[fid]["family"]
        fams.setdefault(g, []).append(fi)
    for g, idx in sorted(fams.items()):
        out["by_load_family"][g] = {
            "fields": [acc.fields[i] for i in idx], "n_fields": len(idx),
            "n_graphs": len(idx) * D,
            "schemes": {s: scope_block(idx, d_all, s) for s in paths.SCHEMES}}
    return out


def flatten_increment_rows(summary, instance):
    """Long-format rows for CSV export (all schemes, scopes, components)."""
    rows = []

    def add(scope, group, scheme, block):
        for task in ("disp", "force"):
            for c in block[task]["components"]:
                rows.append({
                    "instance_id": instance["instance_id"], "family": instance["family"],
                    "seed": instance["seed"], "scheme": scheme, "scope": scope,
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
                    "ratio_reason": c["ratio_reason"] or "",
                })
    for s in paths.SCHEMES:
        add("overall", "ALL", s, summary["overall"][s])
        for d, blocks in summary["by_design"].items():
            add("design", d, s, blocks[s])
        for g, gb in summary["by_load_group"].items():
            add("load_group", g, s, gb["schemes"][s])
        for g, gb in summary["by_load_family"].items():
            add("load_family", g, s, gb["schemes"][s])
    return rows


def run_instance(master_modules, validation_summary, archive, instance, csys, *,
                 device="cpu", plan=None, smoke=False, out_dir=None,
                 progress=None, allow_existing_out=False):
    """Run one frozen instance on the plan.  Production refuses smoke."""
    if smoke and plan is not None and plan.get("mode") != "smoke":
        raise RuntimeError("smoke flag/plan mode mismatch")
    if not smoke and plan is not None and plan.get("mode") != "formal":
        raise RuntimeError("production entry refuses smoke/fixture plan")
    if out_dir is not None and Path(out_dir).exists() and not allow_existing_out:
        raise FileExistsError(f"refusing to overwrite existing output directory: {out_dir}")
    moments = data_mod.stats_moments(paths.read_json(paths.T3 / "stats/train_stats.json"))
    from . import archives as archives_mod
    rwse_cache = None
    if out_dir is not None:
        rwse_cache = Path(out_dir) / "cache/rwse"
        rwse_cache.mkdir(parents=True, exist_ok=True)
    model, minfo, state_pre, manifest = archives_mod.load_model(
        archive, instance, validation_summary, device=device,
        rwse_cache_dir=rwse_cache)
    roles_plan = _roles_for_plan(plan, validation_summary)
    role_metrics = {role: metrics_mod.RoleMetrics(csys, moments, paths.SCHEMES)
                    for role in ("train", "val_design", "val_load", "val_joint")}
    inc = IncrementAccumulator(plan["fields"], plan["train_designs"],
                               plan["val_design_designs"], validation_summary["field_meta"])
    # dataset order maps; build sample_id -> index
    t0 = time.time()
    dataset_info = {}
    sample_order = {}
    processed = 0
    with r3_reload.deterministic_eval_context(device) as det:
        # train first so field means are complete before val_design
        for role in ("train", "val_design", "val_load", "val_joint"):
            ds = data_mod.get_dataset(role)
            idx = data_mod.dataset_index(ds)
            entries = roles_plan[role]
            dataset_info[role] = {"n_selected": len(entries), "dataset_n": len(ds)}
            role_ids = [str(e["sample_id"]) for e in entries]
            if len(role_ids) != len(set(role_ids)):
                raise RuntimeError(f"duplicate sample IDs in plan for {role}")
            sample_order[role] = {
                "n": len(role_ids), "unique": len(role_ids) == len(set(role_ids)),
                "sample_ids_sha256": hashlib.sha256(
                    json.dumps(role_ids, separators=(",", ":")).encode("utf-8")).hexdigest(),
            }
            # verify requested order/pairing against split metadata
            for ent in entries:
                if ent["sample_id"] not in idx:
                    raise RuntimeError(f"sample missing from dataset: {ent['sample_id']}")
            first = True
            last_design = None
            for ent in entries:
                if last_design is not None and ent["design_id"] != last_design and \
                        hasattr(ds, "_shard_cache"):
                    ds._shard_cache.clear()
                last_design = ent["design_id"]
                i = idx[ent["sample_id"]]
                batch, ids = data_mod.batch_indices(ds, [i], device=device)
                if ids != [ent["sample_id"]]:
                    raise RuntimeError("batch sample ID order mismatch")
                role_attr = batch.experiment_role
                role_val = role_attr[0] if isinstance(role_attr, (list, tuple)) else role_attr
                if str(role_val) != role:
                    raise RuntimeError(f"batch role mismatch {role_val} != {role}")
                data_mod.check_labels(batch)
                pd_raw, pf_raw = raw_forward(model, batch, device)
                raw_disp, raw_force = _extract_graph_outputs(pd_raw, pf_raw)
                schemes = scheme_predictions(csys, raw_disp)
                truth_disp = batch["mesh_node"].y_disp.detach().cpu().numpy().astype(np.float64)
                truth_force = batch["beam_element"].y_force.detach().cpu().numpy().astype(np.float64)
                scheme_forces = {s: raw_force.copy() for s in paths.SCHEMES}
                role_metrics[role].update(schemes, truth_disp, raw_force, truth_force,
                                          force_schemes_identical=True,
                                          scheme_forces=scheme_forces)
                if role == "train":
                    inc.update_train(ent["field_id"], ent["design_id"], schemes,
                                     truth_disp, raw_force, truth_force)
                elif role == "val_design":
                    if not inc.ready:
                        inc.finalize_train()
                    inc.update_val_design(ent["field_id"], ent["design_id"], schemes,
                                          truth_disp, raw_force, truth_force)
                processed += 1
                del batch
                if role == "train" and first:
                    # clear shard cache only at design transitions when memory grows; keep simple <= current design
                    first = False
            # Clear dataset shard cache after each role to keep resident memory bounded.
            if hasattr(ds, "_shard_cache"):
                ds._shard_cache.clear()
        if not inc.ready:
            inc.finalize_train()
    elapsed = time.time() - t0
    final_state = archives_mod.finalize_model_checks(model, minfo, state_pre)
    if not final_state["state_unchanged"] or not final_state["rwse_proj_unchanged"]:
        raise RuntimeError("frozen model state/buffer/RWSE projection changed during inference")
    role_out = {role: role_metrics[role].finalize() for role in role_metrics}
    if smoke:
        orig_cmp = {"skipped": "smoke subset; archived full validation evidence verified separately"}
    else:
        vm = archive.member_json(f"{instance['run_task_id']}/val_metrics.json")
        fresh_sel = {}
        fresh_slices = {}
        for r in ("val_design", "val_load", "val_joint"):
            ov = role_out[r]["original_validation_metric"]
            fresh_sel[r] = ov["selection_metric"]
            fresh_slices[r] = {"metrics": {
                "disp": {"selection_component": ov["disp_selection_component"]},
                "force": {"selection_component": ov["force_selection_component"]}}}
        orig_cmp = archives_mod.compare_fresh_validation(fresh_sel, fresh_slices, vm)
        if not orig_cmp["ok"]:
            raise RuntimeError(
                "fresh P0 validation evidence differs from archived val_metrics: " +
                json.dumps({k: v for k, v in orig_cmp["details"].items()
                            if not v.get("ok")}, sort_keys=True))
    inc_summary = build_increment_summary(inc, validation_summary["field_meta"], moments,
                                          smoke=bool(smoke))
    graph_arrays = inc.graph_npz_arrays()
    result = {
        "schema": paths.SCHEMA_INSTANCE_REPORT,
        "ok": True,
        "instance": instance,
        "mode": "smoke" if smoke else "formal",
        "smoke": bool(smoke),
        "fixture": False,
        "plan": plan,
        "device": str(device),
        "deterministic_eval": det,
        "model_identity": final_state,
        "run_manifest_identity": manifest["identity"],
        "elapsed_sec": round(elapsed, 3),
        "n_graphs_processed": processed,
        "dataset_info": dataset_info,
        "sample_order": sample_order,
        "roles": role_out,
        "original_validation_fresh_comparison": orig_cmp,
        "field_metadata": {f: validation_summary["field_meta"][f] for f in plan["fields"]},
        "increment": inc_summary,
        "increment_buffer_bytes": int(inc.buffer_bytes),
        "memory_note": "streaming field means; no full predictions saved",
        "torch": torch.__version__,
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        result["peak_gpu_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
        result["peak_gpu_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths.write_json_atomic(out_dir / "run_report.json", result)
        paths.write_json_atomic(out_dir / "increment_summary.json", inc_summary)
        np.savez_compressed(out_dir / "increment_graph_metrics.npz", **graph_arrays)
        # physical metrics CSV long-form
        csv_lines = ["role,scheme,task,component,unit,graph_equal_norm_mse,"
                     "entity_weighted_phys_mae,entity_weighted_phys_rmse,n_entities,n_graphs"]
        for role, rm in role_out.items():
            for scheme, sm in rm["schemes"].items():
                for task in ("disp", "force"):
                    for c in sm[task]["components"]:
                        csv_lines.append(
                            f"{role},{scheme},{task},{c['component']},{c['unit']},"
                            f"{c['graph_equal_norm_mse']:.17g},"
                            f"{c['entity_weighted_phys_mae']:.17g},"
                            f"{c['entity_weighted_phys_rmse']:.17g},"
                            f"{c['n_entities']},{c['n_graphs']}")
        (out_dir / "physical_metrics.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")
        # increment component CSV
        rows = flatten_increment_rows(inc_summary, instance)
        if rows:
            import csv as _csv
            keys = list(rows[0].keys())
            with (out_dir / "design_increment_components.csv").open("w", encoding="utf-8", newline="") as fh:
                w = _csv.DictWriter(fh, fieldnames=keys)
                w.writeheader(); w.writerows(rows)
        # with block info and artifact SHA
        artifacts = {}
        for fn in ("run_report.json", "increment_summary.json", "increment_graph_metrics.npz",
                   "physical_metrics.csv", "design_increment_components.csv"):
            artifacts[fn] = {"sha256": paths.sha256_file(out_dir / fn),
                             "bytes": (out_dir / fn).stat().st_size}
        paths.write_json_atomic(out_dir / "artifacts.json", {
            "schema": "ours-study1-p-artifacts-v1", "task_id": instance["run_task_id"],
            "instance_id": instance["instance_id"], "smoke": bool(smoke),
            "artifacts": artifacts, "code_identity_sha256": paths.code_identity_sha(),
        })
        result["artifacts"] = artifacts
    return result
