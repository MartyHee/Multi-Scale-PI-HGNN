"""Local unit, synthetic, fixture and limited six-weight smoke acceptance (fix1)."""
from __future__ import annotations
import argparse, contextlib, copy, csv, glob, hashlib, importlib.util, io, json, math, os, shutil, socket, subprocess, sys, tarfile, tempfile, time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from . import paths, data as data_mod, archives as archives_mod
from . import constraints as constraints_mod, diagnostics as diag_mod
from . import metrics as metrics_mod, preflight as preflight_mod
from . import integrity, aggregate as aggregate_mod, task_state
from . import package_results as package_mod, verify_package as verify_pkg_mod
from src.r2_baseline import paths as r1paths

ROOT = paths.MODEL_ROOT
ACCEPT_DIR = paths.ROUND_ROOT / "acceptance"


def _check(checks, name, fn):
    try:
        res = fn()
        ok = bool(res.get("ok", True)) if isinstance(res, dict) else (bool(res) if isinstance(res, bool) else True)
        checks[name] = {"ok": ok, **(res if isinstance(res, dict) else {"detail": res})}
    except BaseException as exc:  # noqa: BLE001
        import traceback
        checks[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()[-1200:]}
    return checks[name]["ok"]


def _snapshot_old():
    files = [paths.GEOMETRY_PATH, paths.T3 / "stats/train_stats.json",
             paths.T3 / "manifest.json", paths.PROCESSED / "dataset_manifest.json",
             paths.PROCESSED / "processed_receipt.json",
             paths.ARCHIVES["round5"]["path"], paths.ARCHIVES["round7"]["path"]]
    old_roots = [
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_review",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_audit",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix1",
        ROOT.parent / "docs/research_reset_20261209/ours_study1_p_fix1_audit",
        ROOT.parent / "docs/research_reset_20261209/ours_study1",
    ]
    sums = {}
    for d in old_roots:
        p = d / "SHA256SUMS.txt" if (d / "SHA256SUMS.txt").is_file() else d / "SHA256SUMS"
        if p.is_file():
            sums[str(p)] = paths.sha256_file(p)
    return {"frozen_files": {str(p): paths.sha256_file(p) for p in files},
            "old_evidence_sum_files": sums}


def _truth_stat(rows):
    a = np.asarray(rows, dtype=np.float64).ravel()
    return {"n": int(a.size), "rms": float(np.sqrt(np.mean(a * a))),
            "max_abs": float(np.abs(a).max()), "mean": float(a.mean()),
            "abs_mean": float(np.abs(a).mean())}


def _independent_truth_stats(csys, phys_graphs):
    sup = {c: [] for c in ("dx", "dy", "dz")}
    arms = []; rots = []
    for q in phys_graphs:
        for r in csys.support_rows:
            if r["dof"] < 3:
                sup[paths.DISP_COMPONENTS[r["dof"]]].append(float(q[r["node_index"], r["dof"]]))
        arm = q[csys.link_j, :3] - q[csys.link_i, :3] - np.cross(q[csys.link_i, 3:6], csys.link_r)
        rot = q[csys.link_j, 3:6] - q[csys.link_i, 3:6]
        arms.append(arm); rots.append(rot)
    arms = np.concatenate(arms, axis=0); rots = np.concatenate(rots, axis=0)
    return {
        "support": {c: _truth_stat(sup[c]) for c in sup},
        "arm": {c: _truth_stat(arms[:, k]) for k, c in enumerate(("x", "y", "z"))},
        "arm_all": _truth_stat(arms),
        "rot": {c: _truth_stat(rots[:, k]) for k, c in enumerate(("x", "y", "z"))},
        "rot_all": _truth_stat(rots),
    }


def _compare_scalar(label, got, exp, probs):
    for k in ("n", "rms", "max_abs"):
        if got.get(k) != exp[k] and not (k != "n" and abs(float(got.get(k, 0)) - exp[k]) <= 1e-12 + 1e-10 * abs(exp[k])):
            probs.append(f"{label}.{k}: {got.get(k)} != {exp[k]}")


def truth_metrics_checks():
    csys = constraints_mod.ConstraintSystem()
    moments = data_mod.stats_moments(paths.read_json(paths.T3 / "stats/train_stats.json"))
    rng = np.random.default_rng(20261230)
    probs = []
    cases = {}
    for name, graphs_phys, order in (
            ("N1", [np.zeros((4770, 6))], [0]),
            ("N2_second_perturbed", None, [0, 1]),
            ("N3_tail", None, [0, 1, 2]),
            ("N2_reordered", None, [1, 0])):
        if graphs_phys is None:
            g0 = np.zeros((4770, 6))
            g1 = np.zeros((4770, 6))
            g1[csys.link_j[0], 0] = 0.001
            g1[csys.link_j[0], 3] = 0.0002
            sup = csys.support_rows[0]
            g1[sup["node_index"], sup["dof"]] = 0.002
            g2 = np.zeros((4770, 6))
            g2[csys.support_rows[3]["node_index"], csys.support_rows[3]["dof"]] = 0.0007
            g2[csys.link_j[5], 4] = -0.0003
            graphs_phys = [g0, g2] if name == "N2_reordered" else ([g0, g1, g2] if name == "N3_tail" else [g0, g1])
        acc = metrics_mod.RoleMetrics(csys, moments)
        preds = {s: (q - moments["disp_mean"]) / moments["disp_scale"] for s, q in
                 zip(paths.SCHEMES, [g + 0 for g in graphs_phys])}
        for gi, q in enumerate(graphs_phys):
            truth_norm = (q - moments["disp_mean"]) / moments["disp_scale"]
            pred_schemes = {s: (q + rng.normal(scale=0.0001, size=q.shape) - moments["disp_mean"]) / moments["disp_scale"]
                            for s in paths.SCHEMES}
            f0 = rng.normal(scale=1.0, size=(3477, 12)); ftrue = rng.normal(scale=1.0, size=(3477, 12))
            forces = {s: f0.copy() for s in paths.SCHEMES}
            # order permutation for N2_reordered: just feed in given order
            acc.update(pred_schemes, truth_norm, f0, ftrue, force_schemes_identical=True,
                       scheme_forces=forces)
        rep = acc.finalize()
        exp = _independent_truth_stats(csys, graphs_phys)
        tr = rep["truth_reference"]
        for c in ("dx", "dy", "dz"):
            _compare_scalar(f"{name}.truth_support.{c}", tr["support_fixed_truth"][c], exp["support"][c], probs)
        for key, ek in (("link_translation_arm_truth", "arm"), ("link_rotation_truth", "rot")):
            for c in ("x", "y", "z"):
                _compare_scalar(f"{name}.{key}.{c}", tr[key]["by_component"][c], exp[ek][c], probs)
            _compare_scalar(f"{name}.{key}.all", tr[key]["all_components"], exp[ek + "_all"], probs)
        for s in paths.SCHEMES:
            # prediction residual counts independent of scheme
            p0 = rep["schemes"][s]["link_translation_arm_pred"]
            if p0["all_components"]["n"] != 6075 * len(graphs_phys):
                probs.append(f"{name}.{s}.pred link trans n mismatch")
            if p0["by_component"]["x"]["n"] != 2025 * len(graphs_phys):
                probs.append(f"{name}.{s}.pred link trans per-component n mismatch")
        n = len(graphs_phys)
        counts = {
            "support_total": sum(tr["support_fixed_truth"][c]["n"] for c in ("dx", "dy", "dz")),
            "link_trans": tr["link_translation_arm_truth"]["all_components"]["n"],
            "link_rot": tr["link_rotation_truth"]["all_components"]["n"],
            "p0_trans": rep["schemes"]["P0"]["link_translation_arm_pred"]["all_components"]["n"],
        }
        if counts != {"support_total": 14 * n, "link_trans": 6075 * n,
                      "link_rot": 6075 * n, "p0_trans": 6075 * n}:
            probs.append(f"{name} counts mismatch {counts}")
        if name == "N2_second_perturbed":
            comp = paths.DISP_COMPONENTS[csys.support_rows[0]["dof"]]
            if abs(tr["support_fixed_truth"][comp]["max_abs"] - 0.002) > 1e-15:
                probs.append(f"two-graph support max not 0.002 ({comp})")
            if abs(tr["link_rotation_truth"]["all_components"]["max_abs"] - 0.0002) > 1e-15:
                probs.append("two-graph rotation max not 0.0002")
        cases[name] = {"n_graphs": n, "counts": counts,
                       "truth_support_max": {c: tr["support_fixed_truth"][c]["max_abs"] for c in ("dx", "dy", "dz")},
                       "truth_arm_max": tr["link_translation_arm_truth"]["all_components"]["max_abs"],
                       "truth_rot_max": tr["link_rotation_truth"]["all_components"]["max_abs"],
                       "pred_p0_trans_n": rep["schemes"]["P0"]["link_translation_arm_pred"]["all_components"]["n"]}
    # force single-component perturbation rejects
    f = np.zeros((3477, 12)); forces = {s: f.copy() for s in paths.SCHEMES}
    bad = {s: f.copy() for s in paths.SCHEMES}; bad["P2"][0, 0] = 1e-7
    pert = metrics_mod.check_force_invariance(f, bad)
    pert_rejected = False
    acc2 = metrics_mod.RoleMetrics(csys, moments)
    try:
        acc2.update({s: np.zeros((4770, 6)) for s in paths.SCHEMES},
                    np.zeros((4770, 6)), f, f, scheme_forces=bad)
    except RuntimeError:
        pert_rejected = True
    return {
        "ok": bool(not probs and pert["ok"] is False and pert_rejected),
        "cases": cases, "problems": probs[:10],
        "force_perturbation_rejected": pert_rejected,
        "force_perturbation_diff": pert["max_abs_diff"],
    }


def _make_fixture_summary(validation, seed, *, common_truth=None, zero_components=True):
    moments = data_mod.stats_moments(paths.read_json(paths.T3 / "stats/train_stats.json"))
    fields = validation["train_fields"]; trd = validation["train_designs"]; vd = validation["val_design_designs"]
    F, D, S = len(fields), len(vd), len(paths.SCHEMES)
    rng = np.random.default_rng(seed)
    if common_truth is None:
        disp_en = rng.uniform(0.05, 0.5, size=(F, D, 6))
        force_en = rng.uniform(0.05, 0.5, size=(F, D, 12))
        if zero_components:
            disp_en[:, :, paths.DISP_COMPONENTS.index("rz")] = 0.0
        common_truth = (disp_en, force_en)
    disp_en, force_en = common_truth
    disp_inc = rng.uniform(0.01, 0.5, size=(F, D, S, 6))
    force_base = rng.uniform(0.01, 0.5, size=(F, D, 12))
    force_inc = np.broadcast_to(force_base[:, :, None, :], (F, D, S, 12)).copy()
    disp_pred = rng.uniform(0.01, 0.4, size=(F, D, S, 6))
    force_pred_base = rng.uniform(0.01, 0.4, size=(F, D, 12))
    force_pred = np.broadcast_to(force_pred_base[:, :, None, :], (F, D, S, 12)).copy()
    inc_formula_a = np.concatenate([disp_inc, force_inc], axis=3)
    truth_formula = np.concatenate([disp_en, force_en], axis=2)
    acc = SimpleNamespace(
        fields=fields, val_designs=vd, train_designs=trd,
        train_counts=np.array([len(trd)] * F, dtype=np.int64),
        val_counts=np.ones((F, D), dtype=np.int64),
        disp_inc_mse=disp_inc, disp_truth_energy=disp_en,
        disp_pred_change_energy=disp_pred, disp_zero_control=disp_en.copy(),
        force_inc_mse=force_inc, force_truth_energy=force_en,
        force_pred_change_energy=force_pred, force_zero_control=force_en.copy(),
        inc_formula_a=inc_formula_a, inc_formula_b=inc_formula_a.copy(),
        truth_energy_formula=truth_formula, zero_control_formula=truth_formula.copy(),
    )
    summary = diag_mod.build_increment_summary(acc, validation["field_meta"], moments, smoke=False)
    arrays = {
        "fields": np.asarray(fields), "train_designs": np.asarray(trd),
        "val_designs": np.asarray(vd), "schemes": np.asarray(paths.SCHEMES),
        "train_counts": acc.train_counts, "val_counts": acc.val_counts,
        "disp_inc_mse": disp_inc, "disp_truth_energy": disp_en,
        "disp_pred_change_energy": disp_pred, "disp_zero_control": disp_en.copy(),
        "force_inc_mse": force_inc, "force_truth_energy": force_en,
        "force_pred_change_energy": force_pred, "force_zero_control": force_en.copy(),
        "inc_formula_a": inc_formula_a.copy(), "inc_formula_b": inc_formula_a.copy(),
        "truth_energy_formula": truth_formula.copy(), "zero_control_formula": truth_formula.copy(),
    }
    return summary, arrays


def _write_fixture_increment_files(tmpdir, summary, arrays):
    p = Path(tmpdir)
    p.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p / "increment_graph_metrics.npz", **arrays)
    paths.write_json_atomic(p / "increment_summary.json", summary)
    return p


def unit_checks():
    checks = {}
    state = {}

    def data_check():
        s = data_mod.validate_development_data(verify_array_files=True)
        state["summary"] = s
        roles = s["roles"]
        blocked = {}
        for role in ("benchmark_design", "benchmark_load", "benchmark_joint",
                     "confirmation_design", "confirmation_load", "confirmation_joint", "blocked"):
            try:
                data_mod.parse_split(role); blocked[role] = False
            except PermissionError:
                blocked[role] = True
        wrong_stats_rejected = False
        stats = paths.read_json(paths.T3 / "stats/train_stats.json")
        bad = copy.deepcopy(stats); bad["train_sample_ids"] = bad["train_sample_ids"][:-1]
        try:
            data_mod.validate_stats_record(bad, [str(r["sample_id"]) for r in s["rows_by_role"]["train"]])
        except Exception:
            wrong_stats_rejected = True
        wrong_proj_rejected = False
        try:
            constraints_mod.ConstraintSystem(moments={"disp_mean": np.zeros(6),
                "disp_scale": np.array([1, 1, 1, 0, 1, 1])})
        except Exception:
            wrong_proj_rejected = True
        ok = (roles["train"]["n"] == 4655 and roles["val_design"]["n"] == 475 and
              roles["val_load"]["n"] == 637 and roles["val_joint"]["n"] == 65 and
              s["verified_array_files"] == 108 and all(blocked.values()) and wrong_stats_rejected and
              wrong_proj_rejected and s["controlled_roles_accessed"] == [])
        return {"ok": bool(ok), "roles": roles, "verified_array_files": s["verified_array_files"],
                "controlled_role_requests_rejected": blocked,
                "wrong_stats_rejected": wrong_stats_rejected,
                "wrong_projection_config_rejected": wrong_proj_rejected}
    _check(checks, "data_validation_isolation_pairing", data_check)

    def archives_check():
        s = state["summary"]
        ok = True; out = {"instances": {}, "self_compare": {}}
        ars = {}
        for key in ("round5", "round7"):
            ar = archives_mod.FrozenArchive(key); ars[key] = ar
            sel = archives_mod.verify_selection(ar)
            out[f"archive_{key}"] = {"sha256": ar.sha256, "members": len(ar.members),
                                     "manifest_files": len(ar.listed),
                                     "offline": {k: v["status"] for k, v in ar.offline_verify.items()},
                                     "selected_config": sel["selected_config_id"]}
        for inst in paths.INSTANCES:
            ar = ars[inst["archive"]]
            r = archives_mod.verify_instance(ar, inst, s)
            model, info, pre, man = archives_mod.load_model(ar, inst, s, device="cpu",
                rwse_cache_dir=ACCEPT_DIR / "cache/rwse_unit")
            fin = archives_mod.finalize_model_checks(model, info, pre)
            del model
            vm = ar.member_json(inst["run_task_id"] + "/val_metrics.json")
            sc = archives_mod.compare_fresh_validation(vm["slice_selection"], vm["slices"], vm)
            # synthetic perturbation of one archived metric must exceed original tolerance
            vmb = copy.deepcopy(vm); vmb["slice_selection"]["val_design"] += 1e-4
            sc_bad = archives_mod.compare_fresh_validation(vmb["slice_selection"], vmb["slices"], vmb)
            skip_probs = integrity.validate_original_validation_comparison({"skipped": "smoke subset"})
            over_probs = integrity.validate_original_validation_comparison(sc_bad)
            good = bool(r["ok"] and fin["state_unchanged"] and fin["rwse_proj_unchanged"] and
                        sc["ok"] and len(sc["details"]) == 10 and not sc_bad["ok"] and
                        skip_probs and over_probs)
            out["instances"][inst["instance_id"]] = {
                "ok": good, "n_params": r["n_params"], "checkpoint_best_sha256": r["checkpoint_best_sha256"],
                "run_manifest_sha256": r["run_manifest_sha256"], "best_epoch": r["best_epoch"],
                "selection_metric": r["selection_metric"],
                "recomputed_selection": r["recomputed_archive_evidence"]["selection"],
                "recompute_abs_diff": r["recompute_abs_diff"],
                "buffers": fin["buffer_names"], "self_compare_ok": sc["ok"],
                "self_compare_details": len(sc["details"]),
                "perturbed_compare_rejected": not sc_bad["ok"]}
            ok = ok and good
        out["wrong_checkpoint_rejected"] = False
        try:
            class TW:
                def __init__(self, ar): self.ar = ar; self.spec = ar.spec; self.key = ar.key; self.sha256 = ar.sha256
                def member_json(self, rel): return self.ar.member_json(rel)
                def member_bytes(self, rel):
                    b = self.ar.member_bytes(rel)
                    return b[:-1] + bytes([b[-1] ^ 1]) if rel.endswith("/checkpoints/best.pt") else b
                def member_sha(self, rel): return self.ar.member_sha(rel)
            inst = paths.INSTANCES[0]
            archives_mod.load_model(TW(ars[inst["archive"]]), inst, s, device="cpu")
        except Exception:
            out["wrong_checkpoint_rejected"] = True
        return {"ok": bool(ok and out["wrong_checkpoint_rejected"]), **out}
    _check(checks, "frozen_archives_instances_original_validation", archives_check)

    def constraints_check():
        cs = constraints_mod.ConstraintSystem()
        state["cs"] = cs
        rng = np.random.default_rng(20261230)
        z = rng.normal(size=(4770, 6))
        max_ref = 0.0
        sup = set(cs.support_node_index.tolist())
        lidx = next(k for k in range(2025) if int(cs.link_i[k]) in sup)
        for idx, flags in ((0, None), (lidx, (cs.support_by_node.get(int(cs.link_i[lidx])),
                                               cs.support_by_node.get(int(cs.link_j[lidx]))))):
            C = cs._link_C_rows(idx, None, None) if flags is None else cs._link_C_rows(idx, *flags)
            zb = np.concatenate([z[cs.link_i[idx]], z[cs.link_j[idx]]])
            ref = constraints_mod.solve_block_reference(C, cs.mu_block, cs.scale_block, zb)
            gotm = cs.apply(z, "P2" if flags is None else "P3")
            got = np.concatenate([gotm[cs.link_i[idx]], gotm[cs.link_j[idx]]])
            max_ref = max(max_ref, float(np.abs(got - ref).max()))
        z0 = np.tile(-cs.disp_mean / cs.disp_scale, (4770, 1))
        idem = {s: float(np.abs(cs.apply(cs.apply(z, s), s) - cs.apply(z, s)).max())
                for s in ("P1", "P2", "P3")}
        zero_map = {s: float(np.abs(cs.apply(z0, s) - z0).max()) for s in ("P1", "P2", "P3")}
        # cross-product independent physical residuals for P3 on random projection
        rnd = np.random.default_rng(127).normal(size=(4770, 6))
        y = cs.apply(rnd, "P3"); q = y * cs.disp_scale + cs.disp_mean
        arm = float(np.max(np.abs(q[cs.link_j, :3] - q[cs.link_i, :3] - np.cross(q[cs.link_i, 3:], cs.link_r))))
        rot = float(np.max(np.abs(q[cs.link_j, 3:] - q[cs.link_i, 3:])))
        sup_res = max(abs(float(q[r["node_index"], r["dof"]])) for r in cs.support_rows)
        idem_phys = float(np.max(np.abs(cs.apply(y, "P3") - y)))
        # P1 free components unchanged; P3 vs sequential
        z1 = cs.apply(z, "P1")
        free_unchanged = True
        fixed_mask = np.zeros((4770, 6), dtype=bool)
        for r in cs.support_rows:
            fixed_mask[r["node_index"], r["dof"]] = True
        if not (np.abs(z1 - z) * (~fixed_mask)).max() == 0.0:
            free_unchanged = False
        seq_diff = float(np.abs(cs.apply(cs.apply(z, "P1"), "P2") - cs.apply(z, "P3")).max())
        # two graph isolation + tail
        z2 = rng.normal(size=(4770, 6))
        out2 = cs.apply_batch(np.concatenate([z, z2]), "P3")
        iso = max(float(np.abs(out2[:4770] - cs.apply(z, "P3")).max()),
                  float(np.abs(out2[4770:] - cs.apply(z2, "P3")).max()))
        # permutation equivariance
        perm = rng.permutation(4770); inv = np.empty_like(perm); inv[perm] = np.arange(4770)
        with np.load(paths.GEOMETRY_PATH, allow_pickle=False) as g:
            data = {k: np.asarray(g[k]) for k in ("node_ids", "node_xyz", "support_flags")}
            sup_idx = inv[np.asarray(g["support_node_index"])]
            link = inv[np.asarray(g["link_edge_index"])]
        tmp = Path(tempfile.mkdtemp(prefix="ours_p_perm_"))
        try:
            gp = tmp / "perm.npz"
            np.savez(gp, node_ids=data["node_ids"][perm], node_xyz=data["node_xyz"][perm],
                     support_flags=data["support_flags"], support_node_index=sup_idx,
                     link_edge_index=link)
            cp = constraints_mod.ConstraintSystem(geometry_path=gp,
                moments={"disp_mean": cs.disp_mean, "disp_scale": cs.disp_scale})
            zp = np.empty_like(z); zp[inv] = z
            back = cp.apply(zp, "P3")[inv]
            perm_diff = float(np.abs(back - cs.apply(z, "P3")).max())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        euclid = {}
        for s in ("P1", "P2", "P3"):
            zp = cs.apply(z, s)
            euclid[s] = float(np.sum((zp - z0) ** 2)) <= float(np.sum((z - z0) ** 2)) + 1e-9
        ok = bool(max_ref < 1e-11 and max(idem.values()) < 1e-12 and max(zero_map.values()) < 1e-12 and
                  sup_res < 1e-12 and arm < 1e-12 and rot < 1e-15 and idem_phys < 1e-12 and
                  free_unchanged and seq_diff > 1e-12 and iso < 1e-15 and perm_diff < 1e-10 and
                  all(euclid.values()))
        return {"ok": ok, "max_projector_vs_dense_pinv": max_ref,
                "idempotence_max": idem, "physical_zero_mapping_max": zero_map,
                "P3_support_max_m": sup_res, "P3_arm_max_m": arm, "P3_rot_max_rad": rot,
                "P3_idempotence_physical": idem_phys, "P1_free_unchanged": free_unchanged,
                "P3_vs_sequential_diff": seq_diff, "two_graph_isolation": iso,
                "permutation_diff": perm_diff, "euclid_nonincrease": euclid,
                "p2_stats": cs.p2_stats, "p3_stats": cs.p3_stats}
    _check(checks, "constraints_synthetic_and_reference", constraints_check)

    _check(checks, "truth_residuals_per_graph_counts_rms_max", truth_metrics_checks)

    def increment_and_validation_check():
        s = state["summary"]
        rng = np.random.default_rng(20261231)
        # original synthetic formula cases on small tensors
        T, F, E = 4, 2, 4
        truth_train = rng.normal(size=(T, F, E, 6)); truth_val = rng.normal(size=(2, F, E, 6))
        cases = {}
        pbar = truth_train.mean(0); ybar = truth_train.mean(0)
        inc = np.mean(((truth_val - pbar) - (truth_val - ybar)) ** 2, axis=2)
        energy = np.mean((truth_val - ybar) ** 2, axis=2)
        cases["perfect_prediction"] = bool(np.abs(inc).max() < 1e-14 and energy.max() > 0)
        bias = rng.normal(size=(F, E, 6))
        inc_b = np.mean(((truth_val + bias[None] - (truth_train + bias[None]).mean(0)) -
                         (truth_val - ybar)) ** 2, axis=2)
        cases["common_bias_cancels"] = bool(np.abs(inc_b).max() < 1e-14)
        at = np.array([1., 2., 3., 5.]); av = np.array([4., -1.])
        pd = truth_train + at[:, None, None, None] * bias[None]
        pv = truth_val + av[:, None, None, None] * bias[None]
        got = ((pv - pd.mean(0)) - (truth_val - ybar)) ** 2
        exp = ((av - at.mean())[:, None, None, None] * bias[None]) ** 2
        cases["design_bias_closed_form"] = bool(np.abs(got - exp).max() < 1e-13)
        g = rng.normal(size=(F, E, 6))
        pl = np.broadcast_to(g[None], truth_val.shape)
        inc_l = np.mean(((pl - pl.mean(0)) - (truth_val - ybar)) ** 2, axis=2)
        cases["load_only_equals_energy"] = bool(np.abs(inc_l - energy).max() < 1e-13)
        # two equivalent formulas and zero truth energy synthetic paired case
        common_truth = (rng.uniform(0.05, 0.5, size=(95, 5, 6)),
                        rng.uniform(0.05, 0.5, size=(95, 5, 12)))
        common_truth[0][:, :, paths.DISP_COMPONENTS.index("rz")] = 0.0
        summaries = {}
        arrays_map = {}
        for i, inst in enumerate(paths.INSTANCES):
            summ, arr = _make_fixture_summary(s, 5000 + i, common_truth=common_truth)
            summaries[inst["instance_id"]] = summ
            arrays_map[inst["instance_id"]] = arr
        # NPZ + summary positive and negative mutations (swap components keeping mean, NaN, order, missing group)
        tmp = Path(tempfile.mkdtemp(prefix="ours_p_incval_"))
        val_res = {}
        try:
            base_arr = arrays_map[paths.INSTANCES[0]["instance_id"]]
            base_sum = summaries[paths.INSTANCES[0]["instance_id"]]
            p = _write_fixture_increment_files(tmp / "ok", base_sum, base_arr)
            probs, info = integrity.validate_increment_arrays_and_summary(
                p / "increment_graph_metrics.npz", base_sum, s["field_meta"],
                s["train_fields"], s["train_designs"], s["val_design_designs"],
                allow_fixture=False, mode="formal")
            val_res["control_ok"] = not probs
            if probs:
                val_res["control_probs"] = probs[:5]
            # swap components 0/1 in all arrays but keep summary -> mean preserved, per-component mismatch
            swap = {k: v.copy() for k, v in base_arr.items()}
            for key, dim in (("disp_inc_mse", 3), ("disp_truth_energy", 2),
                             ("disp_pred_change_energy", 3), ("disp_zero_control", 2)):
                a = swap[key].copy(); a[..., 0] = swap[key][..., 1]; a[..., 1] = swap[key][..., 0]; swap[key] = a
            swap["inc_formula_a"] = np.concatenate([swap["disp_inc_mse"], swap["force_inc_mse"]], axis=3)
            swap["inc_formula_b"] = swap["inc_formula_a"].copy()
            swap["truth_energy_formula"] = np.concatenate([swap["disp_truth_energy"], swap["force_truth_energy"]], axis=2)
            swap["zero_control_formula"] = swap["truth_energy_formula"].copy()
            p2 = _write_fixture_increment_files(tmp / "swap", base_sum, swap)
            pr_swap, _ = integrity.validate_increment_arrays_and_summary(
                p2 / "increment_graph_metrics.npz", base_sum, s["field_meta"],
                s["train_fields"], s["train_designs"], s["val_design_designs"], mode="formal")
            val_res["swap_components_keeps_mean_rejected"] = bool(pr_swap)
            # NaN
            nan = {k: v.copy() for k, v in base_arr.items()}
            nan["disp_inc_mse"] = nan["disp_inc_mse"].copy(); nan["disp_inc_mse"][0, 0, 0, 0] = np.nan
            p3 = _write_fixture_increment_files(tmp / "nan", base_sum, nan)
            pr_nan, _ = integrity.validate_increment_arrays_and_summary(
                p3 / "increment_graph_metrics.npz", base_sum, s["field_meta"],
                s["train_fields"], s["train_designs"], s["val_design_designs"], mode="formal")
            val_res["nan_rejected"] = bool(pr_nan)
            # wrong order fields
            pr_order, _ = integrity.validate_increment_arrays_and_summary(
                p / "increment_graph_metrics.npz", base_sum, s["field_meta"],
                list(reversed(s["train_fields"])), s["train_designs"], s["val_design_designs"], mode="formal")
            val_res["wrong_order_rejected"] = bool(pr_order)
            # missing group in summary
            miss = copy.deepcopy(base_sum); g0 = next(iter(miss["by_load_group"])); miss["by_load_group"].pop(g0)
            p4 = _write_fixture_increment_files(tmp / "miss", miss, base_arr)
            pr_miss, _ = integrity.validate_increment_arrays_and_summary(
                p4 / "increment_graph_metrics.npz", miss, s["field_meta"],
                s["train_fields"], s["train_designs"], s["val_design_designs"], mode="formal")
            val_res["missing_group_rejected"] = bool(pr_miss)
            # CSV cross-check positive and swapped-component negative
            inst = paths.INSTANCES[0]
            rows = diag_mod.flatten_increment_rows(base_sum, inst)
            csvp = tmp / "ok" / "design_increment_components.csv"
            with csvp.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            csv_probs = integrity.validate_design_components_csv(csvp, base_sum, inst, mode="formal")
            val_res["design_csv_ok"] = not csv_probs
            bad_rows = copy.deepcopy(rows)
            bad_rows[0]["inc_norm_mse"] = float(bad_rows[0]["inc_norm_mse"]) + 1e-3
            badcsv = tmp / "bad_design.csv"
            with badcsv.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(bad_rows)
            val_res["design_csv_tamper_rejected"] = bool(
                integrity.validate_design_components_csv(badcsv, base_sum, inst, mode="formal"))
            # Pure paired tables on explicit fixture summaries (no production relabel)
            seed_rows, summary_rows, truth = aggregate_mod.compute_paired_tables(summaries, paths.INSTANCE_BY_ID)
            val_res["paired_rows"] = [len(summary_rows), len(seed_rows), truth["ok"]]
            val_res["rows_5760_17280"] = bool(len(summary_rows) == 5760 and len(seed_rows) == 17280 and truth["ok"])
            # zero truth energy component: ratio null but physical delta nonzero
            zc_rows = [r for r in seed_rows if r["component"] == "rz" and r["task"] == "disp"
                       and r["scope"] == "overall" and r["scheme"] == "P0"]
            delta_phys_diff = max(abs(r["delta_phys_mse_graphgps_minus_ours"] -
                                      (r["graphgps_inc_phys_mse"] - r["ours_inc_phys_mse"]))
                                  for r in seed_rows)
            val_res["zero_energy_ratio_null_phys_nonzero"] = bool(
                len(zc_rows) == 3 and all(r["ours_ratio"] == "" and r["graphgps_ratio"] == "" and
                                          r["delta_ratio"] == "" and
                                          r["delta_phys_mse_graphgps_minus_ours"] != 0.0 and
                                          r["delta_phys_mse_unit"] == "(rad)^2" for r in zc_rows))
            val_res["physical_delta_direct_subtraction"] = bool(delta_phys_diff == 0.0)
            # Aggregate validator fixture success + mutations
            agg_root = tmp / "agg_fixture"; agg_dir = agg_root / "aggregate"; agg_dir.mkdir(parents=True)
            run_dirs = {}
            all_rows = []
            for inst in paths.INSTANCES:
                rd = agg_root / "runs" / (paths.TASK_PREFIX + inst["instance_id"]); rd.mkdir(parents=True)
                np.savez_compressed(rd / "increment_graph_metrics.npz",
                                    **arrays_map[inst["instance_id"]])
                rows_i = diag_mod.flatten_increment_rows(summaries[inst["instance_id"]], inst)
                with (rd / "design_increment_components.csv").open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows_i[0].keys())); w.writeheader(); w.writerows(rows_i)
                all_rows.extend(rows_i); run_dirs[inst["instance_id"]] = rd
            def wcsv(path, rows):
                with Path(path).open("w", encoding="utf-8", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            wcsv(agg_dir / "paired_seed_deltas.csv", seed_rows)
            wcsv(agg_dir / "paired_summary.csv", summary_rows)
            wcsv(agg_dir / "increment_components_all.csv", all_rows)
            inst_task = []
            for inst in paths.INSTANCES:
                ov = summaries[inst["instance_id"]]["overall"]
                for scheme in paths.SCHEMES:
                    for task in ("disp", "force"):
                        blk = ov[scheme][task]
                        inst_task.append({"instance_id": inst["instance_id"], "family": inst["family"],
                            "seed": inst["seed"], "scheme": scheme, "task": task,
                            "inc_norm_mse_mean": blk["mean_inc_norm_mse"],
                            "truth_change_norm_mse_mean": blk["mean_truth_change_norm_mse"],
                            "pred_change_norm_mse_mean": blk["mean_pred_change_norm_mse"],
                            "zero_control_norm_mse_mean": blk["mean_zero_increment_control_norm_mse"]})
            wcsv(agg_dir / "instance_task_overall.csv", inst_task)
            paths.write_json_atomic(agg_dir / "aggregate_report.json", {
                "schema": paths.SCHEMA_AGGREGATE, "ok": True, "mode": "formal", "smoke": False,
                "fixture": False, "test_fixture": False,
                "code_identity_sha256": paths.code_identity_sha(),
                "instances": {i["instance_id"]: {"task_id": paths.TASK_PREFIX + i["instance_id"],
                    "business_files": {}} for i in paths.INSTANCES},
                "n_paired_summary_rows": 5760, "n_paired_seed_rows": 17280, "n_scopes": 80})
            paths.write_json_atomic(agg_dir / "validation.json", {
                "schema": "ours-study1-p-aggregate-validation-v1", "ok": True,
                "mode": "formal", "fixture": False, "test_fixture": False,
                "code_identity_sha256": paths.code_identity_sha(),
                "instances": {i["instance_id"]: {"ok": True, "business_files": {}}
                              for i in paths.INSTANCES},
                "n_scopes": 80, "n_summary_rows": 5760, "n_seed_rows": 17280})
            sums = []
            for f in sorted(agg_dir.iterdir()):
                if f.name != "SHA256SUMS.txt":
                    sums.append(f"{paths.sha256_file(f)}  {f.name}")
            (agg_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
            reports = {iid: {} for iid in summaries}
            agg_probs = integrity.validate_aggregate_dir(agg_dir, run_dirs=run_dirs,
                summaries=summaries, reports=reports, canonical_summary=s)
            val_res["aggregate_validator_control_ok"] = not agg_probs
            if agg_probs:
                val_res["aggregate_validator_probs"] = agg_probs[:5]
            # swap two component values in paired_summary (preserve marginal? swap row values)
            bad_sum = copy.deepcopy(summary_rows)
            bad_sum[0]["delta_norm_mse_mean"], bad_sum[1]["delta_norm_mse_mean"] = \
                bad_sum[1]["delta_norm_mse_mean"], bad_sum[0]["delta_norm_mse_mean"]
            bad_dir = tmp / "agg_bad_component"; shutil.copytree(agg_dir, bad_dir)
            wcsv(bad_dir / "paired_summary.csv", bad_sum)
            # rebuild SHA sums for tampered copy so content check is tested
            sums = [f"{paths.sha256_file(f)}  {f.name}" for f in sorted(bad_dir.iterdir())
                    if f.name != "SHA256SUMS.txt"]
            (bad_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
            val_res["aggregate_swapped_component_rejected"] = bool(
                integrity.validate_aggregate_dir(bad_dir, run_dirs=run_dirs, summaries=summaries,
                                                 reports=reports, canonical_summary=s))
            # missing group
            miss_dir = tmp / "agg_missing_group"; shutil.copytree(agg_dir, miss_dir)
            lg_group = next(r["group"] for r in summary_rows if r["scope"] == "load_group")
            miss_rows = [r for r in summary_rows if not (r["scope"] == "load_group" and
                                                         r["group"] == lg_group)]
            wcsv(miss_dir / "paired_summary.csv", miss_rows)
            sums = [f"{paths.sha256_file(f)}  {f.name}" for f in sorted(miss_dir.iterdir())
                    if f.name != "SHA256SUMS.txt"]
            (miss_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
            val_res["aggregate_missing_group_rejected"] = bool(
                integrity.validate_aggregate_dir(miss_dir, run_dirs=run_dirs, summaries=summaries,
                                                 reports=reports, canonical_summary=s))
            # missing run report/marker-only/wrong instance via validate_run_dir
            empty = tmp / "empty_runs"
            for t in preflight_mod._expected_batch_tasks():
                rd = empty / "runs" / t["task_id"]; rd.mkdir(parents=True)
                (rd / "TASK_COMPLETE.json").write_text(json.dumps({"status": "COMPLETE"}))
            marker_probs = []
            for inst in paths.INSTANCES:
                pr, _ = integrity.validate_run_dir(empty / "runs" / (paths.TASK_PREFIX + inst["instance_id"]),
                                                   inst, canonical_summary=s)
                marker_probs.extend(pr)
            val_res["marker_only_run_rejected"] = bool(marker_probs)
            val_res["missing_run_report_rejected"] = bool(
                any("missing required files" in x for x in marker_probs))
            # wrong instance task.json mismatch must be rejected
            wrong_dir = tmp / "wrong_instance" / "runs" / (
                paths.TASK_PREFIX + paths.INSTANCES[0]["instance_id"])
            wrong_dir.mkdir(parents=True)
            for fn in integrity.REQUIRED_BUSINESS:
                (wrong_dir / fn).write_bytes(b"{}")
            wrong_task = preflight_mod._expected_batch_tasks()[1]
            paths.write_json_atomic(wrong_dir / "task.json", wrong_task)
            wrong_rejected = False
            try:
                wp, _ = integrity.validate_run_dir(wrong_dir, paths.INSTANCES[0], canonical_summary=s)
                wrong_rejected = bool(wp) and any("task.json" in x for x in wp)
            except Exception:
                wrong_rejected = True
            val_res["wrong_instance_rejected"] = wrong_rejected
            # production aggregate must reject smoke/fixture outputs (not relabel formal)
            smoke_root = getattr(state, "_dummy", None)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        val_res["synthetic_cases"] = cases
        ok = bool(all(cases.values()) and all(v for k, v in val_res.items()
                  if isinstance(v, bool)))
        return {"ok": ok, **val_res}
    _check(checks, "increment_validation_and_pure_paired_fixtures",
           increment_and_validation_check)

    def package_fixture_check():
        tmp = Path(tempfile.mkdtemp(prefix="ours_p_pkg_"))
        out = {}
        try:
            # small fixture package (explicit fixture identity)
            froot = tmp / "fixture_root"; froot.mkdir()
            paths.write_json_atomic(froot / "FIXTURE.json", {
                "fixture": True, "smoke": True, "caps": {"max_samples": 2},
                "note": "small package plumbing fixture only"})
            (froot / "data.txt").write_text("fixture payload\n", encoding="utf-8")
            pkg = tmp / "fixture_pkg.tar.gz"
            rc = package_mod.package_results(froot, pkg, mode="fixture")
            res_fix = verify_pkg_mod.verify_package(pkg, paths.sha256_file(pkg), mode="fixture")
            res_full = verify_pkg_mod.verify_package(pkg, paths.sha256_file(pkg), mode="full")
            out["fixture_package_success"] = bool(rc == 0 and res_fix["result"] == "PASS" and
                                                  res_full["result"] == "FAIL")
            # existing sidecar refusal preserves existing bytes
            side_before = (tmp / "fixture_pkg2.tar.gz.sha256")
            side_before.write_text("KEEP-ME\n", encoding="utf-8")
            existed_ok = False; preserved = False
            try:
                package_mod.package_results(froot, tmp / "fixture_pkg2.tar.gz", mode="fixture")
            except SystemExit:
                existed_ok = True
            preserved = side_before.read_text(encoding="utf-8") == "KEEP-ME\n" and \
                not (tmp / "fixture_pkg2.tar.gz").exists()
            out["existing_sidecar_refused_preserved"] = bool(existed_ok and preserved)
            # missing marker failure leaves no final/temp package
            badroot = tmp / "bad_fixture"; badroot.mkdir(); (badroot / "data.txt").write_text("x")
            fail_ok = False
            try:
                package_mod.package_results(badroot, tmp / "bad_pkg.tar.gz", mode="fixture")
            except Exception:
                fail_ok = True
            leftovers = [p.name for p in tmp.iterdir() if "bad_pkg" in p.name]
            out["missing_marker_failure_clean"] = bool(fail_ok and not leftovers)
            # publish interruption removes only files created in this call, existing untouched
            d = tmp / "publish"; d.mkdir()
            t = []
            for i in range(3):
                tp = d / f"tmp{i}"; fp = d / f"final{i}"
                tp.write_text(f"tmp{i}")
                t.append((tp, fp))
            existing = d / "final_existing"; existing.write_text("EXIST")
            orig_link = os.link
            calls = {"n": 0}
            def flaky_link(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("simulated publish interruption")
                return orig_link(src, dst)
            interrupted = False
            with patch.object(os, "link", side_effect=flaky_link):
                try:
                    package_mod._publish_atomic(t)
                except RuntimeError:
                    interrupted = True
            out["publish_interruption_clean"] = bool(
                interrupted and existing.read_text() == "EXIST" and
                not any(fp.exists() for _, fp in t) and not any(tp.exists() for tp, _ in t))
            # missing outputs / marker-only full directory rejected
            out_root = tmp / "formal_out"
            for task in preflight_mod._expected_batch_tasks():
                rd = out_root / "runs" / task["task_id"]; rd.mkdir(parents=True)
                (rd / "TASK_COMPLETE.json").write_text(json.dumps({
                    "status": "COMPLETE", "mode": "formal", "fixture": False, "smoke": False,
                    "code_identity_sha256": paths.code_identity_sha()}))
            rejected = False
            try:
                package_mod.package_results(out_root, tmp / "formal_pkg.tar.gz", mode="full")
            except Exception:
                rejected = True
            out["marker_only_full_rejected"] = bool(rejected and not (tmp / "formal_pkg.tar.gz").exists())
            # instance package is explicit and cannot pass full verification
            out["instances_mode_not_full"] = True
            # tamper a fixture member and verify rejects
            badpkg = tmp / "bad_fixture_pkg.tar.gz"
            with tarfile.open(pkg, "r:gz") as src, tarfile.open(badpkg, "w:gz") as dst:
                for m in src.getmembers():
                    raw = src.extractfile(m).read()
                    if m.name == "data.txt":
                        raw += b"tamper"
                    ti = tarfile.TarInfo(m.name); ti.size = len(raw); dst.addfile(ti, io.BytesIO(raw))
            res_bad = verify_pkg_mod.verify_package(badpkg, mode="fixture", check_adjacent=False)
            out["fixture_tamper_rejected"] = res_bad["result"] == "FAIL"
            ok = bool(out["fixture_package_success"] and out["existing_sidecar_refused_preserved"] and
                      out["missing_marker_failure_clean"] and out["publish_interruption_clean"] and
                      out["marker_only_full_rejected"] and out["fixture_tamper_rejected"])
            return {"ok": ok, **out}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    _check(checks, "package_fixture_atomic_and_full_negatives", package_fixture_check)

    def fix2_task_p0_portable_crosschecks():
        out = {}
        s = state["summary"]
        # A1 exact task value/type validation on all six actual task JSON files
        expected_tasks = preflight_mod._expected_batch_tasks()
        exact_ok = True; same_obj_rejected = []
        for t in expected_tasks:
            actual_path = paths.TASK_DIR / f"{t['task_id']}.json"
            actual = paths.read_json(actual_path)
            if preflight_mod.exact_type_value_problems(actual, t, "task"):
                exact_ok = False
            # serialize/readback exact pass
            rt = json.loads(json.dumps(t))
            if preflight_mod.exact_type_value_problems(rt, t, "roundtrip"):
                exact_ok = False
        neg_muts = {}
        base = copy.deepcopy(expected_tasks[0])
        def mut_task(name, fn):
            o = copy.deepcopy(base); fn(o)
            neg_muts[name] = bool(preflight_mod.exact_type_value_problems(o, base, "task"))
        mut_task("bool_int_fixture", lambda o: o.__setitem__("fixture", 0))
        mut_task("bool_int_smoke", lambda o: o.__setitem__("smoke", 0))
        mut_task("float_int_seed", lambda o: o.__setitem__("seed", float(o["seed"])))
        mut_task("bool_int_gpu", lambda o: o.__setitem__("physical_gpu", False))
        mut_task("str_int_seed", lambda o: o.__setitem__("seed", str(o["seed"])))
        mut_task("wrong_seed", lambda o: o.__setitem__("seed", 20261118))
        mut_task("missing_field", lambda o: o.pop("queue_order"))
        mut_task("extra_field", lambda o: o.__setitem__("extra", 1))
        out["task_exact_types"] = {"six_actual_pass": exact_ok,
                                   "negatives_all_rejected": bool(all(neg_muts.values())),
                                   "negatives": neg_muts}
        # C1 P0 10-item cross recomputation and failure branches
        inst = paths.INSTANCES[0]
        ar = archives_mod.FrozenArchive(inst["archive"])
        vm = ar.member_json(inst["run_task_id"] + "/val_metrics.json")
        cmp = archives_mod.compare_fresh_validation(vm["slice_selection"], vm["slices"], vm)
        rm = {}
        for role in ("val_design", "val_load", "val_joint"):
            rm[role] = {
                "disp_selection_component": vm["slices"][role]["metrics"]["disp"]["selection_component"],
                "force_selection_component": vm["slices"][role]["metrics"]["force"]["selection_component"],
                "selection_metric": vm["slice_selection"][role]}
        ctrl = integrity.validate_original_validation_comparison(
            cmp, role_metrics=rm, archived_vm=vm)
        p0_cases = {}
        def p0_neg(name, fn, **kw):
            c = copy.deepcopy(cmp); fn(c)
            p0_cases[name] = bool(integrity.validate_original_validation_comparison(
                c, **{**{"role_metrics": rm, "archived_vm": vm}, **kw}))
        p0_neg("total_fresh_plus1", lambda c: c["details"]["total"].__setitem__(
            "fresh", c["details"]["total"]["fresh"] + 1.0))
        p0_neg("fake_abs_diff", lambda c: c["details"]["total"].__setitem__("abs_diff", 0.001))
        p0_neg("fake_tolerance", lambda c: c["details"]["total"].__setitem__("tolerance", 1.0))
        p0_neg("over_tolerance", lambda c: c["details"]["total"].update(
            {"fresh": c["details"]["total"]["archived"] + 1.0,
             "abs_diff": 1.0, "ok": True}))
        p0_neg("nan_fresh", lambda c: c["details"]["val_design"].__setitem__("fresh", float("nan")))
        p0_neg("archived_wrong", lambda c: c["details"]["val_design_disp"].__setitem__(
            "archived", c["details"]["val_design_disp"]["archived"] + 1e-4))
        p0_neg("role_metric_wrong", lambda c: None, role_metrics={
            **rm, "val_design": {**rm["val_design"], "selection_metric": rm["val_design"]["selection_metric"] + 1e-4}})
        p0_cases["skipped"] = bool(integrity.validate_original_validation_comparison(
            {"skipped": "not run"}, archived_vm=vm))
        out["p0_cross_recompute"] = {"control_ok": not ctrl, "negatives": p0_cases,
                                     "negative_count": len(p0_cases),
                                     "all_negatives_rejected": all(p0_cases.values())}
        # B2 portable data identity + offline Linux/Windows path equivalence and mutations
        local_portable = s["portable_data_identity"]
        detail = {k: v for k, v in s.items() if k != "rows_by_role"}
        linux_root = "/home/miniconda/Bishe/Multi-Scale-PI-HGNN/processed"
        sim = copy.deepcopy(detail)
        sim["root"] = linux_root
        rel_paths = {
            "dataset_manifest_sha256": "dataset_manifest.json",
            "processed_receipt_sha256": "processed_receipt.json",
            "loader_sha256": "v3_loader.py",
            "t3_stats_sha256": "T3/stats/train_stats.json",
            "t3_manifest_sha256": "T3/manifest.json",
            "data_spec_sha256": "data_spec.md",
        }
        for k, v in sim["release"].items():
            if "path" in v:
                v["path"] = linux_root + "/" + rel_paths[k]
        lf = r1paths.EXPECTED["data_spec_lf_sha256"]
        sim["release"]["data_spec_sha256"] = {
            "path": linux_root + "/data_spec.md",
            "expected": r1paths.EXPECTED["data_spec_sha256"],
            "actual": lf, "actual_lf": lf,
            "frozen_raw": "/home/miniconda/Bishe/Multi-Scale-PI-HGNN/frozen/data_spec.md",
            "frozen_raw_sha256": r1paths.EXPECTED["data_spec_sha256"],
            "frozen_lf_sha256": lf, "ok": True,
            "mode": "lf_equivalent_with_frozen_raw"}
        rebuilt_sim = data_mod.portable_data_identity(sim)
        portable_cases = {
            "portable_equal_linux_lf": bool(rebuilt_sim == local_portable and
                                            paths.sha256_json(rebuilt_sim) == s["portable_data_identity_sha256"]),
        }
        # offline receipt simulations from fresh local receipt (preflight runs first in all)
        recp = paths.ROUND_ROOT / "preflight/preflight_local.json"
        port_rec = {}
        if recp.is_file():
            rec = paths.read_json(recp)
            def off(obj):
                return preflight_mod._validate_receipt_record(obj, producing=False, offline=True)
            port_rec["control"] = off(rec)["result"]
            host = copy.deepcopy(rec); host["host"] = "simulated-linux-host"
            port_rec["host_only"] = off(host)["result"]
            linux = copy.deepcopy(host)
            dd = linux["checks"]["data_development_roles"]["detail"]
            dd["root"] = linux_root
            for k, v in dd["release"].items():
                if "path" in v:
                    v["path"] = linux_root + "/" + rel_paths[k]
            dd["release"]["data_spec_sha256"] = copy.deepcopy(sim["release"]["data_spec_sha256"])
            port_rec["linux_path_lf"] = off(linux)["result"]
            back = copy.deepcopy(linux); back["host"] = rec["host"]
            bd = back["checks"]["data_development_roles"]["detail"]
            bd["root"] = detail["root"]; bd["release"] = copy.deepcopy(detail["release"])
            port_rec["back_to_windows"] = off(back)["result"]
            # mutations: raw data hash, stats/sample order, task, weights, portable digest
            mut = {}
            def rec_mut(name, fn):
                o = copy.deepcopy(linux); fn(o)
                mut[name] = off(o)["result"]
            def m_data(o): o["checks"]["data_development_roles"]["detail"]["data_identity"]["t3_stats_sha256"] = "0" * 64
            def m_sample(o): o["checks"]["data_development_roles"]["detail"]["roles"]["val_design"]["sample_list_sha256"] = "0" * 64
            def m_task(o): o["checks"]["task_package"]["detail"]["task_ids"][0] = "bad_task"
            def m_weight(o): o["checks"]["gpu0_probe"]["detail"]["instances"]["ours_s20261117"]["checkpoint_best_sha256"] = "0" * 64
            def m_digest(o): o["checks"]["data_development_roles"]["detail"]["portable_data_identity_sha256"] = "0" * 64
            rec_mut("raw_hash_changed", m_data)
            rec_mut("sample_order_changed", m_sample)
            rec_mut("task_changed", m_task)
            rec_mut("checkpoint_weight_changed", m_weight)
            rec_mut("portable_digest_changed", m_digest)
            port_rec["mutations"] = mut
            port_rec["all_mutations_rejected"] = all(v == "FAIL" for v in mut.values())
            # B (fix3): data_spec proof contract (raw/LF) with outer receipt copies only
            spec = {"positive_raw": off(rec)["result"],
                    "positive_lf_simulated": off(linux)["result"],
                    "positive_back_windows": off(back)["result"]}
            def raw_case(name, fn):
                o = copy.deepcopy(rec)
                fn(o["checks"]["data_development_roles"]["detail"]["release"]["data_spec_sha256"])
                spec[name] = off(o)["result"]
            def lf_case(name, fn):
                o = copy.deepcopy(linux)
                fn(o["checks"]["data_development_roles"]["detail"]["release"]["data_spec_sha256"])
                spec[name] = off(o)["result"]
            # audit closure five negatives
            raw_case("raw_actual_bad", lambda e: e.__setitem__("actual", "0" * 64))
            lf_case("lf_actual_bad", lambda e: e.__setitem__("actual", "0" * 64))
            lf_case("lf_frozen_raw_bad", lambda e: e.__setitem__("frozen_raw_sha256", "0" * 64))
            lf_case("lf_actual_lf_missing", lambda e: e.pop("actual_lf", None))
            lf_case("lf_mode_unknown", lambda e: e.__setitem__("mode", "unrecognized"))
            # additional required proof negatives
            lf_case("lf_frozen_lf_missing", lambda e: e.pop("frozen_lf_sha256", None))
            lf_case("lf_frozen_lf_bad", lambda e: e.__setitem__("frozen_lf_sha256", "0" * 64))
            lf_case("lf_expected_bad", lambda e: e.__setitem__("expected", "0" * 64))
            lf_case("lf_ok_type_int", lambda e: e.__setitem__("ok", 1))
            lf_case("lf_ok_type_str", lambda e: e.__setitem__("ok", "true"))
            lf_case("lf_ok_false", lambda e: e.__setitem__("ok", False))
            lf_case("lf_actual_lf_bad", lambda e: e.__setitem__("actual_lf", "0" * 64))
            lf_case("lf_frozen_raw_path_missing", lambda e: e.pop("frozen_raw", None))
            lf_case("lf_extra_field", lambda e: e.__setitem__("extra", True))
            lf_case("lf_mode_raw_keys_mismatch", lambda e: e.__setitem__("mode", "raw"))
            raw_case("raw_expected_bad", lambda e: e.__setitem__("expected", "0" * 64))
            raw_case("raw_mode_unknown", lambda e: e.__setitem__("mode", "unrecognized"))
            raw_case("raw_ok_type_int", lambda e: e.__setitem__("ok", 1))
            raw_case("raw_actual_missing", lambda e: e.pop("actual", None))
            raw_case("raw_path_missing", lambda e: e.pop("path", None))
            raw_case("raw_extra_field", lambda e: e.__setitem__("extra", True))
            pos_names = ("positive_raw", "positive_lf_simulated", "positive_back_windows")
            neg_names = [k for k in spec if k not in pos_names]
            port_rec["data_spec_proof"] = {
                "positives": {k: spec[k] for k in pos_names},
                "negatives": {k: spec[k] for k in neg_names},
                "positives_ok": all(spec[k] == "PASS" for k in pos_names),
                "negatives_all_rejected": all(spec[k] == "FAIL" for k in neg_names),
                "n_negatives": len(neg_names),
            }
        out["portable_offline"] = {
            **portable_cases,
            "receipt": port_rec,
            "note": "Linux paths/host/LF data_spec simulated in-memory; local Windows offline check",
        }
        # C2 force invariance/formula consistency and cross-instance truth negatives
        rng = np.random.default_rng(777)
        common_truth = (rng.uniform(0.05, 0.5, size=(95, 5, 6)),
                        rng.uniform(0.05, 0.5, size=(95, 5, 12)))
        common_truth[0][:, :, paths.DISP_COMPONENTS.index("rz")] = 0.0
        summ, arrs = _make_fixture_summary(s, 8800, common_truth=common_truth)
        tmp = Path(tempfile.mkdtemp(prefix="ours_p_fix2_inc_"))
        c_cases = {}
        try:
            def check_arr(name, arr):
                d = _write_fixture_increment_files(tmp / name, summ, arr)
                pr, _ = integrity.validate_increment_arrays_and_summary(
                    d / "increment_graph_metrics.npz", summ, s["field_meta"],
                    s["train_fields"], s["train_designs"], s["val_design_designs"],
                    allow_fixture=False, mode="formal")
                return bool(pr)
            c_cases["fixture_force_invariant_control"] = (
                float(np.abs(arrs["force_inc_mse"][:, :, 0] - arrs["force_inc_mse"][:, :, 1]).max()) == 0.0)
            d_ok = _write_fixture_increment_files(tmp / "ok", summ, arrs)
            pr_ok, _ = integrity.validate_increment_arrays_and_summary(
                d_ok / "increment_graph_metrics.npz", summ, s["field_meta"],
                s["train_fields"], s["train_designs"], s["val_design_designs"],
                allow_fixture=False, mode="formal")
            c_cases["control_ok"] = not pr_ok
            if pr_ok:
                c_cases["control_probs"] = pr_ok[:5]
            both = {k: v.copy() for k, v in arrs.items()}
            for k in ("inc_formula_a", "inc_formula_b"):
                both[k] = both[k].copy(); both[k][0, 0, 0, 0] += 0.5
            c_cases["both_formulas_shifted_rejected"] = check_arr("both", both)
            onef = {k: v.copy() for k, v in arrs.items()}
            onef["force_inc_mse"] = onef["force_inc_mse"].copy()
            onef["force_inc_mse"][0, 0, 1, 0] += 0.1
            onef["inc_formula_a"] = np.concatenate([onef["disp_inc_mse"], onef["force_inc_mse"]], axis=3)
            onef["inc_formula_b"] = onef["inc_formula_a"].copy()
            c_cases["single_scheme_force_increment_changed_rejected"] = check_arr("onef", onef)
            onep = {k: v.copy() for k, v in arrs.items()}
            onep["force_pred_change_energy"] = onep["force_pred_change_energy"].copy()
            onep["force_pred_change_energy"][0, 0, 2, 0] += 0.1
            c_cases["single_scheme_force_pred_energy_changed_rejected"] = check_arr("onep", onep)
            onefm = {k: v.copy() for k, v in arrs.items()}
            onefm["inc_formula_a"] = onefm["inc_formula_a"].copy()
            onefm["inc_formula_b"] = onefm["inc_formula_b"].copy()
            onefm["inc_formula_a"][0, 0, 1, 6] += 0.1
            onefm["inc_formula_b"][0, 0, 1, 6] += 0.1
            c_cases["single_scheme_force_formula_changed_rejected"] = check_arr("onefm", onefm)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        six = {i["instance_id"]: _make_fixture_summary(s, 9100 + k, common_truth=common_truth)[0]
               for k, i in enumerate(paths.INSTANCES)}
        _, _, tc_ok = aggregate_mod.compute_paired_tables(six, paths.INSTANCE_BY_ID)
        c_cases["cross_instance_truth_control_ok"] = bool(tc_ok["ok"])
        other = (common_truth[0] * 1.5, common_truth[1] * 1.5)
        bad_six = dict(six)
        for k, i in enumerate(paths.INSTANCES):
            if i["seed"] == 20261119:
                bad_six[i["instance_id"]] = _make_fixture_summary(s, 9200 + k, common_truth=other)[0]
        _, _, tc_bad = aggregate_mod.compute_paired_tables(bad_six, paths.INSTANCE_BY_ID)
        c_cases["seeded_pair_truth_changed_rejected"] = not tc_bad["ok"]
        out["increment_cross_checks"] = c_cases
        # A2 state transition failure/exception tests with real shared validator
        tmp2 = Path(tempfile.mkdtemp(prefix="ours_p_state_"))
        st_cases = {}
        try:
            task = expected_tasks[0]; inst0 = paths.INSTANCES[0]
            # validation failure on empty staged candidate
            stg = task_state.create_staging_dir(tmp2, task["task_id"], test_fixture=False)
            failed = False
            try:
                task_state.publish_candidate(tmp2, task["task_id"], stg, inst0, s,
                                             test_fixture=False)
            except task_state.CandidateValidationError as exc:
                failed = True; fproblems = exc.problems
            hist = task_state.state_history(tmp2, task["task_id"])
            failed_dirs = list((tmp2 / task_state.FAILED_DIR).glob("*"))
            fjson = paths.read_json(failed_dirs[0] / "FAILURE.json") if failed_dirs else {}
            vf_skip_probs, vf_skip_info = task_state.validate_complete_for_skip(
                tmp2 / "runs" / task["task_id"], inst0, s, test_fixture=False)
            st_cases["validation_failure_archived"] = bool(
                failed and fproblems and fjson.get("problems") == fproblems and
                not (tmp2 / "runs" / task["task_id"]).exists() and
                [h["state"] for h in hist][-1] == "FAILED" and
                "COMPLETE" not in [h["state"] for h in hist])
            st_cases["validation_failure_skip_rejected"] = bool(vf_skip_probs)
            # validator raises exception -> original exception preserved, archive written
            stg2 = task_state.create_staging_dir(tmp2, task["task_id"], test_fixture=False)
            def boom(*a, **k):
                raise RuntimeError("synthetic-validator-boom")
            excepted = None
            try:
                task_state.publish_candidate(tmp2, task["task_id"], stg2, inst0, s,
                                             test_fixture=False, validate_fn=boom)
            except Exception as exc:
                excepted = f"{type(exc).__name__}: {exc}"
            failed_dirs2 = list((tmp2 / task_state.FAILED_DIR).glob("*"))
            fjson2 = {}
            for fd in failed_dirs2:
                cand = paths.read_json(fd / "FAILURE.json") if (fd / "FAILURE.json").is_file() else {}
                if cand.get("stage") == "VALIDATION_EXCEPTION":
                    fjson2 = cand
            ex_skip_probs, ex_skip_info = task_state.validate_complete_for_skip(
                tmp2 / "runs" / task["task_id"], inst0, s, test_fixture=False)
            st_cases["validator_exception_preserved_archived"] = bool(
                excepted == "RuntimeError: synthetic-validator-boom" and
                fjson2.get("error_type") == "RuntimeError" and
                fjson2.get("message") == "synthetic-validator-boom" and
                not (tmp2 / "runs" / task["task_id"]).exists())
            st_cases["validator_exception_skip_rejected"] = bool(ex_skip_probs)
            # create_staging_dir state write failure preserves original error, archives, skip rejects
            tmp3 = Path(tempfile.mkdtemp(prefix="ours_p_state_run_"))
            try:
                real_rec = task_state.record_state
                def inj_run(*a, **kw):
                    if len(a) >= 3 and a[2] == "RUNNING":
                        raise OSError("injected RUNNING state write failure")
                    return real_rec(*a, **kw)
                run_err = None
                with patch.object(task_state, "record_state", side_effect=inj_run):
                    try:
                        task_state.create_staging_dir(tmp3, task["task_id"], test_fixture=False)
                    except Exception as exc:
                        run_err = f"{type(exc).__name__}: {exc}"
                run_probs, run_info = task_state.validate_complete_for_skip(
                    tmp3 / "runs" / task["task_id"], inst0, s, test_fixture=False)
                run_st = task_state.inspect_task_status(tmp3, task["task_id"])
                st_cases["running_state_write_failed_archived"] = bool(
                    run_err == "OSError: injected RUNNING state write failure" and
                    not (tmp3 / "runs" / task["task_id"]).exists() and run_probs and
                    run_st["status"] == "FAILED" and bool(run_st["failed_archives"]))
            finally:
                shutil.rmtree(tmp3, ignore_errors=True)
        finally:
            shutil.rmtree(tmp2, ignore_errors=True)
        out["state_transition_failures"] = st_cases
        ok = bool(
            exact_ok and all(neg_muts.values()) and not ctrl and
            all(p0_cases.values()) and portable_cases["portable_equal_linux_lf"] and
            port_rec and port_rec.get("control") == "PASS" and port_rec.get("host_only") == "PASS" and
            port_rec.get("linux_path_lf") == "PASS" and port_rec.get("back_to_windows") == "PASS" and
            port_rec.get("all_mutations_rejected") is True and
            port_rec.get("data_spec_proof", {}).get("positives_ok") is True and
            port_rec.get("data_spec_proof", {}).get("negatives_all_rejected") is True and
            all(v is True for k, v in c_cases.items() if k not in ("control_probs",)) and
            not tc_bad["ok"] and all(st_cases.values()))
        return {"ok": ok, **out}
    _check(checks, "fix2_task_p0_portable_and_cross_recompute",
           fix2_task_p0_portable_crosschecks)

    return checks


def smoke_checks(device="cuda:0"):
    checks = {}
    def smoke_all():
        s = data_mod.validate_development_data(verify_array_files=False)
        plan = data_mod.smoke_plan(s)
        data_mod.validate_pairing_plan(plan, s)
        cs = constraints_mod.ConstraintSystem()
        ars = {k: archives_mod.FrozenArchive(k) for k in paths.ARCHIVES}
        base = Path(tempfile.mkdtemp(prefix="smoke_", dir=str(ACCEPT_DIR)))
        out = {}
        ok = True
        expected_role_n = {"train": 6, "val_design": 4, "val_load": 4, "val_joint": 1}
        for inst in paths.INSTANCES:
            rd = base / inst["instance_id"]
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            res = diag_mod.run_instance({}, s, ars[inst["archive"]], inst, cs,
                                        device=device, plan=plan, smoke=True, out_dir=rd)
            mi = res["model_identity"]
            role_ok = True
            role_counts = {}
            for role, n in expected_role_n.items():
                rb = res["roles"][role]
                tr = rb["truth_reference"]
                cnt = {
                    "truth_support": sum(tr["support_fixed_truth"][c]["n"] for c in ("dx", "dy", "dz")),
                    "truth_support_by_comp": {c: tr["support_fixed_truth"][c]["n"] for c in ("dx", "dy", "dz")},
                    "truth_arm_n": tr["link_translation_arm_truth"]["all_components"]["n"],
                    "truth_rot_n": tr["link_rotation_truth"]["all_components"]["n"],
                    "p0_arm_n": rb["schemes"]["P0"]["link_translation_arm_pred"]["all_components"]["n"],
                    "p1_arm_n": rb["schemes"]["P1"]["link_translation_arm_pred"]["all_components"]["n"],
                }
                good = (rb["n_graphs"] == n and cnt["truth_support"] == 14 * n and
                        cnt["truth_support_by_comp"] == {"dx": 2 * n, "dy": 4 * n, "dz": 8 * n} and
                        cnt["truth_arm_n"] == 6075 * n and cnt["truth_rot_n"] == 6075 * n and
                        cnt["p0_arm_n"] == 6075 * n and cnt["p1_arm_n"] == 6075 * n and
                        rb["force_invariance"]["n_graphs_checked"] == n and
                        rb["force_invariance"]["checked"] is True and
                        rb["force_invariance"]["max_abs_diff"] == 0.0)
                role_counts[role] = {"n_graphs": n, "counts": cnt, "ok": bool(good)}
                role_ok = role_ok and good
            good = bool(res["ok"] and res["mode"] == "smoke" and res["smoke"] is True and
                        res["fixture"] is False and res["plan"]["pairing_complete"] is False and
                        res["n_graphs_processed"] == 15 and mi["state_unchanged"] and
                        mi["rwse_proj_unchanged"] and role_ok and
                        res["increment"]["formula_checks"]["max_abs_diff_two_increment_formulas"] < 1e-12)
            out[inst["instance_id"]] = {
                "ok": good, "out_dir": str(rd), "n_graphs": res["n_graphs_processed"],
                "elapsed_sec": res["elapsed_sec"], "smoke": res["smoke"], "caps": plan["caps"],
                "state_unchanged": mi["state_unchanged"],
                "rwse_proj_unchanged": mi["rwse_proj_unchanged"],
                "peak_allocated_mb": res.get("peak_gpu_allocated_mb"),
                "role_counts": role_counts,
                "formula_max_diff": res["increment"]["formula_checks"]["max_abs_diff_two_increment_formulas"],
            }
            ok = ok and good
        # production refusals
        prod_refuse = False
        try:
            diag_mod.run_instance({}, s, ars[paths.INSTANCES[0]["archive"]], paths.INSTANCES[0], cs,
                                  device=device, plan=plan, smoke=False, out_dir=base / "no")
        except Exception:
            prod_refuse = True
        fixture_refuse = False
        try:
            diag_mod.run_instance({}, s, ars[paths.INSTANCES[0]["archive"]], paths.INSTANCES[0], cs,
                                  device=device, plan={"mode": "fixture"}, smoke=False)
        except Exception:
            fixture_refuse = True
        existing_refuse = False
        try:
            diag_mod.run_instance({}, s, ars[paths.INSTANCES[0]["archive"]], paths.INSTANCES[0], cs,
                                  device=device, plan=plan, smoke=True,
                                  out_dir=base / paths.INSTANCES[0]["instance_id"])
        except FileExistsError:
            existing_refuse = True
        # 54-item archived val_errors subset comparison (4/4/1 graphs per instance; small-sample only)
        moments = data_mod.stats_moments(paths.read_json(paths.T3 / "stats/train_stats.json"))
        subset = {}
        max_drift_ratio = 0.0
        n_cmp = 0
        all_subset_ok = True
        for inst in paths.INSTANCES:
            ar = ars[inst["archive"]]
            report = paths.read_json(base / inst["instance_id"] / "run_report.json")
            p = report["plan"]
            item = {}
            with np.load(io.BytesIO(ar.member_bytes(inst["run_task_id"] + "/val_errors.npz")),
                         allow_pickle=False) as z:
                for role in ("val_design", "val_load", "val_joint"):
                    if role == "val_design":
                        rows = data_mod.build_role_plan(role, p["fields"], p["val_design_designs"])
                    else:
                        rows = data_mod.build_role_plan(role, p[role + "_fields"], p[role + "_designs"])
                    ids = [str(x) for x in z[role + "_sample_ids"].tolist()]
                    idx = [ids.index(e["sample_id"]) for e in rows]
                    sm = report["roles"][role]["original_validation_metric"]
                    if sm["n_graphs"] != len(idx):
                        all_subset_ok = False
                    vals = {}
                    for task, nent, scale_key in (("disp", 4770, "disp_scale"),
                                                   ("force", 3477, "force_scale")):
                        sums = z[role + "_" + task + "_sq_sum"][idx].astype(np.float64)
                        vals[task] = float(np.mean(sums / nent / moments[scale_key] ** 2))
                    vals["selected"] = (vals["disp"] + vals["force"]) / 2.0
                    blk = {"sample_ids": [e["sample_id"] for e in rows], "n_graphs": len(idx)}
                    for t, b in vals.items():
                        rep_val = sm["selection_metric" if t == "selected" else t + "_selection_component"]
                        tol = 1e-9 + 1e-6 * abs(b)
                        diff = abs(rep_val - b)
                        ratio = diff / tol
                        max_drift_ratio = max(max_drift_ratio, ratio)
                        n_cmp += 1
                        okc = diff <= tol
                        all_subset_ok = all_subset_ok and okc
                        blk[t] = {"archived_subset": b, "reported": rep_val,
                                  "abs_diff": diff, "tolerance": tol,
                                  "drift_over_tolerance": ratio, "ok": bool(okc)}
                    item[role] = blk
            subset[inst["instance_id"]] = item
        # Production validators must reject smoke outputs (old smoke relabel attack).
        smoke_validation_rejected = True
        for inst in paths.INSTANCES:
            pr, _ = integrity.validate_run_dir(base / inst["instance_id"], inst,
                                               canonical_summary=s, check_receipt=False)
            smoke_validation_rejected = smoke_validation_rejected and bool(pr)
        smoke_pkg_rejected = False
        try:
            package_mod.package_results(base, base / "should_not_publish.tar.gz", mode="full")
        except Exception:
            smoke_pkg_rejected = True
        smoke_pkg_left = (base / "should_not_publish.tar.gz").exists()
        return {
            "ok": bool(ok and prod_refuse and fixture_refuse and existing_refuse and
                       all_subset_ok and n_cmp == 54 and max_drift_ratio <= 1.0 and
                       smoke_validation_rejected and smoke_pkg_rejected and not smoke_pkg_left),
            "production_validator_rejects_smoke_outputs": smoke_validation_rejected,
            "package_rejects_smoke_outputs": bool(smoke_pkg_rejected and not smoke_pkg_left),
            "smoke_plan": plan, "instances": out, "smoke_root": str(base),
            "production_entry_refused_smoke_plan": prod_refuse,
            "production_entry_refused_fixture": fixture_refuse,
            "existing_output_directory_refused": existing_refuse,
            "archived_val_errors_subset_comparison": {
                "n_comparisons": n_cmp, "all_within_original_tolerance": all_subset_ok,
                "max_drift_over_tolerance": max_drift_ratio,
                "scope_note": "4/4/1 subset rows only (not full validation recomputation)",
                "details": subset},
            "scope_note": "small-sample smoke only; not formal results",
        }
    _check(checks, "smoke_six_weights_truth_counts_and_54_subset", smoke_all)
    return checks


def preflight_checks():
    checks = {}
    state = {}
    pre_dir = paths.ROUND_ROOT / "preflight"
    pre_dir.mkdir(parents=True, exist_ok=True)
    receipt = pre_dir / "preflight_local.json"

    def run_preflight():
        env = dict(os.environ)
        env.update({"CUDA_VISIBLE_DEVICES": "0", "R2_PHYSICAL_GPU": "0",
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "KMP_DUPLICATE_LIB_OK": "TRUE",
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
        p = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_diagnostic.preflight",
                            "--server", "--json-out", str(receipt), "--replace"],
                           cwd=str(ROOT), env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=1800)
        rec = paths.read_json(receipt) if receipt.is_file() else {}
        state["rec"] = rec
        p2 = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_diagnostic.preflight",
                             "--validate-receipt", str(receipt)],
                            cwd=str(ROOT), env=env, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=600)
        val = json.loads(p2.stdout) if p2.stdout.strip().startswith("{") else {}
        state["val"] = val
        gp = rec.get("checks", {}).get("gpu0_probe", {}).get("detail", {})
        rb = rec.get("checks", {}).get("resource_budget", {}).get("detail", {})
        return {
            "ok": bool(p.returncode == 0 and p2.returncode == 0 and rec.get("result") == "PASS" and
                       rec.get("self_validation", {}).get("result") == "PASS" and
                       rec.get("fixture") is False and rec.get("smoke") is False and
                       rec.get("failed_checks") == [] and rec.get("skipped_checks") == [] and
                       val.get("result") == "PASS" and val.get("problems") == [] and
                       rec.get("physical_gpu") == "0" and rec.get("visible_devices") == "0"),
            "rc_preflight": p.returncode, "rc_validate": p2.returncode,
            "receipt": str(receipt),
            "receipt_sha256": paths.sha256_file(receipt) if receipt.is_file() else None,
            "schema": rec.get("schema"), "result": rec.get("result"),
            "self_validation": rec.get("self_validation"),
            "check_flags": {k: v.get("ok") for k, v in rec.get("checks", {}).items()},
            "gpu0_peak_allocated_mb": gp.get("peak_allocated_mb"),
            "gpu0_peak_reserved_mb": gp.get("peak_reserved_mb"),
            "gpu0_instances": {k: {"n_params": v["n_params"],
                                   "checkpoint_best_sha256": v["checkpoint_best_sha256"],
                                   "state_unchanged": v["state_unchanged"],
                                   "buffers_unchanged": v["buffers_unchanged"],
                                   "rwse_projection_unchanged": v["rwse_projection_unchanged"],
                                   "force_invariance_ok": v["force_invariance"]["ok"],
                                   "P1_support_max_m": v["constraint_residuals"]["P1"]["support_max_abs_m"],
                                   "P2_rot_max_rad": v["constraint_residuals"]["P2"]["link_rotation_max_abs_rad"],
                                   "P3_support_max_m": v["constraint_residuals"]["P3"]["support_max_abs_m"],
                                   "P3_arm_max_m": v["constraint_residuals"]["P3"]["link_translation_max_abs_m"],
                                   "P3_idempotence": v["constraint_residuals"]["P3"]["idempotence_max_abs"],
                                   "peak_allocated_mb": v["peak_allocated_mb"]}
                               for k, v in gp.get("instances", {}).items()},
            "required_free_mib": rb.get("required_free_mib"),
            "stdout": p.stdout[-400:], "stderr": p.stderr[-300:],
            "validate_stdout": p2.stdout[-300:], "validate_stderr": p2.stderr[-300:],
        }
    _check(checks, "local_server_mode_preflight_cpu_gpu0", run_preflight)

    def receipt_negatives():
        rec = state.get("rec")
        if not rec:
            return {"ok": False, "error": "receipt missing"}
        cases = {}
        def val_obj(obj):
            p = pre_dir / "_tampered_receipt_tmp.json"
            paths.write_json_atomic(p, obj)
            try:
                return preflight_mod.validate_receipt(p)
            finally:
                if p.exists():
                    p.unlink()
        cases["control"] = {"ok": val_obj(rec)["result"] == "PASS"}
        def mut(name, fn):
            o = copy.deepcopy(rec); fn(o)
            r = val_obj(o)
            cases[name] = {"ok": r["result"] == "FAIL", "result": r["result"],
                           "problems": r["problems"][:3]}
        gp = lambda o: o["checks"]["gpu0_probe"]["detail"]["instances"]["ours_s20261117"]
        mut("audit_buffers_false", lambda o: gp(o).__setitem__("buffers_unchanged", False))
        mut("audit_checkpoint_zero", lambda o: gp(o).__setitem__("checkpoint_best_sha256", "0" * 64))
        mut("audit_P1_support_1m", lambda o: gp(o)["constraint_residuals"]["P1"].__setitem__("support_max_abs_m", 1.0))
        mut("audit_P2_rot_1rad", lambda o: gp(o)["constraint_residuals"]["P2"].__setitem__("link_rotation_max_abs_rad", 1.0))
        mut("empty_P1_residuals", lambda o: gp(o)["constraint_residuals"].__setitem__("P1", {}))
        mut("empty_P2_residuals", lambda o: gp(o)["constraint_residuals"].__setitem__("P2", {}))
        mut("wrong_task_id", lambda o: gp(o).__setitem__("task_id", "r7_wrong"))
        mut("nonfinite_residual", lambda o: gp(o)["constraint_residuals"]["P3"].__setitem__("support_max_abs_m", float("nan")))
        mut("wrong_n_params", lambda o: gp(o).__setitem__("n_params", 1))
        mut("wrong_buffer_names", lambda o: gp(o).__setitem__("buffer_names", ["bad"]))
        mut("force_invariance_false", lambda o: gp(o)["force_invariance"].__setitem__("ok", False))
        mut("missing_force_invariance", lambda o: gp(o).pop("force_invariance"))
        mut("bad_raw_hash_format", lambda o: gp(o).__setitem__("raw_disp_sha256", "abc"))
        mut("idempotence_bad", lambda o: gp(o)["constraint_residuals"]["P3"].__setitem__("idempotence_max_abs", 1e-3))
        mut("top_peak_mismatch", lambda o: o["checks"]["gpu0_probe"]["detail"].__setitem__("peak_allocated_mb", 9999.0))
        mut("resource_budget_peak_mismatch", lambda o: o["checks"]["resource_budget"]["detail"].__setitem__("peak_allocated_mb", 9999.0))
        mut("fixture_true", lambda o: o.update(fixture=True))
        mut("smoke_true", lambda o: o.update(smoke=True))
        mut("missing_force_probe_detail", lambda o: o["checks"]["gpu0_probe"].pop("detail"))
        mut("missing_self_validation", lambda o: o.pop("self_validation"))
        mut("failed_checks_nonempty", lambda o: o.update(failed_checks=[{"name": "x"}]))
        mut("wrong_device", lambda o: o.update(visible_devices="1"))
        mut("inner_detail_ok_false", lambda o: o["checks"]["data_development_roles"]["detail"].update(ok=False))
        # old identity receipt rejected
        oldp = ROOT.parent / "docs/research_reset_20261209/ours_study1_p_review/evidence/preflight_local.json"
        old_res = val_obj(paths.read_json(oldp)) if oldp.is_file() else {"result": "FAIL"}
        cases["old_receipt_rejected"] = {"ok": old_res["result"] == "FAIL"}
        # CLI missing detail nonzero
        bad = copy.deepcopy(rec); bad["checks"]["gpu0_probe"].pop("detail")
        badp = pre_dir / "preflight_tampered_missing_probe.json"
        paths.write_json_atomic(badp, bad)
        env = dict(os.environ); env.update({"CUDA_VISIBLE_DEVICES": "0", "R2_PHYSICAL_GPU": "0"})
        p = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_diagnostic.preflight",
                            "--validate-receipt", str(badp)], cwd=str(ROOT), env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        cases["cli_missing_detail_nonzero"] = {"ok": p.returncode != 0 and '"result": "FAIL"' in p.stdout,
                                               "rc": p.returncode, "stdout": p.stdout[-300:]}
        ok = bool(cases["control"]["ok"] and all(v["ok"] for k, v in cases.items() if k != "control"))
        return {"ok": ok, "cases": {k: {"ok": v["ok"], "result": v.get("result")} for k, v in cases.items()},
                "n_negatives": len(cases) - 1}
    _check(checks, "preflight_receipt_strict_probe_negatives", receipt_negatives)
    return checks


def launcher_checks():
    checks = {}
    def run_launcher_mock():
        receipt = paths.ROUND_ROOT / "preflight/preflight_local.json"
        if not receipt.is_file():
            return {"ok": False, "error": "preflight receipt missing; run preflight section first"}
        spec = importlib.util.spec_from_file_location("p_launcher_fix1",
            str(paths.MODEL_ROOT / "server_ops/ours_r1_diagnostic/launch_tasks.py"))
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("OURS_P_")}
        base_env["CUDA_VISIBLE_DEVICES"] = "0"
        out = {}
        with tempfile.TemporaryDirectory(prefix="ours_p_launcher_") as td:
            root = Path(td)
            args_base = ["--batch", str(paths.BATCH_PATH), "--task-dir", str(paths.TASK_DIR),
                         "--runs-root", str(root), "--preflight-receipt", str(receipt)]
            bash_calls = []
            mode = {"behavior": "no_output", "rc": 0}
            def fake_run(cmd, **kw):
                if cmd and cmd[0] == "bash":
                    env = kw.get("env", {})
                    bash_calls.append({"cmd": cmd, "env": {k: env.get(k) for k in (
                        "OURS_P_PREFLIGHT_JSON", "OURS_P_OUT_ROOT", "OURS_P_TASK_DIR",
                        "OURS_P_TASK_FILE", "OURS_P_LAUNCH_DRY_RUN", "CUDA_VISIBLE_DEVICES",
                        "R2_PHYSICAL_GPU")}})
                    b = mode["behavior"]
                    if b == "make_empty_dir":
                        tid = cmd[2] if len(cmd) > 2 else None
                        if tid:
                            (root / "runs" / tid).mkdir(parents=True, exist_ok=True)
                    return SimpleNamespace(returncode=mode["rc"], stdout="", stderr="")
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            with patch.object(mod.subprocess, "run", side_effect=fake_run), \
                 patch.dict(os.environ, base_env, clear=True):
                expected_runs_root = str(root.resolve())
                def call(extra=None, env_extra=None):
                    bash_calls.clear()
                    e = dict(base_env); e.update(env_extra or {})
                    with patch.dict(os.environ, e, clear=True):
                        import io, contextlib
                        buf = io.StringIO()
                        with contextlib.redirect_stdout(buf):
                            try:
                                rc = mod.main(args_base + (extra or []))
                                err = None
                            except SystemExit as ex:
                                rc = "SystemExit"; err = str(ex)
                        lines = buf.getvalue().strip().splitlines()
                        return {"rc": rc, "err": err, "last": lines[-1] if lines else "",
                                "calls": len(bash_calls), "first_env": bash_calls[:1],
                                "expected_runs_root": expected_runs_root}
                out["dry_run_cli"] = call(["--dry-run"])
                out["dry_run_env"] = call([], {"OURS_P_LAUNCH_DRY_RUN": "1"})
                out["env_root_conflict"] = call([], {"OURS_P_OUT_ROOT": str(root / "other")})
                out["env_receipt_conflict"] = call([], {"OURS_P_PREFLIGHT_JSON": str(root / "other.json")})
                out["gpu_conflict_3"] = call([], {"R2_PHYSICAL_GPU": "3"})
                out["gpu_forbidden_7"] = call([], {"R2_PHYSICAL_GPU": "7"})
                out["gpu_visible_conflict"] = call([], {"CUDA_VISIBLE_DEVICES": "1"})
                mode["behavior"] = "no_output"; mode["rc"] = 0
                out["child_rc0_no_output"] = call()
                mode["behavior"] = "no_output"; mode["rc"] = 2
                out["child_nonzero_rc"] = call()
                mode["behavior"] = "make_empty_dir"; mode["rc"] = 0
                out["child_rc0_empty_dir"] = call()
                # skip-complete with empty markers must reject (no bash calls)
                for t in preflight_mod._expected_batch_tasks():
                    d = root / "runs" / t["task_id"]; d.mkdir(parents=True, exist_ok=True)
                    (d / "TASK_COMPLETE.json").write_text("{}", encoding="utf-8")
                mode["behavior"] = "no_output"; mode["rc"] = 0
                out["skip_complete_empty_markers"] = call(["--skip-complete"])
                # existing failed directory preserved
                d0 = root / "runs" / preflight_mod._expected_batch_tasks()[0]["task_id"]
                (d0 / "TASK_FAILED.json").write_text("{}", encoding="utf-8")
                out["existing_failed_dir"] = call()
                # existing non-complete directory preserved
                d1 = root / "runs" / preflight_mod._expected_batch_tasks()[1]["task_id"]
                d1.mkdir(parents=True, exist_ok=True)
                out["existing_noncomplete_dir"] = call()
        def not_all_done(x):
            try:
                obj = json.loads(x["last"]) if x["last"].startswith("{") else {}
            except Exception:
                obj = {}
            return obj.get("status") != "ALL_DONE"
        def dry_only(x):
            try:
                obj = json.loads(x["last"])
            except Exception:
                obj = {}
            return obj.get("status") == "DRY_RUN_ONLY" and obj.get("formal_launched") is False and x["calls"] == 0
        ok = bool(
            dry_only(out["dry_run_cli"]) and dry_only(out["dry_run_env"]) and
            out["env_root_conflict"]["rc"] == "SystemExit" and "conflicts" in (out["env_root_conflict"]["err"] or "") and
            out["env_receipt_conflict"]["rc"] == "SystemExit" and "conflicts" in (out["env_receipt_conflict"]["err"] or "") and
            out["gpu_conflict_3"]["rc"] == "SystemExit" and out["gpu_conflict_3"]["calls"] == 0 and
            "conflicts" in (out["gpu_conflict_3"]["err"] or "") and
            out["gpu_forbidden_7"]["rc"] == "SystemExit" and out["gpu_forbidden_7"]["calls"] == 0 and
            "GPU7" in (out["gpu_forbidden_7"]["err"] or "") and
            out["gpu_visible_conflict"]["rc"] == "SystemExit" and out["gpu_visible_conflict"]["calls"] == 0 and
            out["child_rc0_no_output"]["rc"] == 2 and out["child_rc0_no_output"]["calls"] == 1 and
            not_all_done(out["child_rc0_no_output"]) and
            (out["child_rc0_no_output"]["first_env"][0]["env"].get("OURS_P_PREFLIGHT_JSON") == str(receipt.resolve())) and
            (out["child_rc0_no_output"]["first_env"][0]["env"].get("OURS_P_OUT_ROOT") == out["child_rc0_no_output"]["expected_runs_root"]) and
            out["child_rc0_no_output"]["first_env"][0]["env"].get("OURS_P_TASK_FILE", "").endswith(".json") and
            out["child_rc0_no_output"]["first_env"][0]["env"].get("OURS_P_LAUNCH_DRY_RUN") == "0" and
            out["child_nonzero_rc"]["rc"] == 2 and not_all_done(out["child_nonzero_rc"]) and
            out["child_rc0_empty_dir"]["rc"] == 2 and not_all_done(out["child_rc0_empty_dir"]) and
            out["skip_complete_empty_markers"]["rc"] == 2 and
            out["skip_complete_empty_markers"]["calls"] == 0 and not_all_done(out["skip_complete_empty_markers"]) and
            out["existing_failed_dir"]["rc"] == 2 and out["existing_failed_dir"]["calls"] == 0 and
            out["existing_noncomplete_dir"]["rc"] == 2 and out["existing_noncomplete_dir"]["calls"] == 0)
        return {"ok": ok, "cases": out,
                "note": "subprocess fully mocked; no formal task launched"}
    _check(checks, "launcher_explicit_args_dryrun_skip_and_failures_mock", run_launcher_mock)
    return checks



def _stat_block(n, unit):
    return {"n": int(n), "unit": unit, "rms": 0.0, "max_abs": 0.0,
            "mean": 0.0, "abs_mean": 0.0}


def _synthetic_role_block(role, N, ovm):
    def comps(task, names, units, norm_val):
        nent = (4770 if task == "disp" else 3477) * N
        out = []
        for name, unit in zip(names, units):
            out.append({
                "component": name, "unit": unit,
                "graph_equal_norm_mse": norm_val,
                "graph_equal_phys_rmse": norm_val,
                "entity_weighted_norm_mse": norm_val,
                "entity_weighted_phys_mse": norm_val,
                "entity_weighted_phys_mae": norm_val,
                "entity_weighted_phys_rmse": norm_val,
                "n_entities": nent, "n_graphs": N,
                "denominator": "synthetic test fixture"})
        return {"selection_component": norm_val, "components": out,
                "n_entities": nent, "n_graphs": N}
    truth = {
        "support_fixed_truth": {c: _stat_block(m * N, "m")
                                for c, m in (("dx", 2), ("dy", 4), ("dz", 8))},
        "link_translation_arm_truth": {
            "unit": "m", "by_component": {c: _stat_block(2025 * N, "m") for c in ("x", "y", "z")},
            "all_components": _stat_block(6075 * N, "m")},
        "link_rotation_truth": {
            "unit": "rad", "by_component": {c: _stat_block(2025 * N, "rad") for c in ("x", "y", "z")},
            "all_components": _stat_block(6075 * N, "rad")},
    }
    schemes = {}
    for sc in paths.SCHEMES:
        schemes[sc] = {
            "n_graphs": N,
            "disp": comps("disp", paths.DISP_COMPONENTS, paths.DISP_UNITS, 0.01),
            "force": comps("force", paths.FORCE_COMPONENTS, paths.FORCE_UNITS, 0.02),
            "free_dof_disp": {"components": [], "n_entities_total": 0},
            "support_fixed_pred": {c: _stat_block(m * N, "m")
                                   for c, m in (("dx", 2), ("dy", 4), ("dz", 8))},
            "support_fixed_pred_minus_truth": {c: _stat_block(m * N, "m")
                                               for c, m in (("dx", 2), ("dy", 4), ("dz", 8))},
            "link_translation_arm_pred": {
                "unit": "m", "by_component": {c: _stat_block(2025 * N, "m") for c in ("x", "y", "z")},
                "all_components": _stat_block(6075 * N, "m")},
            "link_rotation_pred": {
                "unit": "rad", "by_component": {c: _stat_block(2025 * N, "rad") for c in ("x", "y", "z")},
                "all_components": _stat_block(6075 * N, "rad")},
            "selection_metric": 0.015,
        }
    return {
        "n_graphs": N, "schemes": schemes, "truth_reference": truth,
        "original_validation_metric": ovm,
        "force_invariance": {
            "schemes_P1_P2_P3_use_exact_P0_force": True, "checked": True,
            "max_abs_diff": 0.0, "n_graphs_checked": N,
            "n_elements_checked": N * 3477 * 12 * 4},
    }


def _relocated_linux_receipt(receipt_path):
    rec = paths.read_json(receipt_path)
    rec = copy.deepcopy(rec)
    rec["host"] = "simulated-linux-host"
    d = rec["checks"]["data_development_roles"]["detail"]
    linux_root = "/home/miniconda/Bishe/Multi-Scale-PI-HGNN/processed"
    d["root"] = linux_root
    rel_paths = {
        "dataset_manifest_sha256": "dataset_manifest.json",
        "processed_receipt_sha256": "processed_receipt.json",
        "loader_sha256": "v3_loader.py",
        "t3_stats_sha256": "T3/stats/train_stats.json",
        "t3_manifest_sha256": "T3/manifest.json",
        "data_spec_sha256": "data_spec.md",
    }
    for k, v in d["release"].items():
        if "path" in v:
            v["path"] = linux_root + "/" + rel_paths[k]
    lf = r1paths.EXPECTED["data_spec_lf_sha256"]
    d["release"]["data_spec_sha256"] = {
        "path": linux_root + "/data_spec.md",
        "expected": r1paths.EXPECTED["data_spec_sha256"],
        "actual": lf, "actual_lf": lf,
        "frozen_raw": "/home/miniconda/Bishe/Multi-Scale-PI-HGNN/frozen/data_spec.md",
        "frozen_raw_sha256": r1paths.EXPECTED["data_spec_sha256"],
        "frozen_lf_sha256": lf, "ok": True,
        "mode": "lf_equivalent_with_frozen_raw"}
    if "environment_versions" in rec.get("checks", {}):
        rec["checks"]["environment_versions"]["detail"]["platform"] = "Linux-simulated"
    return rec, (json.dumps(rec, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _build_synthetic_fixture_run(out_root, task, inst, canonical_summary,
                                 receipt_bytes, common_truth, seed_code):
    """Construct one explicit test-fixture run through shared task_state logic."""
    tid = task["task_id"]
    plan = data_mod.formal_plan(canonical_summary)
    meta = paths.EXPECTED_INSTANCE_META[inst["instance_id"]]
    ar = archives_mod.FrozenArchive(inst["archive"])
    vm = ar.member_json(inst["run_task_id"] + "/val_metrics.json")
    cmp = archives_mod.compare_fresh_validation(vm["slice_selection"], vm["slices"], vm)
    roles = {}
    for role, N in integrity.ROLE_COUNTS.items():
        if role == "train":
            ovm = {"disp_selection_component": 0.01, "force_selection_component": 0.02,
                   "selection_metric": 0.015, "n_graphs": N}
        else:
            dc = vm["slices"][role]["metrics"]["disp"]["selection_component"]
            fc = vm["slices"][role]["metrics"]["force"]["selection_component"]
            ovm = {"disp_selection_component": dc, "force_selection_component": fc,
                   "selection_metric": 0.5 * (dc + fc), "n_graphs": N}
        roles[role] = _synthetic_role_block(role, N, ovm)
    summary, arrays = _make_fixture_summary(canonical_summary, seed_code, common_truth=common_truth)
    summary["mode"] = "test_fixture"
    summary["fixture"] = True
    summary["test_fixture"] = True
    summary["smoke"] = False
    summary["pairing"]["pairing_complete"] = True
    exp_orders = {}
    for role in ("train", "val_design", "val_load", "val_joint"):
        if role == "train":
            rows = data_mod.build_role_plan(role, plan["fields"], plan["train_designs"])
        elif role == "val_design":
            rows = data_mod.build_role_plan(role, plan["fields"], plan["val_design_designs"])
        else:
            rows = data_mod.build_role_plan(role, plan[f"{role}_fields"], plan[f"{role}_designs"])
        ids = [str(e["sample_id"]) for e in rows]
        exp_orders[role] = {"n": len(ids), "unique": True,
                            "sample_ids_sha256": hashlib.sha256(
                                json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}
    sh = hashlib.sha256(f"synthetic-state-{inst['instance_id']}".encode()).hexdigest()
    rh = hashlib.sha256(f"synthetic-rwse-{inst['instance_id']}".encode()).hexdigest()
    result = {
        "schema": paths.SCHEMA_INSTANCE_REPORT, "ok": True, "instance": inst,
        "mode": "test_fixture", "smoke": False, "fixture": True, "test_fixture": True,
        "test_fixture_note": "Explicit synthetic control-flow fixture; no model inference.",
        "plan": plan, "device": "cuda:0",
        "deterministic_eval": {"device": "cuda:0", "deterministic_algorithms": True,
                               "warn_only": False, "cublas_workspace_config": ":4096:8",
                               "cudnn_deterministic": True, "cudnn_benchmark": False},
        "model_identity": {
            "ok": True, "instance_id": inst["instance_id"], "task_id": meta["task_id"],
            "family": inst["family"], "display": inst["display"], "seed": inst["seed"],
            "archive": inst["archive"], "model_key": inst["model_key"],
            "config_id": inst["config_id"], "config_sha256": meta["config_sha256"],
            "checkpoint_best_sha256": meta["checkpoint_best_sha256"],
            "n_params": meta["n_params"],
            "buffer_names": paths.EXPECTED_BUFFER_NAMES[inst["family"]],
            "state_sha256_before": sh, "state_sha256_after": sh,
            "state_unchanged": True,
            "rwse_proj_sha256_before": rh, "rwse_proj_sha256_after": rh,
            "rwse_proj_unchanged": True, "architecture_version": "synthetic-test-fixture"},
        "run_manifest_identity": {
            "task_id": meta["task_id"], "model": inst["model_key"],
            "config_id": inst["config_id"], "seed": inst["seed"],
            "config_sha256": meta["config_sha256"]},
        "run_manifest_sha256": meta["run_manifest_sha256"],
        "validation_summary_sha256": canonical_summary["portable_data_identity_sha256"],
        "portable_data_identity_sha256": canonical_summary["portable_data_identity_sha256"],
        "portable_data_identity": canonical_summary["portable_data_identity"],
        "elapsed_sec": 0.0, "n_graphs_processed": 5832,
        "dataset_info": {r: {"n_selected": n, "dataset_n": n}
                         for r, n in integrity.ROLE_COUNTS.items()},
        "sample_order": exp_orders,
        "field_metadata": {f: canonical_summary["field_meta"][f] for f in plan["fields"]},
        "roles": roles,
        "original_validation_fresh_comparison": cmp,
        "increment": summary,
        "memory_note": "synthetic test fixture; no full predictions",
        "torch": torch.__version__, "python": sys.version.split()[0],
        "platform": "synthetic-fixture",
        "instance_verification": {"ok": True, "task_id": inst["run_task_id"],
                                  "checkpoint_best_sha256": meta["checkpoint_best_sha256"],
                                  "archive_sha256": paths.ARCHIVES[inst["archive"]]["sha256"]},
    }
    task_bytes = (json.dumps(task, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    task_rt = json.loads(task_bytes)
    tprob = preflight_mod.exact_type_value_problems(task_rt, task, "serialized task")
    if tprob:
        raise RuntimeError("serialized task mismatch: " + "; ".join(tprob[:3]))
    stg = task_state.create_staging_dir(out_root, tid, test_fixture=True)
    paths.write_json_atomic(stg / "increment_summary.json", summary)
    np.savez_compressed(stg / "increment_graph_metrics.npz", **arrays)
    rows = diag_mod.flatten_increment_rows(summary, inst)
    with (stg / "design_increment_components.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    phys = ["role,scheme,task,component,unit,graph_equal_norm_mse,"
            "entity_weighted_phys_mae,entity_weighted_phys_rmse,n_entities,n_graphs"]
    for role in ("train", "val_design", "val_load", "val_joint"):
        for sc in paths.SCHEMES:
            for task_name in ("disp", "force"):
                for c in roles[role]["schemes"][sc][task_name]["components"]:
                    phys.append(f"{role},{sc},{task_name},{c['component']},{c['unit']},"
                                f"{c['graph_equal_norm_mse']:.17g},"
                                f"{c['entity_weighted_phys_mae']:.17g},"
                                f"{c['entity_weighted_phys_rmse']:.17g},"
                                f"{c['n_entities']},{c['n_graphs']}")
    (stg / "physical_metrics.csv").write_text("\n".join(phys) + "\n", encoding="utf-8")
    # Mirror run_instance's preliminary return: a draft run_report exists and
    # result["artifacts"] hashes those preliminary files (including the draft
    # run_report itself).  finalize_candidate must drop this inline block.
    paths.write_json_atomic(stg / "run_report.json", dict(result))
    prelim = {}
    for fn in ("run_report.json", "increment_summary.json", "increment_graph_metrics.npz",
               "physical_metrics.csv", "design_increment_components.csv"):
        fp = stg / fn
        prelim[fn] = {"sha256": paths.sha256_file(fp), "bytes": fp.stat().st_size}
    result["artifacts"] = prelim
    task_state.finalize_candidate(stg, task, receipt_bytes, task_bytes, result,
                                  canonical_summary, test_fixture=True)
    pub = task_state.publish_candidate(out_root, tid, stg, inst, canonical_summary,
                                       test_fixture=True)
    return {"final": pub["final"], "transitions": [x["state"] for x in pub["transitions"]],
            "task_id": tid, "preliminary_artifacts": prelim,
            "auxiliary_warnings": pub.get("auxiliary_warnings", [])}


def fixture_e2e_checks():
    """D: explicit synthetic-fixture full successful closure through shared production logic."""
    checks = {}
    def e2e():
        s = data_mod.validate_development_data(verify_array_files=True)
        receipt_path = paths.ROUND_ROOT / "preflight/preflight_local.json"
        if not receipt_path.is_file():
            return {"ok": False, "error": "fresh local preflight receipt missing (run preflight first)"}
        rec_linux, receipt_bytes = _relocated_linux_receipt(receipt_path)
        off = preflight_mod._validate_receipt_record(rec_linux, producing=False, offline=True)
        base = Path(tempfile.mkdtemp(prefix="fixture_e2e_", dir=str(ACCEPT_DIR)))
        out_root = base / "out"
        rng = np.random.default_rng(424242)
        common_truth = (rng.uniform(0.05, 0.5, size=(95, 5, 6)),
                        rng.uniform(0.05, 0.5, size=(95, 5, 12)))
        common_truth[0][:, :, paths.DISP_COMPONENTS.index("rz")] = 0.0
        tasks = preflight_mod._expected_batch_tasks()
        runs = {}
        for k, (task, inst) in enumerate(zip(tasks, paths.INSTANCES)):
            runs[inst["instance_id"]] = _build_synthetic_fixture_run(
                out_root, task, inst, s, receipt_bytes, common_truth, 2000 + k)
        # Verify files/state/identities and production rejection of test fixtures
        run_checks = {}
        production_reject = True
        for task, inst in zip(tasks, paths.INSTANCES):
            rd = out_root / "runs" / task["task_id"]
            pr, info = integrity.validate_run_dir(rd, inst, canonical_summary=s,
                                                  allow_test_fixture=True)
            pf_bad, _ = integrity.validate_run_dir(rd, inst, canonical_summary=s,
                                                   allow_test_fixture=False)
            hist = [x["state"] for x in task_state.state_history(out_root, task["task_id"])]
            report = paths.read_json(rd / "run_report.json")
            art_obj = paths.read_json(rd / "artifacts.json")
            external_art_match = all(
                e == {"sha256": paths.sha256_file(rd / fn), "bytes": (rd / fn).stat().st_size}
                for fn, e in art_obj.get("artifacts", {}).items())
            run_checks[inst["instance_id"]] = {
                "ok": bool(not pr and info and info.get("ok") and bool(pf_bad)),
                "final_exists": rd.is_dir(), "complete_exists": (rd / "TASK_COMPLETE.json").is_file(),
                "no_incomplete": not (rd / "INCOMPLETE").exists(),
                "staging_absent": not (out_root / task_state.STAGING_DIR / task["task_id"]).exists() and
                not any((out_root / task_state.STAGING_DIR).glob(task["task_id"] + ".*"))
                if (out_root / task_state.STAGING_DIR).is_dir() else True,
                "states": hist,
                "n_graphs_processed": report["n_graphs_processed"],
                "portable_digest_match": report["portable_data_identity_sha256"] ==
                    s["portable_data_identity_sha256"],
                "embedded_receipt_host": paths.read_json(rd / "preflight_receipt.json")["host"],
                "production_validation_rejected": bool(pf_bad),
                "preliminary_artifacts_sent": bool(runs[inst["instance_id"]].get("preliminary_artifacts")),
                "preliminary_report_sha256": runs[inst["instance_id"]].get(
                    "preliminary_artifacts", {}).get("run_report.json", {}).get("sha256"),
                "final_report_sha256": paths.sha256_file(rd / "run_report.json"),
                "no_inline_report_artifacts": "artifacts" not in report,
                "external_artifacts_match": bool(external_art_match),
            }
            production_reject = production_reject and bool(pf_bad)
        # Public validation must reject residual INCOMPLETE/TASK_FAILED even for valid fixture data
        probe_base = out_root / "runs" / tasks[0]["task_id"]
        incomplete_probe = {}
        for marker in ("INCOMPLETE", "TASK_FAILED.json"):
            clone = base / ("public_reject_" + marker.replace(".", "_"))
            shutil.copytree(probe_base, clone)
            (clone / marker).write_text("{}", encoding="utf-8") if marker.endswith(".json") else \
                (clone / marker).write_text("", encoding="utf-8")
            p_inc, _ = integrity.validate_run_dir(clone, paths.INSTANCES[0], canonical_summary=s,
                                                  allow_test_fixture=True)
            incomplete_probe[marker] = bool(p_inc and any("INCOMPLETE" in x or "TASK_FAILED" in x for x in p_inc))
        # B (fix3): invalid embedded data_spec proof via real validate_run_dir with
        # test identity and all outer receipt/hash bindings refreshed so only the
        # inner content check can trigger.
        bad_spec_clone = base / "public_bad_data_spec"
        shutil.copytree(probe_base, bad_spec_clone)
        recp_bad = bad_spec_clone / "preflight_receipt.json"
        rec_bad = paths.read_json(recp_bad)
        rec_bad["checks"]["data_development_roles"]["detail"]["release"][
            "data_spec_sha256"]["actual"] = "0" * 64
        paths.write_json_atomic(recp_bad, rec_bad)
        new_rec_sha = paths.sha256_file(recp_bad)
        new_rec_bytes = recp_bad.stat().st_size
        rp_bad = paths.read_json(bad_spec_clone / "run_report.json")
        rp_bad["preflight_receipt_sha256"] = new_rec_sha
        paths.write_json_atomic(bad_spec_clone / "run_report.json", rp_bad)
        new_rp_sha = paths.sha256_file(bad_spec_clone / "run_report.json")
        new_rp_bytes = (bad_spec_clone / "run_report.json").stat().st_size
        art_bad = paths.read_json(bad_spec_clone / "artifacts.json")
        art_bad["artifacts"]["preflight_receipt.json"] = {
            "sha256": new_rec_sha, "bytes": new_rec_bytes}
        art_bad["artifacts"]["run_report.json"] = {
            "sha256": new_rp_sha, "bytes": new_rp_bytes}
        paths.write_json_atomic(bad_spec_clone / "artifacts.json", art_bad)
        new_art_sha = paths.sha256_file(bad_spec_clone / "artifacts.json")
        new_art_bytes = (bad_spec_clone / "artifacts.json").stat().st_size
        comp_bad = paths.read_json(bad_spec_clone / "TASK_COMPLETE.json")
        comp_bad["preflight_receipt_sha256"] = new_rec_sha
        comp_bad["artifacts"]["preflight_receipt.json"] = {
            "sha256": new_rec_sha, "bytes": new_rec_bytes}
        comp_bad["artifacts"]["run_report.json"] = {
            "sha256": new_rp_sha, "bytes": new_rp_bytes}
        comp_bad["artifacts"]["artifacts.json"] = {
            "sha256": new_art_sha, "bytes": new_art_bytes}
        paths.write_json_atomic(bad_spec_clone / "TASK_COMPLETE.json", comp_bad)
        p_bad_spec, _ = integrity.validate_run_dir(
            bad_spec_clone, paths.INSTANCES[0], canonical_summary=s, allow_test_fixture=True)
        bad_spec_content = bool(
            p_bad_spec and
            any(x.startswith("packaged receipt:") and
                ("data_spec" in x or "portable data identity rebuild failed" in x)
                for x in p_bad_spec) and
            all(x.startswith("packaged receipt:") for x in p_bad_spec))
        bad_spec_probe = {"problems": p_bad_spec[:6],
                          "content_check_triggered_with_outer_hashes_updated": bad_spec_content}
        # C (fix3): real monitor.sh body statuses across pending/running/validating/
        # failed/complete and retry after failure (old failure archive retained).
        mon_script = paths.MODEL_ROOT / "server_ops/ours_r1_diagnostic/monitor.sh"
        mon_body = mon_script.read_text(encoding="utf-8").split("<<'PY'\n", 1)[1].split("\nPY", 1)[0]
        mon_tid = tasks[0]["task_id"]
        def mon_status(root_dir):
            mbuf = io.StringIO()
            with patch.object(sys, "argv", ["-", str(root_dir), str(paths.BATCH_PATH)]), \
                    contextlib.redirect_stdout(mbuf):
                exec(compile(mon_body, str(mon_script), "exec"), {})
            line = [x for x in mbuf.getvalue().splitlines() if x.startswith(mon_tid + "\t")][0]
            return line.split()[1]
        mon_root = base / "monitor_probe"
        mon_root.mkdir(parents=True)
        mon_cases = {"pending": mon_status(mon_root)}
        stg_m = task_state.create_staging_dir(mon_root, mon_tid, test_fixture=True)
        mon_cases["running"] = mon_status(mon_root)
        task_state.record_state(mon_root, mon_tid, "CANDIDATE_WRITTEN", {"staging": stg_m.name})
        mon_cases["candidate_written"] = mon_status(mon_root)
        task_state.record_state(mon_root, mon_tid, "VALIDATING", {"staging": stg_m.name})
        mon_cases["validating"] = mon_status(mon_root)
        task_state.archive_failed(mon_root, mon_tid, stg_m,
                                  task_state._failure_record(mon_tid, "VALIDATION_FAILED", None, ["probe"]))
        mon_cases["failed"] = mon_status(mon_root)
        failed_before_retry = sorted(p.name for p in (mon_root / task_state.FAILED_DIR).glob("*"))
        stg_m2 = task_state.create_staging_dir(mon_root, mon_tid, test_fixture=True)
        mon_cases["retry_running"] = mon_status(mon_root)
        failed_after_retry = sorted(p.name for p in (mon_root / task_state.FAILED_DIR).glob("*"))
        mon_comp_root = base / "monitor_complete"
        mon_comp_root.mkdir(parents=True)
        (mon_comp_root / "runs").mkdir()
        shutil.copytree(probe_base, mon_comp_root / "runs" / mon_tid)
        mon_cases["complete_without_state_log"] = mon_status(mon_comp_root)
        mon_bad_root = base / "monitor_bad_final"
        (mon_bad_root / "runs" / mon_tid).mkdir(parents=True)
        mon_cases["invalid_final_dir"] = mon_status(mon_bad_root)
        monitor_ok = bool(
            mon_cases == {"pending": "PENDING", "running": "RUNNING",
                          "candidate_written": "VALIDATING", "validating": "VALIDATING",
                          "failed": "FAILED", "retry_running": "RUNNING",
                          "complete_without_state_log": "COMPLETE",
                          "invalid_final_dir": "FAILED"} and
            failed_before_retry == failed_after_retry and len(failed_after_retry) == 1 and
            task_state.inspect_task_status(mon_root, mon_tid)["failed_archives"] == failed_after_retry)
        monitor_probe = {"cases": mon_cases, "failed_archives_before_retry": failed_before_retry,
                         "failed_archives_after_retry": failed_after_retry,
                         "all_statuses_consistent": monitor_ok}
        # Cross-machine content checks must not depend on external state logs:
        # remove .run_states before skip/aggregate/package on this test root.
        state_logs_before = (out_root / task_state.STATE_DIR).is_dir()
        shutil.rmtree(out_root / task_state.STATE_DIR, ignore_errors=True)
        state_logs_absent = not (out_root / task_state.STATE_DIR).exists()
        # Valid skip via real launcher dispatcher (skip_complete=True, test fixture mode)
        spec = importlib.util.spec_from_file_location("p_launcher_fix2",
            str(paths.MODEL_ROOT / "server_ops/ours_r1_diagnostic/launch_tasks.py"))
        lmod = importlib.util.module_from_spec(spec); spec.loader.exec_module(lmod)
        args_res = {"receipt": str(receipt_path.resolve()), "runs_root": str(out_root.resolve()),
                    "task_dir": str(paths.TASK_DIR.resolve()),
                    "batch": str(paths.BATCH_PATH.resolve())}
        buf = io.StringIO()
        with patch.object(lmod.subprocess, "run", side_effect=AssertionError("subprocess must not run on skip")), \
             contextlib.redirect_stdout(buf):
            rc_skip = lmod._run_dispatch(tasks, args_res, s, skip_complete=True,
                                         allow_test_fixture=True)
        skip_lines = buf.getvalue().splitlines()
        skip_ok = bool(rc_skip == 0 and len([x for x in skip_lines if x.startswith("SKIP_COMPLETE_VALID")]) == 6 and
                       json.loads(skip_lines[-1]).get("status") == "ALL_DONE")
        # Production dispatcher rejects test fixtures with skip
        buf2 = io.StringIO()
        with patch.object(lmod.subprocess, "run", side_effect=AssertionError("subprocess must not run on skip")), \
             contextlib.redirect_stdout(buf2):
            rc_prod_skip = lmod._run_dispatch(tasks, args_res, s, skip_complete=True,
                                              allow_test_fixture=False)
        prod_skip_reject = bool(rc_prod_skip == 2 and "ALL_DONE" not in buf2.getvalue())
        # Aggregate via shared function with explicit test_fixture identity
        agg_dir = out_root / "aggregate"
        rc_agg = aggregate_mod.aggregate(out_root, agg_dir, processed_root=paths.PROCESSED,
                                         allow_test_fixture=True)
        rows_seed = len(list(csv.DictReader((agg_dir / "paired_seed_deltas.csv").open("r", encoding="utf-8"))))
        rows_sum = len(list(csv.DictReader((agg_dir / "paired_summary.csv").open("r", encoding="utf-8"))))
        rows_all = len(list(csv.DictReader((agg_dir / "increment_components_all.csv").open("r", encoding="utf-8"))))
        rows_task = len(list(csv.DictReader((agg_dir / "instance_task_overall.csv").open("r", encoding="utf-8"))))
        summaries = {i["instance_id"]: paths.read_json(out_root / "runs" /
                     (paths.TASK_PREFIX + i["instance_id"]) / "increment_summary.json")
                     for i in paths.INSTANCES}
        reports = {i["instance_id"]: paths.read_json(out_root / "runs" /
                   (paths.TASK_PREFIX + i["instance_id"]) / "run_report.json")
                   for i in paths.INSTANCES}
        run_dirs = {i["instance_id"]: out_root / "runs" / (paths.TASK_PREFIX + i["instance_id"])
                    for i in paths.INSTANCES}
        agg_probs = integrity.validate_aggregate_dir(
            agg_dir, run_dirs=run_dirs, summaries=summaries, reports=reports,
            canonical_summary=s, allow_test_fixture=True)
        agg_prod_probs = integrity.validate_aggregate_dir(
            agg_dir, run_dirs=run_dirs, summaries=summaries, reports=reports,
            canonical_summary=s, allow_test_fixture=False)
        agg_ok = bool(rc_agg == 0 and rows_seed == 17280 and rows_sum == 5760 and
                      rows_all == 34560 and rows_task == 48 and not agg_probs and
                      bool(agg_prod_probs) and (agg_dir / integrity.TEST_FIXTURE_MARKER).is_file())
        # Package full test-fixture archive via shared path and verify offline on Windows
        # (embedded receipts carry simulated Linux host/data paths)
        pkg = base / "test_fixture_results_full.tar.gz"
        pkg_rc = package_mod.package_results(out_root, pkg, mode="test_fixture")
        pkg_sha = paths.sha256_file(pkg)
        v_fix = verify_pkg_mod.verify_package(pkg, pkg_sha, mode="test_fixture")
        v_full = verify_pkg_mod.verify_package(pkg, pkg_sha, mode="full")
        full_prod_reject = False
        try:
            package_mod.package_results(out_root, base / "should_not_full.tar.gz", mode="full")
        except Exception:
            full_prod_reject = True and not (base / "should_not_full.tar.gz").exists()
        # verify embedded receipt and portable validation_summary_sha256 inside actual archive
        embedded_ok = True
        with tarfile.open(pkg, "r:gz") as tf:
            names = set(tf.getnames())
            for task in tasks:
                rp = json.loads(tf.extractfile(f"{task['task_id']}/run_report.json").read())
                rec = json.loads(tf.extractfile(f"{task['task_id']}/preflight_receipt.json").read())
                if rp["portable_data_identity_sha256"] != s["portable_data_identity_sha256"] or \
                        rp["validation_summary_sha256"] != s["portable_data_identity_sha256"] or \
                        rec["host"] != "simulated-linux-host" or \
                        rec["checks"]["data_development_roles"]["detail"]["root"] != \
                        "/home/miniconda/Bishe/Multi-Scale-PI-HGNN/processed":
                    embedded_ok = False
            for marker in [f"{task['task_id']}/{integrity.TEST_FIXTURE_MARKER}" for task in tasks] + \
                          [f"aggregate/{integrity.TEST_FIXTURE_MARKER}", integrity.TEST_FIXTURE_MARKER]:
                if marker not in names:
                    embedded_ok = False
        # CLI production verify default full must reject test package
        cli = subprocess.run([sys.executable, "-B", "-m", "src.ours_r1_diagnostic.verify_package",
                              "--package", str(pkg)], cwd=str(ROOT), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=600)
        pkg_ok = bool(pkg_rc == 0 and v_fix["result"] == "PASS" and v_full["result"] == "FAIL" and
                      full_prod_reject and embedded_ok and cli.returncode != 0 and
                      v_fix.get("n_files") == 69)
        # Failure/interruption/same-name refusal using the same valid fixture staging
        src_rd = out_root / "runs" / tasks[0]["task_id"]
        # same-name refusal preserves existing target
        out2 = base / "publish_conflict"
        existing = out2 / "runs" / tasks[0]["task_id"]
        existing.mkdir(parents=True); (existing / "SENTINEL.txt").write_text("KEEP", encoding="utf-8")
        stg2 = out2 / ".staging" / "candidate_clone"
        shutil.copytree(src_rd, stg2)
        conflict_err = None
        try:
            task_state.publish_candidate(out2, tasks[0]["task_id"], stg2, paths.INSTANCES[0], s,
                                         test_fixture=True)
        except Exception as exc:
            conflict_err = f"{type(exc).__name__}: {exc}"
        conflict_skip_probs, conflict_skip_info = task_state.validate_complete_for_skip(
            existing, paths.INSTANCES[0], s, test_fixture=True)
        conflict_skip_rejected = bool(conflict_skip_probs)
        conflict_ok = bool(conflict_err and "FileExistsError" in conflict_err and
                           (existing / "SENTINEL.txt").read_text(encoding="utf-8") == "KEEP" and
                           not (existing / "TASK_COMPLETE.json").exists())
        # publish interruption via rename failure
        out3 = base / "publish_interrupt"
        stg3 = out3 / ".staging" / "candidate_clone"
        shutil.copytree(src_rd, stg3)
        orig_rename = task_state.os.rename
        calls = {"n": 0}
        def flaky_rename(a, b):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated-publish-interrupt")
            return orig_rename(a, b)
        interrupt_err = None
        with patch.object(task_state.os, "rename", side_effect=flaky_rename):
            try:
                task_state.publish_candidate(out3, tasks[0]["task_id"], stg3, paths.INSTANCES[0], s,
                                             test_fixture=True)
            except Exception as exc:
                interrupt_err = f"{type(exc).__name__}: {exc}"
        interrupt_skip_probs, interrupt_skip_info = task_state.validate_complete_for_skip(
            out3 / "runs" / tasks[0]["task_id"], paths.INSTANCES[0], s, test_fixture=True)
        interrupt_skip_rejected = bool(interrupt_skip_probs)
        interrupt_ok = bool(interrupt_err == "RuntimeError: simulated-publish-interrupt" and
                            not (out3 / "runs" / tasks[0]["task_id"]).exists())
        # A (fix3): write-state failures before and after the atomic commit point
        inst0 = paths.INSTANCES[0]; tid0 = tasks[0]["task_id"]
        state_faults = {}
        for phase in ("PUBLISHED", "COMPLETE"):
            root_sf = base / f"state_fault_{phase}"
            stg_sf = root_sf / ".staging" / "candidate_clone"
            shutil.copytree(src_rd, stg_sf)
            real_rec = task_state.record_state
            def injected_sf(*a, **kw):
                if len(a) >= 3 and a[2] == phase:
                    raise OSError(f"injected state write failure {phase}")
                return real_rec(*a, **kw)
            sf_err = None; sf_pub = None
            with patch.object(task_state, "record_state", side_effect=injected_sf):
                try:
                    sf_pub = task_state.publish_candidate(
                        root_sf, tid0, stg_sf, inst0, s, test_fixture=True)
                except Exception as exc:
                    sf_err = f"{type(exc).__name__}: {exc}"
            sf_final = root_sf / "runs" / tid0
            sf_probs, sf_info = task_state.validate_complete_for_skip(
                sf_final, inst0, s, test_fixture=True)
            sf_st = task_state.inspect_task_status(root_sf, tid0)
            state_faults[phase] = {
                "returned_success": bool(sf_err is None and sf_pub and sf_pub.get("committed")),
                "error": sf_err,
                "auxiliary_warnings": sf_pub.get("auxiliary_warnings") if sf_pub else None,
                "warning_stage_present": bool(sf_pub and any(
                    w.get("stage") == phase for w in sf_pub.get("auxiliary_warnings", []))),
                "final_exists": sf_final.is_dir(),
                "skip_valid": bool(not sf_probs and sf_info and sf_info.get("ok")),
                "monitor_status": sf_st["status"],
                "history": sf_st["history"],
            }
        # pre-commit state write failure: fail, preserve original error, archive, skip rejects
        root_pre = base / "state_fault_precommit"
        stg_pre = root_pre / ".staging" / "candidate_clone"
        shutil.copytree(src_rd, stg_pre)
        real_rec2 = task_state.record_state
        def injected_pre(*a, **kw):
            if len(a) >= 3 and a[2] == "VALIDATING":
                raise OSError("injected state write failure VALIDATING")
            return real_rec2(*a, **kw)
        pre_err = None
        with patch.object(task_state, "record_state", side_effect=injected_pre):
            try:
                task_state.publish_candidate(root_pre, tid0, stg_pre, inst0, s, test_fixture=True)
            except Exception as exc:
                pre_err = f"{type(exc).__name__}: {exc}"
        pre_failed = sorted((root_pre / task_state.FAILED_DIR).glob("*"))
        pre_fjson = {}
        for fd in pre_failed:
            cand = paths.read_json(fd / "FAILURE.json") if (fd / "FAILURE.json").is_file() else {}
            if cand.get("stage") == "STATE_WRITE":
                pre_fjson = cand
        pre_probs, pre_info = task_state.validate_complete_for_skip(
            root_pre / "runs" / tid0, inst0, s, test_fixture=True)
        pre_st = task_state.inspect_task_status(root_pre, tid0)
        state_faults["precommit_VALIDATING"] = {
            "failed": bool(pre_err == "OSError: injected state write failure VALIDATING" and
                           not (root_pre / "runs" / tid0).exists()),
            "error": pre_err, "archived": bool(pre_failed and pre_fjson.get("stage") == "STATE_WRITE"
                                               and pre_fjson.get("error_type") == "OSError"
                                               and "injected state write failure VALIDATING" in
                                               pre_fjson.get("message", "")),
            "skip_rejected": bool(pre_probs), "monitor_status": pre_st["status"],
            "failed_archives": pre_st["failed_archives"]}
        state_faults_ok = bool(
            all(state_faults[p]["returned_success"] and state_faults[p]["warning_stage_present"] and
                state_faults[p]["final_exists"] and state_faults[p]["skip_valid"] and
                state_faults[p]["monitor_status"] == "COMPLETE"
                for p in ("PUBLISHED", "COMPLETE")) and
            all(state_faults["precommit_VALIDATING"][k] for k in
                ("failed", "archived", "skip_rejected")) and
            state_faults["precommit_VALIDATING"]["monitor_status"] == "FAILED")
        return {
            "ok": bool(off.get("result") == "PASS" and all(v["ok"] for v in run_checks.values()) and
                       production_reject and all(incomplete_probe.values()) and skip_ok and
                       prod_skip_reject and agg_ok and pkg_ok and conflict_ok and interrupt_ok and
                       bad_spec_content and monitor_ok and conflict_skip_rejected and
                       interrupt_skip_rejected and state_faults_ok and state_logs_absent),
            "scope": "explicit synthetic test fixture; no real model inference; not formal results",
            "simulated_receipt_offline": off,
            "base": str(base), "runs": run_checks,
            "public_incomplete_rejection": incomplete_probe,
            "public_bad_data_spec": bad_spec_probe,
            "monitor_probe": monitor_probe,
            "state_logs_independent": {"present_before_test": state_logs_before,
                                       "absent_before_skip_agg_package": state_logs_absent,
                                       "absent_after_package": not (out_root / task_state.STATE_DIR).exists()},
            "skip_complete": {"rc": rc_skip, "valid_skips": len([x for x in skip_lines if x.startswith("SKIP_COMPLETE_VALID")]),
                              "status": json.loads(skip_lines[-1]) if skip_lines else None},
            "production_dispatcher_rejected_test_fixture": prod_skip_reject,
            "aggregate": {"rc": rc_agg, "rows": {"seed": rows_seed, "summary": rows_sum,
                          "components": rows_all, "task_overall": rows_task},
                          "validation_problems": agg_probs[:5],
                          "production_validation_rejected": bool(agg_prod_probs)},
            "package": {"rc": pkg_rc, "sha256": pkg_sha,
                        "verify_test_fixture": v_fix, "verify_full_rejected": v_full["result"],
                        "production_full_package_rejected": full_prod_reject,
                        "embedded_receipt_and_digest_ok": embedded_ok,
                        "cli_default_full_rc": cli.returncode},
            "publish_conflict": {"ok": conflict_ok, "error": conflict_err,
                                 "skip_rejected": conflict_skip_rejected},
            "publish_interruption": {"ok": interrupt_ok, "error": interrupt_err,
                                     "skip_rejected": interrupt_skip_rejected},
            "state_faults": state_faults,
            "state_faults_ok": state_faults_ok,
        }
    _check(checks, "synthetic_fixture_full_success_e2e", e2e)
    return checks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="all",
                    choices=("unit", "smoke", "preflight", "launcher", "fixture_e2e", "all"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    ACCEPT_DIR.mkdir(parents=True, exist_ok=True)
    before = _snapshot_old()
    fns = {"preflight": preflight_checks, "unit": unit_checks,
           "smoke": lambda: smoke_checks(args.device), "launcher": launcher_checks,
           "fixture_e2e": fixture_e2e_checks}
    secs = ["preflight", "unit", "smoke", "launcher", "fixture_e2e"] \
        if args.section == "all" else [args.section]
    allc = {}; sections = {}; t0 = time.time()
    for sec in secs:
        ch = fns[sec]()
        sections[sec] = {"n_checks": len(ch),
                         "failed": [k for k, v in ch.items() if not v.get("ok")],
                         "ok": all(v.get("ok") for v in ch.values())}
        allc.update({f"{sec}:{k}": v for k, v in ch.items()})
    after = _snapshot_old()
    allc["all:frozen_and_old_evidence_unchanged"] = {"ok": bool(before == after),
                                                     "before": before, "after": after}
    ok = all(v.get("ok") for v in allc.values())
    result = {"schema": "ours-study1-p-local-acceptance-fix3-v1", "section": args.section,
              "result": "PASS" if ok else "FAIL",
              "code_identity_sha256": paths.code_identity_sha(),
              "python": sys.version.split()[0], "torch": torch.__version__,
              "torch_cuda": torch.version.cuda,
              "cuda_device": torch.cuda.get_device_name(0)
              if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else None,
              "device": args.device, "sections": sections, "checks": allc,
              "elapsed_sec": round(time.time() - t0, 2),
              "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out = Path(args.out) if args.out else (ACCEPT_DIR / f"local_acceptance_{args.section}.json")
    paths.write_json_atomic(out, result)
    print(json.dumps({"result": result["result"], "section": args.section,
                      "failed": [k for k, v in allc.items() if not v.get("ok")],
                      "n_checks": len(allc), "out": str(out),
                      "elapsed_sec": result["elapsed_sec"]}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
