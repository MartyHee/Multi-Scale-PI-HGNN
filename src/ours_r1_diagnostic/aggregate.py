"""Aggregate six validated formal P-batch instance reports and paired tables."""
from __future__ import annotations
import argparse, csv, json, math, os
from pathlib import Path
import numpy as np

from . import paths, data as data_mod, archives as archives_mod, integrity


def _scopes(summary):
    out = [("overall", "ALL")]
    out += [("design", d) for d in sorted(summary["by_design"])]
    out += [("load_group", g) for g in sorted(summary["by_load_group"])]
    out += [("load_family", g) for g in sorted(summary["by_load_family"])]
    return out


def _flat_scope(summary, scope, group):
    if scope == "overall":
        return summary["overall"]
    if scope == "design":
        return summary["by_design"][group]
    if scope == "load_group":
        return summary["by_load_group"][group]["schemes"]
    if scope == "load_family":
        return summary["by_load_family"][group]["schemes"]
    raise KeyError((scope, group))


def _values(block, task):
    return {c["component"]: c for c in block[task]["components"]}


def compute_paired_tables(instance_summaries, instance_meta, *, scheme_list=paths.SCHEMES):
    """Pure pairing computation (also usable on explicit fixture summaries).

    instance_summaries maps instance_id -> increment summary dict.
    Returns (seed_rows, summary_rows, truth_consistency).
    """
    seed_pairs = []
    for seed in paths.SEEDS:
        seed_pairs.append((seed, f"ours_s{seed}", f"graphgps_s{seed}"))
    first = instance_summaries[seed_pairs[0][1]]
    scopes = _scopes(first)
    seed_rows = []
    truth_ok = True
    truth_problems = []
    # Cross-instance truth-energy/zero-control alignment across ALL six
    # instances (not only within a seed pair), aligned by scope/group/task/comp.
    all_ids = [i["instance_id"] for i in paths.INSTANCES]
    if set(all_ids) != set(instance_summaries):
        truth_ok = False; truth_problems.append("instance set mismatch")
    for scope, group in scopes:
        ref_blocks = _flat_scope(instance_summaries[all_ids[0]], scope, group)
        for scheme in scheme_list:
            for task in ("disp", "force"):
                ref_v = _values(ref_blocks[scheme], task)
                for iid in all_ids[1:]:
                    try:
                        other_v = _values(_flat_scope(instance_summaries[iid], scope, group)[scheme], task)
                    except Exception:
                        truth_ok = False; truth_problems.append(f"scope missing {iid}/{scope}/{group}"); continue
                    if set(other_v) != set(ref_v):
                        truth_ok = False; truth_problems.append(f"component set {iid}/{scope}/{group}/{task}"); continue
                    for comp in ref_v:
                        for key in ("truth_change_norm_mse", "truth_change_phys_mse",
                                    "zero_increment_control_norm_mse"):
                            if not integrity._close(ref_v[comp][key], other_v[comp][key],
                                                    rtol=1e-12, atol=1e-15):
                                truth_ok = False
                                truth_problems.append(f"{iid}/{scope}/{group}/{scheme}/{task}/{comp}/{key}")
                        if ref_v[comp]["n_graphs"] != other_v[comp]["n_graphs"]:
                            truth_ok = False
                            truth_problems.append(f"n_graphs {iid}/{scope}/{group}/{task}/{comp}")
    for seed, ours_id, gps_id in seed_pairs:
        so = instance_summaries[ours_id]; sg = instance_summaries[gps_id]
        for scope, group in scopes:
            bo = _flat_scope(so, scope, group)
            bg = _flat_scope(sg, scope, group)
            for scheme in scheme_list:
                for task in ("disp", "force"):
                    vo = _values(bo[scheme], task); vg = _values(bg[scheme], task)
                    if set(vo) != set(vg):
                        raise RuntimeError("component set mismatch in paired computation")
                    for comp in vo:
                        co, cg = vo[comp], vg[comp]
                        for key in ("truth_change_norm_mse", "zero_increment_control_norm_mse"):
                            if not integrity._close(co[key], cg[key], rtol=1e-12, atol=1e-15):
                                truth_ok = False
                                truth_problems.append(f"{scope}/{group}/{task}/{comp}/{key}")
                        if co["n_graphs"] != cg["n_graphs"]:
                            truth_ok = False
                            truth_problems.append(f"n_graphs {scope}/{group}/{task}/{comp}")
                        ours_ratio = co["ratio_inc_over_truth_energy"]
                        gps_ratio = cg["ratio_inc_over_truth_energy"]
                        delta_ratio = ("" if ours_ratio is None or gps_ratio is None
                                       else gps_ratio - ours_ratio)
                        seed_rows.append({
                            "seed": seed, "ours_instance": ours_id,
                            "graphgps_instance": gps_id, "scheme": scheme,
                            "scope": scope, "group": group, "task": task,
                            "component": comp, "unit": co["unit"],
                            "unit_squared": f"({co['unit']})^2",
                            "n_graphs": co["n_graphs"],
                            "ours_inc_norm_mse": co["inc_norm_mse"],
                            "graphgps_inc_norm_mse": cg["inc_norm_mse"],
                            "delta_norm_mse_graphgps_minus_ours":
                                cg["inc_norm_mse"] - co["inc_norm_mse"],
                            "ours_inc_phys_mse": co["inc_phys_mse"],
                            "graphgps_inc_phys_mse": cg["inc_phys_mse"],
                            "delta_phys_mse_graphgps_minus_ours":
                                cg["inc_phys_mse"] - co["inc_phys_mse"],
                            "delta_phys_mse_unit": f"({co['unit']})^2",
                            "ours_ratio": "" if ours_ratio is None else ours_ratio,
                            "graphgps_ratio": "" if gps_ratio is None else gps_ratio,
                            "delta_ratio": delta_ratio,
                            "ours_pred_change_norm_mse": co["pred_change_norm_mse"],
                            "graphgps_pred_change_norm_mse": cg["pred_change_norm_mse"],
                            "delta_pred_change_norm_mse":
                                cg["pred_change_norm_mse"] - co["pred_change_norm_mse"],
                            "truth_change_norm_mse": co["truth_change_norm_mse"],
                            "truth_change_phys_mse": co["truth_change_phys_mse"],
                            "zero_increment_control_norm_mse": co["zero_increment_control_norm_mse"],
                            "ratio_reason": co["ratio_reason"] or "",
                        })
    key_fields = ("scheme", "scope", "group", "task", "component")
    by_key = {}
    for r in seed_rows:
        key = tuple(r[k] for k in key_fields)
        by_key.setdefault(key, []).append(r)
    summary_rows = []
    for key, rows in sorted(by_key.items()):
        d_norm = np.asarray([r["delta_norm_mse_graphgps_minus_ours"] for r in rows], dtype=np.float64)
        d_phys = np.asarray([r["delta_phys_mse_graphgps_minus_ours"] for r in rows], dtype=np.float64)
        oi = np.asarray([r["ours_inc_norm_mse"] for r in rows], dtype=np.float64)
        gi = np.asarray([r["graphgps_inc_norm_mse"] for r in rows], dtype=np.float64)
        oi_phys = np.asarray([r["ours_inc_phys_mse"] for r in rows], dtype=np.float64)
        gi_phys = np.asarray([r["graphgps_inc_phys_mse"] for r in rows], dtype=np.float64)
        oi_pred = np.asarray([r["ours_pred_change_norm_mse"] for r in rows], dtype=np.float64)
        gi_pred = np.asarray([r["graphgps_pred_change_norm_mse"] for r in rows], dtype=np.float64)
        summary_rows.append({
            **dict(zip(key_fields, key)),
            "unit": rows[0]["unit"], "unit_squared": rows[0]["unit_squared"],
            "n_graphs": rows[0]["n_graphs"], "n_seeds": len(rows),
            "ours_inc_norm_mse_mean": float(oi.mean()),
            "graphgps_inc_norm_mse_mean": float(gi.mean()),
            "delta_norm_mse_mean": float(d_norm.mean()),
            "delta_norm_mse_sample_std": float(d_norm.std(ddof=1)) if len(d_norm) > 1 else 0.0,
            "ours_inc_phys_mse_mean": float(oi_phys.mean()),
            "graphgps_inc_phys_mse_mean": float(gi_phys.mean()),
            "delta_phys_mse_mean": float(d_phys.mean()),
            "delta_phys_mse_sample_std": float(d_phys.std(ddof=1)) if len(d_phys) > 1 else 0.0,
            "ours_pred_change_norm_mse_mean": float(oi_pred.mean()),
            "graphgps_pred_change_norm_mse_mean": float(gi_pred.mean()),
            "graphgps_lower_count": int((d_norm < 0).sum()),
            "paired_win_fraction": float((d_norm < 0).mean()),
            "truth_change_norm_mse": rows[0]["truth_change_norm_mse"],
            "truth_change_phys_mse": rows[0]["truth_change_phys_mse"],
            "zero_increment_control_norm_mse": rows[0]["zero_increment_control_norm_mse"],
            "ratio_reason": rows[0]["ratio_reason"],
        })
    return seed_rows, summary_rows, {"ok": truth_ok, "problems": truth_problems[:5]}


def _write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def aggregate(out_root, out_dir, *, processed_root=None, allow_test_fixture=False):
    out_root = Path(out_root); out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"refusing to overwrite aggregate dir: {out_dir}")
    summary_ctx = data_mod.validate_development_data(root=processed_root, verify_array_files=True)
    reports = {}
    summaries = {}
    infos = {}
    validation = {}
    for inst in paths.INSTANCES:
        tid = paths.TASK_PREFIX + inst["instance_id"]
        rd = out_root / "runs" / tid
        probs, info = integrity.validate_run_dir(
            rd, inst, canonical_summary=summary_ctx, allow_test_fixture=allow_test_fixture)
        if probs:
            raise RuntimeError(f"run validation failed {tid}: {probs[:5]}")
        infos[inst["instance_id"]] = info
        reports[inst["instance_id"]] = paths.read_json(rd / "run_report.json")
        summaries[inst["instance_id"]] = paths.read_json(rd / "increment_summary.json")
        validation[inst["instance_id"]] = {
            "ok": True, "problems": [], "task_id": info["task_id"],
            "business_files": info["business_files"],
            "checkpoint_best_sha256": info["checkpoint_best_sha256"],
            "n_graphs": info["n_graphs"], "role_counts": info["role_counts"],
            "n_increment_scopes": info["n_increment_scopes"],
        }
    # Cross-instance alignment of raw NPZ truth/zero arrays (keys, order, values).
    first_npz = None
    for inst in paths.INSTANCES:
        rd = out_root / "runs" / (paths.TASK_PREFIX + inst["instance_id"])
        with np.load(rd / "increment_graph_metrics.npz", allow_pickle=False) as z:
            cur = {k: np.array(z[k]) for k in
                   ("fields", "val_designs", "schemes", "disp_truth_energy", "force_truth_energy",
                    "disp_zero_control", "force_zero_control", "truth_energy_formula",
                    "zero_control_formula")}
        if first_npz is None:
            first_npz = cur
        else:
            for k in ("fields", "val_designs", "schemes"):
                if not np.array_equal(cur[k], first_npz[k]):
                    raise RuntimeError(f"cross-instance NPZ order/key mismatch {k} {inst['instance_id']}")
            for k in ("disp_truth_energy", "force_truth_energy", "disp_zero_control",
                      "force_zero_control", "truth_energy_formula", "zero_control_formula"):
                if not np.allclose(cur[k], first_npz[k], rtol=0, atol=1e-12, equal_nan=False):
                    raise RuntimeError(f"cross-instance truth/zero array mismatch {k} {inst['instance_id']}")
    seed_rows, summary_rows, truth_cons = compute_paired_tables(summaries, paths.INSTANCE_BY_ID)
    if not truth_cons["ok"]:
        raise RuntimeError(f"truth energy/zero-control differs across instances: {truth_cons['problems']}")
    # Formal expected shape counts derived from canonical metadata
    exp_scopes = 1 + len(summary_ctx["val_design_designs"]) + \
        len({summary_ctx["field_meta"][f]["pattern_group_id"] for f in summary_ctx["train_fields"]}) + \
        len({summary_ctx["field_meta"][f]["family"] for f in summary_ctx["train_fields"]})
    if len(summary_rows) != exp_scopes * 4 * 18 or len(seed_rows) != 3 * exp_scopes * 4 * 18:
        raise RuntimeError("paired table row count does not match formal 80-scope 4x18 grid")
    if exp_scopes != 80 or len(summary_rows) != 5760 or len(seed_rows) != 17280:
        raise RuntimeError("formal expected 80 scopes / 5760 summary / 17280 seed rows not met")
    out_dir.mkdir(parents=True)
    # all instance increment components CSV (validated per-run CSV concatenated)
    all_rows = []
    for inst in paths.INSTANCES:
        p = out_root / "runs" / (paths.TASK_PREFIX + inst["instance_id"]) / "design_increment_components.csv"
        with p.open("r", encoding="utf-8", newline="") as fh:
            all_rows.extend(list(csv.DictReader(fh)))
    _write_csv(out_dir / "increment_components_all.csv", all_rows)
    _write_csv(out_dir / "paired_seed_deltas.csv", seed_rows)
    _write_csv(out_dir / "paired_summary.csv", summary_rows)
    inst_task = []
    for inst in paths.INSTANCES:
        s = summaries[inst["instance_id"]]["overall"]
        for scheme in paths.SCHEMES:
            for task in ("disp", "force"):
                blk = s[scheme][task]
                inst_task.append({
                    "instance_id": inst["instance_id"], "family": inst["family"],
                    "seed": inst["seed"], "scheme": scheme, "task": task,
                    "inc_norm_mse_mean": blk["mean_inc_norm_mse"],
                    "truth_change_norm_mse_mean": blk["mean_truth_change_norm_mse"],
                    "pred_change_norm_mse_mean": blk["mean_pred_change_norm_mse"],
                    "zero_control_norm_mse_mean": blk["mean_zero_increment_control_norm_mse"],
                })
    _write_csv(out_dir / "instance_task_overall.csv", inst_task)
    validation_doc = {
        "schema": "ours-study1-p-aggregate-validation-v1", "ok": True,
        "mode": "test_fixture" if allow_test_fixture else "formal",
        "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
        "code_identity_sha256": paths.code_identity_sha(),
        "instances": validation,
        "n_scopes": exp_scopes, "n_summary_rows": len(summary_rows),
        "n_seed_rows": len(seed_rows),
        "n_increment_component_rows": len(all_rows),
        "truth_energy_identical_across_instances": True,
        "paired_direction": "GraphGPS - ours",
        "delta_phys_rule": "graphgps_inc_phys_mse - ours_inc_phys_mse (no energy division)",
    }
    paths.write_json_atomic(out_dir / "validation.json", validation_doc)
    report = {
        "schema": paths.SCHEMA_AGGREGATE, "ok": True,
        "mode": "test_fixture" if allow_test_fixture else "formal", "smoke": False,
        "fixture": bool(allow_test_fixture), "test_fixture": bool(allow_test_fixture),
        "code_identity_sha256": paths.code_identity_sha(),
        "instances": {iid: {"task_id": infos[iid]["task_id"],
                            "task_file_sha256": infos[iid]["task_file_sha256"],
                            "checkpoint_best_sha256": infos[iid]["checkpoint_best_sha256"],
                            "business_files": infos[iid]["business_files"]}
                      for iid in infos},
        "truth_energy_identical_across_instances": True,
        "n_scopes": exp_scopes, "n_paired_summary_rows": len(summary_rows),
        "n_paired_seed_rows": len(seed_rows),
        "n_increment_component_rows": len(all_rows),
        "scheme_P0_P3": list(paths.SCHEMES),
        "pairing_note": "paired seeds 20261117/20261118/20261119, ours vs GraphGPS; "
                        "delta = GraphGPS - ours; negative favors GraphGPS",
        "validation_file": "validation.json",
    }
    paths.write_json_atomic(out_dir / "aggregate_report.json", report)
    if allow_test_fixture:
        paths.write_json_atomic(out_dir / integrity.TEST_FIXTURE_MARKER, {
            "schema": "ours-study1-p-test-fixture-v1", "fixture": True,
            "synthetic": True, "smoke": False,
            "note": "Explicit synthetic aggregate control-flow fixture; not formal results."})
    sums = []
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums.append(f"{paths.sha256_file(p)}  {p.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(out_dir),
                      "n_paired_summary_rows": len(summary_rows),
                      "n_paired_seed_rows": len(seed_rows)}, ensure_ascii=False))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default=str(paths.ROUND_ROOT))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--processed-root", default=None)
    args = ap.parse_args(argv)
    return aggregate(args.out_root, args.out_dir, processed_root=args.processed_root)


if __name__ == "__main__":
    raise SystemExit(main())
