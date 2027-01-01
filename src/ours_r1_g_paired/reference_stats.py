"""Independent reference statistics for paired G load contributions, component shares and paired summary.

Does not call aggregate production helpers; formulas are re-implemented directly from
per-field raw scores / tables so fixture tables can be checked independently.
"""
from __future__ import annotations
import collections, csv, hashlib, io, json, math, tarfile, tempfile
from pathlib import Path
from . import paths

EPS = 1e-18
WEIGHT = {"disp": 1.0 / 12.0, "force": 1.0 / 24.0}
REASON = "abs(denominator) <= 1e-18 (normalized MSE scale; derived ratio blanked; raw scores unchanged)"


def _close(a, b, abs_tol=1e-12, rel_tol=1e-10):
    return abs(float(a) - float(b)) <= abs_tol + rel_tol * abs(float(b))


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _fields_map(fields_csv):
    return {r["field_id"]: r for r in _read_csv(fields_csv)}


def _raw_field_scores(val_errors, role, scale):
    ids = [str(x) for x in val_errors[f"{role}_sample_ids"]]
    nn = val_errors[f"{role}_n_nodes"]; nb = val_errors[f"{role}_n_beams"]
    dsq = val_errors[f"{role}_disp_sq_sum"]; fsq = val_errors[f"{role}_force_sq_sum"]
    expected_n = 637 if role == "val_load" else 65
    expected_per = 49 if role == "val_load" else 5
    if len(ids) != expected_n:
        raise RuntimeError(f"reference {role} sample count mismatch")
    buckets = collections.defaultdict(list)
    for i, sid in enumerate(ids):
        parts = sid.split("|")
        if len(parts) != 2:
            raise RuntimeError(f"reference bad sample id {sid}")
        disp = sum((float(dsq[i, c]) / float(nn[i])) / (float(scale[c]) ** 2) for c in range(6)) / 6.0
        force = sum((float(fsq[i, c]) / float(nb[i])) / (float(scale[6 + c]) ** 2) for c in range(12)) / 12.0
        buckets[parts[1]].append(0.5 * (disp + force))
    if len(buckets) != 13 or any(len(v) != expected_per for v in buckets.values()):
        raise RuntimeError(f"reference {role} load partition mismatch")
    return {f: sum(v) / len(v) for f, v in sorted(buckets.items())}


def reference_group_rows(field_scores_variant, field_scores_g0, kin_map, kind, eps=EPS):
    """Independent per-field load/kinship formulas (signed shares preserved)."""
    fields = sorted(field_scores_variant)
    assert fields == sorted(field_scores_g0) and len(fields) == 13
    if kind == "field":
        groups = {f: [f] for f in fields}
    else:
        groups = collections.defaultdict(list)
        for f in fields:
            groups[kin_map[f]].append(f)
        groups = {k: sorted(v) for k, v in sorted(groups.items())}
    delta = {f: field_scores_variant[f] - field_scores_g0[f] for f in fields}
    net = math.fsum(delta[f] for f in fields)
    out = {}
    for g, members in sorted(groups.items()):
        members = sorted(members)
        outside = sorted(set(fields) - set(members))
        s_delta = math.fsum(delta[f] for f in members)
        delta_mean = s_delta / len(members)
        share = None if abs(net) <= eps else s_delta / net
        out[g] = {
            "fields": members,
            "delta": delta_mean,
            "share": share,
            "share_reason": REASON if share is None else "",
            "leave_mean": math.fsum(delta[f] for f in outside) / len(outside),
            "leave_relative": (None if abs(math.fsum(field_scores_g0[f] for f in outside)) <= eps
                               else math.fsum(delta[f] for f in outside) / math.fsum(field_scores_g0[f] for f in outside)),
            "leave_reason": "" if abs(math.fsum(field_scores_g0[f] for f in outside)) > eps else REASON,
            "net": net,
            "group_sum": s_delta,
            "n_outside": len(outside),
        }
    return out


def verify_fixture_load_tables(agg_dir, fields_csv=None):
    agg_dir = Path(agg_dir)
    fields_csv = fields_csv or (paths.PROCESSED / "T3/fields/T3.csv")
    fmap = _fields_map(fields_csv)
    kin = {f: r["pattern_group_id"] for f, r in fmap.items()}
    raw_rows = _read_csv(agg_dir / "raw_group_focus.csv")
    field_raw = {}
    for r in raw_rows:
        if r["group_type"] == "field" and r["role"] in ("val_load", "val_joint"):
            field_raw[(r["seed"], r["variant_id"], r["role"], r["group"])] = float(r["raw_selection"])
    rows = _read_csv(agg_dir / "load_sensitivity.csv")
    counts = collections.defaultdict(collections.Counter)
    samples = {}
    share_sums = collections.defaultdict(float)
    restore_max_diff = 0.0
    examples = {}
    for r in rows:
        seed, v, role, kind = r["seed"], r["variant_id"], r["role"], r["group_type"]
        counts[kind]["rows"] += 1
        if v == "G0":
            counts[kind]["unexpected_g0_row"] += 1
            continue
        a = {f: field_raw[(seed, v, role, f)] for f in sorted(fmap) if (seed, v, role, f) in field_raw}
        b = {f: field_raw[(seed, "G0", role, f)] for f in sorted(fmap) if (seed, "G0", role, f) in field_raw}
        if len(a) != 13 or set(a) != set(b):
            counts[kind]["field_panel_mismatch"] += 1
            continue
        exp = reference_group_rows(a, b, kin, "field" if kind == "field" else "kinship")[r["left_out_group"]]
        counts[kind]["field_list_mismatch"] += (r["fields_in_group"] != ";".join(exp["fields"]))
        counts[kind]["group_delta_vs_G0_mismatch"] += not _close(r["group_delta_vs_G0"], exp["delta"])
        if exp["share"] is None:
            counts[kind]["share_blank_mismatch"] += (r["group_share_of_total_delta"] != "" or r["group_share_blank_reason"] != exp["share_reason"])
        else:
            counts[kind]["group_share_of_total_delta_mismatch"] += not _close(r["group_share_of_total_delta"], exp["share"])
            counts[kind]["share_blank_mismatch"] += (r["group_share_blank_reason"] != "")
            share_sums[f"{seed}/{v}/{role}/{kind}"] += float(r["group_share_of_total_delta"])
        counts[kind]["leave_out_remaining_mean_delta_mismatch"] += not _close(r["leave_out_remaining_mean_delta"], exp["leave_mean"])
        if exp["leave_relative"] is None:
            counts[kind]["leave_blank_mismatch"] += (r["leave_out_remaining_relative_delta"] != "" or r["leave_out_relative_blank_reason"] != exp["leave_reason"])
        else:
            counts[kind]["leave_out_remaining_relative_delta_mismatch"] += not _close(r["leave_out_remaining_relative_delta"], exp["leave_relative"])
            counts[kind]["leave_blank_mismatch"] += (r["leave_out_relative_blank_reason"] != "")
        # restore: group_sum + leave_mean * n_outside == sum(d_all)
        restored = exp["group_sum"] + exp["leave_mean"] * exp["n_outside"]
        restore_max_diff = max(restore_max_diff, abs(restored - exp["net"]))
        if seed == "20261117" and v == "G2" and role == "val_load" and r["left_out_group"] in ("NF27", "NG14", "NG06"):
            examples[r["left_out_group"]] = {"fields": ";".join(exp["fields"]), "delta": exp["delta"],
                                              "share": exp["share"], "leave_relative": exp["leave_relative"]}
    share_sum_max_dev = max((abs(v - 1.0) for v in share_sums.values()), default=None)
    mismatch_keys = [k for c in counts.values() for k in c if ("mismatch" in k or "blank" in k or "unexpected" in k) and c[k]]
    return {"ok": bool(not mismatch_keys and len(rows) == 360 and restore_max_diff <= 1e-12 and
                       share_sum_max_dev is not None and share_sum_max_dev <= 1e-10),
            "rows": len(rows), "counts": {k: dict(v) for k, v in counts.items()},
            "sum_share_keys": len(share_sums), "max_share_sum_deviation": share_sum_max_dev,
            "restore_max_abs_diff": restore_max_diff, "examples": examples,
            "mismatch_keys": mismatch_keys}


def reference_component_expect(comp_rows, scopes_rows, overall_rows):
    """Independent expected weighted_delta/net_share for component rows."""
    scope_net = {}
    for r in scopes_rows:
        scope_net[(r["seed"], r["variant_id"], r["scope"], r["group"])] = float(r["delta_inc_equal_vs_G0"])
    overall_net = {(r["seed"], r["variant_id"]): float(r["inc_equal_delta_vs_G0"]) for r in overall_rows}
    g0_comp = {}
    for r in comp_rows:
        if r["variant_id"] == "G0":
            g0_comp[(r["seed"], r["scope"], r["group"], r["task"], r["component"])] = float(r["inc_norm_mse"])
    expected = {}
    for r in comp_rows:
        key4 = (r["seed"], r["variant_id"], r["scope"], r["group"])
        net = overall_net[(r["seed"], r["variant_id"])] if r["scope"] == "overall" else scope_net[key4]
        delta = float(r["inc_norm_mse"]) - g0_comp[(r["seed"], r["scope"], r["group"], r["task"], r["component"])]
        weighted = delta * WEIGHT[r["task"]]
        share = None if abs(net) <= EPS else weighted / net
        expected[(r["seed"], r["variant_id"], r["scope"], r["group"], r["task"], r["component"])] = {
            "delta": delta, "weighted": weighted, "share": share, "net": net, "reason": REASON,
        }
    return expected, overall_net


def verify_component_rows(comp_rows, scopes_rows, overall_rows, *, mutated_key=None, mutated_field=None, mutated_value=None):
    expected, overall_net = reference_component_expect(comp_rows, scopes_rows, overall_rows)
    counts = collections.Counter()
    max_delta_err = max_weight_err = max_share_err = 0.0
    recon = collections.defaultdict(list)
    share_sum = collections.defaultdict(float)
    for r in comp_rows:
        key = (r["seed"], r["variant_id"], r["scope"], r["group"], r["task"], r["component"])
        exp = expected[key]
        if mutated_key == key and mutated_field:
            row = dict(r); row[mutated_field] = mutated_value
        else:
            row = r
        counts["rows"] += 1
        counts["delta_mismatch"] += not _close(row["delta_vs_G0_inc_norm_mse"], exp["delta"])
        counts["weighted_delta_mismatch"] += not _close(row["weighted_delta"], exp["weighted"])
        max_delta_err = max(max_delta_err, abs(float(row["delta_vs_G0_inc_norm_mse"]) - exp["delta"]))
        max_weight_err = max(max_weight_err, abs(float(row["weighted_delta"]) - exp["weighted"]))
        if exp["share"] is None:
            counts["share_blank_mismatch"] += (row["net_share"] != "" or row["net_share_blank_reason"] != exp["reason"])
        else:
            counts["net_share_mismatch"] += not _close(row["net_share"], exp["share"])
            counts["share_blank_mismatch"] += (row["net_share_blank_reason"] != "")
            max_share_err = max(max_share_err, abs(float(row["net_share"]) - exp["share"]))
            share_sum[(r["seed"], r["variant_id"], r["scope"], r["group"])] += float(row["net_share"])
        recon[(r["seed"], r["variant_id"], r["scope"], r["group"])].append(float(row["weighted_delta"]))
        counts[f"weight_{r['task']}_mismatch"] += not _close(row["component_weight"], WEIGHT[r["task"]])
    max_recon = max(abs(math.fsum(vals) - scope_net) for (s, v, st, g), vals in recon.items()
                    for scope_net in [overall_net[(s, v)] if st == "overall"
                                      else next(float(r["delta_inc_equal_vs_G0"]) for r in scopes_rows
                                                if (r["seed"], r["variant_id"], r["scope"], r["group"]) == (s, v, st, g))])
    nonzero_recon_diff = max(abs(share_sum[k] - 1.0) for k in share_sum) if share_sum else 0.0
    bad = any(v for k, v in counts.items() if k not in ("rows", "weighted_delta_mismatch", "net_share_mismatch",
                                                        "delta_mismatch", "share_blank_mismatch"))
    return {"ok": bool(counts["rows"] == 17280 and counts["delta_mismatch"] == 0 and
                       counts["weighted_delta_mismatch"] == 0 and counts["net_share_mismatch"] == 0 and
                       counts["share_blank_mismatch"] == 0 and counts["weight_disp_mismatch"] == 0 and
                       counts["weight_force_mismatch"] == 0 and max_recon <= 1e-12 and
                       nonzero_recon_diff <= 1e-10),
            "rows": counts["rows"], "counts": dict(counts),
            "max_delta_abs_error": max_delta_err, "max_weighted_abs_error": max_weight_err,
            "max_share_abs_error": max_share_err, "max_weighted_sum_reconstruction_diff": max_recon,
            "max_nonzero_share_sum_deviation": nonzero_recon_diff,
            "checked_scopes": len(recon), "share_sum_scopes": len(share_sum)}


def verify_paired_summary(summary_rows, contrast_rows, *, mutated_key=None, mutated_field=None, mutated_value=None):
    cmap = {(r["seed"], r["variant_id"]): r for r in contrast_rows}
    counts = collections.Counter(); max_mean_err = max_sd_err = 0.0
    for row in summary_rows:
        counts["rows"] += 1
        seeds = row["seeds"].split(";")
        metric = row["metric"]
        vals = []
        for s in seeds:
            c = cmap[(s, row["variant_id"])]
            if mutated_key == (row["variant_id"], row["group_definition"], metric) and mutated_field == s:
                c = dict(c); c[metric] = mutated_value
            vals.append(float(c[metric]))
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)) if len(vals) > 1 else None
        pos = sum(1 for x in vals if x > 0); neg = sum(1 for x in vals if x < 0); zer = len(vals) - pos - neg
        counts["mean_mismatch"] += not _close(row["mean_delta"], mean)
        max_mean_err = max(max_mean_err, abs(float(row["mean_delta"]) - mean))
        if sd is None:
            counts["sd_mismatch"] += (row["sample_sd_ddof1"] != "")
        else:
            counts["sd_mismatch"] += not _close(row["sample_sd_ddof1"], sd)
            max_sd_err = max(max_sd_err, abs(float(row["sample_sd_ddof1"]) - sd))
        counts["direction_mismatch"] += (
            int(row["direction_positive_count"]) != pos or int(row["direction_negative_count"]) != neg or
            int(row["direction_zero_count"]) != zer)
        counts["all_same_mismatch"] += (row["all_same_direction"] != str(pos == len(vals) or neg == len(vals)))
        counts["negative_mismatch"] += (row["negative_result"] != str(mean <= 0.0))
        counts["n_mismatch"] += (int(row["n_seeds"]) != len(vals))
    return {"ok": bool(counts["rows"] == 63 and all(v == 0 for k, v in counts.items() if k != "rows")),
            "rows": counts["rows"], "counts": dict(counts), "max_mean_abs_error": max_mean_err,
            "max_sd_abs_error": max_sd_err}


def verify_fixture_component_and_summary(agg_dir):
    agg_dir = Path(agg_dir)
    comp_rows = _read_csv(agg_dir / "increment_components.csv")
    scopes_rows = _read_csv(agg_dir / "increment_scopes.csv")
    overall_rows = _read_csv(agg_dir / "variant_seed_overall.csv")
    summary_rows = _read_csv(agg_dir / "paired_summary.csv")
    contrast_rows = _read_csv(agg_dir / "paired_contrasts.csv")
    comp = verify_component_rows(comp_rows, scopes_rows, overall_rows)
    ps = verify_paired_summary(summary_rows, contrast_rows)
    # tamper a single component row and one summary contrast in memory
    first_non_g0 = next(r for r in comp_rows if r["variant_id"] != "G0" and r["net_share"] != "")
    key = (first_non_g0["seed"], first_non_g0["variant_id"], first_non_g0["scope"],
           first_non_g0["group"], first_non_g0["task"], first_non_g0["component"])
    t1 = verify_component_rows(comp_rows, scopes_rows, overall_rows, mutated_key=key,
                               mutated_field="weighted_delta", mutated_value=str(float(first_non_g0["weighted_delta"]) + 0.001))
    first_s = summary_rows[0]
    t2 = verify_paired_summary(summary_rows, contrast_rows,
                               mutated_key=(first_s["variant_id"], first_s["group_definition"], first_s["metric"]),
                               mutated_field=first_s["seeds"].split(";")[0], mutated_value="999.0")
    return {"ok": bool(comp["ok"] and ps["ok"] and not t1["ok"] and not t2["ok"]),
            "components": comp, "paired_summary": ps,
            "component_single_tamper_rejected": not t1["ok"],
            "paired_summary_contrast_tamper_rejected": not t2["ok"]}


def compare_history_seed17(history_dir=None):
    """Direct read of real seed17 historical evidence vs preliminary analyze outputs."""
    history_dir = Path(history_dir or (paths.S1_ROOT / "docs/research_reset_20261209/ours_study1_g_results_20270101"))
    # T3 field/kin map and scale from frozen stats
    fmap = _fields_map(paths.PROCESSED / "T3/fields/T3.csv")
    kin = {f: r["pattern_group_id"] for f, r in fmap.items()}
    stats = json.loads((paths.PROCESSED / "T3/stats/train_stats.json").read_text(encoding="utf-8"))
    scale = [float(c["effective_std"]) for task in ("y_disp", "y_force") for c in stats["columns"][task]]
    # read val_errors directly from frozen archives (no aggregate helper)
    def load_npz_bytes(b):
        with __import__("numpy").load(io.BytesIO(b), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    suffix = None
    with tarfile.open(paths.ROUND5_ARCHIVE, "r:gz") as tf:
        errs = {"G0": load_npz_bytes(tf.extractfile("r5_search_graphgps_C4_s20261117/val_errors.npz").read())}
    with tarfile.open(paths.INITIAL_SCREEN_PACKAGE, "r:gz") as tf:
        for v in ("G1", "G2", "G3"):
            errs[v] = load_npz_bytes(tf.extractfile(f"runs/study1g_{v}_s20261117/val_errors.npz").read())
    raw_scores = {}
    for v in errs:
        for role in ("val_load", "val_joint"):
            raw_scores[(v, role)] = _raw_field_scores(errs[v], role, scale)
    hist_rows = _read_csv(history_dir / "load_sensitivity.csv")
    counts = collections.Counter(); max_abs = {"delta": 0.0, "share": 0.0, "leave_out_relative_delta": 0.0}
    selected = {}
    for r in hist_rows:
        v, role = r["variant"], r["role"]
        kind = "field" if r["kind"] == "field_id" else "kinship"
        exp = reference_group_rows(raw_scores[(v, role)], raw_scores[("G0", role)], kin, kind)[r["name"]]
        counts["rows"] += 1
        counts["field_list_mismatch"] += ("|".join(exp["fields"]) != r["fields"])
        for key, val in (("delta", exp["delta"]), ("share", exp["share"]),
                         ("leave_out_relative_delta", exp["leave_relative"])):
            err = abs(float(r[key]) - float(val))
            max_abs[key] = max(max_abs[key], err)
            counts[key + "_mismatch"] += not _close(r[key], val)
        if r["role"] == "val_load" and v == "G2" and r["name"] in ("NF27", "NG14", "NG06"):
            selected[r["name"]] = {"kind": r["kind"], "fields": r["fields"],
                                   "delta_hist": float(r["delta"]), "delta_ref": exp["delta"],
                                   "share_hist": float(r["share"]), "share_ref": exp["share"],
                                   "leave_hist": float(r["leave_out_relative_delta"]),
                                   "leave_ref": exp["leave_relative"]}
    # component_contributions from real repack1 arrays vs history
    with tarfile.open(paths.INITIAL_SCREEN_PACKAGE, "r:gz") as tf:
        g0z = load_npz_bytes(tf.extractfile("G0_REFERENCE.npz").read())
        E = {"G0": __import__("numpy").asarray(g0z["inc_mse"], dtype=float)}
        for v in ("G1", "G2", "G3"):
            z = load_npz_bytes(tf.extractfile(f"diagnostics/study1g_{v}_s20261117/increment_graph_metrics.npz").read())
            E[v] = __import__("numpy").asarray(z["inc_mse"], dtype=float)
    comp_hist = _read_csv(history_dir / "component_contributions.csv")
    comp_counts = collections.Counter(); max_comp = 0.0
    names = list(g0z["components"].astype(str))
    for r in comp_hist:
        v = r["variant"]; c = names.index(r["component"])
        g0val = float(E["G0"][:, :, c].mean()); abl = float(E[v][:, :, c].mean())
        w = WEIGHT["disp"] if c < 6 else WEIGHT["force"]
        net = float(sum((E[v][:, :, k].mean() - E["G0"][:, :, k].mean()) *
                        (WEIGHT["disp"] if k < 6 else WEIGHT["force"]) for k in range(18)))
        wd = (abl - g0val) * w; share = wd / net if abs(net) > EPS else None
        comp_counts["rows"] += 1
        for key, val in (("G0", g0val), ("ablation", abl), ("weighted_delta", wd), ("net_share", share)):
            err = abs(float(r[key]) - val)
            max_comp = max(max_comp, err)
            comp_counts[key + "_mismatch"] += not _close(r[key], val)
    return {"ok": bool(counts["rows"] == 120 and all(v == 0 for k, v in counts.items() if k != "rows") and
                       comp_counts["rows"] == 54 and all(v == 0 for k, v in comp_counts.items() if k != "rows")),
            "load_sensitivity": {"rows": counts["rows"], "counts": dict(counts), "max_abs_error": max_abs,
                                 "selected_G2_val_load": selected},
            "component_contributions": {"rows": comp_counts["rows"], "counts": dict(comp_counts),
                                        "max_abs_error": max_comp},
            "scope": "real historical seed17 evidence only; no new seed records created"}
