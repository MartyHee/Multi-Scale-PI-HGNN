"""Shared eligibility checks for the DeepONet reload supplement.

Historical entry points (select/package/benchmark/preflight/train) are not
modified and keep rejecting original FAILED_ACCEPTANCE runs.  Explicit
versioned tools call this module to re-validate original files and supplement
record bindings at every consumer boundary.
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from . import config as cfg_mod
from . import paths
from . import pod as pod_mod
from . import select as select_mod
from . import supplement_common as sc
from src.r2_baseline import data as data_mod


class EligibilityError(RuntimeError):
    pass


def prepare_context(data=None, expected=None):
    if expected is None:
        expected = select_mod._expected_identity()
    if data is None:
        data = data_mod.R2Data()
    return {"data": data, "expected": expected}


def _require(cond, msg):
    if not cond:
        raise EligibilityError(msg)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _require_finite_tensor(t, label):
    _require(isinstance(t, torch.Tensor), f"{label} is not a tensor")
    _require(bool(torch.isfinite(t).all()), f"{label} non-finite")


def _load_json(path: Path):
    try:
        return paths.read_json(Path(path))
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(f"cannot read JSON {path}: {exc}") from exc


def _expected_task_identity(cid, seed, stage):
    if stage == "search":
        _require(int(seed) == 20261117, "search seed must be 20261117")
        return f"r2_search_deeponet_{cid}_s20261117"
    if stage == "seed":
        _require(int(seed) in (20261118, 20261119), "seed must be 20261118/20261119")
        return f"r2_seed_deeponet_{cid}_s{seed}"
    raise EligibilityError(f"unsupported stage: {stage!r}")


def _check_transform_meta(meta, manifest, transform_path, data, expected, master):
    _require(isinstance(meta, dict), "transform meta missing")
    _require(meta.get("schema") == "r2-round2-pod-transform-v1",
             "transform meta schema mismatch")
    _require(meta.get("key") == sc.FORMAL_TRANSFORM_KEY, "transform key mismatch")
    _require(meta.get("key") == manifest.get("identity", {}).get("transform_key"),
             "manifest/transform key mismatch")
    _require(meta.get("smoke") is False, "smoke transform is not formal")
    kf = meta.get("key_fields")
    _require(isinstance(kf, dict), "transform key_fields missing")
    _require(kf.get("schema") == "r2-round2-pod-transform-key-v1",
             "transform key_fields schema mismatch")
    _require(sc.sha256_json(kf) == meta.get("key"), "transform key_fields hash mismatch")
    _require(kf.get("train_sample_list_sha256") == expected["train_hash"],
             "transform train hash mismatch")
    _require(int(kf.get("n_train", -1)) == expected["train_count"],
             "transform n_train mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256"):
        _require(kf.get(k) == paths.EXPECTED[k], f"transform key_fields {k} mismatch")
    _require(kf.get("implementation_sha256") == paths.code_identity_sha(),
             "transform implementation code identity mismatch")
    _require(int(kf.get("design_rank", -1)) == 12 and int(kf.get("load_rank", -1)) == 48,
             "transform input ranks mismatch")
    _require(int(kf.get("max_output_rank", -1)) == 64,
             "transform output rank mismatch")
    pod_cfg = master.get("pod", {}).get("randomized_svd", {})
    _require(kf.get("algorithm") == "randomized_svd", "transform algorithm mismatch")
    _require(int(kf.get("random_state", -1)) == int(pod_cfg.get("random_state", -999)),
             "transform random_state mismatch")
    _require(int(kf.get("n_iter", -1)) == int(pod_cfg.get("n_iter", -999)),
             "transform n_iter mismatch")
    _require(int(kf.get("n_oversamples", -1)) == int(pod_cfg.get("n_oversamples", -999)),
             "transform n_oversamples mismatch")
    _require(bool(kf.get("smoke")) is False, "transform key_fields smoke true")
    _require(kf.get("schema_sha256") == paths.sha256_file(paths.PROCESSED / "T3/schema.json"),
             "transform schema hash mismatch")
    _require(kf.get("geometry_sha256") == paths.sha256_file(
        paths.PROCESSED / "T3/shared/T3_geometry.npz"), "transform geometry hash mismatch")
    _require(kf.get("design_members_sha256") == paths.sha256_file(
        paths.PROCESSED / "T3/shared/T3_design_members.npz"),
        "transform design members hash mismatch")
    _require(meta.get("load_rank") == 48 and meta.get("design_rank") == 12
             and meta.get("max_output_rank") == 64, "transform meta ranks mismatch")
    try:
        tr = pod_mod.PodTransform.load(transform_path, data, meta)
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(f"transform load failed: {exc}") from exc
    actual = meta.get("actual_rows", {})
    _require(actual.get("design_vt") == int(tr.design_vt.shape[0]) == 12,
             "transform design_vt rows mismatch")
    _require(actual.get("load_vt") == int(tr.load_vt.shape[0]) == 48,
             "transform load_vt rows mismatch")
    _require(actual.get("disp_vt") == int(tr.disp_vt.shape[0])
             and 0 < int(tr.disp_vt.shape[0]) <= 64, "transform disp_vt rows mismatch")
    _require(actual.get("force_vt") == int(tr.force_vt.shape[0])
             and 0 < int(tr.force_vt.shape[0]) <= 64, "transform force_vt rows mismatch")
    _require(manifest.get("transform_meta_sha256")
             == paths.sha256_file(transform_path.with_name("transform_meta.json")),
             "transform meta SHA mismatch")
    if "transform_meta" in manifest:
        _require(manifest["transform_meta"] == meta,
                 "manifest transform_meta differs from transform_meta.json")
    return tr


def _check_evidence_and_metrics(run_dir, manifest, ident, expected, data, score):
    vm_path = run_dir / "val_metrics.json"
    ev_path = run_dir / "val_errors.npz"
    _require(vm_path.is_file() and ev_path.is_file(),
             "val_metrics.json/val_errors.npz missing")
    _require(manifest.get("val_metrics_sha256") == paths.sha256_file(vm_path),
             "val_metrics SHA mismatch")
    _require(manifest.get("val_evidence_sha256") == paths.sha256_file(ev_path),
             "val_errors SHA mismatch")
    vm = _load_json(vm_path)
    _require(vm.get("schema") == "r2-round2-deeponet-val-metrics-v1",
             "val_metrics schema mismatch")
    _require(_is_num(vm.get("selection_metric")), "non-finite val_metrics selection")
    select_mod._same(vm["selection_metric"], score, "val_metrics selection mismatch")
    vm_slices = vm.get("slices")
    _require(isinstance(vm_slices, dict) and set(vm_slices) == set(paths.VAL_ROLES),
             "val_metrics slices roles mismatch")
    for role, n in expected["val_counts"].items():
        sl = vm_slices.get(role, {})
        _require(int(sl.get("n_samples", -1)) == int(n),
                 f"val_metrics n_samples mismatch {role}")
        metrics = sl.get("metrics", {})
        for task in ("disp", "force"):
            _require(int(metrics.get(task, {}).get("n_graphs", -1)) == int(n),
                     f"val_metrics {role}/{task} n_graphs mismatch")
    slice_sel = vm.get("slice_selection")
    _require(isinstance(slice_sel, dict) and set(slice_sel) == set(paths.VAL_ROLES),
             "val_metrics slice_selection roles mismatch")
    for role in paths.VAL_ROLES:
        _require(_is_num(slice_sel[role]), f"non-finite slice selection {role}")
    _require(isinstance(vm.get("reload_ok"), bool), "val_metrics reload_ok missing")
    _require(isinstance(manifest.get("reload_ok"), bool), "manifest reload_ok missing")
    _require(vm["reload_ok"] is manifest["reload_ok"],
             "manifest/val_metrics reload_ok mismatch")
    _require(_is_num(vm.get("recompute_abs_diff")), "val_metrics recompute_abs_diff missing")
    _require(abs(float(vm["recompute_abs_diff"])) < 1e-9,
             "val_metrics recompute_abs_diff exceeds tolerance")
    _require(_is_num(manifest.get("recompute_abs_diff")),
             "manifest recompute_abs_diff missing")
    select_mod._same(vm["recompute_abs_diff"], manifest["recompute_abs_diff"],
                     "manifest/val_metrics recompute_abs_diff mismatch")
    _require(abs(float(manifest["recompute_abs_diff"])) < 1e-9,
             "manifest recompute_abs_diff exceeds tolerance")
    _require(_is_int(vm.get("best_epoch")) and vm["best_epoch"] == manifest.get("best_epoch"),
             "val_metrics best_epoch mismatch")
    _require(_is_int(vm.get("n_params")) and vm["n_params"] == manifest.get("n_params"),
             "val_metrics n_params mismatch")
    trig = vm.get("transform", {})
    _require(trig.get("key") == ident.get("transform_key")
             and trig.get("sha256") == manifest.get("checkpoint_sha256", {}).get("transform"),
             "val_metrics transform binding mismatch")

    # Evidence NPZ: exact roles, full 1177 IDs in frozen order, finite arrays.
    z = np.load(ev_path, allow_pickle=False)
    roles = [str(x) for x in z["roles"]]
    _require(roles == list(paths.VAL_ROLES), "evidence roles order/set mismatch")
    select_mod._check_evidence_ids(ev_path, expected, "deeponet")
    expected_keys = {"roles"}
    for role in paths.VAL_ROLES:
        expected_keys.update({f"{role}_sample_ids", f"{role}_n_nodes",
                              f"{role}_n_beams", f"{role}_disp_abs_sum",
                              f"{role}_disp_sq_sum", f"{role}_force_abs_sum",
                              f"{role}_force_sq_sum"})
    _require(set(z.files) == expected_keys, "evidence NPZ unexpected/missing arrays")
    total_ids = []
    for role in paths.VAL_ROLES:
        n = int(expected["val_counts"][role])
        ids = z[f"{role}_sample_ids"]
        _require(ids.shape == (n,), f"evidence {role} sample_ids shape")
        total_ids.extend([str(x) for x in ids])
        nn = z[f"{role}_n_nodes"]
        nb = z[f"{role}_n_beams"]
        _require(nn.shape == (n,) and nb.shape == (n,),
                 f"evidence {role} node/beam shape")
        _require(bool(np.isfinite(nn.astype(np.float64)).all()
                      and np.isfinite(nb.astype(np.float64)).all()),
                 f"evidence {role} node/beam non-finite")
        _require(bool((nn > 0).all() and (nb > 0).all()),
                 f"evidence {role} node/beam non-positive")
        for suffix in ("disp_abs_sum", "disp_sq_sum", "force_abs_sum", "force_sq_sum"):
            arr = z[f"{role}_{suffix}"].astype(np.float64)
            _require(bool(np.isfinite(arr).all()), f"evidence {role}/{suffix} non-finite")
            _require(bool((arr >= 0).all()), f"evidence {role}/{suffix} negative")
    _require(len(total_ids) == 1177 and len(set(total_ids)) == 1177,
             "evidence full 1177 ID uniqueness/count mismatch")
    rec = data_mod.recompute_selection_from_evidence(ev_path, data.train_std())
    _require(set(rec) == set(paths.VAL_ROLES) | {"selection"},
             "evidence recompute roles mismatch")
    for role in paths.VAL_ROLES:
        _require(_is_num(rec[role].get("selection")),
                 f"non-finite recomputed slice selection {role}")
        _require(abs(float(rec[role]["selection"]) - float(slice_sel[role])) < 1e-9,
                 f"slice recomputation mismatch {role}")
    _require(_is_num(rec.get("selection")), "non-finite recomputed selection")
    select_mod._same(rec["selection"], score, "evidence recomputation mismatch")
    return vm, rec


def _check_train_log(run_dir, manifest, best_val, score, best_epoch, epochs_completed):
    log = run_dir / "train_log.csv"
    _require(log.is_file(), "missing train_log.csv")
    _require(manifest.get("train_log_sha256") == paths.sha256_file(log),
             "train_log SHA mismatch")
    header_expect = ["epoch", "train_loss", "val_design", "val_load", "val_joint",
                     "val_selection", "best_val", "improved", "no_improve", "grad_norm"]
    with log.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        _require(reader.fieldnames == header_expect, "train_log header mismatch")
        raw_rows = list(reader)
    _require(len(raw_rows) == int(epochs_completed),
             "train_log row count != epochs_completed")
    _require(_is_int(best_epoch) and 0 <= int(best_epoch) < len(raw_rows),
             "best_epoch out of range")
    vals = []
    run_best = math.inf
    run_no_improve = 0
    for i, row in enumerate(raw_rows):
        _require(int(row["epoch"]) == i, "train_log epoch continuity mismatch")
        for k in header_expect[1:]:
            _require(_is_num(float(row[k])), f"train_log non-finite {k} row {i}")
        _require(int(row["improved"]) in (0, 1), f"train_log improved invalid row {i}")
        _require(int(row["no_improve"]) >= 0, f"train_log no_improve invalid row {i}")
        sel = float(row["val_selection"])
        vals.append(sel)
        improved = sel < run_best
        if improved:
            run_best = sel
            run_no_improve = 0
            exp_improved = 1
        else:
            run_no_improve += 1
            exp_improved = 0
        _require(int(row["improved"]) == exp_improved,
                 f"train_log improved flag mismatch row {i}")
        _require(int(row["no_improve"]) == run_no_improve,
                 f"train_log no_improve mismatch row {i}")
        _require(abs(float(row["best_val"]) - run_best) < 1e-9,
                 f"train_log best_val mismatch row {i}")
    _require(all(math.isfinite(v) for v in vals), "non-finite per-epoch scores")
    first_best = min(range(len(vals)), key=lambda i: (vals[i], i))
    _require(first_best == int(best_epoch), "best_epoch is not earliest optimum")
    _require(int(raw_rows[best_epoch]["improved"]) == 1, "best epoch improved flag")
    _require(abs(float(raw_rows[best_epoch]["best_val"]) - float(best_val)) < 1e-9,
             "best_val != log running best at best epoch")
    # Preserve original select cross-forward rule and log checks.
    try:
        select_mod._check_train_log(run_dir, manifest, float(best_val), float(score),
                                    int(best_epoch))
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(f"original train_log check failed: {exc}") from exc


def _check_state_dict(state, fresh, label):
    _require(isinstance(state, dict) and state, f"{label} model_state missing")
    fresh_state = fresh.state_dict()
    _require(set(state.keys()) == set(fresh_state.keys()),
             f"{label} state keys mismatch")
    for k, ref in fresh_state.items():
        t = state[k]
        _require(isinstance(t, torch.Tensor), f"{label} state {k} not tensor")
        _require(t.dtype == ref.dtype and tuple(t.shape) == tuple(ref.shape),
                 f"{label} state dtype/shape mismatch {k}")
        _require_finite_tensor(t, f"{label} state {k}")


def validate_deeponet_core(run_dir: Path, master, model: str, cid: str, seed: int,
                           expected_stage: str, ctx=None, allow_fixture=False):
    """Strict original-artifact validation shared by candidate/complete paths."""
    run_dir = Path(run_dir)
    _require(model == "deeponet", "supplement only supports DeepONet")
    _require(cid in cfg_mod.CONFIG_IDS, f"invalid config id {cid}")
    expected_stage = expected_stage or ("search" if int(seed) == 20261117 else "seed")
    expected_task_id = _expected_task_identity(cid, seed, expected_stage)
    sc.assert_original_identity()
    if ctx is None:
        ctx = prepare_context()
    data = ctx["data"]
    expected = ctx["expected"]
    mp = run_dir / "run_manifest.json"
    _require(mp.is_file(), f"run_manifest missing: {mp}")
    m = _load_json(mp)
    _require(m.get("schema") == "r2-round2-deeponet-run-manifest-v1",
             "manifest schema mismatch")
    ident = m.get("identity")
    _require(isinstance(ident, dict), "manifest identity missing")
    is_fixture = bool(m.get("fixture") or ident.get("fixture"))
    if bool(m.get("fixture")) != bool(ident.get("fixture")):
        raise EligibilityError("fixture marker inconsistent")
    if is_fixture and not allow_fixture:
        raise EligibilityError("fixture identity rejected by formal entrypoint")
    if bool(is_fixture) != bool(allow_fixture):
        raise EligibilityError("fixture flag mismatch: formal run under fixture test entry")

    _require(ident.get("schema") == "r2-round2-deeponet-run-identity-v1",
             "identity schema mismatch")
    _require(ident.get("mode") == "formal", "not formal identity")
    _require(ident.get("model") == "deeponet", "model mismatch")
    _require(ident.get("config_id") == cid, "config_id mismatch")
    _require(ident.get("seed") == int(seed), "seed mismatch")
    _require(ident.get("stage") == expected_stage, "stage mismatch")
    _require(ident.get("task_id") == expected_task_id, "task_id mismatch")
    _require(not ident.get("smoke_caps"), "smoke caps present")
    caps = ident.get("caps")
    _require(isinstance(caps, dict)
             and set(caps) == {"max_train_samples", "max_val_samples",
                               "max_train_batches"}
             and all(v is None for v in caps.values()),
             "caps missing or non-formal truncation")
    _require(ident.get("config_sha256") == cfg_mod.config_hash(
        cfg_mod.resolve(master, "deeponet", cid)), "config hash mismatch")
    resolved = cfg_mod.resolve(master, "deeponet", cid)
    rcfg = m.get("resolved_config")
    _require(isinstance(rcfg, dict), "resolved_config missing")
    _require(cfg_mod.config_hash(rcfg) == ident["config_sha256"],
             "manifest resolved_config hash mismatch")
    _require(ident.get("code_sha256") == paths.code_identity(),
             "code identity mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "data_spec_sha256", "loader_sha256"):
        _require(ident.get(k) == paths.EXPECTED[k], f"identity {k} mismatch")
    _require(ident.get("train_sample_list_sha256") == expected["train_hash"],
             "train sample hash mismatch")
    _require(ident.get("train_sample_count") == expected["train_count"],
             "train sample count mismatch")
    _require(ident.get("val_sample_list_sha256") == expected["val_hashes"],
             "val sample hash mismatch")
    _require(ident.get("val_sample_counts") == expected["val_counts"],
             "val sample counts mismatch")
    _require(sum(int(v) for v in expected["val_counts"].values()) == 1177,
             "expected val total != 1177")
    _require(ident.get("transform_key") == sc.FORMAL_TRANSFORM_KEY,
             "formal transform key mismatch")
    _require(Path(ident.get("run_dir", "")).resolve() == run_dir.resolve(),
             "run_dir identity/path mismatch")

    _require(_is_int(m.get("best_epoch")) and _is_int(m.get("epochs_completed"))
             and int(m["epochs_completed"]) >= 1, "epoch fields invalid")
    _require(_is_num(m.get("best_val")) and _is_num(m.get("eval_selection")),
             "non-finite best_val/eval_selection")
    score = float(m["eval_selection"])
    _require(_is_num(m.get("recompute_abs_diff"))
             and abs(float(m["recompute_abs_diff"])) < 1e-9,
             "manifest recompute_abs_diff invalid")
    _require(m.get("error") is None and m.get("traceback") is None,
             "manifest carries unexpected failure error/traceback")

    ck = m.get("checkpoint_sha256")
    _require(isinstance(ck, dict) and all(isinstance(ck.get(k), str)
                                          for k in ("best", "last", "transform")),
             "checkpoint_sha256 incomplete")
    ck_dir = run_dir / "checkpoints"
    best_path = ck_dir / "best.pt"
    last_path = ck_dir / "last.pt"
    tr_path = ck_dir / "transform.npz"
    meta_path = ck_dir / "transform_meta.json"
    for p, digest, label in ((best_path, ck.get("best"), "best.pt"),
                             (last_path, ck.get("last"), "last.pt"),
                             (tr_path, ck.get("transform"), "transform.npz")):
        _require(p.is_file(), f"missing {label}")
        _require(paths.sha256_file(p) == digest, f"{label} SHA mismatch")
    _require(meta_path.is_file(), "transform_meta.json missing")
    _require(m.get("transform_meta_sha256") == paths.sha256_file(meta_path),
             "transform_meta SHA mismatch")
    meta = _load_json(meta_path)
    tr = _check_transform_meta(meta, m, tr_path, data, expected, master)

    vm, _rec = _check_evidence_and_metrics(run_dir, m, ident, expected, data, score)

    fresh = cfg_mod.build_model("deeponet", resolved)
    n_params = cfg_mod.parameter_count(fresh)
    _require(m.get("n_params") == n_params, "manifest n_params mismatch")
    _require(vm.get("n_params") == n_params, "val_metrics n_params mismatch")

    best = torch.load(best_path, map_location="cpu", weights_only=True)
    _require(isinstance(best, dict), "best.pt structure invalid")
    _require(best.get("identity") == ident, "best.pt identity mismatch")
    _require(best.get("epoch") == m.get("best_epoch"), "best.pt epoch mismatch")
    _require(_is_num(best.get("best_val")), "best.pt best_val non-finite")
    best_val = float(best["best_val"])
    _require(abs(best_val - float(m["best_val"])) < 1e-9,
             "best.pt/manifest best_val mismatch")
    _check_state_dict(best.get("model_state"), fresh, "best.pt")
    try:
        fresh.load_state_dict(best["model_state"], strict=True)
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(f"best.pt strict load failed: {exc}") from exc

    last = torch.load(last_path, map_location="cpu", weights_only=False)
    _require(isinstance(last, dict), "last.pt structure invalid")
    _require(last.get("identity") == ident, "last.pt identity mismatch")
    _require(last.get("epoch") == int(m["epochs_completed"]) - 1,
             "last.pt epoch mismatch")
    _require(last.get("next_epoch") == int(m["epochs_completed"]),
             "last.pt next_epoch mismatch")
    _require(last.get("best_epoch") == m.get("best_epoch"),
             "last.pt best_epoch mismatch")
    _require(_is_num(last.get("best_val"))
             and abs(float(last["best_val"]) - best_val) < 1e-9,
             "last.pt best_val mismatch")
    _require("optimizer_state" in last and "rng" in last,
             "last.pt optimizer/rng missing")
    _check_state_dict(last.get("model_state"), fresh, "last.pt")

    _check_train_log(run_dir, m, best_val, score, int(m["best_epoch"]),
                     int(m["epochs_completed"]))
    # Original cross-forward tolerance rule: isclose(rtol=1e-6, atol=1e-9).
    try:
        _require(math.isclose(best_val, score, rel_tol=1e-6, abs_tol=1e-9),
                 f"cross-forward drift: best={best_val} score={score}")
    except Exception as exc:  # noqa: BLE001
        if isinstance(exc, EligibilityError):
            raise
        raise EligibilityError(str(exc)) from exc

    # Committed recovery generation must match the main artifacts.
    rec = m.get("recovery")
    _require(isinstance(rec, dict) and rec.get("gen"), "manifest recovery missing")
    gen_rel = rec["gen"]
    _require(isinstance(gen_rel, str) and gen_rel.startswith("recovery/"),
             "recovery gen must be under recovery/")
    rel_gen = gen_rel[len("recovery/"):]
    try:
        gen_dir = sc.resolve_under(run_dir / "recovery", rel_gen)
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(f"recovery generation path invalid: {exc}") from exc
    _require((run_dir / "recovery").resolve() in gen_dir.parents,
             "recovery generation escapes recovery root")
    _require(gen_dir.is_dir(), "recovery generation directory missing")
    gen_last, gen_best, gen_log = (gen_dir / "last.pt", gen_dir / "best.pt",
                                   gen_dir / "train_log.csv")
    for p in (gen_last, gen_best, gen_log):
        _require(p.is_file(), f"recovery generation missing {p.name}")
    _require(rec.get("log_sha256") == paths.sha256_file(gen_log)
             and rec.get("log_sha256") == m.get("train_log_sha256"),
             "recovery train_log SHA mismatch")
    _require(int(rec.get("log_bytes", -1)) == gen_log.stat().st_size,
             "recovery train_log bytes mismatch")
    _require(rec.get("last_sha256") == paths.sha256_file(gen_last)
             and rec.get("last_sha256") == ck.get("last"),
             "recovery last.pt SHA mismatch")
    _require(rec.get("best_sha256") == paths.sha256_file(gen_best)
             and rec.get("best_sha256") == ck.get("best"),
             "recovery best.pt SHA mismatch")
    _require(rec.get("epoch") == int(m["epochs_completed"]) - 1,
             "recovery epoch mismatch")
    _require(rec.get("best_epoch") == m.get("best_epoch"),
             "recovery best_epoch mismatch")
    _require(_is_num(rec.get("best_val"))
             and abs(float(rec["best_val"]) - best_val) < 1e-9,
             "recovery best_val mismatch")
    _require(rec.get("no_improve") == m.get("no_improve"),
             "recovery no_improve mismatch")
    _require(paths.sha256_file(best_path) == paths.sha256_file(gen_best),
             "main best.pt differs from committed generation")
    _require(paths.sha256_file(last_path) == paths.sha256_file(gen_last),
             "main last.pt differs from committed generation")
    _require(paths.sha256_file(run_dir / "train_log.csv")
             == paths.sha256_file(gen_log), "main train_log differs from committed generation")

    return {
        "identity": ident, "manifest": m, "manifest_sha256": paths.sha256_file(mp),
        "resolved_config": rcfg, "score": score, "best_val": best_val,
        "best_epoch": int(m["best_epoch"]),
        "epochs_completed": int(m["epochs_completed"]),
        "original_status": m.get("status"),
        "original_reload_ok": m.get("reload_ok"),
        "recompute_abs_diff": float(m["recompute_abs_diff"]),
        "checkpoint_sha256": {"best": ck["best"], "last": ck["last"],
                              "transform": ck["transform"]},
        "train_log_sha256": m["train_log_sha256"],
        "transform_meta_sha256": m["transform_meta_sha256"],
        "val_metrics_sha256": m["val_metrics_sha256"],
        "val_evidence_sha256": m["val_evidence_sha256"],
        "recovery_gen": gen_rel, "recovery": rec,
        "task_id": ident["task_id"], "stage": ident["stage"],
        "model": ident["model"], "config_id": ident["config_id"],
        "seed": int(ident["seed"]), "fixture": is_fixture,
        "n_params": n_params, "data": data, "expected": expected,
        "transform": tr, "val_metrics": vm, "core_dir": str(run_dir),
    }


def validate_candidate_failure_only(core: dict) -> dict:
    """Accept only the unique old reload failure condition."""
    m = core["manifest"]
    _require(m.get("status") == "FAILED_ACCEPTANCE",
             f"original status must be FAILED_ACCEPTANCE, got {m.get('status')!r}")
    _require(m.get("reload_ok") is False, "original reload_ok must be false")
    _require(core["val_metrics"].get("reload_ok") is False,
             "val_metrics reload_ok must be false")
    _require(abs(float(core["recompute_abs_diff"])) < 1e-9,
             "recompute failure is not a reload-only failure")
    _require(_is_num(core["score"]) and math.isfinite(float(core["score"])),
             "non-finite original score")
    return core


def validate_original_complete(core: dict) -> dict:
    m = core["manifest"]
    _require(m.get("status") == "COMPLETE", "original status is not COMPLETE")
    _require(m.get("reload_ok") is True, "original COMPLETE reload_ok must be true")
    _require(core["val_metrics"].get("reload_ok") is True,
             "val_metrics reload_ok must be true")
    _require(abs(float(core["recompute_abs_diff"])) < 1e-9,
             "original recompute_abs_diff exceeds tolerance")
    _require(_is_num(core["score"]) and math.isfinite(float(core["score"])),
             "non-finite original score")
    return core


def _check_record_reload_check(rc):
    _require(isinstance(rc, dict), "record reload_check missing")
    _require(rc.get("overall_passed") is True, "record reload_check not passed")
    _require(rc.get("fallback_used") is False, "record used silent fallback")
    _require(rc.get("retried_ordinary_gpu") is False,
             "record retried ordinary GPU instead of deterministic mode")
    _require(rc.get("deterministic_unavailable") is False,
             "record has deterministic_unavailable")
    _require(int(rc.get("rounds", -1)) == sc.RELOAD_ROUNDS,
             "record reload rounds mismatch")
    _require(float(rc.get("rtol", -1)) == sc.RELOAD_RTOL,
             "record reload rtol mismatch")
    _require(float(rc.get("atol", -1)) == sc.RELOAD_ATOL,
             "record reload atol mismatch")
    _require(rc.get("input_sample_id") == sc.EXPECTED_RELOAD_SAMPLE_ID,
             "record reload input sample mismatch")
    for dev_key, need_det in (("cpu", False), ("cuda_deterministic", True)):
        dev = rc.get(dev_key)
        _require(isinstance(dev, dict), f"record reload {dev_key} missing")
        _require(dev.get("passed") is True, f"record reload {dev_key} not passed")
        _require(dev.get("models_independent") is True,
                 f"record reload {dev_key} models not independent")
        _require(dev.get("reload_state_equal") is True,
                 f"record reload {dev_key} reload state mismatch")
        _require(dev.get("state_check_before_after") is True,
                 f"record reload {dev_key} state changed")
        _require(dev.get("finite_outputs") is True,
                 f"record reload {dev_key} non-finite outputs")
        if need_det:
            _require(dev.get("device") == "cuda:0",
                     "record GPU deterministic device mismatch")
            _require(dev.get("deterministic_algorithms") is True,
                     "record GPU deterministic flag false")
            _require(dev.get("warn_only") is False,
                     "record GPU deterministic warn_only must be false")
            _require(dev.get("cublas_workspace_config") == ":4096:8",
                     "record GPU CUBLAS workspace mismatch")
            _require(dev.get("visible_devices") == "0",
                     "record GPU visible devices mismatch")
            _require(dev.get("physical_gpu") == 0,
                     "record GPU physical id mismatch")
            _require(dev.get("cudnn_deterministic") is True,
                     "record cudnn deterministic false")
            _require(dev.get("cudnn_benchmark") is False,
                     "record cudnn benchmark must be false")
        else:
            _require(dev.get("device") == "cpu", "record CPU device mismatch")
            _require(dev.get("torch_num_threads") == 1,
                     "record CPU not single-threaded")
        outs = dev.get("outputs")
        _require(isinstance(outs, dict) and set(outs) == {"disp", "force"},
                 f"record reload {dev_key} outputs keys mismatch")
        for task in ("disp", "force"):
            o = outs[task]
            _require(isinstance(o, dict), f"record {dev_key}/{task} missing")
            for cmp_name in ("same_a", "same_b", "reload"):
                c = o.get(cmp_name)
                _require(isinstance(c, dict), f"record {dev_key}/{task}/{cmp_name} missing")
                _require(c.get("all_close") is True,
                         f"record {dev_key}/{task}/{cmp_name} not close")
                _require(c.get("failed_pairs") == 0
                         and c.get("max_failing_elements") == 0,
                         f"record {dev_key}/{task}/{cmp_name} failed pairs")
                _require(_is_num(c.get("max_abs_diff"))
                         and float(c["max_abs_diff"]) >= 0.0,
                         f"record {dev_key}/{task}/{cmp_name} max_abs_diff invalid")
                _require(isinstance(c.get("all_equal"), bool),
                         f"record {dev_key}/{task}/{cmp_name} all_equal invalid")
                _require(int(c.get("pairs_total", -1)) in (5, 6),
                         f"record {dev_key}/{task}/{cmp_name} pairs_total invalid")
    return True


def validate_supplement_record(run_dir: Path, task_id: str, supplement_root: Path,
                               core: dict, ctx=None, allow_fixture=False):
    """Validate reload record (supplement or COMPLETE seed review) and bindings."""
    run_dir = Path(run_dir)
    _require(ctx is not None, "context required")
    status = core["original_status"]
    if status == "FAILED_ACCEPTANCE":
        validate_candidate_failure_only(core)
        expected_kind = sc.RECORD_KIND_SUPPLEMENT
    elif (status == "COMPLETE" and core["stage"] == "seed"
          and int(core["seed"]) in (20261118, 20261119)
          and core["model"] == "deeponet"):
        validate_original_complete(core)
        expected_kind = sc.RECORD_KIND_COMPLETE_SEED_REVIEW
    else:
        raise EligibilityError(
            f"no reload record kind is allowed for status={status!r} "
            f"stage={core.get('stage')!r} seed={core.get('seed')!r}")
    rec_path = sc.safe_record_paths(Path(supplement_root), task_id)
    try:
        side = sc.read_sidecar(rec_path)
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(str(exc)) from exc
    try:
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise EligibilityError(f"reload record JSON invalid: {exc}") from exc
    required_top = {
        "schema", "tool", "review_kind", "review_status",
        "original_status", "original_reload_ok",
        "task_id", "model", "config_id", "seed", "stage", "fixture",
        "identity", "run_dir", "bindings", "reload_check",
        "original_state_evidence", "environment", "created_utc", "expires_utc",
    }
    _require(isinstance(rec, dict) and required_top.issubset(rec.keys()),
             f"reload record incomplete: missing "
             f"{sorted(required_top - set(rec.keys() if isinstance(rec, dict) else []))}")
    _require(rec["schema"] == sc.SUPPLEMENT_RECORD_SCHEMA,
             "reload record schema mismatch")
    _require(rec["review_kind"] == expected_kind,
             f"reload record kind mismatch: {rec.get('review_kind')!r} != {expected_kind!r}")
    _require(rec["review_status"] == "PASS", "reload record not PASS")
    _require(rec["original_status"] == core["original_status"],
             "reload record original_status changed")
    _require(rec["original_reload_ok"] is core["original_reload_ok"],
             "reload record original_reload_ok changed")
    _require(bool(rec["fixture"]) == bool(core["fixture"]),
             "reload record fixture flag mismatch")
    if rec["fixture"] and not allow_fixture:
        raise EligibilityError("fixture reload record rejected by formal entrypoint")
    if bool(rec["fixture"]) != bool(allow_fixture):
        raise EligibilityError("fixture reload record flag mismatch")
    _require(rec["task_id"] == task_id and rec["task_id"] == core["task_id"],
             "reload record task_id mismatch")
    _require(rec["model"] == core["model"] and rec["config_id"] == core["config_id"]
             and rec["seed"] == core["seed"] and rec["stage"] == core["stage"],
             "reload record model/config/seed/stage mismatch")
    _require(rec["identity"] == core["identity"],
             "reload record identity differs from original manifest")
    _require(Path(rec["run_dir"]).resolve() == run_dir.resolve(),
             "reload record run_dir mismatch/path escape")

    current_tool = sc.tool_identity()
    _require(rec["tool"] == current_tool,
             "reload tool version/hash differs from current tool identity")
    _require(current_tool["original_code_identity_sha256"]
             == sc.ORIGINAL_CODE_IDENTITY_SHA256, "original code identity drift")
    _require(current_tool["original_sync_manifest_sha256"]
             == sc.ORIGINAL_SYNC_MANIFEST_SHA256, "original sync manifest drift")

    created = sc.parse_utc(rec["created_utc"])
    expires = sc.parse_utc(rec["expires_utc"])
    now = sc.parse_utc(sc.utc_now())
    _require(expires > created, "reload record expiry invalid")
    if now > expires:
        raise EligibilityError("reload record expired")
    if created > now + __import__("datetime").timedelta(minutes=5):
        raise EligibilityError("reload record created_utc is in the future")

    b = rec["bindings"]
    _require(isinstance(b, dict), "reload record bindings missing")
    need_bind = {
        "run_manifest_sha256", "checkpoint_sha256", "transform_meta_sha256",
        "train_log_sha256", "val_metrics_sha256", "val_evidence_sha256",
        "config_sha256", "code_identity_sha256", "transform_key",
        "recovery_gen", "recovery_log_sha256", "recovery_last_sha256",
        "recovery_best_sha256",
    }
    _require(need_bind.issubset(b.keys()), "reload record bindings incomplete")
    _require(b["run_manifest_sha256"] == core["manifest_sha256"],
             "reload record run_manifest binding mismatch")
    _require(b["checkpoint_sha256"] == core["checkpoint_sha256"],
             "reload record checkpoint binding mismatch")
    _require(b["transform_meta_sha256"] == core["transform_meta_sha256"],
             "reload record transform_meta binding mismatch")
    _require(b["train_log_sha256"] == core["train_log_sha256"],
             "reload record train_log binding mismatch")
    _require(b["val_metrics_sha256"] == core["val_metrics_sha256"],
             "reload record val_metrics binding mismatch")
    _require(b["val_evidence_sha256"] == core["val_evidence_sha256"],
             "reload record val_evidence binding mismatch")
    _require(b["config_sha256"] == core["identity"]["config_sha256"],
             "reload record config binding mismatch")
    _require(b["code_identity_sha256"] == paths.code_identity_sha(),
             "reload record code identity binding mismatch")
    _require(b["transform_key"] == core["identity"]["transform_key"],
             "reload record transform key binding mismatch")
    _require(b["recovery_gen"] == core["recovery_gen"],
             "reload record recovery gen binding mismatch")
    _require(b["recovery_log_sha256"] == core["recovery"].get("log_sha256")
             and b["recovery_last_sha256"] == core["recovery"].get("last_sha256")
             and b["recovery_best_sha256"] == core["recovery"].get("best_sha256"),
             "reload record recovery hash binding mismatch")
    checks = (
        (run_dir / "run_manifest.json", b["run_manifest_sha256"]),
        (run_dir / "checkpoints/best.pt", b["checkpoint_sha256"].get("best")),
        (run_dir / "checkpoints/last.pt", b["checkpoint_sha256"].get("last")),
        (run_dir / "checkpoints/transform.npz", b["checkpoint_sha256"].get("transform")),
        (run_dir / "checkpoints/transform_meta.json", b["transform_meta_sha256"]),
        (run_dir / "train_log.csv", b["train_log_sha256"]),
        (run_dir / "val_metrics.json", b["val_metrics_sha256"]),
        (run_dir / "val_errors.npz", b["val_evidence_sha256"]),
    )
    for p, exp in checks:
        _require(isinstance(exp, str) and len(exp) == 64,
                 f"reload record binding digest invalid {p.name}")
        _require(p.is_file() and paths.sha256_file(p) == exp,
                 f"actual file differs from reload record binding {p.name}")

    ofe = rec["original_state_evidence"]
    _require(isinstance(ofe, dict), "original_state_evidence missing")
    _require(ofe.get("manifest_status") == core["original_status"]
             and ofe.get("manifest_reload_ok") is core["original_reload_ok"]
             and ofe.get("val_metrics_reload_ok") is core["val_metrics"].get("reload_ok"),
             "reload record original state evidence mismatch")
    _require(ofe.get("run_manifest_sha256") == b["run_manifest_sha256"]
             and ofe.get("val_metrics_sha256") == b["val_metrics_sha256"],
             "reload record original state evidence hash mismatch")
    _require(_is_num(ofe.get("recompute_abs_diff"))
             and abs(float(ofe["recompute_abs_diff"])) < 1e-9,
             "reload record original state evidence recompute mismatch")

    _check_record_reload_check(rec["reload_check"])
    _require(isinstance(rec["environment"], dict) and rec["environment"],
             "reload record environment missing")
    return {
        "record_path": str(rec_path),
        "record_relpath": f"{task_id}/record.json",
        "record_sha256": side["record_sha256"],
        "sidecar_sha256": side["sidecar_sha256"],
        "tool_version": current_tool["version"],
        "tool_sha256": current_tool["sha256"],
        "fixture": bool(rec["fixture"]),
        "review_kind": rec["review_kind"],
        "review_status": rec["review_status"],
        "original_status": rec["original_status"],
        "original_reload_ok": rec["original_reload_ok"],
        "created_utc": rec["created_utc"],
        "expires_utc": rec["expires_utc"],
        "bindings": b,
        "record": rec,
    }


def validate_eligible_run(run_dir: Path, master, model: str, cid: str, seed: int,
                          stage: str, supplement_root: Path, ctx=None,
                          allow_fixture=False):
    """Shared qualification entry: original COMPLETE or reload-reviewed seed."""
    run_dir = Path(run_dir)
    mp = run_dir / "run_manifest.json"
    _require(mp.is_file(), f"run_manifest missing: {mp}")
    m = _load_json(mp)
    status = m.get("status")
    is_fixture = bool(m.get("fixture") or m.get("identity", {}).get("fixture"))
    if bool(is_fixture) != bool(allow_fixture):
        if is_fixture and not allow_fixture:
            raise EligibilityError("fixture identity rejected by formal entrypoint")
        raise EligibilityError("fixture flag mismatch")
    core = validate_deeponet_core(run_dir, master, model, cid, seed, stage,
                                  ctx=ctx, allow_fixture=allow_fixture)
    if status == "COMPLETE":
        validate_original_complete(core)
        if (stage == "seed" and int(seed) in (20261118, 20261119)
                and model == "deeponet"):
            if supplement_root is None:
                raise EligibilityError("DeepONet seed COMPLETE requires independent reload review record")
            rec = validate_supplement_record(run_dir, core["task_id"],
                                             Path(supplement_root), core,
                                             ctx=ctx, allow_fixture=allow_fixture)
            return {
                "eligibility": sc.ELIG_COMPLETE_REVIEWED,
                "original_status": "COMPLETE",
                "original_reload_ok": True,
                "supplement": None,
                "complete_review": rec,
                "record": rec,
                "core": core,
            }
        return {
            "eligibility": sc.ELIG_ORIGINAL_COMPLETE,
            "original_status": "COMPLETE",
            "original_reload_ok": True,
            "supplement": None,
            "complete_review": None,
            "record": None,
            "core": core,
        }
    if status == "FAILED_ACCEPTANCE":
        validate_candidate_failure_only(core)
        if supplement_root is None:
            raise EligibilityError("reload record root required for FAILED_ACCEPTANCE")
        sup = validate_supplement_record(run_dir, core["task_id"], Path(supplement_root),
                                         core, ctx=ctx, allow_fixture=allow_fixture)
        return {
            "eligibility": sc.ELIG_SUPPLEMENTED,
            "original_status": "FAILED_ACCEPTANCE",
            "original_reload_ok": False,
            "supplement": sup,
            "complete_review": None,
            "record": sup,
            "core": core,
        }
    raise EligibilityError(f"run status {status!r} is not eligible")


def _locate_search_runs(runs_root: Path, model: str):
    root = Path(runs_root)
    _require(root.exists() and root.is_dir(), f"runs_root missing/not directory: {root}")
    _require(not root.is_symlink(), "runs_root symlink rejected")
    root_res = root.resolve()
    found = {c: [] for c in cfg_mod.CONFIG_IDS}
    for p in sorted(root.rglob("run_manifest.json")):
        try:
            p_res = p.resolve()
        except Exception as exc:  # noqa: BLE001
            raise EligibilityError(f"run_manifest resolve failed: {p}: {exc}") from exc
        if root_res not in p_res.parents:
            raise EligibilityError(f"run_manifest escapes runs_root: {p}")
        if p.is_symlink() or p.parent.is_symlink():
            raise EligibilityError(f"symlink run path rejected: {p}")
        run_dir = p.parent.resolve()
        if run_dir.parent != root_res:
            raise EligibilityError(f"run path is not a direct child of runs_root: {run_dir}")
        try:
            m = _load_json(p)
        except Exception as exc:  # noqa: BLE001
            raise EligibilityError(f"invalid run_manifest under runs_root: {p}: {exc}") from exc
        ident = m.get("identity", {})
        if (ident.get("model") == model and ident.get("seed") == 20261117
                and str(ident.get("task_id", "")).startswith("r2_search_")):
            cid = ident.get("config_id")
            if cid not in cfg_mod.CONFIG_IDS:
                raise EligibilityError(f"unexpected config_id in search run: {cid!r}")
            found[cid].append(run_dir)
    out = {}
    for cid in cfg_mod.CONFIG_IDS:
        if len(found[cid]) != 1:
            raise EligibilityError(
                f"expected exactly one search run for {cid} under {root_res}, "
                f"got {len(found[cid])}")
        d = found[cid][0]
        expected_tid = f"r2_search_{model}_{cid}_s20261117"
        if d.name != expected_tid:
            raise EligibilityError(
                f"search run path/task mismatch for {cid}: {d.name} != {expected_tid}")
        out[cid] = d
    return out


def _stable_diff(a, b, path=""):
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            return f"{path}: type dict mismatch"
        if set(a) != set(b):
            return (f"{path}: keys differ missing={sorted(set(b) - set(a))} "
                    f"extra={sorted(set(a) - set(b))}")
        for k in sorted(a):
            d = _stable_diff(a[k], b[k], f"{path}.{k}" if path else str(k))
            if d:
                return d
        return None
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)):
            return f"{path}: type list mismatch"
        if len(a) != len(b):
            return f"{path}: length mismatch {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _stable_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    if isinstance(a, bool) or isinstance(b, bool):
        if type(a) is not type(b) or a != b:
            return f"{path}: bool mismatch {a!r} != {b!r}"
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if not (math.isfinite(float(a)) and math.isfinite(float(b))):
            return f"{path}: non-finite numeric"
        if abs(float(a) - float(b)) > 1e-9:
            return f"{path}: numeric mismatch {a!r} != {b!r}"
        return None
    if a != b:
        return f"{path}: value mismatch {a!r} != {b!r}"
    return None


def validate_selection_v2(selection_path: Path, master, runs_root: Path,
                          supplement_root: Path, model="deeponet", ctx=None,
                          allow_fixture=False):
    """Revalidate a v2 FROZEN_SUPPLEMENT selection from real runs_root sources.

    Every one of the four configs is revalidated from the caller-provided
    runs_root (not from paths inside the selection), then the winner and all
    stable selection fields are rebuilt and compared field-by-field.
    """
    sel_path = Path(selection_path)
    if not sel_path.is_file():
        raise EligibilityError(f"selection missing: {sel_path}")
    sel = _load_json(sel_path)
    _require(sel.get("schema") == sc.SUPPLEMENT_SELECTION_SCHEMA,
             "selection schema is not v2 reload supplement")
    _require(sel.get("status") == sc.SELECTION_FROZEN_SUPPLEMENT,
             "selection not FROZEN_SUPPLEMENT")
    _require(sel.get("model") == model, "selection model mismatch")
    _require(isinstance(sel.get("fixture"), bool)
             and sel["fixture"] == bool(allow_fixture),
             "selection fixture flag mismatch")
    _require(sel.get("code_sha256") == paths.code_identity(),
             "selection code identity mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "data_spec_sha256", "loader_sha256"):
        _require(sel.get("data_identity", {}).get(k) == paths.EXPECTED[k],
                 f"selection data identity mismatch {k}")
    _require(sel.get("supplement_tool") == sc.tool_summary(),
             "selection supplement tool identity mismatch")
    cid = sel.get("selected_config_id")
    _require(cid in cfg_mod.CONFIG_IDS, "selection selected_config_id invalid")
    _require(_is_num(sel.get("selection_metric")), "selection metric non-finite")
    configs = sel.get("configs")
    _require(isinstance(configs, dict) and set(configs) == set(cfg_mod.CONFIG_IDS),
             "selection must contain all four configs")
    if ctx is None:
        ctx = prepare_context()
    actual_dirs = _locate_search_runs(Path(runs_root), model)
    rebuilt_per = {}
    results_by_cid = {}
    for c in cfg_mod.CONFIG_IDS:
        d = actual_dirs[c]
        res = validate_eligible_run(d, master, model, c, 20261117, "search",
                                    Path(supplement_root), ctx=ctx,
                                    allow_fixture=allow_fixture)
        core = res["core"]
        sup = res["supplement"]
        rebuilt_per[c] = {
            "status": "PASS",
            "original_status": core["original_status"],
            "original_reload_ok": bool(core["original_reload_ok"]),
            "eligibility": res["eligibility"],
            "score": float(core["score"]),
            "best_val": float(core["best_val"]),
            "best_epoch": int(core["best_epoch"]),
            "run_dir": str(d.resolve()),
            "run_manifest_sha256": core["manifest_sha256"],
            "checkpoint_sha256": core["checkpoint_sha256"]["best"],
            "val_metrics_sha256": core["val_metrics_sha256"],
            "val_evidence_sha256": core["val_evidence_sha256"],
            "config_sha256": core["identity"]["config_sha256"],
            "supplement_record": None if sup is None else {
                "relpath": sup["record_relpath"],
                "sha256": sup["record_sha256"],
                "sidecar_sha256": sup["sidecar_sha256"],
                "tool_version": sup["tool_version"],
                "tool_sha256": sup["tool_sha256"],
            },
            "reason": None,
        }
        results_by_cid[c] = res
    from . import select_supplement
    rebuilt = select_supplement.assemble_selection(
        master, model, rebuilt_per, allow_fixture=allow_fixture)
    stored_cmp = {k: v for k, v in sel.items() if k != "created_utc"}
    rebuilt_cmp = {k: v for k, v in rebuilt.items() if k != "created_utc"}
    diff = _stable_diff(stored_cmp, rebuilt_cmp)
    if diff:
        raise EligibilityError(f"selection differs from real runs_root sources: {diff}")
    _require(rebuilt["status"] == sc.SELECTION_FROZEN_SUPPLEMENT,
             "selection is not a valid rebuilt FROZEN_SUPPLEMENT record")
    wid = rebuilt["selected_config_id"]
    _require(wid == cid, "selection winner mismatch after rebuilding")
    selected_res = results_by_cid[wid]
    return {
        "selection": rebuilt,
        "selection_sha256": paths.sha256_file(sel_path),
        "model": model, "selected_config_id": wid,
        "selected_config": cfg_mod.resolve(master, model, wid),
        "selected_run_dir": str(actual_dirs[wid].resolve()),
        "selected_core": selected_res["core"],
        "selected_eligibility": selected_res["eligibility"],
        "selected_supplement": selected_res["supplement"],
        "selected_record": selected_res.get("record"),
        "selected_run_info": selected_res,
        "all_configs": rebuilt_per,
    }
