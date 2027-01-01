"""Verify and reuse the verified initial seed-20261117 G repack1 package (read-only)."""
from __future__ import annotations
import io, json, tarfile
from pathlib import Path
import numpy as np

from . import paths, data as gdata, metrics as gmetrics, g0_reference
from src.ours_r1_g import verify_package as old_verify


def _tar_bytes(tf, name):
    m = tf.getmember(name)
    if not m.isfile() or m.name.startswith("/") or ".." in Path(m.name).parts:
        raise RuntimeError(f"unsafe/missing package member {name}")
    return tf.extractfile(m).read()


def verify_initial_screen_package():
    pkg = paths.INITIAL_SCREEN_PACKAGE
    if not pkg.is_file():
        raise FileNotFoundError(pkg)
    if paths.sha256_file(pkg) != paths.INITIAL_SCREEN_PACKAGE_SHA256:
        raise RuntimeError("initial screen repack1 package SHA256 mismatch")
    res = old_verify.verify_package(pkg, paths.INITIAL_SCREEN_PACKAGE_SHA256, mode="full",
                                    check_adjacent=True)
    if res.get("result") != "PASS":
        raise RuntimeError("initial screen repack1 full verify failed: " + "; ".join(res.get("problems", [])[:4]))
    tc_path = pkg.with_name("timing_conversion.json")
    if not tc_path.is_file():
        raise RuntimeError("initial screen timing_conversion.json missing")
    proof = paths.read_json(tc_path)
    if proof.get("adapter") != "study1g-g0-timing-v1" or \
            proof.get("normalized_member_sha256") is None:
        raise RuntimeError("initial screen timing conversion adapter mismatch")
    with tarfile.open(pkg, "r:gz") as tf:
        pm = json.loads(_tar_bytes(tf, "PACKAGE_MANIFEST.json"))
        if pm.get("schema") != "ours-study1-g-package-v1" or pm.get("mode") != "full" or \
                pm.get("code_identity_sha256") != paths.INITIAL_SCREEN_CODE_IDENTITY or \
                pm.get("batch_id") != "ours_study1_g_batch_20261231" or pm.get("seed") != paths.INITIAL_SEED:
            raise RuntimeError("initial screen package identity mismatch")
        if pm.get("packaging_adapter") != proof:
            raise RuntimeError("initial screen manifest packaging_adapter != timing_conversion.json")
        g0_raw = _tar_bytes(tf, "G0_REFERENCE.json")
        import hashlib
        if hashlib.sha256(g0_raw).hexdigest() != proof.get("normalized_member_sha256"):
            raise RuntimeError("initial screen G0 member normalized hash mismatch")
        meta = json.loads(g0_raw)
        from . import timing as gtiming
        tp = gtiming.validate_g0_timing(meta.get("timing"))
        if tp:
            raise RuntimeError("initial screen G0 timing readback failed: " + "; ".join(tp[:3]))
        if meta.get("timing") != proof.get("after"):
            raise RuntimeError("initial screen G0 timing != timing_conversion after")
        old_meta = dict(meta, timing=proof.get("before"))
        old_bytes = (json.dumps(old_meta, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        if hashlib.sha256(old_bytes).hexdigest() != proof.get("original_member_sha256"):
            raise RuntimeError("initial screen G0 original member hash mismatch")
        if meta["timing"]["timing_sources"]["training"] != proof["before"]["training_elapsed_source"]:
            raise RuntimeError("initial screen timing conversion source relationship mismatch")
    return {"ok": True, "package": str(pkg), "package_sha256": paths.INITIAL_SCREEN_PACKAGE_SHA256,
            "verify": res, "timing_conversion": proof,
            "code_identity_sha256": pm.get("code_identity_sha256"),
            "initial_sync_manifest_sha256": paths.INITIAL_SCREEN_SYNC_MANIFEST_SHA256}


def load_seed17_records(summary=None):
    """Return {'G1': rec,'G2': rec,'G3': rec} from the verified repack1 package."""
    info = verify_initial_screen_package()
    summary = summary or gdata.validate_data()
    moments = gdata.stats_moments(paths.read_json(paths.PROCESSED / "T3/stats/train_stats.json"))
    out = {}
    with tarfile.open(paths.INITIAL_SCREEN_PACKAGE, "r:gz") as tf:
        for v in paths.TRAIN_VARIANTS:
            tid = f"study1g_{v}_s{paths.INITIAL_SEED}"
            rep = json.loads(_tar_bytes(tf, f"diagnostics/{tid}/diagnostic_report.json"))
            tr_man = json.loads(_tar_bytes(tf, f"runs/{tid}/run_manifest.json"))
            vm = json.loads(_tar_bytes(tf, f"runs/{tid}/val_metrics.json"))
            old_sum = json.loads(_tar_bytes(tf, f"diagnostics/{tid}/increment_summary.json"))
            npz_b = _tar_bytes(tf, f"diagnostics/{tid}/increment_graph_metrics.npz")
            with np.load(io.BytesIO(npz_b), allow_pickle=False) as _z:
                z = {k: _z[k] for k in _z.files}
            probs = gmetrics.validate_arrays(z)
            if probs:
                raise RuntimeError(f"initial screen arrays invalid {v}: {probs[:3]}")
            new_sum = gmetrics.build_summary(z, summary["field_meta"], moments, mode="formal")
            old_cmp = dict(old_sum); old_cmp["schema"] = new_sum["schema"]
            if old_cmp != new_sum:
                raise RuntimeError(f"initial screen summary differs after schema versioning {v}")
            raw = {
                "selection_metric": float(vm["selection_metric"]),
                "slices": {r: float(vm["slice_selection"][r]) for r in paths.VAL_ROLES},
                "comprehensive": float(vm["selection_metric"]),
                "best_epoch": int(vm["best_epoch"]), "n_params": int(vm["n_params"]),
                "source": f"initial_screen_repack1 training val_metrics {tid}",
            }
            timing = {
                "training_elapsed_sec_epochs": tr_man.get("elapsed_sec_epochs_total"),
                "training_elapsed_wall_sec_total": tr_man.get("elapsed_wall_sec_total"),
                "training_peak_allocated_mb": tr_man.get("peak_allocated_mb"),
                "training_peak_reserved_mb": tr_man.get("peak_reserved_mb"),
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
            import hashlib
            out[v] = {
                "variant_id": v, "seed": paths.INITIAL_SEED, "mode": "formal",
                "fixture": False, "test_fixture": False,
                "source_kind": "initial_screen_repack1",
                "source": {
                    "initial_screen_package": "remote_artifacts/ours_study1_g_full_20270101_repack1/results_full.tar.gz",
                    "initial_screen_package_sha256": paths.INITIAL_SCREEN_PACKAGE_SHA256,
                    "initial_screen_code_identity": paths.INITIAL_SCREEN_CODE_IDENTITY,
                    "initial_screen_sync_manifest_sha256": paths.INITIAL_SCREEN_SYNC_MANIFEST_SHA256,
                    "training_manifest_sha256": hashlib.sha256(_tar_bytes(tf, f"runs/{tid}/run_manifest.json")).hexdigest(),
                    "val_metrics_sha256": hashlib.sha256(_tar_bytes(tf, f"runs/{tid}/val_metrics.json")).hexdigest(),
                    "diagnostic_report_sha256": hashlib.sha256(_tar_bytes(tf, f"diagnostics/{tid}/diagnostic_report.json")).hexdigest(),
                    "increment_npz_sha256": hashlib.sha256(npz_b).hexdigest(),
                },
                "raw_validation": raw, "roles_p0": roles_p0,
                "arrays": z, "summary": new_sum, "diagnostic_report": rep,
                "canonical_arrays_sha256": g0_reference.canonical_arrays_digest(z),
                "timing": timing,
            }
    return out
