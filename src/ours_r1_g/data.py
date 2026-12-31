"""G data validation: released T3 R2 identity, 123-file old subset + raw T3.csv (124)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np

from . import paths
from src.r2_baseline import paths as r1paths
from src.r2_round2 import verify_sync as r2_verify
from src.ours_r1_diagnostic import data as pdata

# Re-export the read-only loader helpers used by training and diagnostics.
get_dataset = pdata.get_dataset
batch_indices = pdata.batch_indices
check_labels = pdata.check_labels
stats_moments = pdata.stats_moments
to_physical = pdata.to_physical
build_role_plan = pdata.build_role_plan
parse_split = pdata.parse_split
dataset_index = pdata.dataset_index


def validate_role_sample_ids(role, ids):
    """Shared frozen sample-ID manifest check (count, uniqueness, sorted content, exact order)."""
    if role not in paths.ROLE_COUNTS:
        raise ValueError(f"unknown development role {role!r}")
    ids = [str(x) for x in ids]
    exp_n = paths.ROLE_COUNTS[role]
    if len(ids) != exp_n:
        raise RuntimeError(f"{role} sample count {len(ids)} != {exp_n}")
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{role} duplicate sample IDs")
    content_hash = paths.sha256_ids(ids)
    order_hash = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    if content_hash != paths.ROLE_SAMPLE_LIST_SHA256[role]:
        raise RuntimeError(f"{role} sample ID content hash mismatch")
    if order_hash != paths.ROLE_SAMPLE_ORDER_SHA256[role]:
        raise RuntimeError(f"{role} sample ID order mismatch")
    return {"role": role, "n": len(ids), "sample_list_sha256": content_hash,
            "sample_order_sha256": order_hash}


def check_124_subset():
    """Verify the frozen 123-file train/val subset plus processed/T3/fields/T3.csv raw bytes."""
    if not paths.SUBSET_MANIFEST.is_file():
        raise RuntimeError(f"missing 123-file subset manifest: {paths.SUBSET_MANIFEST}")
    if paths.sha256_file(paths.SUBSET_MANIFEST) != paths.SUBSET_MANIFEST_SHA256:
        raise RuntimeError("123-file subset manifest SHA256 changed")
    man = paths.read_json(paths.SUBSET_MANIFEST)
    res, n = r2_verify._verify_data_subset(man, paths.MODEL_ROOT)
    if not res.get("ok"):
        raise RuntimeError(f"123-file subset mismatch: {res.get('problems', [])[:5]}")
    if int(n) != paths.SUBSET_COUNT:
        raise RuntimeError(f"subset file count {n} != {paths.SUBSET_COUNT}")
    # T3.csv is intentionally kept with its original raw bytes (not LF normalized).
    csv_path = paths.T3 / "fields/T3.csv"
    if not csv_path.is_file():
        raise RuntimeError("missing processed/T3/fields/T3.csv")
    raw = csv_path.read_bytes()
    h = hashlib.sha256(raw).hexdigest()
    if len(raw) != paths.T3_CSV_BYTES or h != paths.T3_CSV_SHA256:
        raise RuntimeError("processed/T3/fields/T3.csv raw bytes changed")
    # Independently bind to the frozen T3 manifest entry.
    t3m = paths.read_json(paths.T3 / "manifest.json")
    maps = {str(x["path"]): x for x in t3m.get("files", [])}
    ent = maps.get("fields/T3.csv")
    if not ent or ent.get("sha256") != h or int(ent.get("bytes", -1)) != len(raw):
        raise RuntimeError("T3.csv does not match frozen T3 manifest raw entry")
    total = int(n) + 1
    if total != paths.TOTAL_DATA_FILES:
        raise RuntimeError(f"total data file count {total} != {paths.TOTAL_DATA_FILES}")
    return {
        "ok": True, "n_subset_files": int(n), "n_extra_files": 1,
        "n_total_files": total, "subset_manifest": str(paths.SUBSET_MANIFEST),
        "subset_manifest_sha256": paths.sha256_file(paths.SUBSET_MANIFEST),
        "t3_csv_path": "processed/T3/fields/T3.csv",
        "t3_csv_sha256": h, "t3_csv_bytes": len(raw),
        "t3_csv_raw_bytes_preserved": True,
        "data_spec_policy": "raw bytes or LF-equivalent with frozen raw copy",
    }


def validate_release_proof(release):
    """Enforce raw/LF data_spec proof fields returned by check_release_identity."""
    spec = release.get("data_spec_sha256", {}) if isinstance(release, dict) else {}
    mode = spec.get("mode") if isinstance(spec, dict) else None
    if mode == "raw":
        if not (spec.get("ok") is True and spec.get("actual") == paths.EXPECTED_DATA["data_spec_sha256"]
                and spec.get("expected") == paths.EXPECTED_DATA["data_spec_sha256"]):
            raise RuntimeError("data_spec raw identity invalid")
    elif mode == "lf_equivalent_with_frozen_raw":
        lf = r1paths.EXPECTED["data_spec_lf_sha256"]
        if not (spec.get("ok") is True and spec.get("expected") == paths.EXPECTED_DATA["data_spec_sha256"]
                and spec.get("actual_lf") == lf and spec.get("frozen_raw_sha256") == paths.EXPECTED_DATA["data_spec_sha256"]
                and spec.get("frozen_lf_sha256") == lf):
            raise RuntimeError("data_spec LF proof invalid")
    else:
        raise RuntimeError(f"data_spec mode unsupported: {mode!r}")
    return {"mode": mode, "ok": True, "expected_raw_sha256": paths.EXPECTED_DATA["data_spec_sha256"],
            "expected_lf_sha256": r1paths.EXPECTED["data_spec_lf_sha256"]}


def validate_data():
    """Validate release raw/LF identity, 124 data files and P-compatible metadata/plan."""
    release = r1paths.check_release_identity(paths.PROCESSED)
    validate_release_proof(release)
    spec = release.get("data_spec_sha256", {})
    subset = check_124_subset()
    summary = pdata.validate_development_data(paths.PROCESSED, verify_array_files=False)
    for k in ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256", "data_spec_sha256"):
        if summary["data_identity"][k] != paths.EXPECTED_DATA[k]:
            raise RuntimeError(f"data identity mismatch {k}")
    summary = dict(summary)
    summary["g_subset_124"] = subset
    summary["g_data_spec_release"] = spec
    summary["g_data_identity_sha256"] = paths.sha256_json({
        "data_identity": paths.EXPECTED_DATA, "geometry_sha256": paths.GEOMETRY_SHA256,
        "subset_124": {k: subset[k] for k in ("n_subset_files", "n_total_files",
                                               "subset_manifest_sha256", "t3_csv_sha256",
                                               "t3_csv_bytes")},
    })
    return summary


def formal_plan(summary):
    return {
        "mode": "formal",
        "fields": list(summary["train_fields"]),
        "train_designs": list(summary["train_designs"]),
        "val_design_designs": list(summary["val_design_designs"]),
        "val_load_fields": list(summary["val_load_fields"]),
        "val_load_designs": list(summary["train_designs"]),
        "val_joint_fields": list(summary["val_load_fields"]),
        "val_joint_designs": list(summary["val_design_designs"]),
        "pairing_complete": True,
    }


def smoke_plan(summary):
    fields = summary["train_fields"][:2]
    train_designs = summary["train_designs"][:3]
    val_designs = summary["val_design_designs"][:2]
    vl_fields = summary["val_load_fields"][:2]
    return {
        "mode": "smoke",
        "fields": fields, "train_designs": train_designs,
        "val_design_designs": val_designs,
        "val_load_fields": vl_fields, "val_load_designs": summary["train_designs"][:2],
        "val_joint_fields": vl_fields[:1], "val_joint_designs": val_designs[:1],
        "caps": {"common_fields": len(fields), "train_designs": len(train_designs),
                 "val_design_designs": len(val_designs),
                 "val_load_samples": len(vl_fields) * 2,
                 "val_joint_samples": 1,
                 "train_samples": len(fields) * len(train_designs),
                 "val_design_samples": len(fields) * len(val_designs)},
        "pairing_complete": False,
    }


def validate_pairing_plan(plan, summary):
    if plan.get("mode") == "smoke":
        return True
    if plan.get("mode") != "formal":
        raise RuntimeError("unknown plan mode")
    if plan["fields"] != list(summary["train_fields"]) or len(plan["fields"]) != 95:
        raise RuntimeError("formal fields/order must be 95 development fields")
    if plan["train_designs"] != list(summary["train_designs"]) or len(plan["train_designs"]) != 49:
        raise RuntimeError("formal train designs/order must be 49 exact")
    if plan["val_design_designs"] != list(summary["val_design_designs"]) or len(plan["val_design_designs"]) != 5:
        raise RuntimeError("formal val_design designs/order must be 5 exact")
    if plan["val_load_fields"] != list(summary["val_load_fields"]) or len(plan["val_load_fields"]) != 13:
        raise RuntimeError("formal val_load fields/order must be 13 exact")
    if plan["val_load_designs"] != list(summary["train_designs"]):
        raise RuntimeError("formal val_load designs mismatch")
    if plan["val_joint_fields"] != list(summary["val_load_fields"]) or plan["val_joint_designs"] != list(summary["val_design_designs"]):
        raise RuntimeError("formal val_joint grid mismatch")
    return True
