"""Strict development-role data validation and design/load pairing for P batch.

Only train and the three validation slices are ever opened.  Benchmark,
confirmation and blocked response arrays are never accessed, even though the
published manifest metadata lists their paths/hashes.
"""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from torch_geometric.data import Batch

from . import paths
from src.r2_baseline import paths as r1paths
from src.r2_baseline.data import validate_stats_record


def _manifest_map(manifest):
    files = manifest.get("files", [])
    out = {}
    for ent in files:
        rel = str(ent["path"])
        if rel in out:
            raise RuntimeError(f"duplicate T3 manifest path: {rel}")
        out[rel] = ent
    return out


def _verify_file(root, files, rel, *, hash_actual=True):
    if rel not in files:
        raise RuntimeError(f"manifest missing {rel}")
    ent = files[rel]
    p = root / rel
    if not p.is_file():
        raise RuntimeError(f"file missing: {rel}")
    if hash_actual:
        if paths.sha256_file(p) != ent["sha256"]:
            raise RuntimeError(f"file sha256 mismatch: {rel}")
        if p.stat().st_size != int(ent["bytes"]):
            raise RuntimeError(f"file size mismatch: {rel}")
    return p


def parse_split(role, root=None):
    if role not in paths.ALLOWED_ROLES:
        raise PermissionError(f"role outside development whitelist: {role!r}")
    root = paths.PROCESSED if root is None else Path(root)
    p = root / "T3/splits" / f"{role}.jsonl"
    rows = [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]
    return rows


_RELEASE_KEYS = (
    "dataset_manifest_sha256", "processed_receipt_sha256", "loader_sha256",
    "t3_stats_sha256", "t3_manifest_sha256", "data_spec_sha256",
)
_DATA_SPEC_RAW_KEYS = {"path", "expected", "actual", "ok", "mode"}
_DATA_SPEC_LF_KEYS = {
    "path", "expected", "actual", "actual_lf", "frozen_raw",
    "frozen_raw_sha256", "frozen_lf_sha256", "ok", "mode",
}


def _nonempty_str(v):
    return isinstance(v, str) and bool(v.strip())


def validate_data_spec_release_identity(entry):
    """Validate the receipt's data_spec proof under check_release_identity rules.

    Raw bytes must match the published raw SHA exactly.  The LF checkout form
    is accepted only with the frozen raw/LF copy proof and an LF-normalized
    hash matching the published LF identity.  Paths are checked only as
    non-empty strings here (host/path equality is onsite-only).
    """
    raw_exp = r1paths.EXPECTED["data_spec_sha256"]
    lf_exp = r1paths.EXPECTED.get("data_spec_lf_sha256")
    if not isinstance(lf_exp, str) or len(lf_exp) != 64:
        raise ValueError("expected data_spec LF constant invalid")
    if not isinstance(entry, dict):
        raise ValueError("data_spec release identity not an object")
    mode = entry.get("mode")
    if type(mode) is not str:
        raise ValueError("data_spec mode missing or not string")
    if entry.get("ok") is not True:
        raise ValueError("data_spec ok must be boolean true")
    if not _nonempty_str(entry.get("path")):
        raise ValueError("data_spec path missing or invalid")
    if mode == "raw":
        if set(entry) != _DATA_SPEC_RAW_KEYS:
            raise ValueError(f"data_spec raw keys invalid: {sorted(set(entry) ^ _DATA_SPEC_RAW_KEYS)}")
        if entry.get("expected") != raw_exp:
            raise ValueError("data_spec raw expected hash mismatch")
        if entry.get("actual") != raw_exp:
            raise ValueError("data_spec raw actual hash is not the published raw bytes")
        return {
            "expected_raw_sha256": raw_exp,
            "expected_lf_sha256": lf_exp,
            "ok": True,
            "equivalence": "raw_bytes_or_lf_equivalent_with_frozen_raw_copy",
        }
    if mode == "lf_equivalent_with_frozen_raw":
        if set(entry) != _DATA_SPEC_LF_KEYS:
            raise ValueError(f"data_spec LF keys invalid: {sorted(set(entry) ^ _DATA_SPEC_LF_KEYS)}")
        if not _nonempty_str(entry.get("frozen_raw")):
            raise ValueError("data_spec LF frozen_raw path invalid")
        if entry.get("expected") != raw_exp:
            raise ValueError("data_spec LF expected hash mismatch")
        if entry.get("frozen_raw_sha256") != raw_exp:
            raise ValueError("data_spec LF frozen raw copy hash mismatch")
        if entry.get("actual_lf") != lf_exp or entry.get("frozen_lf_sha256") != lf_exp:
            raise ValueError("data_spec LF normalized/frozen LF hash mismatch")
        if entry.get("actual") != lf_exp:
            raise ValueError("data_spec LF actual bytes hash is not the published LF form")
        return {
            "expected_raw_sha256": raw_exp,
            "expected_lf_sha256": lf_exp,
            "ok": True,
            "equivalence": "raw_bytes_or_lf_equivalent_with_frozen_raw_copy",
        }
    raise ValueError(f"data_spec mode unrecognized: {mode!r}")


def portable_release_identity(release):
    """Content-only release identity after validating the recorded release proof.

    Host absolute paths do not participate in cross-machine equality.  The
    data_spec raw/LF spelling is normalized only after validating the actual
    receipt proof (mode/ok/expected/actual/LF frozen-copy branch); invalid or
    contradictory entries raise instead of being silently accepted.
    """
    if not isinstance(release, dict) or set(release) != set(_RELEASE_KEYS):
        raise ValueError("release identity keys missing or unexpected")
    out = {}
    for key in _RELEASE_KEYS:
        val = release[key]
        if key == "data_spec_sha256":
            out[key] = validate_data_spec_release_identity(val)
            continue
        if not isinstance(val, dict) or set(val) != {"path", "expected", "actual", "ok"}:
            raise ValueError(f"release {key} fields invalid")
        if not _nonempty_str(val.get("path")):
            raise ValueError(f"release {key} path invalid")
        if val.get("ok") is not True:
            raise ValueError(f"release {key} ok must be boolean true")
        if val.get("expected") != r1paths.EXPECTED[key] or val.get("actual") != r1paths.EXPECTED[key]:
            raise ValueError(f"release {key} expected/actual hash mismatch")
        out[key] = {"expected": val["expected"], "actual": val["actual"], "ok": True}
    return out


def portable_data_identity(summary):
    """Portable cross-machine data identity (no absolute paths/host strings)."""
    return {
        "schema": "ours-study1-p-portable-data-identity-v1",
        "release_identity": portable_release_identity(summary["release"]),
        "data_identity": {k: summary["data_identity"][k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "geometry_sha256": summary["geometry_sha256"],
        "roles": summary["roles"],
        "verified_array_files": summary["verified_array_files"],
        "train_designs": summary["train_designs"],
        "train_fields": summary["train_fields"],
        "val_design_designs": summary["val_design_designs"],
        "val_load_fields": summary["val_load_fields"],
        "train_field_groups": summary["train_field_groups"],
        "train_field_families": summary["train_field_families"],
        "field_meta": summary["field_meta"],
        "supports": summary["supports"],
        "links": summary["links"],
        "excluded": summary["excluded"],
        "controlled_roles_accessed": summary["controlled_roles_accessed"],
    }


def portable_data_identity_sha256(summary):
    return paths.sha256_json(portable_data_identity(summary))


def validate_development_data(root=None, *, verify_array_files=True):
    """Validate release, receipt, manifest, stats, split pairing and actual files."""
    root = Path(paths.PROCESSED if root is None else root)
    t3 = root / "T3"
    # Frozen release receipt (only allowed files are read here).
    rel = r1paths.check_release_identity(root)
    for key in ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256",
                "data_spec_sha256"):
        if paths.EXPECTED_DATA[key] != r1paths.EXPECTED[key]:
            raise RuntimeError(f"expected-data constant mismatch {key}")
    dataset_manifest_path = root / "dataset_manifest.json"
    if paths.sha256_file(dataset_manifest_path) != paths.EXPECTED_DATA["dataset_manifest_sha256"]:
        raise RuntimeError("dataset manifest sha mismatch")
    t3_manifest_path = t3 / "manifest.json"
    if paths.sha256_file(t3_manifest_path) != paths.EXPECTED_DATA["t3_manifest_sha256"]:
        raise RuntimeError("T3 manifest sha mismatch")
    receipt = paths.read_json(root / "processed_receipt.json")
    if receipt.get("dataset_manifest_sha256") != paths.EXPECTED_DATA["dataset_manifest_sha256"]:
        raise RuntimeError("processed receipt does not bind dataset manifest")
    if receipt.get("topologies", {}).get("T3", {}).get("manifest_sha256") != \
            paths.EXPECTED_DATA["t3_manifest_sha256"]:
        raise RuntimeError("processed receipt does not bind T3 manifest")
    t3_manifest = paths.read_json(t3_manifest_path)
    files = _manifest_map(t3_manifest)
    # Shared/stats/field/split metadata files used by this diagnostic.
    for relpath in ("shared/T3_geometry.npz", "shared/T3_design_members.npz",
                    "fields/T3_loads.npz", "fields/T3.csv", "shared/units.json",
                    "schema.json", "stats/train_stats.json"):
        _verify_file(t3, files, relpath, hash_actual=True)
    stats = paths.read_json(t3 / "stats/train_stats.json")
    if paths.sha256_file(t3 / "stats/train_stats.json") != paths.EXPECTED_DATA["t3_stats_sha256"]:
        raise RuntimeError("stats sha mismatch")
    if stats.get("topology_token") != "topology3" or \
            stats.get("fit_scope") != "experiment_train_only" or \
            int(stats.get("counts", {}).get("samples", -1)) != paths.ROLE_COUNTS["train"]:
        raise RuntimeError("stats identity/scope mismatch")
    col_disp = stats["columns"]["y_disp"]
    col_force = stats["columns"]["y_force"]
    if tuple(c["name"] for c in col_disp) != paths.DISP_COMPONENTS:
        raise RuntimeError("y_disp component names/order mismatch")
    if tuple(c["unit"] for c in col_disp) != paths.DISP_UNITS:
        raise RuntimeError("y_disp units mismatch")
    if tuple(c["name"] for c in col_force) != paths.FORCE_COMPONENTS:
        raise RuntimeError("y_force component names/order mismatch")
    if tuple(c["unit"] for c in col_force) != paths.FORCE_UNITS:
        raise RuntimeError("y_force units mismatch")
    for task, ncomp in (("y_disp", 6), ("y_force", 12)):
        arr = stats["arrays"][task]
        for key in ("mean", "scale"):
            v = np.asarray(arr[key], dtype=np.float64)
            if v.shape != (ncomp,) or not np.isfinite(v).all():
                raise RuntimeError(f"stats {task}.{key} invalid")
        if not (np.asarray(arr["scale"], dtype=np.float64) > 0).all():
            raise RuntimeError(f"stats {task}.scale must be positive")

    rows_all = {}
    for role in paths.ALLOWED_ROLES:
        relpath = f"splits/{role}.jsonl"
        p = _verify_file(t3, files, relpath, hash_actual=True)
        rows = [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]
        if len(rows) != paths.ROLE_COUNTS[role]:
            raise RuntimeError(f"{role} row count {len(rows)} != {paths.ROLE_COUNTS[role]}")
        ids = [str(r["sample_id"]) for r in rows]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"{role} duplicate sample IDs")
        if any(str(r.get("experiment_role")) != role for r in rows):
            raise RuntimeError(f"{role} experiment_role mismatch")
        design_ids = sorted({str(r["design_id"]) for r in rows})
        field_ids = sorted({str(r["field_id"]) for r in rows})
        if len(rows) != len(design_ids) * len(field_ids):
            raise RuntimeError(f"{role} is not a complete design x field grid")
        expected_pairs = {(d, f) for d in design_ids for f in field_ids}
        actual_pairs = set()
        for r in rows:
            did, fid = str(r["design_id"]), str(r["field_id"])
            sid = f"{did}|{fid}"
            if str(r["sample_id"]) != sid:
                raise RuntimeError(f"{role} sample_id/design/field mismatch {sid}")
            if str(r["array_path"]) != f"arrays/{role}/{did}.npz":
                raise RuntimeError(f"{role} array_path outside role/design shard: {sid}")
            if int(r["array_index"]) < 0 or int(r["field_index"]) < 0:
                raise RuntimeError(f"{role} negative index {sid}")
            actual_pairs.add((did, fid))
        if actual_pairs != expected_pairs:
            raise RuntimeError(f"{role} design/field pairing incomplete")
        # actual files referenced by this role's split list (never other roles)
        shard_paths = sorted({str(r["array_path"]) for r in rows})
        for relpath in shard_paths:
            if not relpath.startswith(f"arrays/{role}/"):
                raise RuntimeError(f"cross-role array path {relpath}")
            ent = files.get(relpath)
            if ent is None:
                raise RuntimeError(f"manifest missing role shard {relpath}")
            if verify_array_files:
                _verify_file(t3, files, relpath, hash_actual=True)
        rows_all[role] = {
            "rows": rows, "ids": ids, "designs": design_ids, "fields": field_ids,
            "n_designs": len(design_ids), "n_fields": len(field_ids),
            "shard_paths": shard_paths,
        }
    # Pairing invariants across development roles.
    tr, vd, vl, vj = (rows_all[r] for r in paths.ALLOWED_ROLES)
    if tr["n_designs"] != paths.TRAIN_DESIGNS or tr["n_fields"] != paths.TRAIN_FIELDS:
        raise RuntimeError("train grid is not 49x95")
    if vd["n_designs"] != paths.VAL_DESIGN_DESIGNS or vd["n_fields"] != paths.TRAIN_FIELDS:
        raise RuntimeError("val_design grid is not 5x95")
    if vd["fields"] != tr["fields"]:
        raise RuntimeError("val_design field set differs from train field set")
    if vl["n_designs"] != paths.TRAIN_DESIGNS or vl["n_fields"] != paths.VAL_LOAD_FIELDS:
        raise RuntimeError("val_load grid is not 49x13")
    if vl["designs"] != tr["designs"] or vj["designs"] != vd["designs"]:
        raise RuntimeError("val_load/val_joint design sets differ from paired train/val_design")
    if vj["n_designs"] != paths.VAL_DESIGN_DESIGNS or vj["n_fields"] != paths.VAL_LOAD_FIELDS:
        raise RuntimeError("val_joint grid is not 5x13")
    if set(vl["fields"]) != set(vj["fields"]):
        raise RuntimeError("val_load/val_joint field sets differ")
    if set(tr["fields"]) & set(vl["fields"]):
        raise RuntimeError("development field sets overlap unexpectedly")
    # stats must be fitted on exactly the train rows.
    validate_stats_record(stats, tr["ids"], stats_path=t3 / "stats/train_stats.json")

    # Geometry and load/design metadata checks (no response arrays).
    geometry = np.load(t3 / "shared/T3_geometry.npz", allow_pickle=False)
    geo_sha = paths.sha256_file(t3 / "shared/T3_geometry.npz")
    if geo_sha != paths.GEOMETRY_SHA256:
        raise RuntimeError("T3 geometry sha mismatch")
    node_ids = geometry["node_ids"]
    node_xyz = geometry["node_xyz"]
    if node_ids.shape != (paths.SINGLE_GRAPH_COUNTS["mesh_node"],) or node_xyz.shape != (4770, 3):
        raise RuntimeError("geometry mesh shape mismatch")
    if len(set(int(x) for x in node_ids)) != len(node_ids):
        raise RuntimeError("duplicate node IDs in geometry")
    if len(geometry["beam_ids"]) != paths.SINGLE_GRAPH_COUNTS["beam_element"] or \
            len(geometry["plate_ids"]) != paths.SINGLE_GRAPH_COUNTS["plate_element"]:
        raise RuntimeError("geometry beam/plate count mismatch")
    support_idx = geometry["support_node_index"].astype(np.int64)
    support_flags = geometry["support_flags"].astype(bool)
    if support_idx.shape != (10,) or support_flags.shape != (10, 6):
        raise RuntimeError("support geometry shape mismatch")
    if support_flags.sum(axis=0).tolist() != [2, 4, 8, 0, 0, 0]:
        raise RuntimeError("support flags DOF counts differ from [2,4,8,0,0,0]")
    link = geometry["link_edge_index"].astype(np.int64)
    if link.shape != (2, 2025):
        raise RuntimeError("link edge count/shape mismatch")
    li, lj = link[0], link[1]
    if len(set(li.tolist())) != 2025 or len(set(lj.tolist())) != 2025 or set(li.tolist()) & set(lj.tolist()):
        raise RuntimeError("link endpoints not unique/disjoint")
    delta = node_xyz[lj] - node_xyz[li]
    if not np.allclose(delta, np.array([0.0, 0.0, 0.73]), rtol=0.0, atol=1e-12):
        raise RuntimeError("link endpoint offset is not (0,0,0.73) m")
    if len(geometry["release_ids"]) != 60 or len(geometry["master_ids"]) != 32:
        raise RuntimeError("release/master metadata count mismatch")
    if len(set(li.tolist()) & set(support_idx.tolist())) != 6:
        raise RuntimeError("expected 6 link start nodes on supports")
    # Load/field metadata (used only for 95 development fields; no responses).
    field_meta = {}
    with paths.FIELDS_CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            field_meta[str(row["field_id"])] = {
                "family": str(row["family"]),
                "role": str(row["role"]),
                "pattern_group_id": str(row["pattern_group_id"]),
            }
    for fid in tr["fields"]:
        if fid not in field_meta:
            raise RuntimeError(f"development field missing metadata: {fid}")
    groups = sorted({field_meta[f]["pattern_group_id"] for f in tr["fields"]})
    families = sorted({field_meta[f]["family"] for f in tr["fields"]})
    loads = np.load(t3 / "fields/T3_loads.npz", allow_pickle=False)
    field_ids_pub = [str(x) for x in loads["field_ids"]]
    if len(field_ids_pub) != len(set(field_ids_pub)):
        raise RuntimeError("published load field IDs duplicated")
    for fid in set(tr["fields"]) | set(vl["fields"]):
        if fid not in field_ids_pub:
            raise RuntimeError(f"field absent from published loads: {fid}")
    result = {
        "ok": True, "root": str(root),
        "release": rel,
        "data_identity": {k: paths.EXPECTED_DATA[k] for k in
                          ("dataset_manifest_sha256", "t3_stats_sha256",
                           "loader_sha256", "data_spec_sha256")},
        "geometry_sha256": geo_sha,
        "roles": {r: {"n": len(rows_all[r]["ids"]),
                      "n_designs": rows_all[r]["n_designs"],
                      "n_fields": rows_all[r]["n_fields"],
                      "n_shards": len(rows_all[r]["shard_paths"]),
                      "sample_list_sha256": hashlib.sha256(
                          json.dumps(rows_all[r]["ids"], separators=(",", ":")).encode()).hexdigest()}
                  for r in paths.ALLOWED_ROLES},
        "verified_array_files": sum(len(rows_all[r]["shard_paths"]) for r in paths.ALLOWED_ROLES),
        "array_file_hashes_verified": bool(verify_array_files),
        "train_designs": tr["designs"], "train_fields": tr["fields"],
        "val_design_designs": vd["designs"],
        "val_load_fields": vl["fields"],
        "train_field_groups": {g: sorted([f for f in tr["fields"]
                                           if field_meta[f]["pattern_group_id"] == g])
                               for g in groups},
        "train_field_families": {g: sorted([f for f in tr["fields"]
                                             if field_meta[f]["family"] == g])
                                 for g in families},
        "field_meta": {f: field_meta[f] for f in tr["fields"]},
        "supports": {"n_nodes": 10, "n_constraints": int(support_flags.sum()),
                     "flags_sum": support_flags.sum(axis=0).tolist(),
                     "node_indices": support_idx.tolist()},
        "links": {"n": 2025, "n_start_on_support": 6,
                  "delta_m": [float(x) for x in delta[0]],
                  "max_delta_deviation_m": float(np.abs(delta - np.array([0, 0, 0.73])).max())},
        "excluded": {"release_records": 60, "master_slave_records": 32},
        "controlled_roles_accessed": [],
        "rows_by_role": {r: rows_all[r]["rows"] for r in paths.ALLOWED_ROLES},
    }
    portable = portable_data_identity(result)
    result["portable_data_identity"] = portable
    result["portable_data_identity_sha256"] = paths.sha256_json(portable)
    return result


def get_dataset(role):
    if role not in paths.ALLOWED_ROLES:
        raise PermissionError(f"role outside development whitelist: {role!r}")
    if str(paths.PROCESSED) not in sys.path:
        sys.path.insert(0, str(paths.PROCESSED))
    from v3_loader import V3Dataset
    ds = V3Dataset(paths.PROCESSED, "T3", [role])
    if len(ds) != paths.ROLE_COUNTS[role]:
        raise RuntimeError(f"{role} dataset length mismatch")
    if list(ds.sample_ids) != sorted(ds.sample_ids):
        raise RuntimeError(f"{role} dataset sample order not sorted")
    if len(set(ds.sample_ids)) != len(ds.sample_ids):
        raise RuntimeError(f"{role} duplicate dataset sample IDs")
    return ds


def split_index_maps(split_rows):
    """Map design/field to split row; verify unique pairing."""
    by_id = {}
    for r in split_rows:
        sid = str(r["sample_id"])
        if sid in by_id:
            raise RuntimeError(f"duplicate split sample ID {sid}")
        by_id[sid] = r
    return by_id


def dataset_index(ds):
    return {str(sid): i for i, sid in enumerate(ds.sample_ids)}


def batch_indices(ds, indices, device="cpu"):
    samples = [ds[int(i)] for i in indices]
    ids = [str(ds.sample_ids[int(i)]) for i in indices]
    batch = Batch.from_data_list(samples)
    if str(device) != "cpu":
        batch = batch.to(torch.device(device))
    return batch, ids


def check_labels(batch):
    yd = batch["mesh_node"].y_disp
    yf = batch["beam_element"].y_force
    rd = batch["mesh_node"].y_disp_raw
    rf = batch["beam_element"].y_force_raw
    if not (torch.isfinite(yd).all() and torch.isfinite(yf).all()):
        raise RuntimeError("non-finite labels")
    if float(rd.abs().sum()) != 0.0 or float(rf.abs().sum()) != 0.0:
        raise RuntimeError("raw label placeholders are not zero")
    if yd.shape[1] != 6 or yf.shape[1] != 12:
        raise RuntimeError("label component count mismatch")
    return {"y_disp_shape": list(yd.shape), "y_force_shape": list(yf.shape),
            "raw_placeholders_zero": True}


def stats_moments(stats):
    d = stats["arrays"]["y_disp"]
    f = stats["arrays"]["y_force"]
    return {
        "disp_mean": np.asarray(d["mean"], dtype=np.float64),
        "disp_scale": np.asarray(d["scale"], dtype=np.float64),
        "force_mean": np.asarray(f["mean"], dtype=np.float64),
        "force_scale": np.asarray(f["scale"], dtype=np.float64),
    }


def to_physical(norm, moments, task):
    norm = np.asarray(norm, dtype=np.float64)
    if task == "disp":
        return norm * moments["disp_scale"] + moments["disp_mean"]
    if task == "force":
        return norm * moments["force_scale"] + moments["force_mean"]
    raise ValueError(task)


def build_role_plan(role, fields=None, designs=None):
    """Return ordered (design_id, field_id, sample_id) entries for a role."""
    rows = parse_split(role)
    by = {(str(r["design_id"]), str(r["field_id"])): str(r["sample_id"]) for r in rows}
    if fields is None:
        fields = sorted({str(r["field_id"]) for r in rows})
    if designs is None:
        designs = sorted({str(r["design_id"]) for r in rows})
    missing = [(d, f) for d in designs for f in fields if (d, f) not in by]
    if missing:
        raise RuntimeError(f"role {role} missing requested sample(s): {missing[:3]}")
    return [{"design_id": d, "field_id": f, "sample_id": by[(d, f)]}
            for d in designs for f in fields]


def smoke_plan(validation_summary):
    """Small fixed-scope smoke plan: 2 common loads x (3 train + 2 val designs)
    plus very small val_load / val_joint slices."""
    common_fields = validation_summary["train_fields"][:2]
    train_designs = validation_summary["train_designs"][:3]
    val_designs = validation_summary["val_design_designs"][:2]
    val_load_fields = validation_summary["val_load_fields"][:2]
    vl_train_designs = validation_summary["train_designs"][:2]
    vj_val_designs = validation_summary["val_design_designs"][:1]
    return {
        "mode": "smoke",
        "fields": common_fields,
        "train_designs": train_designs,
        "val_design_designs": val_designs,
        "val_load_fields": val_load_fields,
        "val_load_designs": vl_train_designs,
        "val_joint_fields": val_load_fields[:1],
        "val_joint_designs": vj_val_designs,
        "caps": {
            "common_fields": len(common_fields), "train_designs": len(train_designs),
            "val_design_designs": len(val_designs),
            "val_load_samples": len(val_load_fields) * len(vl_train_designs),
            "val_joint_samples": 1 * len(vj_val_designs),
            "train_samples": len(common_fields) * len(train_designs),
            "val_design_samples": len(common_fields) * len(val_designs),
        },
        "pairing_complete": False,
        "note": "smoke subset only; production entry rejects smoke/fixture identity",
    }


def validate_pairing_plan(plan, validation_summary):
    """Check a plan covers complete design x field grids for formal runs."""
    if plan.get("mode") == "smoke":
        # Smoke must still have complete small grids for selected fields/designs.
        if not (len(plan["fields"]) == 2 and len(plan["train_designs"]) == 3 and
                len(plan["val_design_designs"]) == 2):
            raise RuntimeError("smoke plan shape changed")
        return True
    if plan["fields"] != list(validation_summary["train_fields"]):
        raise RuntimeError("formal plan fields/order != 95 development fields")
    if len(plan["fields"]) != 95 or len(set(plan["fields"])) != 95:
        raise RuntimeError("formal plan fields must be 95 unique")
    if plan["train_designs"] != list(validation_summary["train_designs"]) or \
            len(plan["train_designs"]) != 49 or len(set(plan["train_designs"])) != 49:
        raise RuntimeError("formal plan train designs/order must be 49 unique exact")
    if plan["val_design_designs"] != list(validation_summary["val_design_designs"]) or \
            len(plan["val_design_designs"]) != 5 or len(set(plan["val_design_designs"])) != 5:
        raise RuntimeError("formal plan val_design designs/order must be 5 unique exact")
    if plan["val_load_fields"] != list(validation_summary["val_load_fields"]) or \
            len(plan["val_load_fields"]) != 13 or \
            plan["val_load_designs"] != list(validation_summary["train_designs"]):
        raise RuntimeError("formal val_load grid/order must be 49x13 exact")
    if plan.get("val_joint_fields", []) != list(validation_summary["val_load_fields"]) or \
            len(plan.get("val_joint_fields", [])) != 13 or \
            plan.get("val_joint_designs", []) != list(validation_summary["val_design_designs"]):
        raise RuntimeError("formal val_joint grid/order must be 5x13 exact")
    return True


def formal_plan(validation_summary):
    return {
        "mode": "formal",
        "fields": list(validation_summary["train_fields"]),
        "train_designs": list(validation_summary["train_designs"]),
        "val_design_designs": list(validation_summary["val_design_designs"]),
        "val_load_fields": list(validation_summary["val_load_fields"]),
        "val_load_designs": list(validation_summary["train_designs"]),
        "val_joint_fields": list(validation_summary["val_load_fields"]),
        "val_joint_designs": list(validation_summary["val_design_designs"]),
        "pairing_complete": True,
    }
