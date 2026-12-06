#!/usr/bin/env python
"""Server-capable, read-only adapter/checks for A confirmation cells.

Default mode reads no response arrays: it verifies IDs, field_ids, load
consistency, C0, endpoints and optional metadata hashes. Full response-value
QC is opt-in with ``--check-values`` and should reuse the already completed
scan rather than repeat by default.

No model forward, prediction, scoring, training, or statistics fitting.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

MODEL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODEL_ROOT))

from src.data.three_topology_fe_v2 import assemble, graph, paths, stats as stats_mod  # noqa: E402
from src.data.three_topology_fe_v2 import index as index_mod  # noqa: E402
from src.data.three_topology_fe_v2.shared_cache import SharedCache  # noqa: E402

TOPO = "topology3"
EXPECTED_MANIFEST = "5074c5a07449e9fa698fd4d7283460967f4b0573095fe198ee06e86e225d92fe"
EXPECTED_C0 = "eea1654e2a45c48b6320cd5b9f69b1deb15dfba6eae2d1303b4e9b6b9bbdbfb4"


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


class ConfirmationA:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = load_json(self.root / "dataset_manifest.json")
        self.samples = [json.loads(x) for x in
                        (self.root / "manifests/a_samples.jsonl").read_text(encoding="utf-8").splitlines() if x]
        self.by_id = {x["sample_id"]: x for x in self.samples}
        self.idx = index_mod.load_index(paths.PACKAGE_ROOT)
        self.shared = SharedCache(self.idx, TOPO, verify=False)
        self.geometry = self.shared.geometry
        self.node_index = {int(n): i for i, n in enumerate(self.geometry["node_ids"])}
        self.design_ids = set(self.shared.design_ids)
        self._load_cache = {}
        self._label_cache = {}
        self.field_meta = {}
        for f in load_json(self.root / "manifests/load_fields.json")["fields"]:
            self.field_meta[f["field_id"]] = f

    def _source_root(self, sample):
        if sample["label_source"] == "new":
            return self.root
        sm = sample.get("source_manifest", "")
        if sm.startswith("../pilot/"):
            return (self.root / sm).resolve().parent
        if sm.startswith("../a_cells/"):
            return (self.root / sm).resolve().parent
        raise ValueError(f"unknown reuse source {sm!r}")

    def loads_for(self, sample):
        design = sample["design_id"]
        src = self._source_root(sample)
        key = (src, design)
        if key not in self._load_cache:
            p = (src / "cases" / "loads.json") if "a_cells" in str(src) else (src / "cases" / design / "loads.json")
            if not p.is_file():
                raise FileNotFoundError(p)
            self._load_cache[key] = load_json(p)
        return self._load_cache[key][sample["load_field_id"]]

    def node_load(self, sample):
        n = len(self.geometry["node_ids"])
        arr = np.zeros((n, 6), dtype=np.float64)
        seen = set()
        for row in self.loads_for(sample):
            nid = int(row["node_id"])
            if nid not in self.node_index:
                raise ValueError(f"unknown node {nid}")
            if nid in seen:
                raise ValueError(f"duplicate load node {nid}")
            seen.add(nid)
            arr[self.node_index[nid]] = np.asarray(row["load_info"], dtype=np.float64)
        return arr

    def _label_npz(self, sample):
        key = (sample["node_disp"], sample["beam_force"])
        if key not in self._label_cache:
            n = np.load(self.root / sample["node_disp"])
            b = np.load(self.root / sample["beam_force"])
            self._label_cache[key] = (n, b)
        n, b = self._label_cache[key]
        i = int(sample["field_index"])
        if str(n["field_ids"][i]) != sample["load_field_id"]:
            raise ValueError("node field id mismatch")
        if str(b["field_ids"][i]) != sample["load_field_id"]:
            raise ValueError("beam field id mismatch")
        return n, b, i

    def label_ids(self, sample):
        n, b, _ = self._label_npz(sample)
        return np.asarray(n["node_id"]), np.asarray(b["beam_id"])

    def labels_for(self, sample):
        """Return the single-case node/beam response (public convenience API)."""
        n, b, i = self._label_npz(sample)
        return n["node_disp"][i], b["beam_force"][i]

    def response_slices(self, sample):
        """Return full node/beam shards plus the case index for shared assembly."""
        n, b, i = self._label_npz(sample)
        return np.asarray(n["node_disp"]), np.asarray(b["beam_force"]), i

    def raw(self, sid):
        s = self.by_id[sid]
        design_id = s["design_id"]
        if design_id not in self.design_ids:
            raise ValueError(f"unknown design {design_id}")
        loads = self.node_load(s)
        # assemble_raw_shared indexes the full response shards by field_index.
        node_ys, beam_ys, field_i = self.response_slices(s)
        row = {"sample_id": sid, "topology_token": TOPO,
               "design_id": design_id, "field_id": s["load_field_id"]}
        meta = {"family": s.get("category"), "coordinate_system": "Global"}
        return assemble.assemble_raw_shared({
            "row": row, "meta": meta, "geometry": self.geometry,
            "design": self.shared.design(design_id),
            "field": {"loads": loads, "meta": meta},
            "arrays": {"node_disp": node_ys, "beam_force": beam_ys},
            "field_index": int(field_i),
        })

    def graph(self, sid, stats, normalize=True):
        d = graph.build_graph(self.raw(sid))
        if normalize:
            graph.apply_normalization_(d, stats)
        return d

    def close(self):
        for n, b in self._label_cache.values():
            n.close(); b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=os.environ.get("CONFIRMATION_A_ROOT"),
                    help="A confirmation collection root; required unless CONFIRMATION_A_ROOT is set")
    ap.add_argument("--out", type=Path, default=None,
                    help="optional JSON output path; does not default to S1/docs")
    ap.add_argument("--check-label-hashes", action="store_true",
                    help="also hash referenced NPZ files; off by default")
    ap.add_argument("--check-values", action="store_true",
                    help="read response arrays for shape/dtype/finite; opt-in, reuse prior full scan")
    ap.add_argument("--check-graphs", action="store_true",
                    help="build graphs; requires --check-values and reads labels")
    args = ap.parse_args()
    if not args.root:
        raise SystemExit("--root or CONFIRMATION_A_ROOT is required (no S1/docs/Windows default)")
    if args.check_graphs and not args.check_values:
        raise SystemExit("--check-graphs requires --check-values")
    root = Path(args.root).expanduser().resolve()
    a = ConfirmationA(root)
    checks = {}
    checks["root"] = str(root)
    checks["manifest_sha"] = sha(root / "dataset_manifest.json")
    checks["manifest_expected"] = EXPECTED_MANIFEST
    checks["n_samples"] = len(a.samples)
    checks["unique_samples"] = len(a.by_id) == len(a.samples)
    cells = [s["cell_id"] for s in a.samples]
    checks["unique_cells"] = len(set(cells)) == len(cells)
    designs = sorted({s["design_id"] for s in a.samples})
    fields = sorted({s["load_field_id"] for s in a.samples})
    checks["designs"] = len(designs)
    checks["fields"] = len(fields)
    checks["cartesian"] = (len(cells) == len(designs) * len(fields)
                           and not ({(s["design_id"], s["load_field_id"]) for s in a.samples}
                                    ^ {(d, f) for d in designs for f in fields}))
    checks["status"] = dict(Counter(s["sample_status"] for s in a.samples))
    checks["coverage"] = dict(Counter(s["coverage"] for s in a.samples))
    checks["stratum"] = dict(Counter(s["exposure_stratum"] for s in a.samples))
    checks["category"] = dict(Counter(s["category"] for s in a.samples))

    ref_ok = True
    shards = set()
    c0_ok = True
    endpoint_ok = True
    load_sig = defaultdict(set)
    id_ok = True
    node_geom = np.asarray(a.geometry["node_ids"])
    beam_geom = np.asarray(a.geometry["beam_ids"])
    for s in a.samples:
        for key in ("node_disp", "beam_force"):
            p = (root / s[key]).resolve()
            if not p.is_file():
                ref_ok = False
            elif args.check_label_hashes and sha(p) != s[key + "_sha256"]:
                ref_ok = False
            shards.add(str(p))
        for key in ("endpoint_resolution_ref", "numeric_qc_ref"):
            if s.get(key) and not (root / s[key]).is_file():
                ref_ok = False
        if s.get("source_manifest"):
            p = (root / s["source_manifest"]).resolve()
            if not p.is_file() or sha(p) != s["source_manifest_sha256"]:
                ref_ok = False
        load_sig[s["load_field_id"]].add(json.dumps(a.loads_for(s), sort_keys=True))
        p = root / "cases" / s["design_id"] / "c0.json"
        if p.is_file():
            x = load_json(p)
            if x.get("before") != EXPECTED_C0 or x.get("after") != EXPECTED_C0:
                c0_ok = False
        try:
            nid, bid = a.label_ids(s)
            if not np.array_equal(nid, node_geom) or not np.array_equal(bid, beam_geom):
                id_ok = False
        except Exception:  # noqa: BLE001
            id_ok = False
    for d in designs:
        p = root / "cases" / d / "endpoint_resolution.json"
        if not p.is_file():
            endpoint_ok = False; continue
        e = load_json(p)["design"]
        if not (e["resolved_unique_keys"] == 6954 and e["missing"] == 0
                and e["duplicates"] == 0 and e["zero_fill"] is False):
            endpoint_ok = False
    checks["refs_exist_ok"] = ref_ok
    checks["label_hashes_checked"] = bool(args.check_label_hashes)
    checks["response_shards_referenced"] = len(shards)
    checks["c0_authority_ok"] = c0_ok
    checks["endpoint_resolution_ok"] = endpoint_ok
    checks["field_load_consistency"] = {f: len(v) for f, v in load_sig.items()}
    checks["response_id_order_vs_shared_geometry"] = id_ok

    load_ok = label_ok = True
    assembly_ok = True
    label_arrays_read = 0
    graph_ok = True
    stats1 = stats_mod.load_stats(paths.PROCESSED_ROOT / "dev_v2_split1/stats/topology3.json")
    stats2 = stats_mod.load_stats(paths.PROCESSED_ROOT / "dev_v2_split2_rotated/stats/topology3.json")
    try:
        for s in a.samples:
            nl = a.node_load(s)
            if nl.shape != (4770, 6) or not np.isfinite(nl).all():
                load_ok = False
            if args.check_values:
                ny, by = a.labels_for(s)
                ns, bs, fi = a.response_slices(s)
                if s["label_source"] == "new":
                    label_arrays_read += 1
                if (ns.shape != (len(ns), 4770, 6) or bs.shape != (len(bs), 3477, 12)
                        or ns.dtype != np.float64 or bs.dtype != np.float64
                        or not np.isfinite(ns).all() or not np.isfinite(bs).all()):
                    label_ok = False
                if fi != int(s["field_index"]) or not np.array_equal(ns[fi], ny) \
                        or not np.array_equal(bs[fi], by):
                    label_ok = False
                # Exact raw-assembly check: full shards + correct field index,
                # matching the single-case public labels_for interface.
                raw = a.raw(s["sample_id"])
                if (raw["field_id"] != s["load_field_id"]
                        or not np.array_equal(raw["node_ids"], node_geom)
                        or not np.array_equal(raw["beam_ids"], beam_geom)
                        or not np.array_equal(raw["node_y"], ny)
                        or not np.array_equal(raw["beam_y"], by)):
                    assembly_ok = False
            if args.check_graphs:
                for st in (stats1, stats2):
                    g = a.graph(s["sample_id"], st, normalize=True)
                    if (tuple(g["mesh_node"].x.shape) != (4770, 15)
                            or tuple(g["beam_element"].x.shape) != (3477, 18)
                            or tuple(g["plate_element"].x.shape) != (1792, 9)):
                        graph_ok = False
                    if not all(bool(np.isfinite(g[k].x.detach().numpy()).all())
                               for k in ("mesh_node", "beam_element", "plate_element")):
                        graph_ok = False
                    del g
    except Exception as exc:  # noqa: BLE001
        print("FAIL", repr(exc), flush=True)
        label_ok = False
        assembly_ok = False
    checks["load_shape_finite"] = load_ok
    checks["value_qc_run"] = bool(args.check_values)
    checks["label_arrays_read_samples"] = label_arrays_read
    checks["response_shards_numeric_read_samples"] = len(a.samples) if args.check_values else 0
    checks["label_shape_dtype_finite"] = label_ok if args.check_values else "not_run"
    checks["assembly_values_ok"] = assembly_ok if args.check_values else "not_run"
    checks["node_beam_id_order"] = id_ok
    checks["graph_conversion"] = graph_ok if args.check_graphs else "not_run"
    checks["graph_stats"] = ["dev_v2_split1", "dev_v2_split2_rotated"] if args.check_graphs else []
    checks["shards_id_metadata_read"] = len(shards)
    checks["id_only_statement"] = (
        f"Read {len(shards)} NPZ shards for node_id/beam_id/field_ids only; "
        "response arrays not read unless --check-values was explicitly passed.")
    checks["label_read_statement"] = (
        f"Response arrays read for {len(a.samples) if args.check_values else 0} samples "
        "(opt-in --check-values); no model forward, prediction, scoring or training.")
    checks["graph_read_statement"] = (
        f"Real graph conversion for {2 * len(a.samples) if args.check_graphs else 0} "
        "sample×stats combinations; no model forward, prediction or scoring.")
    a.close()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    ok = (checks["manifest_sha"] == EXPECTED_MANIFEST and checks["n_samples"] == 576
          and checks["unique_samples"] and checks["unique_cells"] and checks["cartesian"]
          and ref_ok and c0_ok and endpoint_ok and load_ok and id_ok
          and (not args.check_values or (label_ok and assembly_ok))
          and (not args.check_graphs or graph_ok))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
