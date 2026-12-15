"""T3 geometry normalization and cached GINO grid neighborhoods.

Only geometry-derived coordinates, grid points and neighbor edge lists are
cached; no labels, load fields or design identifiers are cached.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from . import paths

T3_GEOMETRY_SHA256 = "74acd92d3318a03319e1098b10a70cb23adc5816509db727f52e7745fdafe229"


def _sha(p: Path) -> str:
    return paths.sha256_file(p)


def _find_neighbors(src: np.ndarray, query: np.ndarray, radius: float,
                    chunk: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Euclidean ball neighbor lists via chunked dense distances.

    Returns (query_index_per_edge, source_index_per_edge, count_per_query).
    """
    src = np.asarray(src, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    r2 = float(radius) * float(radius)
    q_idx_list = []
    s_idx_list = []
    counts = np.zeros(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk):
        end = min(start + chunk, len(query))
        q = query[start:end]
        d = q[:, None, :] - src[None, :, :]
        dist2 = np.einsum("qsc,qsc->qs", d, d)
        mask = dist2 <= r2
        for local_i in range(end - start):
            src_ids = np.flatnonzero(mask[local_i])
            q_global = start + local_i
            counts[q_global] = len(src_ids)
            if len(src_ids):
                q_idx_list.append(np.full(len(src_ids), q_global, dtype=np.int64))
                s_idx_list.append(src_ids.astype(np.int64))
    q_idx = np.concatenate(q_idx_list) if q_idx_list else np.empty(0, dtype=np.int64)
    s_idx = np.concatenate(s_idx_list) if s_idx_list else np.empty(0, dtype=np.int64)
    return q_idx, s_idx, counts


def build_neighbor_arrays(input_coords: np.ndarray, query_coords: np.ndarray,
                          grid: Tuple[int, int, int], radius_factor: float = 1.02):
    grid = tuple(int(x) for x in grid)
    grid_axes = [np.linspace(0.0, 1.0, k) for k in grid]
    grid_coords = np.stack(np.meshgrid(*grid_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    radius = float(radius_factor * 0.5 * np.linalg.norm(1.0 / (np.array(grid) - 1)))
    in_q, in_s, in_counts = _find_neighbors(input_coords, grid_coords, radius)
    out_q, out_s, out_counts = _find_neighbors(grid_coords, query_coords, radius)
    _, _, all_counts = _find_neighbors(grid_coords, input_coords, radius)
    return {
        "grid": np.asarray(grid, dtype=np.int64),
        "radius": np.asarray(radius, dtype=np.float64),
        "grid_coords": grid_coords.astype(np.float64),
        "input_coords": np.asarray(input_coords, dtype=np.float64),
        "query_coords": np.asarray(query_coords, dtype=np.float64),
        "input_grid_idx": in_q,
        "input_entity_idx": in_s,
        "input_counts": in_counts,
        "output_query_idx": out_q,
        "output_grid_idx": out_s,
        "output_counts": out_counts,
        "all_entity_counts": all_counts,
    }


class GinoGeometry:
    def __init__(self, grid, radius_factor=1.02, coords_input=None,
                 coords_query=None, grid_coords=None, arrays=None,
                 n_mesh=4770, n_beam=3477, n_plate=1792,
                 cache_key=None, geometry_sha=None):
        self.grid = tuple(int(x) for x in grid)
        self.radius_factor = float(radius_factor)
        self.n_mesh = int(n_mesh)
        self.n_beam = int(n_beam)
        self.n_plate = int(n_plate)
        self.n_input = self.n_mesh + self.n_beam + self.n_plate
        self.n_query = self.n_mesh + self.n_beam
        if arrays is None:
            if coords_input is None or coords_query is None:
                raise ValueError("coords required when arrays not supplied")
            arrays = build_neighbor_arrays(coords_input, coords_query, self.grid,
                                           self.radius_factor)
        self.arrays = arrays
        self.grid_coords = np.asarray(arrays["grid_coords"], dtype=np.float64)
        self.input_coords = np.asarray(arrays["input_coords"], dtype=np.float64)
        self.query_coords = np.asarray(arrays["query_coords"], dtype=np.float64)
        self.radius = float(np.asarray(arrays["radius"]).reshape(-1)[0])
        self.input_grid_idx = np.asarray(arrays["input_grid_idx"])
        self.input_entity_idx = np.asarray(arrays["input_entity_idx"])
        self.input_counts = np.asarray(arrays["input_counts"])
        self.output_query_idx = np.asarray(arrays["output_query_idx"])
        self.output_grid_idx = np.asarray(arrays["output_grid_idx"])
        self.output_counts = np.asarray(arrays["output_counts"])
        self.all_entity_counts = np.asarray(arrays.get(
            "all_entity_counts", arrays["output_counts"]))
        self.n_grid = int(np.prod(self.grid))
        if len(self.input_coords) != self.n_input or len(self.query_coords) != self.n_query:
            raise ValueError("geometry entity counts mismatch")
        if len(self.grid_coords) != self.n_grid:
            raise ValueError("grid size mismatch")
        self.cache_key = cache_key
        self.geometry_sha = geometry_sha
        self.counts = {
            "input_edges": int(len(self.input_entity_idx)),
            "output_edges": int(len(self.output_grid_idx)),
            "empty_sites": int((self.input_counts == 0).sum()),
            "max_inputs_per_site": int(self.input_counts.max()),
            "min_neighbors_per_entity": int(self.all_entity_counts.min()),
            "max_neighbors_per_entity": int(self.all_entity_counts.max()),
            "query_min_neighbors": int(self.output_counts.min()),
            "query_max_neighbors": int(self.output_counts.max()),
        }

    def to_tensors(self, device):
        return {
            "grid_coords": torch.as_tensor(self.grid_coords, dtype=torch.float32, device=device),
            "input_coords": torch.as_tensor(self.input_coords, dtype=torch.float32, device=device),
            "query_coords": torch.as_tensor(self.query_coords, dtype=torch.float32, device=device),
            "input_grid_idx": torch.as_tensor(self.input_grid_idx, dtype=torch.long, device=device),
            "input_entity_idx": torch.as_tensor(self.input_entity_idx, dtype=torch.long, device=device),
            "input_counts": torch.as_tensor(self.input_counts, dtype=torch.float32, device=device),
            "output_query_idx": torch.as_tensor(self.output_query_idx, dtype=torch.long, device=device),
            "output_grid_idx": torch.as_tensor(self.output_grid_idx, dtype=torch.long, device=device),
            "output_counts": torch.as_tensor(self.output_counts, dtype=torch.float32, device=device),
        }


def load_t3_coords():
    geom_path = paths.PROCESSED / "T3/shared/T3_geometry.npz"
    geometry_sha = _sha(geom_path)
    if geometry_sha != T3_GEOMETRY_SHA256:
        raise RuntimeError(f"T3 geometry SHA mismatch: {geometry_sha}")
    with np.load(geom_path, allow_pickle=False) as z:
        node_xyz = np.asarray(z["node_xyz"], dtype=np.float64)
        beam_centroid = node_xyz[z["beam_node_index"]].mean(axis=1)
        plate_centroid = node_xyz[z["plate_node_index"]].mean(axis=1)
    # Recover real-order centroids using geometry node relations (indices refer
    # to the same ordered node set used by the loader; IDs are not features).
    input_coords = np.vstack([node_xyz, beam_centroid, plate_centroid])
    query_coords = np.vstack([node_xyz, beam_centroid])
    lo = input_coords.min(axis=0)
    hi = input_coords.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    norm_in = (input_coords - lo) / span
    norm_q = (query_coords - lo) / span
    return norm_in, norm_q, geometry_sha, lo, hi


def get_t3_geometry(grid, radius_factor: float = 1.02, cache_root=None):
    norm_in, norm_q, geom_sha, lo, hi = load_t3_coords()
    grid = tuple(int(x) for x in grid)
    key_obj = {
        "schema": "r3-gino-geometry-cache-v1",
        "geometry_sha256": geom_sha,
        "grid": list(grid),
        "radius_factor": float(radius_factor),
        "input_order": "mesh_node,beam_centroid,plate_centroid",
        "query_order": "mesh_node,beam_centroid",
    }
    key = paths.sha256_json(key_obj)
    cache_root = Path(cache_root or (paths.ROUND3_OUT / "cache/geometry"))
    npz = cache_root / f"gino_geom_{grid[0]}x{grid[1]}x{grid[2]}_{key[:12]}.npz"
    meta_path = cache_root / f"gino_geom_{grid[0]}x{grid[1]}x{grid[2]}_{key[:12]}.json"
    if npz.is_file() and meta_path.is_file():
        meta = paths.read_json(meta_path)
        if meta.get("key") != key or meta.get("geometry_sha256") != geom_sha:
            raise RuntimeError("geometry cache key mismatch")
        if meta.get("cache_npz_sha256") != _sha(npz):
            raise RuntimeError("geometry cache NPZ SHA mismatch")
        with np.load(npz, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        geom = GinoGeometry(grid, radius_factor, arrays=arrays,
                            cache_key=key, geometry_sha=geom_sha)
        if geom.counts != meta.get("counts"):
            raise RuntimeError("geometry cache counts drift")
        geom.lo = lo; geom.hi = hi
        return geom
    arrays = build_neighbor_arrays(norm_in, norm_q, grid, radius_factor)
    geom = GinoGeometry(grid, radius_factor, arrays=arrays, cache_key=key,
                        geometry_sha=geom_sha)
    # Verify the precomputed geometry table when using the two registered grids.
    expected = {
        (48, 8, 6): {"input_edges": 119382, "output_edges": 98238, "empty_sites": 896,
                     "min_neighbors_per_entity": 5, "max_neighbors_per_entity": 20},
        (64, 10, 8): {"input_edges": 138776, "output_edges": 112000, "empty_sites": 2956,
                      "min_neighbors_per_entity": 6, "max_neighbors_per_entity": 20},
    }
    if grid in expected:
        for k, v in expected[grid].items():
            if geom.counts[k] != v:
                raise RuntimeError(f"geometry count mismatch {grid} {k}: "
                                   f"{geom.counts[k]} != {v}")
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_name(npz.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    import os
    os.replace(tmp, npz)
    meta = {
        "schema": "r3-gino-geometry-cache-v1",
        "key": key,
        "key_fields": key_obj,
        "geometry_sha256": geom_sha,
        "grid": list(grid),
        "radius": geom.radius,
        "bbox_min": lo.tolist(),
        "bbox_max": hi.tolist(),
        "counts": geom.counts,
        "n_input_entities": geom.n_input,
        "n_query_entities": geom.n_query,
        "no_label_or_condition_cache": True,
        "cache_npz_sha256": _sha(npz),
    }
    paths.write_json_atomic(meta_path, meta)
    geom.lo = lo; geom.hi = hi
    return geom


def synthetic_geometry(grid=(8, 4, 3), n_mesh=12, n_beam=6, n_plate=4,
                       radius_factor=1.02, seed=0):
    rng = np.random.RandomState(seed)
    n_in = n_mesh + n_beam + n_plate
    n_q = n_mesh + n_beam
    coords_in = rng.rand(n_in, 3)
    coords_q = coords_in[:n_q].copy()
    return GinoGeometry(grid, radius_factor, coords_input=coords_in,
                        coords_query=coords_q, n_mesh=n_mesh, n_beam=n_beam,
                        n_plate=n_plate)
