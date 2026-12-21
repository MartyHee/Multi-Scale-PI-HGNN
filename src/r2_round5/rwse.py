"""Static random-walk structural encoding (RWSE) for GraphGPS on T3.

P = D^{-1} A over the frozen bidirectional, no-self-loop graph; diagonal of
P^(2), P^(4), ..., P^(16) forms the 10039 x 8 raw structural encoding.  Only
this static, graph-topology quantity is cached (never projected activations).
The cache key binds node count, type-major entity order, edge order, steps and
algorithm version; T3 reference output is checked against the frozen SHA256.
"""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from . import paths

CACHE_SCHEMA = "r2-round5-rwse-cache-v1"

def edge_index_sha256(edge_index) -> str:
    a = np.ascontiguousarray(torch.as_tensor(edge_index).detach().cpu().numpy().astype("<i8"))
    return hashlib.sha256(a.tobytes()).hexdigest()

def _default_cache_dir() -> Path:
    env = os.environ.get("R2_ROUND5_RWSE_CACHE")
    return Path(env) if env else paths.ROUND5_CACHE

def _key_payload(n_nodes: int, edge_sha: str, entity_order: str,
                 geometry_sha, counts) -> dict:
    return {
        "schema": CACHE_SCHEMA,
        "n_nodes": int(n_nodes),
        "edge_order_sha256": edge_sha,
        "entity_order": str(entity_order),
        "steps": list(paths.RWSE_STEPS),
        "algorithm": paths.RWSE_ALGORITHM_VERSION,
        "geometry_sha256": geometry_sha,
        "entity_counts": counts,
    }

def cache_key(n_nodes: int, edge_index, entity_order="mesh_beam_plate_type_major",
              geometry_sha=None, counts=None) -> str:
    payload = _key_payload(n_nodes, edge_index_sha256(edge_index), entity_order,
                           geometry_sha, counts)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

def compute_rwse(edge_index, n_nodes: int, steps=paths.RWSE_STEPS) -> np.ndarray:
    """Sparse scipy implementation matching round5 geometry_probe.py."""
    ei = torch.as_tensor(edge_index).detach().cpu().numpy().astype(np.int64)
    if ei.ndim != 2 or ei.shape[0] != 2:
        raise ValueError("edge_index must be [2,E]")
    n = int(n_nodes)
    if ei.shape[1] and (ei.min() < 0 or ei.max() >= n):
        raise ValueError("edge_index out of range")
    if ei.shape[1] and bool((ei[0] == ei[1]).any()):
        raise ValueError("RWSE requires no self loops")
    if tuple(steps) != tuple(paths.RWSE_STEPS):
        raise ValueError("RWSE steps mismatch pre-registered 2..16 even")
    A = csr_matrix((np.ones(ei.shape[1], dtype=np.float64), (ei[0], ei[1])), shape=(n, n))
    degree = np.asarray(A.sum(axis=1)).ravel()
    if degree.size != n or (degree <= 0).any():
        raise ValueError("RWSE requires positive degree for every entity")
    P = A.multiply((1.0 / degree)[:, None]).tocsr()
    if not np.allclose(np.asarray(P.sum(axis=1)).ravel(), 1.0):
        raise ValueError("P is not row stochastic")
    power = P
    cols = []
    for k in range(1, len(steps) + 1):
        if k > 1:
            power = power @ P
        cols.append(np.asarray(power.multiply(power.T).sum(axis=1)).ravel())
    rwse = np.column_stack(cols).astype(np.float64)
    if rwse.shape != (n, len(paths.RWSE_STEPS)):
        raise RuntimeError("RWSE shape mismatch")
    if not (np.isfinite(rwse).all() and (rwse >= 0).all() and (rwse <= 1 + 1e-12).all()):
        raise RuntimeError("RWSE numeric range invalid")
    return rwse

def rwse_f32_sha256(rwse: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rwse.astype("<f4")).tobytes()).hexdigest()

def _cache_paths(cache_dir: Path, key: str):
    base = Path(cache_dir) / "rwse_v1"
    return base / f"{key}.npy", base / f"{key}.json"

def get_rwse(edge_index, n_nodes: int, cache_dir=None, *, use_cache=True,
             geometry_sha=None, counts=None,
             entity_order="mesh_beam_plate_type_major") -> tuple[np.ndarray, dict]:
    """Return raw float64 RWSE and cache/verification metadata.

    The cache is keyed by topology/order/steps/algorithm; a corrupted or
    mismatched cache entry is never silently trusted (it is recomputed).
    """
    edge_sha = edge_index_sha256(edge_index)
    key = cache_key(n_nodes, edge_index, entity_order=entity_order,
                    geometry_sha=geometry_sha, counts=counts)
    is_t3_reference = (int(n_nodes) == paths.SINGLE_GRAPH_ENTITIES and
                       edge_sha == paths.SINGLE_GRAPH_EDGES_SHA256)
    cdir = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    npy, meta_p = _cache_paths(cdir, key)
    cache_status = "miss"
    if use_cache and npy.is_file() and meta_p.is_file():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            arr = np.load(npy, allow_pickle=False)
            expected_hash = meta.get("rwse_f32_le_sha256")
            if (meta.get("key") == key and meta.get("edge_order_sha256") == edge_sha
                    and meta.get("n_nodes") == int(n_nodes)
                    and meta.get("steps") == list(paths.RWSE_STEPS)
                    and meta.get("algorithm") == paths.RWSE_ALGORITHM_VERSION
                    and tuple(arr.shape) == (int(n_nodes), len(paths.RWSE_STEPS))
                    and np.isfinite(arr).all()
                    and rwse_f32_sha256(arr) == expected_hash):
                cache_status = "hit"
                if is_t3_reference and expected_hash != paths.RWSE_F32_LE_SHA256:
                    raise RuntimeError("cached T3 RWSE hash differs from frozen reference")
                return arr.astype(np.float64, copy=False), {
                    "cache_status": cache_status, "key": key,
                    "edge_order_sha256": edge_sha, "cache_path": str(npy),
                    "rwse_f32_le_sha256": expected_hash,
                    "t3_reference": bool(is_t3_reference)}
            cache_status = "invalid_recomputed"
        except Exception:
            cache_status = "invalid_recomputed"
    arr = compute_rwse(edge_index, n_nodes)
    h = rwse_f32_sha256(arr)
    if is_t3_reference and h != paths.RWSE_F32_LE_SHA256:
        raise RuntimeError("computed T3 RWSE hash differs from frozen reference")
    if use_cache:
        try:
            npy.parent.mkdir(parents=True, exist_ok=True)
            tmp_npy = npy.with_name(npy.stem + f".tmp{os.getpid()}.npy")
            np.save(tmp_npy, arr)
            os.replace(tmp_npy, npy)
            meta = {
                "key": key, **_key_payload(n_nodes, edge_sha, entity_order,
                                           geometry_sha, counts),
                "rwse_f32_le_sha256": h,
                "rwse_shape": list(arr.shape),
                "rwse_min": arr.min(axis=0).tolist(),
                "rwse_max": arr.max(axis=0).tolist(),
                "torch": torch.__version__,
            }
            tmp_meta = meta_p.with_name(meta_p.name + f".tmp{os.getpid()}")
            tmp_meta.write_bytes((json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            os.replace(tmp_meta, meta_p)
            if cache_status == "miss":
                cache_status = "written"
        except Exception:
            pass
    return arr, {"cache_status": cache_status, "key": key,
                 "edge_order_sha256": edge_sha, "cache_path": str(npy),
                 "rwse_f32_le_sha256": h, "t3_reference": bool(is_t3_reference)}

def build_batch_rwse(info: dict, cache_dir=None, use_cache=True) -> torch.Tensor:
    """Assemble per-graph RWSE into the original (type-major) batch order.

    Entity order in round4/5 batches is type-major across graphs
    (all mesh, all beam, all plate); each graph's local order is
    mesh_g, beam_g, plate_g.  Directly repeating a whole graph's RWSE would
    therefore misalign multi-graph batches; this function indexes every entity
    explicitly and preserves the exact per-type order.
    """
    node_graph = info["node_graph"]
    edge_index = info["edge_index"]
    n = int(info["N"])
    device = node_graph.device
    ng_cpu = node_graph.detach().cpu()
    if ng_cpu.numel() != n:
        raise ValueError("node_graph length mismatch")
    n_graphs = int(ng_cpu.max().item()) + 1 if n else 0
    if n_graphs <= 0:
        raise ValueError("empty graph batch")
    out = torch.empty((n, paths.RWSE_DIM), dtype=torch.float32, device="cpu")
    seen = torch.zeros(n, dtype=torch.bool)
    edge_cpu = edge_index.detach().cpu()
    for g in range(n_graphs):
        idx = torch.nonzero(ng_cpu == g, as_tuple=False).flatten()
        if idx.numel() == 0:
            raise ValueError(f"graph {g} has no entities")
        local_map = torch.full((n,), -1, dtype=torch.long)
        local_map[idx] = torch.arange(idx.numel(), dtype=torch.long)
        mask = ng_cpu[edge_cpu[0]] == g
        if not bool(torch.equal(ng_cpu[edge_cpu[1]][mask], torch.full((int(mask.sum()),), g, dtype=ng_cpu.dtype))):
            raise ValueError(f"graph {g} has cross-graph edge")
        local_edge = local_map[edge_cpu[:, mask]]
        if bool((local_edge < 0).any()):
            raise ValueError(f"graph {g} edge endpoint outside entities")
        local_n = int(idx.numel())
        local_t3 = (local_n == paths.SINGLE_GRAPH_ENTITIES and
                    edge_index_sha256(local_edge) == paths.SINGLE_GRAPH_EDGES_SHA256)
        counts = dict(paths.SINGLE_GRAPH_COUNTS) if local_t3 else None
        rwse, _meta = get_rwse(local_edge, local_n, cache_dir=cache_dir,
                               use_cache=use_cache,
                               geometry_sha=paths.GEOMETRY_SHA256 if local_t3 else None,
                               counts=counts)
        out[idx] = torch.from_numpy(rwse.astype(np.float32))
        seen[idx] = True
    if not bool(seen.all()):
        raise ValueError("node_graph contains missing graph ids")
    return out.to(device=device)
