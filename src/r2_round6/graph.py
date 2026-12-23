"""Round-6 T3 heterogeneous graph utilities (six directed relations, no edge features).

Relation order is fixed by the pre-registered reference:
0 mesh_node -> belongs_to_beam -> beam_element (6954)
1 beam_element -> rev_belongs_to_beam -> mesh_node (6954)
2 mesh_node -> belongs_to_plate -> plate_element (7168)
3 plate_element -> rev_belongs_to_plate -> mesh_node (7168)
4 mesh_node -> structural_link -> mesh_node (2025)
5 mesh_node -> rev_structural_link -> mesh_node (2025, independent reverse pass)
Total entities 10039, directed edges 32294; no self loops, no added self loops.
The reverse structural relation is model-side message topology only; the
finite-element data contract is unchanged.
"""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from . import paths

ROLE_NAMES = ("mesh_beam", "beam_mesh", "mesh_plate", "plate_mesh",
              "structural_link", "rev_structural_link")
EXPECTED_PER_GRAPH_COUNTS = tuple(paths.RELATION_COUNTS)
EXPECTED_SINGLE_EDGE_SHA256 = paths.SINGLE_GRAPH_EDGES_SHA256
EXPECTED_EDGE_TYPE_SHA256 = paths.EDGE_TYPE_SHA256


def _batch_vec(store, n, device):
    v = getattr(store, "batch", None)
    return torch.zeros(n, dtype=torch.long, device=device) if v is None else v


def tensor_int64_sha256(t: torch.Tensor) -> str:
    a = np.ascontiguousarray(t.detach().cpu().numpy().astype("<i8"))
    return hashlib.sha256(a.tobytes()).hexdigest()


def _beam_endpoints(batch, g_mesh, g_beam, B):
    memb = batch["mesh_node", "belongs_to_beam", "beam_element"]
    ei_mb = memb.edge_index
    role_attr = memb.edge_attr
    if role_attr is None:
        raise RuntimeError("membership beam edge_attr role missing")
    role_flat = role_attr.reshape(-1).long()
    if int(role_flat.numel()) != int(ei_mb.shape[1]):
        raise RuntimeError("beam membership role/edge count mismatch")
    beam_target = ei_mb[1]
    if int(ei_mb.shape[1]) != 2 * B:
        raise RuntimeError("beam membership edge count != 2*B")
    if int((role_flat == 0).sum()) != B or int((role_flat == 1).sum()) != B:
        raise RuntimeError("beam I/J membership role count mismatch")
    beam_i = torch.full((B,), -1, dtype=torch.long, device=ei_mb.device)
    beam_j = torch.full((B,), -1, dtype=torch.long, device=ei_mb.device)
    for role, target in ((0, beam_i), (1, beam_j)):
        mask = role_flat == role
        bt = beam_target[mask]
        counts = torch.bincount(bt, minlength=B)
        if not bool((counts == 1).all()):
            raise RuntimeError(f"beam role {role} endpoint not unique per beam")
        target[bt] = ei_mb[0][mask]
    if bool((beam_i < 0).any() or (beam_j < 0).any()):
        raise RuntimeError("beam endpoint missing")
    if bool((beam_i == beam_j).any()):
        raise RuntimeError("beam I/J endpoint collapsed")
    if bool((g_mesh[beam_i] != g_beam).any() or (g_mesh[beam_j] != g_beam).any()):
        raise RuntimeError("beam endpoint cross-graph")
    if not bool(((beam_i >= 0) & (beam_i < g_mesh.numel()) &
                 (beam_j >= 0) & (beam_j < g_mesh.numel())).all()):
        raise RuntimeError("beam endpoint out of range")
    return beam_i, beam_j


def beam_endpoints(batch):
    """Return ordered per-beam I/J mesh-node indices from membership role 0/1."""
    mesh_x = batch["mesh_node"].x
    B = int(batch["beam_element"].x.shape[0])
    device = mesh_x.device
    g_mesh = _batch_vec(batch["mesh_node"], int(mesh_x.shape[0]), device)
    g_beam = _batch_vec(batch["beam_element"], B, device)
    return _beam_endpoints(batch, g_mesh, g_beam, B)


def build_homogeneous(batch):
    """Concatenate entity types (mesh, beam, plate) and build relation IDs.

    Returns edge_index [2,E] and edge_type [E] in the fixed six-relation order.
    """
    mesh_x = batch["mesh_node"].x
    beam_x = batch["beam_element"].x
    plate_x = batch["plate_element"].x
    device = mesh_x.device
    M, B, P = mesh_x.shape[0], beam_x.shape[0], plate_x.shape[0]
    N = M + B + P
    g_mesh = _batch_vec(batch["mesh_node"], M, device)
    g_beam = _batch_vec(batch["beam_element"], B, device)
    g_plate = _batch_vec(batch["plate_element"], P, device)
    node_graph = torch.cat([g_mesh, g_beam, g_plate], dim=0)
    mb = batch["mesh_node", "belongs_to_beam", "beam_element"].edge_index
    bm = batch["beam_element", "rev_belongs_to_beam", "mesh_node"].edge_index
    mp = batch["mesh_node", "belongs_to_plate", "plate_element"].edge_index
    pm = batch["plate_element", "rev_belongs_to_plate", "mesh_node"].edge_index
    link = batch["mesh_node", "structural_link", "mesh_node"].edge_index
    if link.numel():
        if bool((link[0] == link[1]).any()):
            raise RuntimeError("structural_link contains self loop")
    ei_list = [
        torch.stack([mb[0], mb[1] + M], dim=0),
        torch.stack([bm[0] + M, bm[1]], dim=0),
        torch.stack([mp[0], mp[1] + M + B], dim=0),
        torch.stack([pm[0] + M + B, pm[1]], dim=0),
        link,
        link.flip(0),
    ]
    roles = []
    for name, ei in zip(ROLE_NAMES, ei_list):
        if ei.numel():
            if bool((ei[0] == ei[1]).any()):
                raise RuntimeError(f"edge role {name} contains self loop")
            if not bool(torch.equal(node_graph[ei[0]], node_graph[ei[1]])):
                raise RuntimeError(f"edge role {name} crosses graph boundary")
            if int(ei.max()) >= N or int(ei.min()) < 0:
                raise RuntimeError(f"edge role {name} index out of range")
        roles.append(torch.full((ei.shape[1],), ROLE_NAMES.index(name),
                                dtype=torch.long, device=device))
    edge_index = torch.cat(ei_list, dim=1)
    edge_type = torch.cat(roles, dim=0)
    beam_i, beam_j = _beam_endpoints(batch, g_mesh, g_beam, B)
    role_counts = {name: int(ei.shape[1]) for name, ei in zip(ROLE_NAMES, ei_list)}
    return {
        "mesh_x": mesh_x, "beam_x": beam_x, "plate_x": plate_x,
        "M": int(M), "B": int(B), "P": int(P), "N": int(N),
        "mesh_batch": g_mesh, "beam_batch": g_beam, "plate_batch": g_plate,
        "node_graph": node_graph,
        "edge_index": edge_index, "edge_type": edge_type,
        "edge_role": edge_type,
        "role_names": list(ROLE_NAMES), "role_counts": role_counts,
        "beam_i": beam_i, "beam_j": beam_j,
    }


def build_hetero_edge_index_dict(batch):
    """Six-relation native per-type edge_index_dict in pre-registered order."""
    d = {}
    device = batch["mesh_node"].x.device
    graph_of_type = {}
    n_of_type = {}
    for nt in paths.NODE_TYPES:
        x = batch[nt].x
        n_of_type[nt] = int(x.shape[0])
        graph_of_type[nt] = _batch_vec(batch[nt], int(x.shape[0]), device)
    for key in paths.EDGE_TYPES[:5]:
        if key not in batch.edge_types:
            raise RuntimeError(f"missing hetero edge type {key}")
        d[key] = batch[key].edge_index
    link_key = paths.EDGE_TYPES[4]
    rev_key = paths.EDGE_TYPES[5]
    if link_key not in d:
        raise RuntimeError("missing structural_link")
    d[rev_key] = d[link_key].flip(0)
    total = int(graph_of_type["mesh_node"].max().item()) + 1 if n_of_type["mesh_node"] else 0
    for rid, key in enumerate(paths.EDGE_TYPES):
        ei = d[key]
        src_t, _, dst_t = key
        ns, nd = n_of_type[src_t], n_of_type[dst_t]
        if ei.dtype != torch.long or ei.dim() != 2 or ei.shape[0] != 2:
            raise RuntimeError(f"relation {rid} edge_index dtype/shape invalid")
        if ei.numel():
            if int(ei[0].min()) < 0 or int(ei[0].max()) >= ns or \
                    int(ei[1].min()) < 0 or int(ei[1].max()) >= nd:
                raise RuntimeError(f"relation {rid} index out of range")
            if src_t == dst_t and bool((ei[0] == ei[1]).any()):
                raise RuntimeError(f"relation {rid} has self loop")
            if not bool(torch.equal(graph_of_type[src_t][ei[0]],
                                    graph_of_type[dst_t][ei[1]])):
                raise RuntimeError(f"relation {rid} crosses graph boundary")
        expected_total = paths.RELATION_COUNTS[rid] * max(total, 1)
        if int(ei.shape[1]) != expected_total:
            raise RuntimeError(f"relation {rid} count {int(ei.shape[1])} != {expected_total}")
    return d


def relation_counts(edge_dict):
    return {key: int(edge_dict[key].shape[1]) for key in paths.EDGE_TYPES}


def single_graph_reference_check(batch, hom=None, edge_dict=None):
    """Validate the single-graph frozen edge order, relation IDs and local hashes."""
    hom = hom if hom is not None else build_homogeneous(batch)
    edge_dict = edge_dict if edge_dict is not None else build_hetero_edge_index_dict(batch)
    if int(hom["N"]) != paths.SINGLE_GRAPH_ENTITIES:
        raise RuntimeError(f"entity count {hom['N']} != 10039")
    if [hom["role_counts"][k] for k in ROLE_NAMES] != list(paths.RELATION_COUNTS):
        raise RuntimeError("relation role counts mismatch reference")
    e_sha = tensor_int64_sha256(hom["edge_index"])
    et_sha = tensor_int64_sha256(hom["edge_type"])
    if e_sha != paths.SINGLE_GRAPH_EDGES_SHA256:
        raise RuntimeError(f"edge_index sha {e_sha} != frozen reference")
    if et_sha != paths.EDGE_TYPE_SHA256:
        raise RuntimeError(f"edge_type sha {et_sha} != frozen reference")
    local_hashes = []
    for i, key in enumerate(paths.EDGE_TYPES):
        ei = edge_dict[key]
        h = tensor_int64_sha256(ei)
        if h != paths.RELATION_LOCAL_EDGE_SHA256[i]:
            raise RuntimeError(f"relation {i} local edge hash mismatch {h}")
        if int(ei.shape[1]) != paths.RELATION_COUNTS[i]:
            raise RuntimeError(f"relation {i} local count mismatch")
        local_hashes.append(h)
    return {"edge_sha256": e_sha, "edge_type_sha256": et_sha,
            "relation_hashes": local_hashes,
            "role_counts": hom["role_counts"],
            "relation_keys": [list(k) for k in paths.EDGE_TYPES]}


def batch_graph_count(batch):
    b = batch["mesh_node"].batch
    if b is None:
        return 1
    return int(b.max().item()) + 1


def per_graph_relation_local_hashes(batch, edge_dict=None):
    """Extract per-graph local edges (subtract per-type offsets) and hash each relation.

    Assumes each graph contributes the same per-type entity counts (true for T3).
    Returns list of per-graph list of six local relation hashes.
    """
    edge_dict = edge_dict if edge_dict is not None else build_hetero_edge_index_dict(batch)
    G = batch_graph_count(batch)
    counts = {nt: int(batch[nt].x.shape[0]) // G for nt in paths.NODE_TYPES}
    for nt in paths.NODE_TYPES:
        if int(batch[nt].x.shape[0]) != counts[nt] * G:
            raise RuntimeError("unequal graph node counts for local extraction")
    out = []
    for g in range(G):
        row = []
        for key in paths.EDGE_TYPES:
            src_t, _, dst_t = key
            ei = edge_dict[key]
            src_g = batch[src_t].batch[ei[0]] if ei.numel() else torch.zeros(0, dtype=torch.long)
            mask = src_g == g
            local = torch.stack([ei[0][mask] - g * counts[src_t],
                                 ei[1][mask] - g * counts[dst_t]], dim=0)
            row.append(tensor_int64_sha256(local))
        out.append(row)
    return out
