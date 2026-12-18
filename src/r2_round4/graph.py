"""Hetero T3 batch -> homogeneous entity graph conversion (PyG 2.7.0).

Roles in order: mesh_beam, beam_mesh, mesh_plate, plate_mesh, structural_link,
reverse_structural_link (added exactly once).  Member reverse edges already
exist in the loader and are never reversed a second time.
"""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch_geometric.utils import scatter
from . import paths

ROLE_NAMES = ("mesh_beam", "beam_mesh", "mesh_plate", "plate_mesh",
              "structural_link", "reverse_structural_link")
EXPECTED_PER_GRAPH_COUNTS = (6954, 6954, 7168, 7168, 2025, 2025)
EXPECTED_SINGLE_EDGE_SHA256 = "28e1ce53e127e2a22cc73fa75990bbdc82c1cb38cb4f2f6e2b27894455a3e00e"

def _batch_vec(store, n, device):
    v = getattr(store, "batch", None)
    return torch.zeros(n, dtype=torch.long, device=device) if v is None else v

def convert_batch(batch, need_edge_attr=True):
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
    ei_mb = batch["mesh_node", "belongs_to_beam", "beam_element"].edge_index
    ei_bm = batch["beam_element", "rev_belongs_to_beam", "mesh_node"].edge_index
    ei_mp = batch["mesh_node", "belongs_to_plate", "plate_element"].edge_index
    ei_pm = batch["plate_element", "rev_belongs_to_plate", "mesh_node"].edge_index
    ei_link = batch["mesh_node", "structural_link", "mesh_node"].edge_index
    ei_list = [
        torch.stack([ei_mb[0], ei_mb[1] + M], dim=0),
        torch.stack([ei_bm[0] + M, ei_bm[1]], dim=0),
        torch.stack([ei_mp[0], ei_mp[1] + M + B], dim=0),
        torch.stack([ei_pm[0] + M + B, ei_pm[1]], dim=0),
        ei_link,
        ei_link.flip(0),
    ]
    roles = []
    for name, ei in zip(ROLE_NAMES, ei_list):
        if ei.numel():
            same = bool(torch.equal(node_graph[ei[0]], node_graph[ei[1]]))
            if not same:
                raise RuntimeError(f"edge role {name} crosses graph boundary")
            if int(ei.max()) >= N or int(ei.min()) < 0:
                raise RuntimeError(f"edge role {name} index out of range")
        roles.append(torch.full((ei.shape[1],), ROLE_NAMES.index(name), dtype=torch.long, device=device))
    edge_index = torch.cat(ei_list, dim=1)
    edge_role = torch.cat(roles, dim=0)
    # role edge maps for beam endpoint readout (I=role 0, J=role 1 in mesh->beam)
    role_attr = batch["mesh_node", "belongs_to_beam", "beam_element"].edge_attr
    if role_attr is None:
        raise RuntimeError("membership beam edge_attr role missing")
    role_flat = role_attr.view(-1).long()
    beam_target = ei_mb[1]
    beam_i = torch.full((B,), -1, dtype=torch.long, device=device)
    beam_j = torch.full((B,), -1, dtype=torch.long, device=device)
    role0 = role_flat == 0; role1 = role_flat == 1
    if int(role0.sum()) != B or int(role1.sum()) != B:
        raise RuntimeError("beam I/J membership role count mismatch")
    beam_i[beam_target[role0]] = ei_mb[0][role0]
    beam_j[beam_target[role1]] = ei_mb[0][role1]
    if bool((beam_i < 0).any() or (beam_j < 0).any()):
        raise RuntimeError("beam endpoint missing")
    if bool((beam_i == beam_j).any()):
        raise RuntimeError("beam I/J endpoint collapsed")
    edge_attr = None
    edge_feature_info = None
    if need_edge_attr:
        # Physical coordinates in metres from raw node coordinates; beam/plate
        # centres are averaged from their member nodes in real I/J/vertex order.
        mesh_raw = batch["mesh_node"].raw_x[:, :3].to(torch.float64)
        beam_center = scatter(mesh_raw[ei_mb[0]], ei_mb[1], dim=0, dim_size=B, reduce="mean")
        plate_center = scatter(mesh_raw[ei_mp[0]], ei_mp[1], dim=0, dim_size=P, reduce="mean")
        pos = torch.cat([mesh_raw, beam_center, plate_center], dim=0)
        src, dst = edge_index[0], edge_index[1]
        diff = pos[dst] - pos[src]
        length = torch.linalg.norm(diff, dim=-1)
        safe_len = length.clamp(min=1e-12)
        unit = diff / safe_len[:, None]
        unit = torch.where((length > 1e-12)[:, None], unit, torch.zeros_like(unit))
        norm_len = length / float(paths.MAX_EDGE_LENGTH_M)
        edge_attr = torch.cat([unit, norm_len[:, None]], dim=-1).to(torch.float32)
        if not bool(torch.isfinite(edge_attr).all()):
            raise RuntimeError("non-finite ECC edge feature")
        edge_feature_info = {
            "dims": 4, "fields": ["unit_x", "unit_y", "unit_z", "length_over_max"],
            "model": "source->target directed unit direction and length / fixed max edge length",
            "max_edge_length_m": float(paths.MAX_EDGE_LENGTH_M),
            "zero_length_guard": 1e-12,
            "original_coordinates": "metres from raw node coordinates; beam/plate member centroids",
        }
    return {
        "mesh_x": mesh_x, "beam_x": beam_x, "plate_x": plate_x,
        "M": M, "B": B, "P": P, "N": N,
        "mesh_batch": g_mesh, "beam_batch": g_beam, "plate_batch": g_plate,
        "node_graph": node_graph,
        "edge_index": edge_index, "edge_role": edge_role,
        "role_names": list(ROLE_NAMES),
        "role_counts": {name: int(ei.shape[1]) for name, ei in zip(ROLE_NAMES, ei_list)},
        "beam_i": beam_i, "beam_j": beam_j,
        "edge_attr": edge_attr, "edge_feature_info": edge_feature_info,
    }

def single_graph_edge_sha256(batch):
    info = convert_batch(batch, need_edge_attr=False)
    arr = info["edge_index"].detach().cpu().numpy().astype("<i8")
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()

def validate_homogeneous_batch(info):
    from torch_geometric.utils import to_undirected
    ei = info["edge_index"]
    if ei.shape[1] == 0:
        return {"ok": True, "edges": 0}
    # Check no self loops in raw converted edges, no cross-graph edges.
    if bool((ei[0] == ei[1]).any()):
        raise RuntimeError("raw unified edge_index contains self loops")
    if not bool(torch.equal(info["node_graph"][ei[0]], info["node_graph"][ei[1]])):
        raise RuntimeError("cross-graph edge detected")
    return {"ok": True, "edges": int(ei.shape[1]),
            "role_counts": info["role_counts"],
            "has_self_loop": False}
