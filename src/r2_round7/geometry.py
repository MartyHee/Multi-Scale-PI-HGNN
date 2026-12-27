"""Round-7 static T3 geometry, FPS regions and per-batch ID-safe remapping.

Static region matrices are built once on CPU in canonical geometry row order
(FP32, K=8, FPS, nearest-anchor one-hot, beam/plate fractional endpoint means)
and verified against the frozen geometry reference hashes. Only geometry is
cached per device; no per-sample hidden state, q or load tensors are cached.
Per-batch raw IDs are remapped to canonical rows; missing/duplicate IDs,
coordinate drift, wrong membership/link connectivity are rejected.  Per-graph
region pooling is vectorized across graphs on the tensor device.
"""
from __future__ import annotations
import hashlib
import threading
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from src.r2_round6 import graph as r6graph
from . import paths

_LOCK = threading.Lock()
_STATIC = None
_DEVICE_CACHE = {}


def _sha_np(a, dtype="<f4"):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=dtype).tobytes()).hexdigest()


def normalize_coords(c):
    centred = c - c.mean(dim=0, keepdim=True)
    extent = centred.max(dim=0).values - centred.min(dim=0).values
    scale = extent.max().clamp(min=1e-12)
    return centred / scale


def fps_anchors(c, k):
    n = c.shape[0]
    if n < k:
        raise ValueError(f"cannot choose {k} anchors from {n} nodes")
    d0 = c.norm(dim=1)
    first = torch.nonzero(d0 == d0.min(), as_tuple=False)[0, 0]
    anchors = [c[first]]
    for _ in range(1, k):
        d = torch.cdist(c, torch.stack(anchors, dim=0), p=2)
        min_d = d.min(dim=1).values
        idx = torch.nonzero(min_d == min_d.max(), as_tuple=False)[0, 0]
        anchors.append(c[idx])
    return torch.stack(anchors, dim=0)


def nearest_one_hot(c, anchors):
    d = torch.cdist(c, anchors, p=2)
    min_d = d.min(dim=1).values
    nearest = (d == min_d[:, None]).float().argmax(dim=1)
    return F.one_hot(nearest, num_classes=anchors.shape[0]).to(dtype=c.dtype), nearest


def member_assignment(a_mesh, edge_index, src_start, src_end, dst_start, dst_end, n_dst):
    mask = ((edge_index[0] >= src_start) & (edge_index[0] < src_end)
            & (edge_index[1] >= dst_start) & (edge_index[1] < dst_end))
    src = edge_index[0][mask] - src_start
    dst = edge_index[1][mask] - dst_start
    out = torch.zeros(n_dst, a_mesh.shape[1], dtype=a_mesh.dtype, device=a_mesh.device)
    count = torch.zeros(n_dst, dtype=a_mesh.dtype, device=a_mesh.device)
    if src.numel():
        out.index_add_(0, dst, a_mesh[src])
        count.index_add_(0, dst, torch.ones_like(dst, dtype=a_mesh.dtype))
    valid = count > 0
    denom = torch.where(valid, count, torch.ones_like(count))
    out = out / denom.unsqueeze(1)
    out = out * valid.unsqueeze(1)
    return out, valid


class StaticGeometry:
    """CPU static canonical geometry (built once, hash-verified)."""

    def __init__(self):
        geom_path = paths.PROCESSED / "T3/shared/T3_geometry.npz"
        if not geom_path.is_file():
            raise FileNotFoundError(geom_path)
        if paths.sha256_file(geom_path) != paths.GEOMETRY_SHA256:
            raise RuntimeError("T3 geometry SHA mismatch")
        with np.load(geom_path, allow_pickle=False) as g:
            self.node_ids = np.asarray(g["node_ids"], dtype=np.int64)
            self.beam_ids = np.asarray(g["beam_ids"], dtype=np.int64)
            self.plate_ids = np.asarray(g["plate_ids"], dtype=np.int64)
            xyz = torch.tensor(g["node_xyz"], dtype=torch.float32).contiguous()
            beam_node_index = np.asarray(g["beam_node_index"], dtype=np.int64)
            plate_node_index = np.asarray(g["plate_node_index"], dtype=np.int64)
            beam_node_ids = np.asarray(g["beam_node_ids"], dtype=np.int64)
            plate_node_ids = np.asarray(g["plate_node_ids"], dtype=np.int64)
            link_edge_index = torch.tensor(g["link_edge_index"], dtype=torch.long).contiguous()
        n_node, n_beam, n_plate = len(self.node_ids), len(self.beam_ids), len(self.plate_ids)
        if (n_node, n_beam, n_plate) != (4770, 3477, 1792):
            raise RuntimeError("unexpected T3 entity counts")
        if len(np.unique(self.node_ids)) != n_node or len(np.unique(self.beam_ids)) != n_beam or \
                len(np.unique(self.plate_ids)) != n_plate:
            raise RuntimeError("duplicate raw geometry IDs")
        for name, ids in (("node", self.node_ids), ("beam", self.beam_ids), ("plate", self.plate_ids)):
            if _sha_np(ids, "<i8") != paths.TYPE_IDS_SHA[name]:
                raise RuntimeError(f"{name} raw ID order hash mismatch")
        if not torch.isfinite(xyz).all() or tuple(xyz.shape) != (n_node, 3):
            raise RuntimeError("invalid node coordinates")
        if np.any(beam_node_index < 0) or np.any(beam_node_index >= n_node) or \
                np.any(plate_node_index < 0) or np.any(plate_node_index >= n_node):
            raise RuntimeError("geometry membership index out of range")
        if not (np.array_equal(self.node_ids[beam_node_index], beam_node_ids) and
                np.array_equal(self.node_ids[plate_node_index], plate_node_ids)):
            raise RuntimeError("geometry membership IDs differ from node ID mapping")
        self.n_node, self.n_beam, self.n_plate = n_node, n_beam, n_plate
        self.c = normalize_coords(xyz).contiguous()
        if _sha_np(self.c.numpy(), "<f4") != paths.NORMALIZED_COORD_SHA256:
            raise RuntimeError("normalized coordinate hash mismatch")
        anchors = fps_anchors(self.c, paths.NUM_REGIONS)
        A_m, labels = nearest_one_hot(self.c, anchors)
        if _sha_np(labels.numpy(), "<i8") != paths.LABELS_SHA256:
            raise RuntimeError("region label hash mismatch")
        # Verify anchor rows/IDs and normalized anchor values.
        anchor_rows = []
        for k in range(anchors.shape[0]):
            eq = torch.nonzero(torch.all(self.c == anchors[k], dim=1), as_tuple=False)
            if eq.numel() != 1:
                raise RuntimeError("anchor row not uniquely recoverable")
            anchor_rows.append(int(eq[0, 0]))
        if tuple(anchor_rows) != tuple(paths.ANCHOR_ROWS):
            raise RuntimeError(f"anchor rows {anchor_rows} != reference")
        if tuple(int(self.node_ids[r]) for r in anchor_rows) != tuple(paths.ANCHOR_IDS):
            raise RuntimeError("anchor raw IDs != reference")
        self.raw_xyz = xyz.contiguous()
        self.anchors = anchors.contiguous()
        self.A_m = A_m.contiguous()
        # Beam/plate membership assignments (canonical row order) via legacy member_assignment.
        ix_b = torch.from_numpy(beam_node_index)
        ei_b = torch.stack([ix_b.reshape(-1), torch.arange(n_beam).repeat_interleave(2)], dim=0)
        self.A_b, valid_b = member_assignment(self.A_m, ei_b, 0, n_node, 0, n_beam, n_beam)
        if not bool(valid_b.all()):
            raise RuntimeError("beam with no canonical endpoints")
        ix_p = torch.from_numpy(plate_node_index)
        ei_p = torch.stack([ix_p.reshape(-1), torch.arange(n_plate).repeat_interleave(4)], dim=0)
        self.A_p, valid_p = member_assignment(self.A_m, ei_p, 0, n_node, 0, n_plate, n_plate)
        if not bool(valid_p.all()):
            raise RuntimeError("plate with no canonical corners")
        for name, a in (("node", self.A_m), ("beam", self.A_b), ("plate", self.A_p)):
            if _sha_np(a.numpy(), "<f4") != paths.TYPE_MATRIX_SHA[name]:
                raise RuntimeError(f"{name} region matrix hash mismatch")
            masses = [float(x) for x in a.sum(dim=0).tolist()]
            if masses != [float(x) for x in paths.TYPE_MASS[name]]:
                raise RuntimeError(f"{name} region mass mismatch")
            multi = int(((a > 0).sum(dim=1) > 1).sum())
            if multi != int(paths.TYPE_MULTIPLE_REGIONS[name]):
                raise RuntimeError(f"{name} multiple-region entity count mismatch")
        self.beam_node_ids = torch.from_numpy(beam_node_ids).long().contiguous()
        self.plate_node_ids = torch.from_numpy(plate_node_ids).long().contiguous()
        self.link_edge_index = link_edge_index
        if link_edge_index.shape != (2, 2025) or int(link_edge_index.min()) < 0 or \
                int(link_edge_index.max()) >= n_node:
            raise RuntimeError("canonical structural link edges invalid")
        if bool((link_edge_index[0] == link_edge_index[1]).any()):
            raise RuntimeError("canonical structural link self-loop")
        self.link_codes = torch.sort(
            link_edge_index[0] * n_node + link_edge_index[1]).values.contiguous()
        # Lookup table raw ID -> canonical row (-1 missing).
        def lookup(ids):
            size = int(ids.max()) + 1
            tab = torch.full((size,), -1, dtype=torch.long)
            tab[torch.from_numpy(ids)] = torch.arange(len(ids), dtype=torch.long)
            return tab.contiguous()
        self.node_lookup = lookup(self.node_ids)
        self.beam_lookup = lookup(self.beam_ids)
        self.plate_lookup = lookup(self.plate_ids)


def static_geometry():
    global _STATIC
    if _STATIC is None:
        with _LOCK:
            if _STATIC is None:
                old = torch.get_num_threads()
                try:
                    torch.set_num_threads(1)
                    _STATIC = StaticGeometry()
                finally:
                    torch.set_num_threads(old)
    return _STATIC


class DeviceGeometry:
    __slots__ = ("anchors", "A_m", "A_b", "A_p", "c_norm", "raw_xyz", "node_lookup", "beam_lookup",
                 "plate_lookup", "beam_node_ids", "plate_node_ids", "link_codes")

    def __init__(self, st: StaticGeometry, device):
        dev = torch.device(device)
        for name in ("anchors", "A_m", "A_b", "A_p", "c_norm", "raw_xyz", "node_lookup", "beam_lookup",
                     "plate_lookup", "beam_node_ids", "plate_node_ids", "link_codes"):
            src = st.c if name == "c_norm" else getattr(st, name)
            setattr(self, name, src.to(dev))


def device_geometry(device):
    key = str(torch.device(device))
    if key not in _DEVICE_CACHE:
        _DEVICE_CACHE[key] = DeviceGeometry(static_geometry(), device)
    return _DEVICE_CACHE[key]


class GroupSpec:
    __slots__ = ("G", "n", "order", "inv", "device")

    def __init__(self, G, n, order=None, inv=None, device=None):
        self.G = int(G); self.n = int(n); self.order = order; self.inv = inv; self.device = device


def make_group_spec(g, n_expected, G, name="type"):
    g = g.long()
    if g.dim() != 1 or int(g.numel()) != int(G) * int(n_expected):
        raise RuntimeError(f"{name} graph/entity count mismatch ({int(g.numel())} != {G}*{n_expected})")
    if int(G) < 1 or int(g.min()) < 0 or int(g.max()) != int(G) - 1:
        raise RuntimeError(f"{name} graph ids invalid")
    counts = torch.bincount(g, minlength=G)
    if int(counts.numel()) != int(G) or not bool((counts == n_expected).all()):
        raise RuntimeError(f"{name} per-graph entity count mismatch")
    expected = torch.arange(G, device=g.device).repeat_interleave(int(n_expected))
    if bool(torch.equal(g, expected)):
        return GroupSpec(G, n_expected, None, None, g.device)
    order = torch.argsort(g, stable=True)
    if not bool(torch.equal(g[order], expected)):
        raise RuntimeError(f"{name} graph ordering unsupported")
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=g.device)
    return GroupSpec(G, n_expected, order, inv, g.device)


def group_view(x, spec: GroupSpec):
    x = x[spec.order] if spec.order is not None else x
    return x.reshape(spec.G, spec.n, *x.shape[1:])


def ungroup(xg, spec: GroupSpec):
    flat = xg.reshape(spec.G * spec.n, *xg.shape[2:])
    return flat[spec.inv] if spec.inv is not None else flat


class RegionBatch:
    """Per-forward geometry bundle (tensors on device; no cached hidden/q/load)."""
    __slots__ = ("G", "K", "anchors", "A_m", "A_b", "A_p", "g_m", "g_b", "g_p",
                 "spec_m", "spec_b", "spec_p", "beam_i", "beam_j", "c_mesh")

    def __init__(self, G, anchors, A_m, A_b, A_p, g_m, g_b, g_p, spec_m, spec_b, spec_p,
                 beam_i=None, beam_j=None, c_mesh=None):
        self.G = int(G); self.K = int(anchors.shape[0]); self.anchors = anchors
        self.A_m, self.A_b, self.A_p = A_m, A_b, A_p
        self.g_m, self.g_b, self.g_p = g_m, g_b, g_p
        self.spec_m, self.spec_b, self.spec_p = spec_m, spec_b, spec_p
        self.beam_i, self.beam_j = beam_i, beam_j
        self.c_mesh = c_mesh


def make_synthetic_region_batch(anchors, A_m, A_b, A_p, g_m, g_b, g_p, G, c_mesh=None):
    """Helper for independent unit tests (equal-sized graphs per type)."""
    dev = anchors.device
    g_m = g_m.to(dev).long(); g_b = g_b.to(dev).long(); g_p = g_p.to(dev).long()
    nm, nb, np_ = A_m.shape[0], A_b.shape[0], A_p.shape[0]
    if nm % G or nb % G or np_ % G:
        raise ValueError("synthetic region batch requires divisible graph sizes")
    spec_m = make_group_spec(g_m, nm // G, G, "mesh_node")
    spec_b = make_group_spec(g_b, nb // G, G, "beam_element")
    spec_p = make_group_spec(g_p, np_ // G, G, "plate_element")
    return RegionBatch(G, anchors, A_m, A_b, A_p, g_m, g_b, g_p, spec_m, spec_b, spec_p,
                       c_mesh=c_mesh)


def _batch_vec(store, n, device):
    b = getattr(store, "batch", None)
    if b is None:
        return torch.zeros(n, dtype=torch.long, device=device)
    b = b.to(device).long()
    if b.numel() != n:
        raise RuntimeError("graph batch vector length mismatch")
    return b


def _map_ids(raw_ids, lookup, n_expected, G, device, name, spec):
    if raw_ids is None:
        raise RuntimeError(f"missing raw_id for {name}")
    rid = raw_ids.to(device).long()
    if rid.dim() != 1 or rid.numel() != n_expected * G:
        raise RuntimeError(f"wrong {name} raw_id shape")
    if bool((rid < 0).any()) or bool((rid >= lookup.numel()).any()):
        raise RuntimeError(f"{name} raw ID out of geometry range")
    rows = lookup[rid]
    if bool((rows < 0).any()):
        raise RuntimeError(f"{name} raw ID missing from geometry")
    rg = group_view(rows.unsqueeze(1), spec).squeeze(-1)  # (G,n)
    sr = torch.sort(rg, dim=1).values
    exp = torch.arange(n_expected, device=device).unsqueeze(0).expand(G, n_expected)
    if not torch.equal(sr, exp):
        raise RuntimeError(f"{name} raw IDs duplicate/missing in a graph (wrong geometry)")
    return rows


def prepare_batch_regions(batch, device=None, K=paths.NUM_REGIONS):
    if int(K) != paths.NUM_REGIONS:
        raise RuntimeError("round-7 fixed K=8")
    m_store = batch["mesh_node"]; b_store = batch["beam_element"]; p_store = batch["plate_element"]
    if device is None:
        device = m_store.x.device
    dev = torch.device(device)
    dg = device_geometry(dev)
    n_m = int(m_store.x.shape[0]); n_b = int(b_store.x.shape[0]); n_p = int(p_store.x.shape[0])
    g_m = _batch_vec(m_store, n_m, dev)
    g_b = _batch_vec(b_store, n_b, dev)
    g_p = _batch_vec(p_store, n_p, dev)
    if n_m == 0:
        raise RuntimeError("empty mesh graph")
    G = int(g_m.max()) + 1
    if int(g_m.min()) < 0:
        raise RuntimeError("negative mesh graph id")
    if int(g_b.max()) != G - 1 or int(g_p.max()) != G - 1:
        raise RuntimeError("per-type graph counts differ")
    st = static_geometry()
    spec_m = make_group_spec(g_m, st.n_node, G, "mesh_node")
    spec_b = make_group_spec(g_b, st.n_beam, G, "beam_element")
    spec_p = make_group_spec(g_p, st.n_plate, G, "plate_element")
    rows_m = _map_ids(getattr(m_store, "raw_id", None), dg.node_lookup, st.n_node, G, dev, "mesh_node", spec_m)
    rows_b = _map_ids(getattr(b_store, "raw_id", None), dg.beam_lookup, st.n_beam, G, dev, "beam_element", spec_b)
    rows_p = _map_ids(getattr(p_store, "raw_id", None), dg.plate_lookup, st.n_plate, G, dev, "plate_element", spec_p)
    # Coordinate verification (FP32 canonical row order per graph).
    raw_x = getattr(m_store, "raw_x", None)
    if raw_x is None or raw_x.dim() != 2 or raw_x.shape[1] < 3:
        raise RuntimeError("mesh_node.raw_x missing/too small")
    raw3 = raw_x[:, :3].to(device=dev, dtype=torch.float32).contiguous()
    # Canonical-row-order FP32 geometry: raw coordinates must match canonical
    # values by raw ID; normalized coordinates are the frozen canonical FP32
    # values (computed once in canonical row order) mapped safely by raw ID.
    expected_raw = dg.raw_xyz[rows_m]
    if not torch.equal(raw3, expected_raw):
        raise RuntimeError("mesh raw coordinates differ from canonical geometry")
    c_batch = dg.c_norm[rows_m].contiguous()
    # Beam connectivity + ordered I/J roles.
    try:
        beam_i, beam_j = r6graph.beam_endpoints(batch)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"beam membership connectivity invalid: {exc}") from exc
    raw_m_ids = m_store.raw_id.to(dev).long()
    exp_bi = dg.beam_node_ids[rows_b, 0]
    exp_bj = dg.beam_node_ids[rows_b, 1]
    if not (torch.equal(raw_m_ids[beam_i], exp_bi) and torch.equal(raw_m_ids[beam_j], exp_bj)):
        raise RuntimeError("beam membership raw IDs differ from canonical geometry")
    # Plate connectivity (4 roles per plate).
    key_mp = ("mesh_node", "belongs_to_plate", "plate_element")
    try:
        mp_ei = batch[key_mp].edge_index
        role_attr = batch[key_mp].edge_attr
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"plate membership missing: {exc}") from exc
    if role_attr is None:
        raise RuntimeError("plate membership role attr missing")
    role_flat = role_attr.reshape(-1).to(dev).long()
    if int(mp_ei.shape[1]) != 4 * n_p or int(role_flat.numel()) != int(mp_ei.shape[1]):
        raise RuntimeError("plate membership edge/role count mismatch")
    if bool(((role_flat < 0) | (role_flat > 3)).any()):
        raise RuntimeError("plate membership role out of range")
    enc = mp_ei[1].to(dev) * 4 + role_flat
    order = torch.argsort(enc)
    exp_enc = torch.arange(4 * n_p, device=dev)
    if not torch.equal(enc[order], exp_enc):
        raise RuntimeError("plate membership role completeness invalid")
    src_sorted = mp_ei[0].to(dev)[order]
    actual_plate_nodes = raw_m_ids[src_sorted].reshape(n_p, 4)
    expected_plate_nodes = dg.plate_node_ids[rows_p]
    if not torch.equal(actual_plate_nodes, expected_plate_nodes):
        raise RuntimeError("plate membership raw IDs differ from canonical geometry")
    # Structural link connectivity exact canonical directed multiset per graph.
    key_sl = ("mesh_node", "structural_link", "mesh_node")
    try:
        sl_ei = batch[key_sl].edge_index
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"structural links missing: {exc}") from exc
    if int(sl_ei.shape[1]) != int(st.link_codes.numel()) * G:
        raise RuntimeError("structural link count differs from canonical geometry")
    row_of_mesh_batch = rows_m[sl_ei[0].to(dev)]
    row_of_mesh_dst = rows_m[sl_ei[1].to(dev)]
    codes = torch.sort(row_of_mesh_batch * st.n_node + row_of_mesh_dst).values
    exp_codes = torch.sort(st.link_codes.to(dev).repeat(G)).values
    if not torch.equal(codes, exp_codes):
        raise RuntimeError("structural links differ from canonical geometry")
    A_m = dg.A_m[rows_m].contiguous()
    A_b = dg.A_b[rows_b].contiguous()
    A_p = dg.A_p[rows_p].contiguous()
    return RegionBatch(G, dg.anchors, A_m, A_b, A_p, g_m, g_b, g_p, spec_m, spec_b, spec_p,
                       beam_i, beam_j, c_mesh=c_batch)


def weighted_region_mean(h, A, spec: GroupSpec, mask_zero=True):
    """Per-graph region weighted mean: sum_i A[i,k] h[i] / sum_i A[i,k].

    The denominator is the true positive weight (may be <1 for fractional
    memberships); zero-mass regions are masked out.
    """
    hg = group_view(h, spec)  # (G,n,H)
    Ag = group_view(A, spec)  # (G,n,K)
    num = torch.bmm(Ag.transpose(1, 2), hg)  # (G,K,H)
    den = Ag.sum(dim=1)                      # (G,K)
    valid = den > 0
    den_safe = torch.where(valid, den, torch.ones_like(den))
    tok = num / den_safe.unsqueeze(2)
    if mask_zero:
        tok = tok * valid.unsqueeze(2)
    return tok, valid
