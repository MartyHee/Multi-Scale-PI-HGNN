"""Load/design-summary-conditioned regional context variants on HGT.

Four-way controlled design requested on 2026-11-29:

  * ``global_pool`` (V1): one type-balanced pool per graph, conditioned by the
    load/design summary descriptor, broadcast to all entity types.
  * ``region_uniform`` (V2): K input-defined structural regions; region tokens
    are conditioned by the same summary descriptor; one mean context is
    broadcast to all entities.
  * ``region_entity`` (V3): same region tokens as V2, but every entity queries
    the region tokens with its own hidden state.

The direct-beam control is implemented separately in
``hgt_global_beam.py`` and is not part of this class.

Important boundary
------------------
Region membership uses **raw node coordinates only** (centred by the per-graph
coordinate mean and divided by one scalar length = the largest bounding-box
extent).  The summary descriptor uses encoded input features only.  No response,
target statistic, validation/test label or response-derived clustering is used.

The summary descriptor is a graph-level *load/design summary*, not a complete
spatial field.  It is intentionally named ``q`` / summary descriptor, not
"field".
"""
from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter

from .hgt_baseline import HGTBaseline, EDGE_TYPES


def derive_context_init_seed(seed: int) -> int:
    """Stable seed stream for the regional context modules."""
    value = (int(seed) * 1000003 + 193) % (2 ** 31 - 1)
    return value if value else 1


def derive_load_init_seed(seed: int) -> int:
    """Stable private seed stream for the optional load-token branch."""
    value = (int(seed) * 1000003 + 7919) % (2 ** 31 - 1)
    return value if value else 1


def derive_membership_permutation(n: int, seed: int) -> torch.Tensor:
    """Fixed CPU permutation for the random-membership ablation.

    Uses a private Generator so the global/training RNG streams are untouched.
    The permutation depends only on (n, seed); for T3 n=4770 is fixed across
    designs/loads, so every graph uses the same frozen node-index partition.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return torch.randperm(int(n), generator=gen)


def membership_perm_sha256(n: int, seed: int) -> str:
    perm = derive_membership_permutation(n, seed)
    return hashlib.sha256(perm.numpy().tobytes()).hexdigest()


class RegionalContext(nn.Module):
    """Regional/global context builder and gated-residual fusion.

    V2 and V3 share token construction, value projection and fusion.  V3 only
    adds query/key projections and replaces mean pooling with single-head
    cross-attention.  V1 shares the summary/FiLM/fusion modules but has no
    anchor, value or output projection.
    """

    VARIANTS = ("global_pool", "region_uniform", "region_entity")
    Q_MODES = ("normal", "constant")
    MEMBERSHIP_MODES = ("fps", "random")

    def __init__(
        self,
        hidden_dim,
        mesh_feat_dim,
        beam_feat_dim,
        plate_feat_dim,
        variant: str = "region_entity",
        num_regions: int = 8,
        q_mode: str = "normal",
        membership_mode: str = "fps",
        membership_seed: int = 20261130,
        load_mode: str = "off",
        load_init_seed: Optional[int] = None,
        load_injection_target: str = "all",
    ):
        super().__init__()
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; options {self.VARIANTS}")
        if q_mode not in self.Q_MODES:
            raise ValueError(f"unknown q_mode {q_mode!r}; options {self.Q_MODES}")
        if membership_mode not in self.MEMBERSHIP_MODES:
            raise ValueError(
                f"unknown membership_mode {membership_mode!r}; options {self.MEMBERSHIP_MODES}")
        if int(mesh_feat_dim) < 15:
            raise ValueError("mesh_feat_dim must be at least 15 for load/support summary")
        self.hidden_dim = int(hidden_dim)
        self.variant = str(variant)
        self.num_regions = int(num_regions)
        self.q_mode = str(q_mode)
        self.membership_mode = str(membership_mode)
        self.membership_seed = int(membership_seed)
        self.load_mode = str(load_mode)
        if self.load_mode not in ("off", "region", "global"):
            raise ValueError(f"unknown load_mode {self.load_mode!r}; options off/region/global")
        self.load_injection_target = str(load_injection_target)
        if self.load_injection_target not in ("all", "mesh"):
            raise ValueError(
                f"unknown load_injection_target {self.load_injection_target!r}; options all/mesh")
        if self.load_mode == "off" and self.load_injection_target != "all":
            raise ValueError("load_mode=off requires load_injection_target='all'")
        self.load_init_seed = None if load_init_seed is None else int(load_init_seed)
        if self.load_mode != "off" and self.load_init_seed is None:
            raise ValueError("load_mode != off requires load_init_seed")
        self._membership_perm_cache = {}
        if self.num_regions < 2:
            raise ValueError("num_regions must be >= 2")
        self.descriptor_dim = 12 + 6 + int(beam_feat_dim) + int(plate_feat_dim)

        # Common modules are built first in a fixed order so V1/V2/V3 receive
        # identical initialisation for the modules they share.
        self.q_mlp = nn.Sequential(
            nn.Linear(self.descriptor_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
        self.film_beta = nn.Linear(hidden_dim, hidden_dim)
        self.fuse_out = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.gate.bias.data.fill_(-2.0)

        # V2/V3 shared token/value modules.
        if self.variant != "global_pool":
            self.anchor_mlp = nn.Sequential(
                nn.Linear(3, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.value_proj = nn.Linear(hidden_dim, hidden_dim)
            self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # V3-only query/key; value/output/fusion remain shared with V2.
        if self.variant == "region_entity":
            self.query_proj = nn.Linear(hidden_dim, hidden_dim)
            self.key_proj = nn.Linear(hidden_dim, hidden_dim)

        # Optional explicit load-token branch (stage 2).  Built last under a
        # private RNG fork so all original V3 parameters keep their historical
        # initialization and state_dict keys when load_mode == "off".
        if self.load_mode != "off":
            if self.variant != "region_entity":
                raise ValueError("load_mode requires variant='region_entity' (V3)")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.load_init_seed)
                self.load_mlp = nn.Sequential(
                    nn.Linear(15, hidden_dim), nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                self.load_proj = nn.Linear(hidden_dim, hidden_dim)
            self.alpha = nn.Parameter(torch.zeros(1))
            self.last_load_stats = None
        # Lightweight, detached diagnostics for the load branch.  Disabled by
        # default; the training engine starts/consumes them per epoch/split.
        self.collect_load_diagnostics = False
        self._load_diag = None

    # ------------------------------------------------------------------
    # Input-only summary descriptor
    # ------------------------------------------------------------------
    @staticmethod
    def _mean(x: torch.Tensor, batch_vec: torch.Tensor, n_graphs: int) -> torch.Tensor:
        return scatter(x, batch_vec, dim=0, dim_size=n_graphs, reduce="mean")

    def summary_descriptor(self, batch) -> torch.Tensor:
        """45-dim (v2) graph-level load/design summary; input features only."""
        x_m = batch["mesh_node"].x
        x_b = batch["beam_element"].x
        x_p = batch["plate_element"].x
        g_m = batch["mesh_node"].batch
        g_b = batch["beam_element"].batch
        g_p = batch["plate_element"].batch
        B = int(batch["mesh_node"].ptr.numel()) - 1
        load = x_m[:, 3:9]
        support = x_m[:, 9:15]
        desc = torch.cat([
            self._mean(load, g_m, B),
            self._mean(load.abs(), g_m, B),
            self._mean(support, g_m, B),
            self._mean(x_b, g_b, B),
            self._mean(x_p, g_p, B),
        ], dim=1)
        if desc.shape[1] != self.descriptor_dim:
            raise RuntimeError(
                f"summary descriptor dim {desc.shape[1]} != {self.descriptor_dim}")
        if self.q_mode == "constant":
            # Ablation A: replace the 45-d descriptor by an all-zero constant
            # before q_mlp.  q_mlp/FiLM/anchor and all other parameters remain.
            desc = torch.zeros_like(desc)
        return self.q_mlp(desc)

    # ------------------------------------------------------------------
    # Deterministic input-only region construction
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_coords(c: torch.Tensor) -> torch.Tensor:
        """Centre raw coordinates and divide by one scalar length scale.

        ``scale`` is the largest bounding-box extent over x/y/z.  This avoids
        per-axis z-score anisotropy and keeps one length unit for all axes.
        """
        centred = c - c.mean(dim=0, keepdim=True)
        extent = centred.max(dim=0).values - centred.min(dim=0).values
        scale = extent.max().clamp(min=1e-12)
        return centred / scale

    @staticmethod
    def _fps_anchors(c: torch.Tensor, k: int) -> torch.Tensor:
        """Deterministic farthest-point anchors; ties choose lowest node index."""
        n = c.shape[0]
        if n < k:
            raise ValueError(f"cannot choose {k} anchors from {n} mesh nodes")
        d0 = c.norm(dim=1)
        first = torch.nonzero(d0 == d0.min(), as_tuple=False)[0, 0]
        anchors = [c[first]]
        for _ in range(1, k):
            d = torch.cdist(c, torch.stack(anchors, dim=0), p=2)
            min_d = d.min(dim=1).values
            idx = torch.nonzero(min_d == min_d.max(), as_tuple=False)[0, 0]
            anchors.append(c[idx])
        return torch.stack(anchors, dim=0)

    @staticmethod
    def _nearest_one_hot(c: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Nearest-anchor one-hot; ties choose lowest anchor index."""
        d = torch.cdist(c, anchors, p=2)
        min_d = d.min(dim=1).values
        nearest = (d == min_d[:, None]).float().argmax(dim=1)
        return F.one_hot(nearest, num_classes=anchors.shape[0]).to(dtype=c.dtype)

    @staticmethod
    def _member_assignment(
        a_mesh: torch.Tensor,
        edge_index: torch.Tensor,
        src_start: int, src_end: int,
        dst_start: int, dst_end: int,
        n_dst: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Average mesh-node assignments over a member's endpoint nodes."""
        mask = ((edge_index[0] >= src_start) & (edge_index[0] < src_end)
                & (edge_index[1] >= dst_start) & (edge_index[1] < dst_end))
        src = edge_index[0][mask] - src_start
        dst = edge_index[1][mask] - dst_start
        out = torch.zeros(n_dst, a_mesh.shape[1], dtype=a_mesh.dtype, device=a_mesh.device)
        count = torch.zeros(n_dst, dtype=a_mesh.dtype, device=a_mesh.device)
        if src.numel():
            out.index_add_(0, dst, a_mesh[src])
            count.index_add_(0, dst, torch.ones_like(dst, dtype=a_mesh.dtype))
        # The denominator is a fractional membership weight (0.5 per beam
        # endpoint, 0.25 per plate node), not an entity count.  Use the true
        # positive denominator; zero rows stay zero and are masked.
        valid = count > 0
        denom = torch.where(valid, count, torch.ones_like(count))
        out = out / denom.unsqueeze(1)
        out = out * valid.unsqueeze(1)
        return out, valid

    @staticmethod
    def _pool_load_tokens(l: torch.Tensor, a_m: torch.Tensor, mode: str) -> torch.Tensor:
        """Pool per-node load tokens to K region tokens.

        region: weighted mean over the FPS membership rows (true positive
        denominator; empty regions stay zero).  global: one full-node mean,
        broadcast to K rows -- not a mean of region means.
        """
        if mode == "global":
            return l.mean(dim=0, keepdim=True).expand(a_m.shape[1], -1)
        count = a_m.sum(dim=0)
        token = a_m.transpose(0, 1) @ l
        valid = count > 0
        denom = torch.where(valid, count, torch.ones_like(count))
        token = token / denom.unsqueeze(1)
        return token * valid.unsqueeze(1)

    def build_load_tokens(self, batch, regions) -> Optional[torch.Tensor]:
        """Per-graph [K,H] projected load context, computed once per forward."""
        if self.load_mode == "off":
            return None
        if not hasattr(batch["mesh_node"], "raw_x"):
            raise RuntimeError("load branch requires mesh_node.raw_x")
        x_m = batch["mesh_node"].x
        raw = batch["mesh_node"].raw_x[:, :3].to(dtype=x_m.dtype, device=x_m.device)
        f = x_m[:, 3:9]
        m_ptr = batch["mesh_node"].ptr
        p = torch.empty_like(raw)
        for b in range(int(m_ptr.numel()) - 1):
            m0, m1 = int(m_ptr[b]), int(m_ptr[b + 1])
            p[m0:m1] = self._normalize_coords(raw[m0:m1])
        inp = torch.cat([f, f.abs(), p], dim=1)
        if inp.shape[1] != 15:
            raise RuntimeError(f"load encoder input dim {inp.shape[1]} != 15")
        l = self.load_mlp(inp)
        outs = []
        for b, region in enumerate(regions):
            m0, m1 = int(m_ptr[b]), int(m_ptr[b + 1])
            outs.append(self.load_proj(
                self._pool_load_tokens(l[m0:m1], region["A_m"], self.load_mode)))
        return torch.stack(outs, dim=0)

    # ------------------------------------------------------------------
    # Lightweight load-branch diagnostics (no activation storage)
    # ------------------------------------------------------------------
    def start_load_diagnostics(self) -> bool:
        if self.load_mode == "off":
            return False
        self._load_diag = {"n_forwards": 0, "layers": {}}
        self.collect_load_diagnostics = True
        return True

    def note_load_forward(self) -> None:
        if self.collect_load_diagnostics and self._load_diag is not None:
            self._load_diag["n_forwards"] += 1

    def _diag_layer(self, layer_idx: int):
        if self._load_diag is None:
            return None
        return self._load_diag["layers"].setdefault(int(layer_idx), {
            "n_graphs": 0, "n_tokens": 0,
            "alpha_sum": 0.0, "supp_norm_sum": 0.0, "base_norm_sum": 0.0,
            "supp_rel_sum": 0.0, "base_near_zero": 0,
            "rel_context_sum": {"m": 0.0, "b": 0.0, "p": 0.0},
            "rel_context_n": {"m": 0, "b": 0, "p": 0},
            "actual_context_sum": {"m": 0.0, "b": 0.0, "p": 0.0},
            "actual_context_n": {"m": 0, "b": 0, "p": 0},
        })

    def _diag_add_layer(self, layer_idx: int, alpha: torch.Tensor,
                        supp: torch.Tensor, base: torch.Tensor) -> None:
        acc = self._diag_layer(layer_idx)
        if acc is None:
            return
        supp_norm = supp.detach().norm(dim=1)
        base_norm = base.detach().norm(dim=1)
        n = int(supp_norm.numel())
        if n == 0:
            return
        acc["n_graphs"] += 1
        acc["n_tokens"] += n
        acc["alpha_sum"] += float(alpha.detach())
        acc["supp_norm_sum"] += float(supp_norm.sum())
        acc["base_norm_sum"] += float(base_norm.sum())
        acc["supp_rel_sum"] += float((supp_norm / base_norm.clamp_min(1e-12)).sum())
        acc["base_near_zero"] += int((base_norm < 1e-6).sum())

    def _diag_add_context_change(self, layer_idx: int, key: str,
                                 rel: float, actual_rel: float) -> None:
        acc = self._diag_layer(layer_idx)
        if acc is None:
            return
        acc["rel_context_sum"][key] += float(rel)
        acc["rel_context_n"][key] += 1
        acc["actual_context_sum"][key] += float(actual_rel)
        acc["actual_context_n"][key] += 1

    def consume_load_diagnostics(self) -> Optional[Dict]:
        self.collect_load_diagnostics = False
        diag = self._load_diag
        self._load_diag = None
        if diag is None:
            return None
        layers = []
        for idx in sorted(diag["layers"]):
            acc = diag["layers"][idx]
            n_graphs, n_tokens = acc["n_graphs"], acc["n_tokens"]
            if n_graphs == 0 or n_tokens == 0:
                continue
            rel_context, actual_context = {}, {}
            for key, name in (("m", "mesh"), ("b", "beam"), ("p", "plate")):
                cnt = acc["rel_context_n"][key]
                rel_context[name] = (acc["rel_context_sum"][key] / cnt) if cnt else None
                acnt = acc["actual_context_n"][key]
                actual_context[name] = (acc["actual_context_sum"][key] / acnt) if acnt else None
            layers.append({
                "layer": int(idx),
                "n_graphs": n_graphs,
                "n_tokens": n_tokens,
                "alpha": acc["alpha_sum"] / n_graphs,
                "mean_supp_norm": acc["supp_norm_sum"] / n_tokens,
                "mean_base_norm": acc["base_norm_sum"] / n_tokens,
                "mean_supp_relative_norm": acc["supp_rel_sum"] / n_tokens,
                "base_near_zero_tokens": acc["base_near_zero"],
                "base_near_zero_fraction": acc["base_near_zero"] / n_tokens,
                "mean_direct_context_relative_change": rel_context,
                "mean_actual_direct_context_relative_change": actual_context,
            })
        return {"n_forwards": diag["n_forwards"], "layers": layers}

    def _membership_perm(self, n: int, device: torch.device) -> torch.Tensor:
        if n not in self._membership_perm_cache:
            self._membership_perm_cache[n] = derive_membership_permutation(
                n, self.membership_seed)
        return self._membership_perm_cache[n].to(device)

    def membership_perm_sha256(self, n: int) -> Optional[str]:
        if self.membership_mode != "random":
            return None
        return membership_perm_sha256(n, self.membership_seed)

    def build_regions(self, batch) -> Optional[List[Dict[str, torch.Tensor]]]:
        """Per-graph input-only region memberships; None for V1."""
        if self.variant == "global_pool":
            return None
        if not hasattr(batch["mesh_node"], "raw_x"):
            raise RuntimeError("regional variants require mesh_node.raw_x (raw coordinates)")
        m_ptr = batch["mesh_node"].ptr
        b_ptr = batch["beam_element"].ptr
        p_ptr = batch["plate_element"].ptr
        B = int(m_ptr.numel()) - 1
        raw = batch["mesh_node"].raw_x[:, :3].to(
            dtype=batch["mesh_node"].x.dtype, device=batch["mesh_node"].x.device)
        ei_b = batch[("mesh_node", "belongs_to_beam", "beam_element")].edge_index
        ei_p = batch[("mesh_node", "belongs_to_plate", "plate_element")].edge_index
        regions: List[Dict[str, torch.Tensor]] = []
        for b in range(B):
            m0, m1 = int(m_ptr[b]), int(m_ptr[b + 1])
            b0, b1 = int(b_ptr[b]), int(b_ptr[b + 1])
            p0, p1 = int(p_ptr[b]), int(p_ptr[b + 1])
            c = self._normalize_coords(raw[m0:m1])
            anchors = self._fps_anchors(c, self.num_regions)
            a_m = self._nearest_one_hot(c, anchors)
            if self.membership_mode == "random":
                # Ablation B: fixed permutation of the membership rows relative
                # to mesh-node indices.  Region sizes are preserved exactly;
                # anchors are unchanged; beam/plate assignments are rebuilt
                # below from the shuffled mesh membership.
                n = int(m1 - m0)
                a_m = a_m[self._membership_perm(n, a_m.device)]
            a_b, valid_b = self._member_assignment(
                a_m, ei_b, m0, m1, b0, b1, b1 - b0)
            a_p, valid_p = self._member_assignment(
                a_m, ei_p, m0, m1, p0, p1, p1 - p0)
            regions.append({
                "anchors": anchors,
                "A_m": a_m,
                "A_b": a_b,
                "A_p": a_p,
                "valid_b": valid_b,
                "valid_p": valid_p,
            })
        return regions

    # ------------------------------------------------------------------
    # Region tokens and conditioning
    # ------------------------------------------------------------------
    @staticmethod
    def combine_region_tokens(
        h_m: torch.Tensor, h_b: torch.Tensor, h_p: torch.Tensor,
        region: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Type-balanced region tokens; empty type-regions are masked out."""
        k = region["A_m"].shape[1]
        tokens = []
        masks = []
        for h, key in ((h_m, "A_m"), (h_b, "A_b"), (h_p, "A_p")):
            a = region[key]
            count = a.sum(dim=0)
            token = a.transpose(0, 1) @ h
            # count is a fractional membership weight, not an entity count.
            # Divide by the true positive weight; a zero region stays zero.
            valid = count > 0
            denom = torch.where(valid, count, torch.ones_like(count))
            token = token / denom.unsqueeze(1)
            token = token * valid.unsqueeze(1)
            tokens.append(token)
            masks.append(valid.unsqueeze(1))
        mask = torch.cat(masks, dim=1).to(dtype=h_m.dtype)  # K x 3
        stacked = torch.stack(tokens, dim=1)                # K x 3 x H
        return (stacked * mask.unsqueeze(2)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def _film(self, r: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        gamma = 1.0 + torch.tanh(self.film_gamma(q))
        beta = self.film_beta(q)
        return gamma * r + beta

    def _type_mean(self, h: torch.Tensor, batch_vec: torch.Tensor,
                   n_graphs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-graph type mean with a presence mask (empty type is not NaN)."""
        count = scatter(torch.ones(batch_vec.numel(), dtype=h.dtype, device=h.device),
                        batch_vec, dim=0, dim_size=n_graphs, reduce="sum")
        total = scatter(h, batch_vec, dim=0, dim_size=n_graphs, reduce="sum")
        valid = count > 0
        denom = torch.where(valid, count, torch.ones_like(count))
        mean = total / denom.unsqueeze(1)
        mean = mean * valid.unsqueeze(1)
        return mean, valid

    def _uniform_context(
        self, q: torch.Tensor, regions: List[Dict[str, torch.Tensor]],
        h_m: torch.Tensor, h_b: torch.Tensor, h_p: torch.Tensor,
        m_ptr: torch.Tensor, b_ptr: torch.Tensor, p_ptr: torch.Tensor,
    ) -> torch.Tensor:
        out = []
        for b, region in enumerate(regions):
            r = self.combine_region_tokens(
                h_m[int(m_ptr[b]):int(m_ptr[b + 1])],
                h_b[int(b_ptr[b]):int(b_ptr[b + 1])],
                h_p[int(p_ptr[b]):int(p_ptr[b + 1])],
                region,
            )
            qk = q[b:b + 1] + self.anchor_mlp(region["anchors"])
            rp = self._film(r, qk)
            v = self.value_proj(rp)
            out.append(self.out_proj(v.mean(dim=0)))
        return torch.stack(out, dim=0)

    def _attend(self, qq: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                scale: float) -> torch.Tensor:
        scores = (qq @ k.transpose(0, 1)) / scale
        attn = F.softmax(scores, dim=1)
        return self.out_proj(attn @ v)

    def _entity_context(
        self, q: torch.Tensor, regions: List[Dict[str, torch.Tensor]],
        h_m: torch.Tensor, h_b: torch.Tensor, h_p: torch.Tensor,
        m_ptr: torch.Tensor, b_ptr: torch.Tensor, p_ptr: torch.Tensor,
        load_ctx: Optional[torch.Tensor] = None, layer_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        outs = {k: [] for k in ("m", "b", "p")}
        scale = math.sqrt(self.hidden_dim)
        rel_norms = []
        for b, region in enumerate(regions):
            r = self.combine_region_tokens(
                h_m[int(m_ptr[b]):int(m_ptr[b + 1])],
                h_b[int(b_ptr[b]):int(b_ptr[b + 1])],
                h_p[int(p_ptr[b]):int(p_ptr[b + 1])],
                region,
            )
            qk = q[b:b + 1] + self.anchor_mlp(region["anchors"])
            rp_base = self._film(r, qk)
            supp = None
            k_base = v_base = None
            if load_ctx is None:
                rp_supp = rp_base
                k_supp = self.key_proj(rp_base)
                v_supp = self.value_proj(rp_base)
            else:
                supp = self.alpha * load_ctx[b]
                rp_supp = rp_base + supp
                rel_norms.append(float(supp.norm() / rp_supp.norm().clamp_min(1e-12)))
                k_supp = self.key_proj(rp_supp)
                v_supp = self.value_proj(rp_supp)
                need_base = (self.load_injection_target == "mesh"
                             or self.collect_load_diagnostics)
                if need_base:
                    k_base = self.key_proj(rp_base)
                    v_base = self.value_proj(rp_base)
            for key, h, ptr in (("m", h_m, m_ptr), ("b", h_b, b_ptr),
                                ("p", h_p, p_ptr)):
                hb = h[int(ptr[b]):int(ptr[b + 1])]
                qq = self.query_proj(hb)
                if load_ctx is None:
                    c = self._attend(qq, k_supp, v_supp, scale)
                else:
                    use_supp = (key == "m" or self.load_injection_target == "all")
                    if use_supp:
                        c = self._attend(qq, k_supp, v_supp, scale)
                    else:
                        c = self._attend(qq, k_base, v_base, scale)
                    if self.collect_load_diagnostics:
                        with torch.no_grad():
                            c_alt = (self._attend(qq.detach(), k_base.detach(),
                                                  v_base.detach(), scale)
                                     if use_supp else
                                     self._attend(qq.detach(), k_supp.detach(),
                                                  v_supp.detach(), scale))
                        cd = c.detach()
                        rel = float((c_alt - cd).norm() / cd.norm().clamp_min(1e-12))
                        actual_rel = rel if use_supp else 0.0
                        self._diag_add_context_change(layer_idx, key, rel, actual_rel)
                outs[key].append(c)
            if (load_ctx is not None and self.collect_load_diagnostics
                    and supp is not None and k_base is not None):
                self._diag_add_layer(layer_idx, self.alpha, supp, rp_base)
        if load_ctx is not None:
            self.last_load_stats = {
                "alpha": float(self.alpha.detach()),
                "mean_supplement_relative_norm": float(sum(rel_norms) / max(len(rel_norms), 1)),
                "load_injection_target": self.load_injection_target,
            }
        return (torch.cat(outs["m"], dim=0),
                torch.cat(outs["b"], dim=0),
                torch.cat(outs["p"], dim=0))

    def forward_step(
        self, x_dict: Dict[str, torch.Tensor], batch, q: torch.Tensor,
        regions: Optional[List[Dict[str, torch.Tensor]]],
        load_ctx: Optional[torch.Tensor] = None, layer_idx: int = 0,
    ) -> Dict[str, torch.Tensor]:
        h_m = x_dict["mesh_node"]
        h_b = x_dict["beam_element"]
        h_p = x_dict["plate_element"]
        m_ptr = batch["mesh_node"].ptr
        b_ptr = batch["beam_element"].ptr
        p_ptr = batch["plate_element"].ptr
        B = int(m_ptr.numel()) - 1

        if self.variant == "global_pool":
            means = []
            masks = []
            for h, key in ((h_m, "mesh_node"), (h_b, "beam_element"),
                           (h_p, "plate_element")):
                m, valid = self._type_mean(h, batch[key].batch, B)
                means.append(m)
                masks.append(valid)
            mask = torch.stack(masks, dim=1).to(dtype=h_m.dtype)  # B x 3
            r = (torch.stack(means, dim=1) * mask.unsqueeze(2)).sum(dim=1)
            r = r / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            c = self._film(r, q)  # B x H
            return {
                "mesh_node": self._fuse(h_m, c[batch["mesh_node"].batch]),
                "beam_element": self._fuse(h_b, c[batch["beam_element"].batch]),
                "plate_element": self._fuse(h_p, c[batch["plate_element"].batch]),
            }

        if regions is None:
            raise RuntimeError("regional variant requires regions")
        if self.variant == "region_uniform":
            c = self._uniform_context(q, regions, h_m, h_b, h_p, m_ptr, b_ptr, p_ptr)
            return {
                "mesh_node": self._fuse(h_m, c[batch["mesh_node"].batch]),
                "beam_element": self._fuse(h_b, c[batch["beam_element"].batch]),
                "plate_element": self._fuse(h_p, c[batch["plate_element"].batch]),
            }

        c_m, c_b, c_p = self._entity_context(q, regions, h_m, h_b, h_p,
                                             m_ptr, b_ptr, p_ptr, load_ctx=load_ctx,
                                             layer_idx=layer_idx)
        return {
            "mesh_node": self._fuse(h_m, c_m),
            "beam_element": self._fuse(h_b, c_b),
            "plate_element": self._fuse(h_p, c_p),
        }

    def _fuse(self, h: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(torch.cat([h, c], dim=-1)))
        return h + gate * self.fuse_out(c)


class HGTRegionalBaseline(HGTBaseline):
    """HGT backbone + input-only regional/global context variants."""

    def __init__(self, *args, variant: str = "region_entity",
                 num_regions: int = 8, context_init_seed: Optional[int] = None,
                 q_mode: str = "normal", membership_mode: str = "fps",
                 membership_seed: int = 20261130, load_mode: str = "off",
                 load_init_seed: Optional[int] = None,
                 load_injection_target: str = "all", **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = str(variant)
        self.num_regions = int(num_regions)
        self.q_mode = str(q_mode)
        self.membership_mode = str(membership_mode)
        self.membership_seed = int(membership_seed)
        self.load_mode = str(load_mode)
        if self.load_mode not in ("off", "region", "global"):
            raise ValueError(f"unknown load_mode {self.load_mode!r}")
        self.load_injection_target = str(load_injection_target)
        if self.load_injection_target not in ("all", "mesh"):
            raise ValueError(f"unknown load_injection_target {self.load_injection_target!r}")
        if self.load_mode == "off" and self.load_injection_target != "all":
            raise ValueError("load_mode=off requires load_injection_target='all'")
        if self.load_mode == "off":
            self.load_init_seed = None
        elif load_init_seed is not None:
            self.load_init_seed = int(load_init_seed)
        elif self.init_seed is not None:
            self.load_init_seed = derive_load_init_seed(self.init_seed)
        else:
            raise ValueError("load_mode != off requires load_init_seed or init_seed")
        self.context_init_seed = (
            None if self.init_seed is None else
            int(context_init_seed if context_init_seed is not None
                else derive_context_init_seed(self.init_seed))
        )
        ctx_kwargs = dict(
            hidden_dim=self.hidden_dim,
            mesh_feat_dim=self.mesh_encoder.in_features,
            beam_feat_dim=self.beam_encoder.in_features,
            plate_feat_dim=self.plate_encoder.in_features,
            variant=self.variant,
            num_regions=self.num_regions,
            q_mode=self.q_mode,
            membership_mode=self.membership_mode,
            membership_seed=self.membership_seed,
            load_mode=self.load_mode,
            load_init_seed=self.load_init_seed,
            load_injection_target=self.load_injection_target,
        )
        if self.context_init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.context_init_seed)
                self.context = RegionalContext(**ctx_kwargs)
        else:
            self.context = RegionalContext(**ctx_kwargs)

    def start_load_diagnostics(self) -> bool:
        return self.context.start_load_diagnostics()

    def consume_load_diagnostics(self):
        return self.context.consume_load_diagnostics()

    def forward(self, batch):
        x_dict = {
            "mesh_node": self.mesh_encoder(batch["mesh_node"].x),
            "beam_element": self.beam_encoder(batch["beam_element"].x),
            "plate_element": self.plate_encoder(batch["plate_element"].x),
        }
        edge_index_dict = {}
        for et in EDGE_TYPES:
            edge_index_dict[et] = batch[et].edge_index

        q = self.context.summary_descriptor(batch)
        regions = self.context.build_regions(batch)
        load_ctx = self.context.build_load_tokens(batch, regions)
        self.context.note_load_forward()

        for layer_idx, conv in enumerate(self.convs):
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: self._activation(v) for k, v in x_dict.items()}
            x_dict = {k: F.dropout(v, p=self.dropout, training=self.training)
                      for k, v in x_dict.items()}
            if self.use_layer_norm:
                x_dict = {k: self.layer_norms[k](v) for k, v in x_dict.items()}
            x_dict = self.context.forward_step(x_dict, batch, q, regions,
                                               load_ctx=load_ctx, layer_idx=layer_idx)

        return (self.disp_decoder(x_dict["mesh_node"]),
                self.force_decoder(x_dict["beam_element"]))
