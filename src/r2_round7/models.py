"""Round-7 T3 R2 regional baselines: V3 and region-all.

Shared R6 HGT backbone (six relations, 3 node types, ordered beam I/J readout)
plus legacy RegionalContext V3 (region_entity, K=8 FPS regions) and, only for
region-all, the explicit regional load-context branch injected into the K/V
region representations before cross-attention for all three entity types.
Construction isolates the CPU default generator (fork_rng(devices=[])) so
CUDA RNG state and paired dropout streams are preserved.
"""
from __future__ import annotations
import hashlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.utils import scatter
from src.r2_round6 import models as r6models
from src.r2_round6 import graph as r6graph
from src.r2_round6 import paths as r6paths
from . import geometry as geom_mod
from . import paths


def derive_context_init_seed(seed: int) -> int:
    value = (int(seed) * 1000003 + paths.CONTEXT_SEED_OFFSET) % (2 ** 31 - 1)
    return value if value else 1


def derive_load_init_seed(seed: int) -> int:
    value = (int(seed) * 1000003 + paths.LOAD_SEED_OFFSET) % (2 ** 31 - 1)
    return value if value else 1


def _seed_cpu_default_generator(seed: int) -> None:
    """Seed only the CPU default generator inside a CPU-only fork."""
    torch.random.default_generator.manual_seed(int(seed))


class RegionalContextR7(nn.Module):
    """Legacy RegionalContext V3 (region_entity) adapted to R2 batching.

    Parameter names, shapes, construction order and initialisation streams are
    identical to the reference legacy module (``context`` / ``context_with_load``
    hashes); the optional load branch is built under its own CPU-only fork and
    has a single shared zero-initialised scalar ``alpha``.
    """

    def __init__(self, hidden_dim, mesh_feat_dim=15, beam_feat_dim=18, plate_feat_dim=9,
                 variant="region_entity", num_regions=8, q_mode="normal",
                 membership_mode="fps", load_mode="off", load_init_seed=None,
                 load_injection_target="all"):
        super().__init__()
        if variant != paths.VARIANT:
            raise ValueError(f"round-7 fixed variant must be {paths.VARIANT!r}")
        if q_mode != paths.Q_MODE or membership_mode != paths.MEMBERSHIP_MODE:
            raise ValueError("round-7 fixed q_mode/membership_mode changed")
        if load_mode not in ("off", "region"):
            raise ValueError(f"unsupported round-7 load_mode {load_mode!r}")
        if load_injection_target != paths.LOAD_INJECTION_TARGET:
            raise ValueError("round-7 load_injection_target must be all")
        if load_mode == "region" and load_init_seed is None:
            raise ValueError("load_mode=region requires load_init_seed")
        self.hidden_dim = int(hidden_dim)
        self.variant = variant
        self.num_regions = int(num_regions)
        self.q_mode = q_mode
        self.membership_mode = membership_mode
        self.load_mode = load_mode
        self.load_injection_target = load_injection_target
        self.load_init_seed = None if load_init_seed is None else int(load_init_seed)
        self.mesh_feat_dim = int(mesh_feat_dim)
        self.beam_feat_dim = int(beam_feat_dim)
        self.plate_feat_dim = int(plate_feat_dim)
        self.descriptor_dim = 12 + 6 + self.beam_feat_dim + self.plate_feat_dim
        if int(num_regions) != paths.NUM_REGIONS:
            raise ValueError("round-7 fixed K=8")
        # ---- Construction order/parameter shapes must match legacy RC exactly ----
        self.q_mlp = nn.Sequential(
            nn.Linear(self.descriptor_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.film_gamma = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.film_beta = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.fuse_out = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.gate = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.gate.bias.data.fill_(-2.0)
        self.anchor_mlp = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.value_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.query_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.key_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        if self.load_mode == "region":
            with torch.random.fork_rng(devices=[]):
                _seed_cpu_default_generator(self.load_init_seed)
                self.load_mlp = nn.Sequential(
                    nn.Linear(15, self.hidden_dim), nn.ReLU(),
                    nn.Linear(self.hidden_dim, self.hidden_dim),
                )
                self.load_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.alpha = nn.Parameter(torch.zeros(1))

    # ------------------------------------------------------------------
    def _graph_vec(self, store, n, device):
        b = getattr(store, "batch", None)
        if b is None:
            return torch.zeros(n, dtype=torch.long, device=device)
        b = b.to(device).long()
        if b.numel() != n:
            raise RuntimeError("graph batch vector length mismatch")
        return b

    def _graph_count(self, batch, g_m):
        return int(g_m.max().item()) + 1 if g_m.numel() else 0

    def summary_descriptor(self, batch):
        """45-dim graph-level load/support/design summary descriptor -> q (G,H)."""
        x_m = batch["mesh_node"].x
        x_b = batch["beam_element"].x
        x_p = batch["plate_element"].x
        dev = x_m.device
        g_m = self._graph_vec(batch["mesh_node"], x_m.shape[0], dev)
        g_b = self._graph_vec(batch["beam_element"], x_b.shape[0], dev)
        g_p = self._graph_vec(batch["plate_element"], x_p.shape[0], dev)
        G = self._graph_count(batch, g_m)
        if G < 1:
            raise RuntimeError("empty graph batch in summary descriptor")
        if x_m.shape[1] < 15 or x_b.shape[1] != self.beam_feat_dim or x_p.shape[1] != self.plate_feat_dim:
            raise RuntimeError("input feature dimension mismatch")
        load = x_m[:, 3:9]
        support = x_m[:, 9:15]
        desc = torch.cat([
            scatter(load, g_m, dim=0, dim_size=G, reduce="mean"),
            scatter(load.abs(), g_m, dim=0, dim_size=G, reduce="mean"),
            scatter(support, g_m, dim=0, dim_size=G, reduce="mean"),
            scatter(x_b, g_b, dim=0, dim_size=G, reduce="mean"),
            scatter(x_p, g_p, dim=0, dim_size=G, reduce="mean"),
        ], dim=1)
        if desc.shape[1] != self.descriptor_dim:
            raise RuntimeError(f"summary descriptor dim {desc.shape[1]} != {self.descriptor_dim}")
        if self.q_mode == "constant":
            desc = torch.zeros_like(desc)
        return self.q_mlp(desc)

    def build_load_context(self, batch, region_batch):
        """Once-per-forward explicit regional load context (G,K,H), differentiable."""
        if self.load_mode != "region":
            raise RuntimeError("V3 has no load branch")
        store = batch["mesh_node"]
        if getattr(store, "raw_x", None) is None:
            raise RuntimeError("load branch requires mesh_node.raw_x")
        x_m = store.x
        if region_batch.c_mesh is None:
            raise RuntimeError("load branch requires canonical normalized coordinates")
        c = region_batch.c_mesh
        f = x_m[:, 3:9]
        inp = torch.cat([f, f.abs(), c], dim=1)
        if inp.shape[1] != 15:
            raise RuntimeError(f"load encoder input dim {inp.shape[1]} != 15")
        l = self.load_mlp(inp)
        tok, _valid = geom_mod.weighted_region_mean(l, region_batch.A_m, region_batch.spec_m,
                                                     mask_zero=True)
        return self.load_proj(tok)

    def layer_step(self, x_dict, q, region_batch, load_ctx=None):
        """One vectorized regional fusion step across all graphs in the batch."""
        h_m = x_dict["mesh_node"]; h_b = x_dict["beam_element"]; h_p = x_dict["plate_element"]
        tok_m, val_m = geom_mod.weighted_region_mean(h_m, region_batch.A_m, region_batch.spec_m)
        tok_b, val_b = geom_mod.weighted_region_mean(h_b, region_batch.A_b, region_batch.spec_b)
        tok_p, val_p = geom_mod.weighted_region_mean(h_p, region_batch.A_p, region_batch.spec_p)
        tokens = torch.stack([tok_m, tok_b, tok_p], dim=2)  # G,K,3,H
        masks = torch.stack([val_m, val_b, val_p], dim=2).to(dtype=h_m.dtype)  # G,K,3
        denom = masks.sum(dim=2, keepdim=True).clamp(min=1.0)
        r = (tokens * masks.unsqueeze(-1)).sum(dim=2) / denom  # G,K,H
        anchors = region_batch.anchors
        qk = q.unsqueeze(1) + self.anchor_mlp(anchors).unsqueeze(0)
        rp = (1.0 + torch.tanh(self.film_gamma(qk))) * r + self.film_beta(qk)
        if self.load_mode == "region":
            if load_ctx is None:
                raise RuntimeError("region-all layer requires load_ctx")
            rp = rp + self.alpha * load_ctx
        k = self.key_proj(rp)
        v = self.value_proj(rp)
        scale = math.sqrt(float(self.hidden_dim))

        def update(h, spec):
            hg = geom_mod.group_view(h, spec)
            qq = self.query_proj(hg)
            scores = torch.bmm(qq, k.transpose(1, 2)) / scale
            attn = torch.softmax(scores, dim=-1)
            c = self.out_proj(torch.bmm(attn, v))
            gate = torch.sigmoid(self.gate(torch.cat([hg, c], dim=-1)))
            upd = hg + gate * self.fuse_out(c)
            return geom_mod.ungroup(upd, spec)

        return {
            "mesh_node": update(h_m, region_batch.spec_m),
            "beam_element": update(h_b, region_batch.spec_b),
            "plate_element": update(h_p, region_batch.spec_p),
        }


class Round7Regional(nn.Module):
    model_name = None
    version = None

    def __init__(self, resolved, init_seed=None):
        super().__init__()
        if resolved.get("variant") != paths.VARIANT:
            raise ValueError("round-7 variant mismatch")
        if int(resolved.get("num_regions", -1)) != paths.NUM_REGIONS:
            raise ValueError("round-7 K mismatch")
        if resolved.get("q_mode") != paths.Q_MODE or \
                resolved.get("membership_mode") != paths.MEMBERSHIP_MODE:
            raise ValueError("round-7 q/membership mismatch")
        if resolved.get("load_injection_target") != paths.LOAD_INJECTION_TARGET:
            raise ValueError("round-7 load_injection_target mismatch")
        expected_load = paths.MODEL_LOAD_MODE[self.model_name]
        if resolved.get("load_mode") != expected_load:
            raise ValueError(f"{self.model_name} requires load_mode={expected_load}")
        if bool(resolved.get("load_branch_present")) != (expected_load == "region"):
            raise ValueError("load_branch_present mismatch")
        self.width = int(resolved["width"])
        self.layers = int(resolved["layers"])
        self.heads = int(resolved["heads"])
        self.dropout = float(resolved.get("dropout", 0.1))
        self.checkpoint_blocks = bool(resolved.get("checkpoint_blocks", True))
        self.micro_batch_size = int(resolved.get("micro_batch_size", 2))
        self.load_mode = str(resolved["load_mode"])
        self.num_regions = int(resolved["num_regions"])
        self.metadata = (list(r6paths.NODE_TYPES), list(r6paths.EDGE_TYPES))
        self.init_seed = init_seed
        if init_seed is None and self.load_mode == "region":
            raise ValueError("region-all construction requires init_seed for the load seed stream")
        if init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                _seed_cpu_default_generator(int(init_seed))
                self._build_backbone(resolved)
            with torch.random.fork_rng(devices=[]):
                _seed_cpu_default_generator(derive_context_init_seed(int(init_seed)))
                self._build_context(resolved, int(init_seed))
        else:
            self._build_backbone(resolved)
            self._build_context(resolved, None)

    def _build_backbone(self, resolved):
        # Same module order/names as src/r2_round6 Round6HGT._build_shared.
        r6models.Round6HGT._build_shared(self, resolved)

    def _build_context(self, resolved, init_seed):
        load_seed = None
        if self.load_mode == "region":
            load_seed = derive_load_init_seed(int(init_seed))
        self.context = RegionalContextR7(
            self.width, 15, 18, 9, variant=resolved["variant"],
            num_regions=int(resolved["num_regions"]), q_mode=resolved["q_mode"],
            membership_mode=resolved["membership_mode"], load_mode=self.load_mode,
            load_init_seed=load_seed, load_injection_target=resolved["load_injection_target"])

    def _layer_forward(self, idx, xm, xb, xp, q, load_ctx, region_batch,
                       e0, e1, e2, e3, e4, e5):
        x_dict = {"mesh_node": xm, "beam_element": xb, "plate_element": xp}
        edge_dict = {
            r6paths.EDGE_TYPES[0]: e0, r6paths.EDGE_TYPES[1]: e1,
            r6paths.EDGE_TYPES[2]: e2, r6paths.EDGE_TYPES[3]: e3,
            r6paths.EDGE_TYPES[4]: e4, r6paths.EDGE_TYPES[5]: e5,
        }
        out = self.convs[idx](x_dict, edge_dict)
        hm = self.layer_norms["mesh_node"](F.dropout(F.relu(out["mesh_node"]), p=self.dropout, training=self.training))
        hb = self.layer_norms["beam_element"](F.dropout(F.relu(out["beam_element"]), p=self.dropout, training=self.training))
        hp = self.layer_norms["plate_element"](F.dropout(F.relu(out["plate_element"]), p=self.dropout, training=self.training))
        upd = self.context.layer_step(
            {"mesh_node": hm, "beam_element": hb, "plate_element": hp}, q, region_batch,
            load_ctx=load_ctx if self.load_mode == "region" else None)
        return upd["mesh_node"], upd["beam_element"], upd["plate_element"]

    def encode_forward_parts(self, batch):
        x_dict = self.encoders.forward_dict({
            "mesh_node": batch["mesh_node"].x,
            "beam_element": batch["beam_element"].x,
            "plate_element": batch["plate_element"].x,
        })
        edge_dict = r6graph.build_hetero_edge_index_dict(batch)
        edges = [edge_dict[key] for key in r6paths.EDGE_TYPES]
        q = self.context.summary_descriptor(batch)
        region_batch = geom_mod.prepare_batch_regions(batch, device=x_dict["mesh_node"].device)
        if self.load_mode == "region":
            load_ctx = self.context.build_load_context(batch, region_batch)
        else:
            load_ctx = x_dict["mesh_node"].new_zeros(0)
        xm, xb, xp = x_dict["mesh_node"], x_dict["beam_element"], x_dict["plate_element"]
        for idx in range(self.layers):
            if self.checkpoint_blocks and self.training:
                xm, xb, xp = grad_checkpoint(
                    self._layer_forward, idx, xm, xb, xp, q, load_ctx, region_batch,
                    *edges, use_reentrant=False, preserve_rng_state=True)
            else:
                xm, xb, xp = self._layer_forward(
                    idx, xm, xb, xp, q, load_ctx, region_batch, *edges)
        return {"mesh_node": xm, "beam_element": xb, "plate_element": xp}, region_batch

    def forward(self, batch):
        x_dict, rb = self.encode_forward_parts(batch)
        return r6models._ordered_decode(
            x_dict["mesh_node"], x_dict["beam_element"], rb.beam_i, rb.beam_j,
            self.disp_decoder, self.force_decoder)


class Round7V3(Round7Regional):
    model_name = "v3"
    version = "t3_round7_v3_20261227"


class Round7RegionAll(Round7Regional):
    model_name = "region_all"
    version = "t3_round7_region_all_20261227"


def parameter_state_sha256(model):
    return r6models.parameter_state_sha256(model)


def _subset_state_sha256(state_dict, predicate):
    h = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        if not predicate(name):
            continue
        h.update(name.encode("utf-8")); h.update(str(tensor.dtype).encode())
        h.update(tuple(tensor.shape).__repr__().encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def backbone_state_sha256(model):
    return _subset_state_sha256(model.state_dict(), lambda n: not n.startswith("context."))


def context_state_sha256(model):
    return _subset_state_sha256(model.state_dict(), lambda n: n.startswith("context."))


def legacy_context_state_sha256(context):
    """Hash context local keys exactly as reference initial_states.json (no prefix)."""
    return _subset_state_sha256(context.state_dict(), lambda n: True)


def alpha_value(model):
    ctx = getattr(model, "context", None)
    if ctx is not None and hasattr(ctx, "alpha"):
        return float(ctx.alpha.detach().cpu().item())
    return None


def load_branch_param_names(model):
    if getattr(model, "load_mode", "off") != "region":
        return []
    return sorted(n for n, _ in model.named_parameters()
                  if n.startswith("context.load_mlp.") or n.startswith("context.load_proj."))


def expected_context_params(width: int) -> int:
    h = int(width)
    return 11 * h * h + 60 * h


def expected_load_extra_params(width: int) -> int:
    h = int(width)
    return 2 * h * h + 18 * h + 1


def structural_no_grad_names(model_name, layers):
    """Expected zero-gradient parameters for the one-step alpha=0 probe.

    At alpha=0 the explicit load branch receives zero data gradient through
    alpha*load_ctx (not a broken graph); alpha itself still gets gradient.
    All other parameters (including last-layer plate projections/skip/relation)
    must receive non-zero gradients in this architecture.
    """
    if model_name == "region_all":
        return set(), {
            "context.load_mlp.0.weight", "context.load_mlp.0.bias",
            "context.load_mlp.2.weight", "context.load_mlp.2.bias",
            "context.load_proj.weight", "context.load_proj.bias",
        }
    return set(), set()


def build_model(model_name, resolved, init_seed=None):
    if model_name == "v3":
        return Round7V3(resolved, init_seed=init_seed)
    if model_name == "region_all":
        return Round7RegionAll(resolved, init_seed=init_seed)
    raise ValueError(model_name)
