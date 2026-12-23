"""Round-6 T3 R2 heterogeneous baselines: R-GCN, HGT and HGT-global.

No type embeddings, no geometric edge vectors, no original stiffness, no
external residual.  Type-specific Linear projections, ordered beam I/J
readout (beam, node_I, node_J concatenation -> 12), shared per-type
LayerNorm across layers, layer-independent message parameters.
"""
from __future__ import annotations
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import RGCNConv, HGTConv
from torch_geometric.utils import scatter
from src.models.baselines.decoders import MLPHead
from . import backend as backend_mod
from . import graph as graph_mod
from . import paths


def derive_global_init_seed(seed: int) -> int:
    """Legacy project-derived independent seed for global modules."""
    value = (int(seed) * 1000003 + 97) % (2 ** 31 - 1)
    return value if value else 1


def _seed_cpu_default_generator(seed: int) -> None:
    """Seed only the CPU default generator inside a CPU-only fork.

    ``torch.manual_seed`` also reseeds CUDA, which polluted the CUDA RNG
    state during construction and broke paired HGT/HGT-global dropout
    streams. ``torch.random.fork_rng(devices=[])`` restores this CPU
    generator on exit, so construction neither depends on nor mutates the
    ambient CPU/CUDA random streams.
    """
    torch.random.default_generator.manual_seed(int(seed))


def _finite_require(t: torch.Tensor, name: str, layer_idx=None):
    if not bool(torch.isfinite(t).all()):
        prefix = f"layer {layer_idx} " if layer_idx is not None else ""
        raise RuntimeError(f"non-finite {prefix}{name} in HGT-global path")


class Round6GlobalBroadcastFusion(nn.Module):
    """Gated residual broadcast, equivalent to project GlobalBroadcastFusion.

    No cross-forward state is stored (returns gate only when explicitly asked).
    """
    def __init__(self, hidden_dim, method="gated_residual"):
        super().__init__()
        self.method = method
        if method == "gated_residual":
            self.gate_net = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.gate_net[-1].bias.data.fill_(-2.0)
        elif method != "additive":
            raise ValueError(f"unknown global fusion {method!r}")

    def forward_with_gate(self, h_mesh, broadcast):
        if self.method == "additive":
            return h_mesh + broadcast, None
        gate = torch.sigmoid(self.gate_net(torch.cat([h_mesh, broadcast], dim=-1)))
        return h_mesh + gate * broadcast, gate

    def forward(self, h_mesh, broadcast):
        out, _gate = self.forward_with_gate(h_mesh, broadcast)
        return out


class _TypeEncoders(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mesh_encoder = nn.Linear(15, width)
        self.beam_encoder = nn.Linear(18, width)
        self.plate_encoder = nn.Linear(9, width)

    def forward_dict(self, x_dict):
        return {
            "mesh_node": self.mesh_encoder(x_dict["mesh_node"]),
            "beam_element": self.beam_encoder(x_dict["beam_element"]),
            "plate_element": self.plate_encoder(x_dict["plate_element"]),
        }


def _decoders(width, resolved):
    head_dims = list(resolved.get("head_hidden_dims", [64, 32]))
    dropout = float(resolved.get("dropout", 0.1))
    act = resolved.get("decoder_activation", resolved.get("activation", "relu"))
    disp = MLPHead(width, 6, head_dims, dropout, act, False, norm=resolved.get("decoder_norm", "layer"))
    force = MLPHead(3 * width, 12, head_dims, dropout, act, False, norm=resolved.get("decoder_norm", "layer"))
    return disp, force


def _ordered_decode(mesh_h, beam_h, beam_i, beam_j, disp_decoder, force_decoder):
    force_in = torch.cat([beam_h, mesh_h[beam_i], mesh_h[beam_j]], dim=-1)
    return disp_decoder(mesh_h), force_decoder(force_in)


class Round6RGCN(nn.Module):
    version = "t3_round6_rgcn_20261223"
    model_name = "rgcn"

    def __init__(self, resolved, init_seed=None):
        super().__init__()
        self.width = int(resolved["width"])
        self.layers = int(resolved["layers"])
        self.dropout = float(resolved.get("dropout", 0.1))
        self.checkpoint_blocks = bool(resolved.get("checkpoint_blocks", True))
        self.micro_batch_size = int(resolved.get("micro_batch_size", 2))
        self.num_relations = int(resolved.get("num_relations", 6))
        self.init_seed = init_seed
        if init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                _seed_cpu_default_generator(int(init_seed))
                self._build(resolved)
        else:
            self._build(resolved)

    def _build(self, resolved):
        self.encoders = _TypeEncoders(self.width)
        self.convs = nn.ModuleList([
            RGCNConv(self.width, self.width, self.num_relations,
                     num_bases=None, num_blocks=None, aggr="mean",
                     root_weight=True, bias=True)
            for _ in range(self.layers)
        ])
        self.layer_norms = nn.ModuleDict({
            nt: nn.LayerNorm(self.width) for nt in paths.NODE_TYPES
        })
        self.disp_decoder, self.force_decoder = _decoders(self.width, resolved)

    def _layer_forward(self, idx, x, edge_index, edge_type, M, B):
        with backend_mod.segment_matmul_disabled():
            out = self.convs[idx](x, edge_index, edge_type)
        out = F.relu(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        hm = self.layer_norms["mesh_node"](out[:M])
        hb = self.layer_norms["beam_element"](out[M:M + B])
        hp = self.layer_norms["plate_element"](out[M + B:])
        return torch.cat([hm, hb, hp], dim=0)

    def encode(self, batch):
        info = graph_mod.build_homogeneous(batch)
        x_dict = {
            "mesh_node": info["mesh_x"],
            "beam_element": info["beam_x"],
            "plate_element": info["plate_x"],
        }
        enc = self.encoders.forward_dict(x_dict)
        x = torch.cat([enc["mesh_node"], enc["beam_element"], enc["plate_element"]], dim=0)
        edge_index = info["edge_index"]
        edge_type = info["edge_type"]
        M, B = info["M"], info["B"]
        for idx in range(self.layers):
            if self.checkpoint_blocks and self.training:
                x = grad_checkpoint(self._layer_forward, idx, x, edge_index,
                                    edge_type, M, B, use_reentrant=False,
                                    preserve_rng_state=True)
            else:
                x = self._layer_forward(idx, x, edge_index, edge_type, M, B)
        return x, info

    def forward(self, batch):
        x, info = self.encode(batch)
        M, B = info["M"], info["B"]
        mesh_h = x[:M]
        beam_h = x[M:M + B]
        return _ordered_decode(mesh_h, beam_h, info["beam_i"], info["beam_j"],
                               self.disp_decoder, self.force_decoder)


class Round6HGT(nn.Module):
    version = "t3_round6_hgt_20261223"
    model_name = "hgt"
    _supports_global = False

    def __init__(self, resolved, init_seed=None):
        super().__init__()
        self.width = int(resolved["width"])
        self.layers = int(resolved["layers"])
        self.heads = int(resolved["heads"])
        self.dropout = float(resolved.get("dropout", 0.1))
        self.checkpoint_blocks = bool(resolved.get("checkpoint_blocks", True))
        self.micro_batch_size = int(resolved.get("micro_batch_size", 2))
        self.init_seed = init_seed
        self.metadata = (list(paths.NODE_TYPES), list(paths.EDGE_TYPES))
        requested_global = resolved.get("global_mode", "off")
        if not self._supports_global:
            if requested_global != "off":
                raise ValueError("base HGT must not instantiate global parameters")
            self.global_mode = "off"
        else:
            if requested_global not in ("mesh_global", "off"):
                raise ValueError(f"unsupported global_mode {requested_global!r}")
            self.global_mode = requested_global
        self.global_fusion = resolved.get("global_fusion", "gated_residual")
        if init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                _seed_cpu_default_generator(int(init_seed))
                self._build_shared(resolved)
            if self.global_mode == "mesh_global":
                with torch.random.fork_rng(devices=[]):
                    _seed_cpu_default_generator(derive_global_init_seed(int(init_seed)))
                    self._build_global(resolved)
        else:
            self._build_shared(resolved)
            if self.global_mode == "mesh_global":
                self._build_global(resolved)

    def _build_shared(self, resolved):
        self.encoders = _TypeEncoders(self.width)
        self.convs = nn.ModuleList([
            HGTConv(in_channels=self.width, out_channels=self.width,
                    metadata=self.metadata, heads=self.heads)
            for _ in range(self.layers)
        ])
        self.layer_norms = nn.ModuleDict({
            nt: nn.LayerNorm(self.width) for nt in paths.NODE_TYPES
        })
        self.disp_decoder, self.force_decoder = _decoders(self.width, resolved)

    def _build_global(self, resolved):
        self.global_cell = nn.GRUCell(self.width, self.width)
        self.global_bcast = nn.Linear(self.width, self.width)
        self.fusion = Round6GlobalBroadcastFusion(
            self.width, method=resolved.get("global_fusion", "gated_residual"))

    def _hgt_layer_forward(self, idx, xm, xb, xp, mesh_batch, g_prev,
                           e0, e1, e2, e3, e4, e5):
        x_dict = {"mesh_node": xm, "beam_element": xb, "plate_element": xp}
        edge_dict = {
            paths.EDGE_TYPES[0]: e0, paths.EDGE_TYPES[1]: e1,
            paths.EDGE_TYPES[2]: e2, paths.EDGE_TYPES[3]: e3,
            paths.EDGE_TYPES[4]: e4, paths.EDGE_TYPES[5]: e5,
        }
        out = self.convs[idx](x_dict, edge_dict)
        hm = self.layer_norms["mesh_node"](F.dropout(F.relu(out["mesh_node"]), p=self.dropout, training=self.training))
        hb = self.layer_norms["beam_element"](F.dropout(F.relu(out["beam_element"]), p=self.dropout, training=self.training))
        hp = self.layer_norms["plate_element"](F.dropout(F.relu(out["plate_element"]), p=self.dropout, training=self.training))
        if self.global_mode == "mesh_global":
            hm_new, g_new, _gate = self._global_update(hm, mesh_batch, g_prev, idx)
            return hm_new, hb, hp, g_new
        return hm, hb, hp, g_prev

    def _global_update(self, hm, mesh_batch, g_prev, layer_idx=None):
        """Single explicit global step (no persistent state on the module)."""
        if mesh_batch is None:
            raise RuntimeError("HGT-global requires mesh_node.batch")
        if mesh_batch.numel() == 0 or int(mesh_batch.min()) < 0:
            raise RuntimeError("empty/invalid mesh_node.batch")
        B = int(mesh_batch.max().item()) + 1
        counts = torch.bincount(mesh_batch, minlength=B)
        if bool((counts <= 0).any()):
            raise RuntimeError("mesh_node.batch has empty graph in HGT-global")
        _finite_require(hm, "mesh hidden before global pooled mean", layer_idx)
        pooled = scatter(hm, mesh_batch, dim=0, dim_size=B, reduce="mean")
        _finite_require(pooled, "global pooled mean", layer_idx)
        if g_prev.shape != (B, self.width):
            raise RuntimeError(f"HGT-global state shape mismatch at layer {layer_idx}")
        g_new = self.global_cell(pooled, g_prev)
        _finite_require(g_new, "GRU global state", layer_idx)
        projected = self.global_bcast(g_new)
        _finite_require(projected, "global projection", layer_idx)
        broadcast = projected[mesh_batch]
        hm_new, gate = self.fusion.forward_with_gate(hm, broadcast)
        if gate is not None:
            _finite_require(gate, "global gate", layer_idx)
        _finite_require(hm_new, "mesh hidden after global fusion", layer_idx)
        return hm_new, g_new, gate

    def encode(self, batch):
        x_dict = self.encoders.forward_dict({
            "mesh_node": batch["mesh_node"].x,
            "beam_element": batch["beam_element"].x,
            "plate_element": batch["plate_element"].x,
        })
        edge_dict = graph_mod.build_hetero_edge_index_dict(batch)
        edges = [edge_dict[key] for key in paths.EDGE_TYPES]
        mesh_batch = batch["mesh_node"].batch
        if mesh_batch is None:
            mesh_batch = torch.zeros(batch["mesh_node"].x.shape[0], dtype=torch.long,
                                     device=batch["mesh_node"].x.device)
        B = int(mesh_batch.max().item()) + 1 if mesh_batch.numel() else 0
        xm = x_dict["mesh_node"]; xb = x_dict["beam_element"]; xp = x_dict["plate_element"]
        g_prev = torch.zeros(B, self.width, device=xm.device)
        for idx in range(self.layers):
            if self.checkpoint_blocks and self.training:
                xm, xb, xp, g_prev = grad_checkpoint(
                    self._hgt_layer_forward, idx, xm, xb, xp, mesh_batch, g_prev,
                    *edges, use_reentrant=False, preserve_rng_state=True)
            else:
                xm, xb, xp, g_prev = self._hgt_layer_forward(
                    idx, xm, xb, xp, mesh_batch, g_prev, *edges)
        return {"mesh_node": xm, "beam_element": xb, "plate_element": xp}

    def forward(self, batch):
        x_dict = self.encode(batch)
        beam_i, beam_j = graph_mod.beam_endpoints(batch)
        return _ordered_decode(x_dict["mesh_node"], x_dict["beam_element"],
                               beam_i, beam_j, self.disp_decoder, self.force_decoder)


class Round6HGTGlobal(Round6HGT):
    version = "t3_round6_hgt_global_20261223"
    model_name = "hgt_global"
    _supports_global = True


def parameter_state_sha256(model, exclude_global=False):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if exclude_global and (name.startswith("global_cell.") or
                               name.startswith("global_bcast.") or
                               name.startswith("fusion.")):
            continue
        h.update(name.encode("utf-8")); h.update(str(tensor.dtype).encode())
        h.update(tuple(tensor.shape).__repr__().encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def global_parameter_count_and_names(model):
    names = []
    for n, p in model.named_parameters():
        if n.startswith("global_cell.") or n.startswith("global_bcast.") or n.startswith("fusion."):
            names.append((n, int(p.numel())))
    return names


def structural_no_grad_names(model_name, layers):
    """Expected structural no-gradient/zero-gradient parameters (last-layer plate output)."""
    if model_name in ("hgt", "hgt_global"):
        last = int(layers) - 1
        none = {
            f"convs.{last}.out_lin.lins.plate_element.weight",
            f"convs.{last}.out_lin.lins.plate_element.bias",
            f"convs.{last}.skip.plate_element",
        }
        zero = {
            f"convs.{last}.p_rel.mesh_node__belongs_to_plate__plate_element",
        }
        return none, zero
    return set(), set()


def expected_extra_global_params(width):
    w = int(width)
    gru = 6 * w * w + 6 * w
    bcast = w * w + w
    fusion = (2 * w * w + w) + (w * w + w)
    return gru + bcast + fusion


def build_model(model_name, resolved, init_seed=None):
    if model_name == "rgcn":
        return Round6RGCN(resolved, init_seed=init_seed)
    if model_name == "hgt":
        return Round6HGT(resolved, init_seed=init_seed)
    if model_name == "hgt_global":
        return Round6HGTGlobal(resolved, init_seed=init_seed)
    raise ValueError(model_name)
