"""Round-5 T3 R2 baselines: MeshGraphNets and GraphGPS (RWSE+GINE+Performer).

Both models reuse the round-4 homogeneous entity conversion, type tokenizer,
4-D edge features (source->target unit direction + length / fixed max length),
persistent per-entity readout heads and dropout 0.1 at the shared input and
readout.  GraphGPS reorders non-monotonic type-major batches by stable graph
order for to_dense_batch/Performer and restores original entity offsets before
readout.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import GINEConv, GPSConv
from torch_geometric.utils import scatter
from src.models.baselines.decoders import MLPHead
from . import graph as graph_mod
from . import rwse as rwse_mod


class HomoEntityTokenizer(nn.Module):
    """Round-4 input tokenizer: type-specific projection + type embedding."""
    def __init__(self, width, dropout=0.1):
        super().__init__()
        self.mesh_proj = nn.Linear(15, width)
        self.beam_proj = nn.Linear(18, width)
        self.plate_proj = nn.Linear(9, width)
        self.type_embed = nn.Parameter(torch.randn(3, width) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.width = width

    def forward(self, info):
        h_m = self.mesh_proj(info["mesh_x"]) + self.type_embed[0]
        h_b = self.beam_proj(info["beam_x"]) + self.type_embed[1]
        h_p = self.plate_proj(info["plate_x"]) + self.type_embed[2]
        return self.dropout(torch.cat([h_m, h_b, h_p], dim=0))


def _activation(name):
    return {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}.get(
        str(name).lower(), nn.GELU())


def _two_hidden_mlp(in_dim, hidden_dim, out_dim, activation_cls=nn.ReLU,
                    final_norm=True, hidden_layers=2):
    layers = []
    prev = int(in_dim)
    for _ in range(int(hidden_layers)):
        layers += [nn.Linear(prev, int(hidden_dim)), activation_cls()]
        prev = int(hidden_dim)
    layers += [nn.Linear(prev, int(out_dim))]
    if final_norm:
        layers += [nn.LayerNorm(int(out_dim))]
    return nn.Sequential(*layers)


class MeshGraphNetBlock(nn.Module):
    """One independent Encode-Process block with persistent edge state.

    de = edge_mlp([x_src, x_dst, e_old]); aggregate de to receiver only;
    dx = node_mlp([x_old, sum_in(de)]); simultaneous update e += de, x += dx.
    """
    def __init__(self, width, hidden_layers=2):
        super().__init__()
        self.width = int(width)
        self.edge_mlp = _two_hidden_mlp(3 * self.width, self.width, self.width,
                                        nn.ReLU, True, hidden_layers)
        self.node_mlp = _two_hidden_mlp(2 * self.width, self.width, self.width,
                                        nn.ReLU, True, hidden_layers)

    def forward(self, x, e, edge_index):
        src, dst = edge_index[0], edge_index[1]
        de = self.edge_mlp(torch.cat([x[src], x[dst], e], dim=-1))
        incoming = scatter(de, dst, dim=0, dim_size=x.shape[0], reduce="sum")
        dx = self.node_mlp(torch.cat([x, incoming], dim=-1))
        return x + dx, e + de


class Round5MeshGraphNets(nn.Module):
    version = "t3_round5_meshgraphnets_20261221"

    def __init__(self, resolved):
        super().__init__()
        self.model_name = "meshgraphnets"
        self.width = int(resolved["width"])
        self.layers = int(resolved["layers"])
        self.dropout = float(resolved["dropout"])
        fixed = resolved.get("fixed", {})
        self.hidden_layers = int(fixed.get("mlp_hidden_layers", 2))
        self.tokenizer = HomoEntityTokenizer(self.width, self.dropout)
        # Entity encoding: type projection/tokenizer -> 2-hidden ReLU MLP + terminal LN.
        self.entity_encoder = _two_hidden_mlp(self.width, self.width, self.width,
                                              nn.ReLU, True, self.hidden_layers)
        # Edge encoding: 4-D geometric edge input -> width, 2 hidden + terminal LN.
        self.edge_encoder = _two_hidden_mlp(4, self.width, self.width,
                                            nn.ReLU, True, self.hidden_layers)
        self.blocks = nn.ModuleList([
            MeshGraphNetBlock(self.width, self.hidden_layers) for _ in range(self.layers)])
        head_dims = list(resolved.get("head_hidden_dims", [64, 32]))
        self.disp_decoder = MLPHead(self.width, 6, head_dims, self.dropout, "gelu",
                                    False, norm="layer")
        self.force_decoder = MLPHead(3 * self.width, 12, head_dims, self.dropout, "gelu",
                                     False, norm="layer")
        self.checkpoint_blocks = bool(resolved.get("checkpoint_blocks", True))
        self.micro_batch_size = int(resolved.get("micro_batch_size", 2))

    def forward(self, batch):
        info = graph_mod.convert_batch(batch, need_edge_attr=True)
        graph_mod.validate_homogeneous_batch(info)
        x = self.entity_encoder(self.tokenizer(info))
        e = self.edge_encoder(info["edge_attr"])
        edge_index = info["edge_index"]
        for blk in self.blocks:
            if self.checkpoint_blocks and self.training:
                x, e = grad_checkpoint(blk, x, e, edge_index,
                                       use_reentrant=False, preserve_rng_state=True)
            else:
                x, e = blk(x, e, edge_index)
        M, B = info["M"], info["B"]
        beam_h = x[M:M + B]
        force_in = torch.cat([beam_h, x[info["beam_i"]], x[info["beam_j"]]], dim=-1)
        disp = self.disp_decoder(x[:M])
        force = self.force_decoder(force_in)
        return disp, force


class GraphGPSLayer(nn.Module):
    """PyG 2.7 GPSConv layer with local GINEConv + global Performer."""
    def __init__(self, width, resolved):
        super().__init__()
        heads = int(resolved["heads"])
        head_channels = int(resolved.get("head_channels", 16))
        if heads * head_channels != width:
            raise ValueError(f"GraphGPS heads*head_channels {heads*head_channels} != width {width}")
        local_mlp = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
        gine = GINEConv(local_mlp, eps=0.0, train_eps=True, edge_dim=4)
        self.gps = GPSConv(
            channels=width, conv=gine, heads=heads,
            dropout=float(resolved.get("dropout", 0.1)),
            act="gelu", norm="layer_norm", norm_kwargs={"mode": "node"},
            attn_type="performer",
            attn_kwargs={"head_channels": head_channels,
                         "dropout": float(resolved.get("attn_internal_dropout", 0.0))},
        )
        self.width = int(width)

    def forward(self, x, edge_index, batch, edge_attr):
        return self.gps(x, edge_index, batch=batch, edge_attr=edge_attr)


class Round5GraphGPS(nn.Module):
    version = "t3_round5_graphgps_20261221"

    def __init__(self, resolved):
        super().__init__()
        self.model_name = "graphgps"
        self.width = int(resolved["width"])
        self.layers = int(resolved["layers"])
        self.dropout = float(resolved["dropout"])
        self.heads = int(resolved["heads"])
        self.head_channels = int(resolved.get("head_channels", 16))
        self.tokenizer = HomoEntityTokenizer(self.width, self.dropout)
        self.rwse_proj = nn.Linear(int(resolved.get("rwse_dim", 8)), self.width, bias=True)
        self.blocks = nn.ModuleList([
            GraphGPSLayer(self.width, resolved) for _ in range(self.layers)])
        head_dims = list(resolved.get("head_hidden_dims", [64, 32]))
        self.disp_decoder = MLPHead(self.width, 6, head_dims, self.dropout, "gelu",
                                    False, norm="layer")
        self.force_decoder = MLPHead(3 * self.width, 12, head_dims, self.dropout, "gelu",
                                     False, norm="layer")
        self.checkpoint_blocks = bool(resolved.get("checkpoint_blocks", True))
        self.micro_batch_size = int(resolved.get("micro_batch_size", 2))

    def _run_blocks(self, x, edge_index, batch, edge_attr):
        for blk in self.blocks:
            if self.checkpoint_blocks and self.training:
                x = grad_checkpoint(blk, x, edge_index, batch, edge_attr,
                                    use_reentrant=False, preserve_rng_state=True)
            else:
                x = blk(x, edge_index, batch, edge_attr)
        return x

    def _forward_graphs_separate(self, x, node_graph, edge_index, edge_attr):
        out = torch.empty_like(x)
        n_graphs = int(node_graph.max().item()) + 1
        for g in range(n_graphs):
            mask = node_graph == g
            idx = torch.nonzero(mask, as_tuple=False).flatten()
            if idx.numel() == 0:
                raise ValueError(f"graph {g} has no entities")
            n = int(idx.numel())
            local_map = torch.full((node_graph.numel(),), -1, dtype=torch.long,
                                   device=node_graph.device)
            local_map[idx] = torch.arange(n, dtype=torch.long, device=node_graph.device)
            emask = node_graph[edge_index[0]] == g
            if not bool(torch.equal(node_graph[edge_index[1]][emask],
                                    torch.full((int(emask.sum()),), g, dtype=node_graph.dtype,
                                               device=node_graph.device))):
                raise ValueError(f"graph {g} has cross-graph edge")
            le = local_map[edge_index[:, emask]]
            if bool((le < 0).any()):
                raise ValueError(f"graph {g} edge endpoint outside entities")
            batch_g = torch.zeros(n, dtype=torch.long, device=node_graph.device)
            out[idx] = self._run_blocks(x[idx], le, batch_g, edge_attr[emask])
        return out

    def _forward_batch_sorted(self, x, node_graph, edge_index, edge_attr):
        # Stable graph sort: perm maps new position -> old position.
        perm = torch.argsort(node_graph, stable=True)
        inv = torch.argsort(perm)
        batch_s = node_graph[perm]
        if batch_s.numel() > 1 and bool((batch_s[1:] < batch_s[:-1]).any()):
            raise RuntimeError("stable graph sort did not produce monotonic batch")
        x_s = x[perm]
        edge_s = inv[edge_index]
        # Edge columns are not reordered: edge_attr rows stay aligned.
        x_s = self._run_blocks(x_s, edge_s, batch_s, edge_attr)
        return x_s[inv]

    def forward(self, batch):
        info = graph_mod.convert_batch(batch, need_edge_attr=True)
        graph_mod.validate_homogeneous_batch(info)
        h = self.tokenizer(info)
        rwse = rwse_mod.build_batch_rwse(info)
        h = h + self.rwse_proj(rwse)
        node_graph = info["node_graph"]
        edge_index = info["edge_index"]
        edge_attr = info["edge_attr"]
        n_graphs = int(node_graph.max().item()) + 1
        counts = torch.bincount(node_graph, minlength=n_graphs)
        if bool((counts <= 0).any()):
            raise ValueError("node_graph has empty graph id")
        if n_graphs == 1 or bool((counts == counts[0]).all()):
            h = self._forward_batch_sorted(h, node_graph, edge_index, edge_attr)
        else:
            # Variable-length synthetic graphs: process each graph separately
            # so padding can never enter the Performer denominator.
            h = self._forward_graphs_separate(h, node_graph, edge_index, edge_attr)
        M, B = info["M"], info["B"]
        beam_h = h[M:M + B]
        force_in = torch.cat([beam_h, h[info["beam_i"]], h[info["beam_j"]]], dim=-1)
        disp = self.disp_decoder(h[:M])
        force = self.force_decoder(force_in)
        return disp, force


def build_model(model_name, resolved):
    if model_name == "meshgraphnets":
        return Round5MeshGraphNets(resolved)
    if model_name == "graphgps":
        return Round5GraphGPS(resolved)
    raise ValueError(model_name)
