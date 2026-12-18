"""Six PyG 2.7.0 homogeneous GNN baselines for T3 R2."""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, GATv2Conv, GINConv, NNConv
from src.models.baselines.decoders import MLPHead
from . import graph as graph_mod

class HomoEntityTokenizer(nn.Module):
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

def _act(name):
    return {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}.get(str(name).lower(), nn.GELU())

class GNNBlock(nn.Module):
    def __init__(self, model_name, width, resolved):
        super().__init__()
        self.model_name = model_name
        self.width = int(width)
        self.norm = nn.LayerNorm(self.width)
        self.dropout = nn.Dropout(float(resolved["dropout"]))
        self.act = _act(resolved.get("activation", "gelu"))
        fixed = resolved.get("fixed", {})
        if model_name == "gcn":
            self.conv = GCNConv(self.width, self.width, cached=False,
                                add_self_loops=True, normalize=True,
                                improved=False, bias=True)
        elif model_name == "graphsage":
            self.conv = SAGEConv(self.width, self.width, aggr="mean",
                                 root_weight=True, normalize=False,
                                 project=False, bias=True)
        elif model_name == "gat":
            self.conv = GATConv(self.width, int(resolved["head_dim"]),
                                heads=int(resolved["heads"]), concat=True,
                                negative_slope=float(fixed.get("negative_slope", 0.2)),
                                dropout=float(resolved["dropout"]),
                                add_self_loops=True, bias=True, residual=False)
        elif model_name == "gatv2":
            self.conv = GATv2Conv(self.width, int(resolved["head_dim"]),
                                  heads=int(resolved["heads"]), concat=True,
                                  negative_slope=float(fixed.get("negative_slope", 0.2)),
                                  dropout=float(resolved["dropout"]),
                                  add_self_loops=True, bias=True,
                                  share_weights=False, residual=False)
        elif model_name == "gin":
            mlp = nn.Sequential(nn.Linear(self.width, self.width), nn.GELU(),
                                nn.Linear(self.width, self.width))
            self.conv = GINConv(mlp, eps=0.0, train_eps=True, aggr="sum")
        elif model_name == "ecc_mpnn":
            inner = int(resolved["ecc_inner"])
            self.inner = inner
            self.in_proj = nn.Linear(self.width, inner)
            self.out_proj = nn.Linear(inner, self.width)
            edge_hidden = int(fixed.get("edge_hidden", inner))
            self.edge_net = nn.Sequential(
                nn.Linear(int(resolved.get("edge_feature_dims", 4)), edge_hidden),
                nn.GELU(),
                nn.Linear(edge_hidden, inner * inner),
            )
            self.conv = NNConv(inner, inner, nn=self.edge_net,
                               aggr="mean", root_weight=True, bias=True)
            self.edge_net_module = self.edge_net
        else:
            raise ValueError(model_name)

    def forward(self, h, edge_index, edge_attr=None):
        x = self.norm(h)
        if self.model_name == "ecc_mpnn":
            if edge_attr is None:
                raise RuntimeError("ECC-MPNN requires edge_attr")
            x_inner = self.in_proj(x)
            msg = self.conv(x_inner, edge_index, edge_attr)
            out = self.out_proj(msg)
        elif self.model_name == "gin":
            out = self.conv(x, edge_index)
        else:
            out = self.conv(x, edge_index)
        out = self.dropout(self.act(out))
        return h + out

class Round4HomoGNN(nn.Module):
    version = "t3_round4_homo_20261218"
    def __init__(self, model_name, resolved):
        super().__init__()
        self.model_name = model_name
        self.operator = resolved.get("operator")
        self.width = int(resolved["width"])
        self.layers = int(resolved["layers"])
        self.dropout = float(resolved["dropout"])
        self.tokenizer = HomoEntityTokenizer(self.width, self.dropout)
        self.blocks = nn.ModuleList([
            GNNBlock(model_name, self.width, resolved) for _ in range(self.layers)])
        head_dims = list(resolved.get("head_hidden_dims", [64, 32]))
        self.disp_decoder = MLPHead(self.width, 6, head_dims, self.dropout, "gelu",
                                    False, norm="layer")
        self.force_decoder = MLPHead(3 * self.width, 12, head_dims, self.dropout, "gelu",
                                     False, norm="layer")
        self.needs_edge_attr = model_name == "ecc_mpnn"
        self.gradient_checkpointing = bool(resolved.get("gradient_checkpointing", False))
        self.micro_batch_size = int(resolved.get("micro_batch_size", 8))
    def forward(self, batch):
        info = graph_mod.convert_batch(batch, need_edge_attr=self.needs_edge_attr)
        graph_mod.validate_homogeneous_batch(info)
        h = self.tokenizer(info)
        edge_index = info["edge_index"]
        edge_attr = info["edge_attr"]
        for blk in self.blocks:
            if self.gradient_checkpointing and self.training:
                h = grad_checkpoint(blk, h, edge_index, edge_attr, use_reentrant=False)
            else:
                h = blk(h, edge_index, edge_attr)
        M, B = info["M"], info["B"]
        mesh_h = h[:M]
        beam_h = h[M:M + B]
        beam_i = info["beam_i"]
        beam_j = info["beam_j"]
        force_in = torch.cat([beam_h, h[beam_i], h[beam_j]], dim=-1)
        disp = self.disp_decoder(mesh_h)
        force = self.force_decoder(force_in)
        return disp, force

def build_model(model_name, resolved):
    if model_name not in ("gcn", "graphsage", "gat", "gatv2", "gin", "ecc_mpnn"):
        raise ValueError(model_name)
    return Round4HomoGNN(model_name, resolved)
