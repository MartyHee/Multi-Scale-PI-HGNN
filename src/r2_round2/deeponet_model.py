"""Fixed-template multi-output Branch-Trunk DeepONet adaptation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.utils import scatter


def _act(name: str):
    return {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}.get(name, nn.GELU())


def _mlp(in_dim: int, hidden: int, layers: int, out_dim: int, act: str, dropout: float):
    mods = []
    d = in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), _act(act)]
        if dropout > 0:
            mods.append(nn.Dropout(dropout))
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


class DeepONetBaseline(nn.Module):
    """Branch encodes the full nodal load field + design code; two trunks
    (node/beam) produce per-entity output-component basis values.
    """

    def __init__(self, p: int = 64, hidden_dim: int = 128, hidden_layers: int = 3,
                 activation: str = "gelu", dropout: float = 0.0):
        super().__init__()
        self.p = int(p)
        self.hidden_dim = int(hidden_dim)
        self.activation = activation
        self.load_proj = nn.Linear(6, hidden_dim)
        self.coord_proj = nn.Sequential(
            nn.Linear(3, hidden_dim), _act(activation), nn.Linear(hidden_dim, hidden_dim))
        self.token_mlp = _mlp(hidden_dim, hidden_dim, hidden_layers, hidden_dim,
                              activation, dropout)
        self.attn = nn.Linear(hidden_dim, 1)
        self.branch = _mlp(3 * hidden_dim + 12, hidden_dim, hidden_layers,
                           2 * self.p, activation, dropout)
        self.node_trunk = _mlp(18, hidden_dim, hidden_layers, self.p * 6,
                               activation, dropout)
        self.beam_trunk = _mlp(21, hidden_dim, hidden_layers, self.p * 12,
                               activation, dropout)
        self.node_bias = nn.Parameter(torch.zeros(6))
        self.beam_bias = nn.Parameter(torch.zeros(12))

    @staticmethod
    def _graph_vec(store, n, device):
        v = getattr(store, "batch", None)
        if v is None:
            return torch.zeros(n, dtype=torch.long, device=device)
        return v

    def _branch(self, batch):
        x = batch["mesh_node"].x
        g = self._graph_vec(batch["mesh_node"], x.shape[0], x.device)
        B = int(g.max().item()) + 1 if g.numel() else 1
        loads = x[:, 3:9]
        coords = x[:, :3]
        h = self.load_proj(loads) + self.coord_proj(coords)
        h = self.token_mlp(h)
        score = self.attn(h).squeeze(-1)
        mx = scatter(score, g, dim=0, dim_size=B, reduce="max")
        score = score - mx[g]
        w = torch.exp(score)
        denom = scatter(w, g, dim=0, dim_size=B, reduce="sum").clamp(min=1e-12)
        w = w / denom[g]
        attn_vec = scatter(w[:, None] * h, g, dim=0, dim_size=B, reduce="sum")
        mean_vec = scatter(h, g, dim=0, dim_size=B, reduce="mean")
        max_vec = scatter(h, g, dim=0, dim_size=B, reduce="max")
        dcode = getattr(batch, "design_code", None)
        if dcode is None:
            dcode = torch.zeros(B, 12, device=x.device, dtype=x.dtype)
        elif dcode.dim() == 1:
            dcode = dcode.view(1, -1).expand(B, -1)
        elif dcode.shape[0] != B:
            dcode = dcode.view(B, -1)
        return self.branch(torch.cat([attn_vec, mean_vec, max_vec, dcode], dim=1))

    def forward(self, batch):
        branch = self._branch(batch)
        node_x = batch["mesh_node"].x
        node_g = self._graph_vec(batch["mesh_node"], node_x.shape[0], node_x.device)
        pm = getattr(batch["mesh_node"], "plate_mean", None)
        if pm is None:
            pm = torch.zeros(node_x.shape[0], 9, device=node_x.device, dtype=node_x.dtype)
        node_in = torch.cat([node_x[:, :3], node_x[:, 9:15], pm], dim=1)
        nt = self.node_trunk(node_in).reshape(node_x.shape[0], 6, self.p)
        nb = branch[node_g, :self.p]
        pred_disp = torch.einsum("np,ncp->nc", nb, nt) + self.node_bias
        beam_x = batch["beam_element"].x
        beam_g = self._graph_vec(batch["beam_element"], beam_x.shape[0], beam_x.device)
        ei = batch[("mesh_node", "belongs_to_beam", "beam_element")].edge_index
        beam_coords = scatter(node_x[ei[0], :3], ei[1], dim=0,
                              dim_size=beam_x.shape[0], reduce="mean")
        beam_in = torch.cat([beam_x, beam_coords], dim=1)  # 18 + 3
        bt = self.beam_trunk(beam_in).reshape(beam_x.shape[0], 12, self.p)
        bb = branch[beam_g, self.p:]
        pred_force = torch.einsum("np,ncp->nc", bb, bt) + self.beam_bias
        return pred_disp, pred_force


class DeepONetDataset:
    """Wrap V3Dataset and attach frozen design code + node plate aggregates."""

    def __init__(self, base, transform):
        self.base = base
        self.transform = transform
        self.sample_ids = base.sample_ids
        self.rows = base.rows
        self.n_nodes = base.n_nodes
        self.n_beams = base.n_beams
        self._design_index = {}
        for i, row in enumerate(base.rows):
            self._design_index.setdefault(str(row["design_id"]), i)
        self._plate_cache = {}

    def __len__(self):
        return len(self.base)

    def _plate_mean(self, design_id):
        if design_id not in self._plate_cache:
            idx = self._design_index[design_id]
            g = self.base[int(idx)]
            px = g["plate_element"].x.numpy().astype(np.float64)
            pidx = self.base.geometry["plate_node_index"]
            sums = np.zeros((self.n_nodes, 9), dtype=np.float64)
            cnt = np.zeros((self.n_nodes, 1), dtype=np.float64)
            for k in range(pidx.shape[1]):
                np.add.at(sums, pidx[:, k], px)
                np.add.at(cnt, pidx[:, k], 1.0)
            pm = sums / np.maximum(cnt, 1.0)
            self._plate_cache[design_id] = torch.as_tensor(pm, dtype=torch.float32)
        return self._plate_cache[design_id]

    def __getitem__(self, i):
        i = int(i)
        d = self.base[i]
        row = self.base.rows[i]
        code = self.transform.design_feature(str(row["design_id"]))
        d.design_code = torch.as_tensor(np.asarray(code, dtype=np.float32)).view(1, 12)
        d["mesh_node"].plate_mean = self._plate_mean(str(row["design_id"]))
        return d
