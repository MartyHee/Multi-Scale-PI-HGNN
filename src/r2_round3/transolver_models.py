"""T3 adaptations of Transolver original and Transolver++ (THUML, MIT).

Original Transolver (ICML 2024, irregular-mesh Physics Attention):
  * separate slice projection ``in_project_x`` and aggregate projection
    ``in_project_fx``;
  * per-head learnable scalar temperature;
  * deterministic soft assignment ``softmax(slice_logits / temperature)``
    on the slice axis (no Gumbel);
  * mass denominator ``sum_N w`` and ``sum_N w * fx``;
  * per-head slice Q/K/V scaled dot-product attention, deslice with original
    slice weights, output projection, pre-LN residual + FFN.

Transolver++ (ICML 2025, Eidetic Physics Attention; official file
``thuml/Transolver_plus`` commit d5a23bc7... ``models/Transolver_plus.py``):
  * single ``in_project_x`` -> per-head tokens;
  * per-point/per-head adaptive temperature MLP + bias, floor 0.01;
  * train-time Gumbel-softmax on slice logits; official eval also samples but
    this round pre-registers ``gumbel_mode='train_only'``: training keeps
    noise, validation/reload/future tests use noiseless softmax;
  * mass denominator, per-head SDPA, deslice with original weights;
  * single-card: official distributed all-reduce is omitted (no-op for one
    graph/card); per-graph loop prevents cross-graph mixing.

Both versions share the project entity tokenizer, readout MLP heads, Adam/
FP32/grad-clip budget and 200-epoch/patience-15 schedule.  Readout heads use
LayerNorm explicitly (no BatchNorm running-stat / accumulation ambiguity).
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.baselines.decoders import MLPHead
from src.models.strong_baselines._tokens import EntityTokens


def gumbel_softmax(logits: torch.Tensor, tau: torch.Tensor, hard: bool = False):
    u = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(u + 1e-8) + 1e-8)
    y = (logits + gumbel_noise) / tau
    y = F.softmax(y, dim=-1)
    if hard:
        _, idx = y.max(dim=-1)
        hard_y = torch.zeros_like(y).scatter_(-1, idx.unsqueeze(-1), 1.0)
        y = (hard_y - y).detach() + y
    return y


class PhysicsAttentionOriginal(nn.Module):
    version = "transolver_original_t3"

    def __init__(self, dim: int, heads: int = 4, dim_head: Optional[int] = None,
                 slice_num: int = 64, dropout: float = 0.0):
        super().__init__()
        dim_head = int(dim_head or dim // heads)
        if dim_head * heads != dim:
            raise ValueError("dim_head * heads != dim")
        self.heads = heads
        self.dim_head = dim_head
        self.slice_num = int(slice_num)
        self.scale = dim_head ** -0.5
        inner = dim_head * heads
        self.in_project_x = nn.Linear(dim, inner)
        self.in_project_fx = nn.Linear(dim, inner)
        self.in_project_slice = nn.Linear(dim_head, self.slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)
        self.temperature = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head) \
            .permute(0, 2, 1, 3).contiguous()
        fx_mid = self.in_project_fx(x).reshape(B, N, self.heads, self.dim_head) \
            .permute(0, 2, 1, 3).contiguous()
        logits = self.in_project_slice(x_mid) / self.temperature
        slice_weights = torch.softmax(logits, dim=-1)
        slice_norm = slice_weights.sum(dim=2)
        slice_token = torch.einsum("bhnc,bhng->bhgc", fx_mid, slice_weights)
        slice_token = slice_token / ((slice_norm + 1e-5)[:, :, :, None]
                                     .expand(-1, -1, -1, self.dim_head))
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale,
                             dim=-1)
        out_slice = torch.matmul(attn, v)
        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice, slice_weights)
        out_x = out_x.permute(0, 2, 1, 3).reshape(B, N, self.heads * self.dim_head)
        return self.to_out(out_x)


class PhysicsAttentionPlus(nn.Module):
    version = "transolver_plus_eidetic_t3"

    def __init__(self, dim: int, heads: int = 4, dim_head: Optional[int] = None,
                 slice_num: int = 64, dropout: float = 0.0,
                 gumbel_mode: str = "train_only", ada_temp_min: float = 0.01):
        super().__init__()
        if gumbel_mode not in ("train_only", "always", "off"):
            raise ValueError(f"unknown gumbel_mode {gumbel_mode!r}")
        dim_head = int(dim_head or dim // heads)
        if dim_head * heads != dim:
            raise ValueError("dim_head * heads != dim")
        self.heads = heads
        self.dim_head = dim_head
        self.slice_num = int(slice_num)
        self.gumbel_mode = gumbel_mode
        self.ada_temp_min = float(ada_temp_min)
        inner = dim_head * heads
        self.bias = nn.Parameter(torch.ones([1, heads, 1, 1]) * 0.5)
        self.proj_temperature = nn.Sequential(
            nn.Linear(dim_head, self.slice_num), nn.GELU(),
            nn.Linear(self.slice_num, 1), nn.GELU())
        self.in_project_x = nn.Linear(dim, inner)
        self.in_project_slice = nn.Linear(dim_head, self.slice_num)
        torch.nn.init.orthogonal_(self.in_project_slice.weight)
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        x_mid = self.in_project_x(x).reshape(B, N, self.heads, self.dim_head) \
            .permute(0, 2, 1, 3).contiguous()
        temperature = torch.clamp(
            self.proj_temperature(x_mid) + self.bias, min=self.ada_temp_min)
        logits = self.in_project_slice(x_mid)
        use_gumbel = (self.gumbel_mode == "always" or
                      (self.gumbel_mode == "train_only" and self.training))
        if use_gumbel:
            w = gumbel_softmax(logits, temperature)
        else:
            w = torch.softmax(logits / temperature, dim=-1)
        slice_norm = w.sum(dim=2)
        slice_token = torch.einsum("bhnc,bhng->bhgc", x_mid, w)
        slice_token = slice_token / ((slice_norm + 1e-5)[:, :, :, None]
                                     .expand(-1, -1, -1, self.dim_head))
        q = self.to_q(slice_token)
        k = self.to_k(slice_token)
        v = self.to_v(slice_token)
        out_slice = F.scaled_dot_product_attention(q, k, v)
        out_x = torch.einsum("bhgc,bhng->bhnc", out_slice, w)
        out_x = out_x.permute(0, 2, 1, 3).reshape(B, N, self.heads * self.dim_head)
        return self.to_out(out_x)


class TransolverBlock(nn.Module):
    def __init__(self, dim: int, heads: int, slice_num: int, dropout: float,
                 attention_cls, mlp_ratio: float = 2.0, **attn_kwargs):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = attention_cls(dim, heads, dim // heads, slice_num,
                                  dropout, **attn_kwargs)
        self.ln_2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.ln_1(x).unsqueeze(0)).squeeze(0)
        x = x + self.mlp(self.ln_2(x))
        return x


class _EntityTransolverBase(nn.Module):
    attention_cls = None
    version = "base"

    def __init__(self, hidden_dim=64, n_layers=4, heads=4, n_slices=32,
                 dropout=0.1, mlp_ratio=2.0,
                 decoder_hidden_dims: Optional[List[int]] = None,
                 decoder_norm: str = "layer", **attn_kwargs):
        super().__init__()
        if decoder_hidden_dims is None:
            decoder_hidden_dims = [64, 32]
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.heads = int(heads)
        self.n_slices = int(n_slices)
        self.dropout = float(dropout)
        self.mlp_ratio = float(mlp_ratio)
        self.tokenizer = EntityTokens(15, 18, 9, self.hidden_dim, self.dropout)
        self.blocks = nn.ModuleList([
            TransolverBlock(self.hidden_dim, self.heads, self.n_slices,
                            self.dropout, self.attention_cls,
                            mlp_ratio=self.mlp_ratio, **attn_kwargs)
            for _ in range(self.n_layers)
        ])
        self.disp_decoder = MLPHead(self.hidden_dim, 6, list(decoder_hidden_dims),
                                    self.dropout, "gelu", False, norm=decoder_norm)
        self.force_decoder = MLPHead(self.hidden_dim, 12, list(decoder_hidden_dims),
                                     self.dropout, "gelu", False, norm=decoder_norm)

    def forward(self, batch):
        tok = self.tokenizer(batch)
        x, graph = tok["tokens"], tok["graph"]
        out = torch.empty_like(x)
        n_graphs = int(graph.max().item()) + 1 if graph.numel() else 1
        for b in range(n_graphs):
            sel = graph == b
            if not bool(sel.any()):
                continue
            h = x[sel]
            for blk in self.blocks:
                h = blk(h)
            out[sel] = h
        n_mesh, n_beam = tok["n_mesh"], tok["n_beam"]
        if n_mesh + n_beam > out.shape[0]:
            raise RuntimeError("token/entity count mismatch")
        return (self.disp_decoder(out[:n_mesh]),
                self.force_decoder(out[n_mesh:n_mesh + n_beam]))


class TransolverOriginalBaseline(_EntityTransolverBase):
    attention_cls = PhysicsAttentionOriginal
    version = "t3_transolver_original_20261215"

    def __init__(self, hidden_dim=64, n_layers=4, heads=4, n_slices=32,
                 dropout=0.1, mlp_ratio=2.0,
                 decoder_hidden_dims: Optional[List[int]] = None,
                 decoder_norm: str = "layer"):
        super().__init__(hidden_dim=hidden_dim, n_layers=n_layers, heads=heads,
                         n_slices=n_slices, dropout=dropout, mlp_ratio=mlp_ratio,
                         decoder_hidden_dims=decoder_hidden_dims,
                         decoder_norm=decoder_norm)
        self.gumbel_mode = "off"


class TransolverPlusBaseline(_EntityTransolverBase):
    attention_cls = PhysicsAttentionPlus
    version = "t3_transolver_plus_20261215"

    def __init__(self, hidden_dim=64, n_layers=4, heads=4, n_slices=32,
                 dropout=0.1, mlp_ratio=2.0,
                 gumbel_mode: str = "train_only", ada_temp_min: float = 0.01,
                 decoder_hidden_dims: Optional[List[int]] = None,
                 decoder_norm: str = "layer"):
        super().__init__(hidden_dim=hidden_dim, n_layers=n_layers, heads=heads,
                         n_slices=n_slices, dropout=dropout, mlp_ratio=mlp_ratio,
                         decoder_hidden_dims=decoder_hidden_dims,
                         decoder_norm=decoder_norm,
                         gumbel_mode=gumbel_mode, ada_temp_min=ada_temp_min)
        self.gumbel_mode = gumbel_mode
        self.ada_temp_min = float(ada_temp_min)
