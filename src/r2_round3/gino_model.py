"""T3 adaptation of GINO (Graph Integral Neural Operator).

Official reference: neuraloperator/neuraloperator, commit
a6648eeeb60fe0837f2d7d021517a945a159a0c8, neuralop/models/gino.py (MIT).
Because the upstream package/torchdiffeq dependencies are not available in the
server environment, this is a traceable pure-PyTorch adaptation of the three
core mechanisms:

  * input local graph-kernel integral from entities to a regular 3D latent grid;
  * 3D spectral convolution (real FFT on the last axis, complex low-mode
    weights including positive/negative frequencies on full-FFT axes);
  * output local graph-kernel integral from the latent grid to node/beam query
    points.

Differences from upstream (T3 adaptation): entity tokenizer/decoders are this
project's shared entity tokens; normalized [0,1] per-axis geometry coordinates
are used for the radius neighborhoods (original physical coordinates remain in
the node/beam/plate feature inputs); per-graph loop replaces graph batching;
no pretrained weights.  Empty latent sites use a safe zero mean reduction.
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.baselines.decoders import MLPHead
from src.models.strong_baselines._tokens import EntityTokens

from . import geometry as geom_mod


class SpectralConv3d(nn.Module):
    """3D spectral convolution using rFFT on the real last axis.

    Axes (-3,-2) use full complex frequencies and retain the m0/m1 lowest
    |frequency| bands (including positive and negative frequencies); the last
    axis (-1) uses the real-FFT half spectrum and retains the first m2 modes.
    Complex weights are stored for every retained mode triple.
    """

    def __init__(self, in_channels: int, out_channels: int, modes, grid):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.grid = tuple(int(x) for x in grid)
        raw = [int(x) for x in modes]
        self.requested_modes = tuple(raw)
        self.modes = (
            min(raw[0], self.grid[0]),
            min(raw[1], self.grid[1]),
            min(raw[2], self.grid[2] // 2 + 1),
        )
        self.idx0 = self._low_indices(self.grid[0], self.modes[0])
        self.idx1 = self._low_indices(self.grid[1], self.modes[1])
        self.idx2 = list(range(self.modes[2]))
        self.idx0_t = torch.tensor(self.idx0, dtype=torch.long)
        self.idx1_t = torch.tensor(self.idx1, dtype=torch.long)
        scale = 1.0 / math.sqrt(self.in_channels * self.out_channels)
        shape = (self.in_channels, self.out_channels,
                 self.modes[0], self.modes[1], self.modes[2])
        real = torch.randn(shape) * scale
        imag = torch.randn(shape) * scale
        self.weight = nn.Parameter(torch.complex(real, imag))

    @staticmethod
    def _low_indices(length: int, m: int) -> List[int]:
        if m >= length:
            return list(range(length))
        order = sorted(range(length), key=lambda k: (min(k, length - k), k))
        return sorted(order[:m])

    @property
    def effective_modes(self):
        return tuple(self.modes)

    @property
    def retained_frequency_shapes(self):
        return (len(self.idx0), len(self.idx1), len(self.idx2))

    @property
    def frequency_indices(self):
        return {"axis0_full_fft": list(self.idx0),
                "axis1_full_fft": list(self.idx1),
                "axis2_rfft_nonnegative": list(self.idx2)}

    def forward(self, x):
        # x: [B, C, X, Y, Z]
        B, C, X, Y, Z = x.shape
        if (X, Y, Z) != self.grid:
            raise ValueError(f"grid mismatch {x.shape[-3:]} != {self.grid}")
        x_ft = torch.fft.rfftn(x, dim=(-3, -2, -1))
        idx0 = self.idx0_t.to(x.device)
        idx1 = self.idx1_t.to(x.device)
        sub = x_ft[:, :, idx0][:, :, :, idx1][:, :, :, :, :self.modes[2]]
        # sub: [B, C, m0, m1, m2]
        out_sub = torch.einsum("bixyz,ioxyz->boxyz", sub, self.weight)
        out_ft = torch.zeros(B, self.out_channels, X, Y, Z // 2 + 1,
                             dtype=x_ft.dtype, device=x.device)
        # Scatter back into the low-frequency slots selected above.
        index = torch.empty(0)
        # assign via index_copy on flattened spatial-frequency slices
        grid_shape = (X, Y, Z // 2 + 1)
        flat = torch.zeros(B, self.out_channels, X * Y * (Z // 2 + 1),
                           dtype=x_ft.dtype, device=x.device)
        lin = (idx0[:, None, None] * (Y * (Z // 2 + 1))
               + idx1[None, :, None] * (Z // 2 + 1)
               + torch.arange(self.modes[2], device=x.device)[None, None, :])
        lin = lin.reshape(-1)
        flat[:, :, lin] = out_sub.reshape(B, self.out_channels, -1)
        out_ft = flat.reshape(B, self.out_channels, *grid_shape)
        return torch.fft.irfftn(out_ft, s=(X, Y, Z), dim=(-3, -2, -1))


class FNOBlock(nn.Module):
    def __init__(self, width: int, modes, grid, activation: str = "gelu"):
        super().__init__()
        self.spectral = SpectralConv3d(width, width, modes, grid)
        self.pointwise = nn.Conv3d(width, width, kernel_size=1)
        self.act = {"gelu": nn.GELU(), "relu": nn.ReLU(),
                    "silu": nn.SiLU()}.get(activation.lower(), nn.GELU())

    def forward(self, x):
        return self.act(self.spectral(x) + self.pointwise(x))


class GINOBaseline(nn.Module):
    version = "t3_gino_adaptation_20261215"

    def __init__(self, resolved: dict, geometry=None):
        super().__init__()
        self.resolved_meta = {
            "model": "gino",
            "config_id": resolved.get("config_id"),
            "grid": list(resolved["grid"]),
            "modes": list(resolved["modes"]),
            "fno_width": int(resolved["fno_width"]),
            "fno_layers": int(resolved["fno_layers"]),
            "radius_factor": float(resolved["fixed"].get("radius_factor", 1.02)),
        }
        self.grid = tuple(int(x) for x in resolved["grid"])
        self.modes = tuple(int(x) for x in resolved["modes"])
        self.hidden_dim = int(resolved["hidden_dim"])
        self.fno_width = int(resolved["fno_width"])
        self.fno_layers = int(resolved["fno_layers"])
        self.dropout = float(resolved["dropout"])
        self.decoder_hidden_dims = list(resolved["decoder_hidden_dims"])
        self.decoder_norm = str(resolved["decoder_norm"])
        if geometry is None:
            geometry = geom_mod.get_t3_geometry(
                self.grid, float(resolved["fixed"].get("radius_factor", 1.02)))
        self.geometry = geometry
        if tuple(self.geometry.grid) != self.grid:
            raise ValueError("geometry grid mismatch")
        self.input_radius = self.geometry.radius
        self.output_radius = self.geometry.radius
        self.input_kernel_hidden = int(resolved["fixed"].get("gno_kernel_hidden", 32))
        self.tokenizer = EntityTokens(15, 18, 9, self.hidden_dim, self.dropout)
        self.input_kernel = nn.Sequential(
            nn.Linear(3 + self.hidden_dim, self.input_kernel_hidden),
            nn.GELU(),
            nn.Linear(self.input_kernel_hidden, self.input_kernel_hidden),
            nn.GELU(),
            nn.Linear(self.input_kernel_hidden, self.hidden_dim),
        )
        self.output_kernel = nn.Sequential(
            nn.Linear(3 + self.hidden_dim, self.input_kernel_hidden),
            nn.GELU(),
            nn.Linear(self.input_kernel_hidden, self.input_kernel_hidden),
            nn.GELU(),
            nn.Linear(self.input_kernel_hidden, self.hidden_dim),
        )
        self.grid_in = nn.Linear(self.hidden_dim, self.fno_width)
        self.fno_blocks = nn.ModuleList([
            FNOBlock(self.fno_width, self.modes, self.grid,
                     resolved["fixed"].get("fno_activation", "gelu"))
            for _ in range(self.fno_layers)
        ])
        self.grid_out = nn.Linear(self.fno_width, self.hidden_dim)
        self.disp_decoder = MLPHead(self.hidden_dim, 6, self.decoder_hidden_dims,
                                    self.dropout, "gelu", False,
                                    norm=self.decoder_norm)
        self.force_decoder = MLPHead(self.hidden_dim, 12, self.decoder_hidden_dims,
                                     self.dropout, "gelu", False,
                                     norm=self.decoder_norm)
        self._tensor_cache = {}
        self.effective_modes = [
            tuple(blk.spectral.effective_modes) for blk in self.fno_blocks]
        self.mode_frequency_shapes = [
            tuple(blk.spectral.retained_frequency_shapes)
            for blk in self.fno_blocks]
        self.mode_frequency_indices = [
            blk.spectral.frequency_indices for blk in self.fno_blocks]
        self.mode_semantics = {
            "requested": list(self.modes),
            "axes0_1": "full complex FFT along RFFT-supported axes 0/1; keep m lowest |k| signed frequencies",
            "axis2": "real last dimension uses rFFT nonnegative slots 0..m2-1 (single conversion; requested m2 capped at Z//2+1)",
            "fft_call": "torch.fft.rfftn(x, dim=(-3,-2,-1)); inverse irfftn with original grid shape",
            "effective_modes": [list(x) for x in self.effective_modes],
            "frequency_indices_layer0": self.mode_frequency_indices[0],
        }

    def _geom_tensors(self, device):
        key = str(device)
        if key not in self._tensor_cache:
            self._tensor_cache[key] = self.geometry.to_tensors(device)
        return self._tensor_cache[key]

    @staticmethod
    def _segment_mean(values, index, counts, size):
        out = torch.zeros(size, values.shape[1], dtype=values.dtype,
                          device=values.device)
        out.index_add_(0, index, values)
        return out / counts.clamp(min=1.0).unsqueeze(-1)

    def _gno_in(self, entities, geom):
        src = entities[geom["input_entity_idx"]]
        rel = geom["grid_coords"][geom["input_grid_idx"]] - \
            geom["input_coords"][geom["input_entity_idx"]]
        edge_feat = self.input_kernel(torch.cat([rel, src], dim=-1))
        return self._segment_mean(edge_feat, geom["input_grid_idx"],
                                  geom["input_counts"], self.geometry.n_grid)

    def _gno_out(self, grid_feat, geom):
        src = grid_feat[geom["output_grid_idx"]]
        rel = geom["query_coords"][geom["output_query_idx"]] - \
            geom["grid_coords"][geom["output_grid_idx"]]
        edge_feat = self.output_kernel(torch.cat([rel, src], dim=-1))
        return self._segment_mean(edge_feat, geom["output_query_idx"],
                                  geom["output_counts"], self.geometry.n_query)

    def _grid_fno(self, grid_feat):
        # grid_feat: [Ngrid, hidden]
        g = self.grid_in(grid_feat)
        x = g.reshape(*self.grid, self.fno_width).permute(3, 0, 1, 2).unsqueeze(0)
        for blk in self.fno_blocks:
            x = blk(x)
        x = x.squeeze(0).permute(1, 2, 3, 0).reshape(-1, self.fno_width)
        return self.grid_out(x)

    def forward(self, batch):
        tok = self.tokenizer(batch)
        tokens = tok["tokens"]
        graph = tok["graph"]
        device = tokens.device
        geom = self._geom_tensors(device)
        n_mesh_total = batch["mesh_node"].x.shape[0]
        n_beam_total = batch["beam_element"].x.shape[0]
        out_disp = torch.zeros(n_mesh_total, 6, dtype=tokens.dtype, device=device)
        out_force = torch.zeros(n_beam_total, 12, dtype=tokens.dtype, device=device)
        n_graphs = int(graph.max().item()) + 1 if graph.numel() else 1
        mesh_batch = batch["mesh_node"].batch
        beam_batch = batch["beam_element"].batch
        if mesh_batch is None:
            mesh_batch = torch.zeros(n_mesh_total, dtype=torch.long, device=device)
        if beam_batch is None:
            beam_batch = torch.zeros(n_beam_total, dtype=torch.long, device=device)
        for b in range(n_graphs):
            sel = graph == b
            h = tokens[sel]
            if h.shape[0] != self.geometry.n_input:
                raise RuntimeError(f"graph {b}: token count {h.shape[0]} != "
                                   f"{self.geometry.n_input}")
            g = self._gno_in(h, geom)
            g = self._grid_fno(g)
            q = self._gno_out(g, geom)
            node_h = q[:self.geometry.n_mesh]
            beam_h = q[self.geometry.n_mesh:self.geometry.n_mesh + self.geometry.n_beam]
            mesh_idx = torch.nonzero(mesh_batch == b, as_tuple=False).flatten()
            beam_idx = torch.nonzero(beam_batch == b, as_tuple=False).flatten()
            if mesh_idx.numel() != self.geometry.n_mesh or \
                    beam_idx.numel() != self.geometry.n_beam:
                raise RuntimeError("graph entity count mismatch")
            out_disp[mesh_idx] = self.disp_decoder(node_h)
            out_force[beam_idx] = self.force_decoder(beam_h)
        return out_disp, out_force
