"""HGT-global + direct beam broadcast control.

This class deliberately **subclasses** :class:`HGTGlobalBaseline` without
changing it.  The mesh path is byte-for-byte the existing HGT-global path:
mesh-only mean pooling, GRU update, ``global_bcast`` and per-layer mesh gated
residual.  The only addition is applied **after the final HGT layer and before
the force decoder**: the final global broadcast is passed through a separate
gated residual on ``beam_element``.

Why final-only:
  Injecting at every layer would let the modified beam hidden state propagate
  back to mesh through ``beam -> mesh`` reverse edges and change later node
  states / the next global update.  Final-only keeps all earlier beam states
  and the whole mesh path unchanged.  A one-layer smoke run alone cannot prove
  three-layer invariance; the acceptance check uses the formal 3-layer config.

Why a separate control:
  HGT-global's final-layer global update is applied to ``mesh_node`` only, so
  the final ``beam_element`` hidden state (and therefore ``force_decoder``)
  never sees the current global state.  This control isolates the effect of
  making the beam readout directly global-aware, without changing the global
  generator, pooling, GRU, broadcast projection or decoder.

No plate broadcast is added.  No output head, loss or training budget changes.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hgt_global import (
    HGTGlobalBaseline,
    GlobalBroadcastFusion,
    EDGE_TYPES,
)


def derive_beam_init_seed(seed: int) -> int:
    """Stable seed stream for the extra beam gate (independent of build order)."""
    value = (int(seed) * 1000003 + 211) % (2 ** 31 - 1)
    return value if value else 1


class HGTGlobalBeamBaseline(HGTGlobalBaseline):
    """HGT-global plus the same global broadcast on beam elements.

    Args:
        Same as :class:`HGTGlobalBaseline`.
        beam_init_seed: optional override for the beam-gate stream.  When
            ``init_seed`` is given, the default is
            ``derive_beam_init_seed(init_seed)``.
    """

    def __init__(self, *args, beam_init_seed: Optional[int] = None,
                 beam_enabled: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        if self.global_mode != "mesh_global":
            raise ValueError(
                "HGTGlobalBeamBaseline requires global_mode='mesh_global'; "
                f"got {self.global_mode!r}"
            )
        # beam_enabled=False is a diagnostic control only: it keeps the exact
        # HGT-global outputs with the same weights and does not create a variant.
        self.beam_enabled = bool(beam_enabled)
        self.beam_broadcast = True
        self.beam_init_seed = (
            None if self.init_seed is None else
            int(beam_init_seed if beam_init_seed is not None
                else derive_beam_init_seed(self.init_seed))
        )
        if self.beam_init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.beam_init_seed)
                self.beam_fusion = GlobalBroadcastFusion(
                    hidden_dim=self.hidden_dim, method=self.global_fusion)
        else:
            self.beam_fusion = GlobalBroadcastFusion(
                hidden_dim=self.hidden_dim, method=self.global_fusion)

    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Same as HGT-global, plus beam gated residual from the same global."""
        device = batch["mesh_node"].x.device
        if self.global_mode == "off" or not self.beam_enabled:
            self.beam_fusion._last_gate = None
        if self.global_mode == "off":
            self.fusion._last_gate = None

        x_dict: Dict[str, torch.Tensor] = {
            "mesh_node": self.mesh_encoder(batch["mesh_node"].x),
            "beam_element": self.beam_encoder(batch["beam_element"].x),
            "plate_element": self.plate_encoder(batch["plate_element"].x),
        }
        edge_index_dict = {}
        for et in EDGE_TYPES:
            edge_index_dict[et] = batch[et].edge_index

        mesh_vec = batch["mesh_node"].batch
        beam_vec = batch["beam_element"].batch
        B = int(mesh_vec.max().item()) + 1
        g_prev = torch.zeros(B, self.hidden_dim, device=device)

        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: self._activation(v) for k, v in x_dict.items()}
            x_dict = {
                k: F.dropout(v, p=self.dropout, training=self.training)
                for k, v in x_dict.items()
            }
            if self.use_layer_norm:
                x_dict = {k: self.layer_norms[k](v) for k, v in x_dict.items()}

            if self.global_mode != "off":
                h_mesh = x_dict["mesh_node"]
                g_pooled = self._pool_mesh_global(h_mesh, mesh_vec)
                g_new = self.global_cell(g_pooled, g_prev)
                g_prev = g_new
                # Mesh path unchanged: same broadcast and same mesh fusion.
                broadcast = self.global_bcast(g_new)[mesh_vec]
                x_dict["mesh_node"] = self.fusion(h_mesh, broadcast)

        # Narrow direct-beam control: inject the FINAL global only after all
        # HGT layers, immediately before the force decoder.  The beam hidden
        # states used by earlier layers are untouched, so reverse beam->mesh
        # edges cannot feed the new branch back into later node/global updates.
        if self.beam_enabled and self.global_mode != "off":
            beam_broadcast = self.global_bcast(g_prev)[beam_vec]
            x_dict["beam_element"] = self.beam_fusion(
                x_dict["beam_element"], beam_broadcast)

        pred_disp = self.disp_decoder(x_dict["mesh_node"])
        pred_force = self.force_decoder(x_dict["beam_element"])

        self._last_global_stats = {
            "global_mode": self.global_mode,
            "global_fusion": self.global_fusion,
            "n_graphs": B,
            "gate_stats": (
                None if self.global_fusion != "gated_residual"
                else {
                    "mean": float(self.fusion._last_gate.mean().item()),
                    "std": float(self.fusion._last_gate.std().item()),
                }
                if getattr(self.fusion, "_last_gate", None) is not None
                else None
            ),
            "beam_gate_stats": (
                None if self.global_fusion != "gated_residual"
                else {
                    "mean": float(self.beam_fusion._last_gate.mean().item()),
                    "std": float(self.beam_fusion._last_gate.std().item()),
                }
                if getattr(self.beam_fusion, "_last_gate", None) is not None
                else None
            ),
        }
        return pred_disp, pred_force

    def get_beam_gate_stats(self) -> Optional[Dict]:
        stats = getattr(self, "_last_global_stats", None) or {}
        return stats.get("beam_gate_stats")
