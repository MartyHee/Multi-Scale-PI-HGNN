"""HGT-global with a final-layer, gated regional residual.

Two readout variants share every regional module except the query/key readout:

  * ``region_uniform``: one graph-level regional summary (V2 readout).
  * ``region_entity``: per-entity single-head query over the same tokens (V3
    readout).

Design boundaries
-----------------
* The original HGT-global path is kept verbatim: three HGT layers, mesh-only
  GRU global state, per-layer gated broadcast, and both decoders.  The regional
  branch is applied **only after the final layer and before the decoders**.
* Region tokens, q/FiLM conditioning, value projection, output projection,
  fusion and initialization are shared between the two variants.  Only the
  mean-vs-query readout differs.
* The branch is end-to-end (no detach).  Mesh and beam residual gates are
  scalar parameters initialized to zero, so at initialization the model is
  exactly HGT-global.  ``region_enabled=False`` restores the original model at
  any time.  This does **not** guarantee that a trained model cannot degrade;
  it only guarantees an exact off/zero-gate path.
* No loss, output-head or budget changes.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from .hgt_global import HGTGlobalBaseline
from .hgt_regional import RegionalContext, derive_context_init_seed


class HGTGlobalRegionResidual(HGTGlobalBaseline):
    """HGT-global + final-layer regional residual (uniform or entity readout)."""

    VARIANTS = ("region_uniform", "region_entity")

    def __init__(
        self,
        *args,
        variant: str = "region_uniform",
        num_regions: int = 8,
        context_init_seed: Optional[int] = None,
        region_enabled: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if self.global_mode != "mesh_global":
            raise ValueError(
                "HGTGlobalRegionResidual requires global_mode='mesh_global'; "
                f"got {self.global_mode!r}"
            )
        if variant not in self.VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; options {self.VARIANTS}")
        self.variant = str(variant)
        self.num_regions = int(num_regions)
        self.region_enabled = bool(region_enabled)
        self.context_init_seed = (
            None if self.init_seed is None else
            int(context_init_seed if context_init_seed is not None
                else derive_context_init_seed(self.init_seed))
        )
        if self.context_init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.context_init_seed)
                self.context = RegionalContext(
                    hidden_dim=self.hidden_dim,
                    mesh_feat_dim=self.mesh_encoder.in_features,
                    beam_feat_dim=self.beam_encoder.in_features,
                    plate_feat_dim=self.plate_encoder.in_features,
                    variant=self.variant,
                    num_regions=self.num_regions,
                )
        else:
            self.context = RegionalContext(
                hidden_dim=self.hidden_dim,
                mesh_feat_dim=self.mesh_encoder.in_features,
                beam_feat_dim=self.beam_encoder.in_features,
                plate_feat_dim=self.plate_encoder.in_features,
                variant=self.variant,
                num_regions=self.num_regions,
            )

        # Zero-initialized scalar residual gates.  They are the only new
        # parameters besides the shared regional context modules.
        self.residual_gate_mesh = nn.Parameter(torch.zeros(1))
        self.residual_gate_beam = nn.Parameter(torch.zeros(1))
        self._last_region_stats: Optional[Dict] = None

    @staticmethod
    def _relative_residual(
        effective: torch.Tensor,
        hidden: torch.Tensor,
        batch_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Per-graph ||effective|| / ||hidden|| (safe denominator)."""
        num = scatter((effective * effective).sum(dim=1), batch_vec,
                      dim=0, reduce="sum").clamp(min=0.0).sqrt()
        den = scatter((hidden * hidden).sum(dim=1), batch_vec,
                      dim=0, reduce="sum").clamp(min=0.0).sqrt().clamp(min=1e-12)
        return num / den

    def _region_delta(
        self,
        x_dict: Dict[str, torch.Tensor],
        batch,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(delta_mesh, delta_beam)`` from the final hidden states."""
        h_m = x_dict["mesh_node"]
        h_b = x_dict["beam_element"]
        h_p = x_dict["plate_element"]
        m_ptr = batch["mesh_node"].ptr
        b_ptr = batch["beam_element"].ptr
        p_ptr = batch["plate_element"].ptr

        q = self.context.summary_descriptor(batch)
        regions = self.context.build_regions(batch)
        if self.variant == "region_uniform":
            c = self.context._uniform_context(
                q, regions, h_m, h_b, h_p, m_ptr, b_ptr, p_ptr)
            c_m = c[batch["mesh_node"].batch]
            c_b = c[batch["beam_element"].batch]
        else:
            c_m, c_b, _ = self.context._entity_context(
                q, regions, h_m, h_b, h_p, m_ptr, b_ptr, p_ptr)

        fused_m = self.context._fuse(h_m, c_m)
        fused_b = self.context._fuse(h_b, c_b)
        return fused_m - h_m, fused_b - h_b

    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with the original HGT-global path plus a final residual."""
        x_dict = self.encode(batch)
        if not self.region_enabled:
            self._last_region_stats = {
                "variant": self.variant,
                "enabled": False,
                "gate_mesh": float(self.residual_gate_mesh.item()),
                "gate_beam": float(self.residual_gate_beam.item()),
            }
            return (self.disp_decoder(x_dict["mesh_node"]),
                    self.force_decoder(x_dict["beam_element"]))

        delta_m, delta_b = self._region_delta(x_dict, batch)
        h_m = x_dict["mesh_node"]
        h_b = x_dict["beam_element"]
        eff_m = self.residual_gate_mesh * delta_m
        eff_b = self.residual_gate_beam * delta_b
        x_dict["mesh_node"] = h_m + eff_m
        x_dict["beam_element"] = h_b + eff_b

        m_vec = batch["mesh_node"].batch
        b_vec = batch["beam_element"].batch
        rel_m = self._relative_residual(eff_m, h_m, m_vec)
        rel_b = self._relative_residual(eff_b, h_b, b_vec)
        self._last_region_stats = {
            "variant": self.variant,
            "enabled": True,
            "n_graphs": int(m_vec.max().item()) + 1,
            "gate_mesh": float(self.residual_gate_mesh.item()),
            "gate_beam": float(self.residual_gate_beam.item()),
            "residual_mesh_abs_mean": float(delta_m.abs().mean().item()),
            "residual_beam_abs_mean": float(delta_b.abs().mean().item()),
            "effective_mesh_abs_mean": float(eff_m.abs().mean().item()),
            "effective_beam_abs_mean": float(eff_b.abs().mean().item()),
            "effective_mesh_rel_mean": float(rel_m.mean().item()),
            "effective_mesh_rel_max": float(rel_m.max().item()),
            "effective_beam_rel_mean": float(rel_b.mean().item()),
            "effective_beam_rel_max": float(rel_b.max().item()),
            "finite": bool(torch.isfinite(eff_m).all() and torch.isfinite(eff_b).all()),
        }
        return (self.disp_decoder(x_dict["mesh_node"]),
                self.force_decoder(x_dict["beam_element"]))

    def get_region_stats(self) -> Optional[Dict]:
        """Effective residual diagnostics from the most recent forward."""
        return self._last_region_stats
