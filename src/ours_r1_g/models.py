"""GraphGPS C4 single-factor ablation models (G1 no-RWSE, G2 zero edge geometry, G3 local-only)."""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.r2_round5 import graph as graph_mod
from src.r2_round5 import rwse as rwse_mod
from src.r2_round5.models import Round5GraphGPS, GraphGPSLayer  # read-only reuse

VARIANTS = ("G1", "G2", "G3")


def _forward_blocks_decoders(model, h, info):
    """Shared tail copied from Round5GraphGPS.forward after input h is formed."""
    node_graph = info["node_graph"]
    edge_index = info["edge_index"]
    edge_attr = info.get("_g_edge_attr_override", info["edge_attr"])
    n_graphs = int(node_graph.max().item()) + 1
    counts = torch.bincount(node_graph, minlength=n_graphs)
    if bool((counts <= 0).any()):
        raise ValueError("node_graph has empty graph id")
    if n_graphs == 1 or bool((counts == counts[0]).all()):
        h = model._forward_batch_sorted(h, node_graph, edge_index, edge_attr)
    else:
        h = model._forward_graphs_separate(h, node_graph, edge_index, edge_attr)
    M, B = info["M"], info["B"]
    beam_h = h[M:M + B]
    force_in = torch.cat([beam_h, h[info["beam_i"]], h[info["beam_j"]]], dim=-1)
    disp = model.disp_decoder(h[:M])
    force = model.force_decoder(force_in)
    return disp, force


def _build_rwse_for_model(model, info):
    return rwse_mod.build_batch_rwse(info, cache_dir=getattr(model, "rwse_cache_dir", None))


class GPSLocalOnly(nn.Module):
    """PyG 2.7 GPSConv with only the local branch + FFN retained.

    Mirrors GPSConv.forward local segment exactly:
      h = norm1(x + dropout(GINE(x, edge_index, edge_attr)))
      out = norm3(h + mlp(h))
    No global attention call, no global dropout/residual, no norm2.
    Parameters are moved (not reinitialized) from the full module.
    """
    def __init__(self, gps):
        super().__init__()
        self.channels = int(gps.channels)
        self.conv = gps.conv
        self.mlp = gps.mlp
        self.norm1 = gps.norm1
        self.norm3 = gps.norm3
        self.dropout = float(gps.dropout)
        self.norm_with_batch = bool(gps.norm_with_batch)

    def forward(self, x, edge_index, batch=None, edge_attr=None):
        h = self.conv(x, edge_index, edge_attr=edge_attr)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = h + x
        if self.norm1 is not None:
            if self.norm_with_batch:
                h = self.norm1(h, batch=batch)
            else:
                h = self.norm1(h)
        out = h + self.mlp(h)
        if self.norm3 is not None:
            if self.norm_with_batch:
                out = self.norm3(out, batch=batch)
            else:
                out = self.norm3(out)
        return out


class G1GraphGPS(Round5GraphGPS):
    """Remove all RWSE additive contribution (including rwse_proj bias).

    rwse_proj is retained in registered parameters with requires_grad=False and
    excluded from the optimizer; forward never reads it.
    """
    def __init__(self, resolved):
        super().__init__(resolved)
        self._g_variant = "G1"
        self.rwse_proj.requires_grad_(False)
        for p in self.rwse_proj.parameters():
            p.requires_grad_(False)

    def forward_info(self, info):
        h = self.tokenizer(info)
        # Deliberately no rwse_mod.build_batch_rwse / rwse_proj call.
        return _forward_blocks_decoders(self, h, info)

    def forward(self, batch):
        info = graph_mod.convert_batch(batch, need_edge_attr=True)
        graph_mod.validate_homogeneous_batch(info)
        return self.forward_info(info)


class G2GraphGPS(Round5GraphGPS):
    """Zero the four geometry inputs passed to every GINEConv layer."""
    def __init__(self, resolved):
        super().__init__(resolved)
        self._g_variant = "G2"

    def forward_info(self, info):
        h = self.tokenizer(info)
        h = h + self.rwse_proj(_build_rwse_for_model(self, info))
        zero_edge = torch.zeros_like(info["edge_attr"])
        info2 = dict(info)
        info2["_g_edge_attr_override"] = zero_edge
        return _forward_blocks_decoders(self, h, info2)

    def forward(self, batch):
        info = graph_mod.convert_batch(batch, need_edge_attr=True)
        graph_mod.validate_homogeneous_batch(info)
        return self.forward_info(info)


class G3GraphGPS(Round5GraphGPS):
    """Remove each layer's Performer branch, its dropout/residual, and norm2."""
    def __init__(self, resolved):
        super().__init__(resolved)
        self._g_variant = "G3"
        for blk in self.blocks:
            blk.gps = GPSLocalOnly(blk.gps)

    def forward_info(self, info):
        h = self.tokenizer(info)
        h = h + self.rwse_proj(_build_rwse_for_model(self, info))
        return _forward_blocks_decoders(self, h, info)

    def forward(self, batch):
        info = graph_mod.convert_batch(batch, need_edge_attr=True)
        graph_mod.validate_homogeneous_batch(info)
        return self.forward_info(info)


MODEL_CLASSES = {"G1": G1GraphGPS, "G2": G2GraphGPS, "G3": G3GraphGPS}


def build_g_model(variant, resolved):
    if variant == "G0":
        from src.r2_round5.models import Round5GraphGPS
        m = Round5GraphGPS(resolved)
        m._g_variant = "G0"
        m.rwse_cache_dir = None
        return m
    if variant not in MODEL_CLASSES:
        raise ValueError(f"unknown G variant {variant}")
    m = MODEL_CLASSES[variant](resolved)
    m.rwse_cache_dir = None
    return m


def forward_from_info(model, info, rwse_override=None):
    """Diagnostic helper to run either original or G variant on a converted info dict.

    Production forward() uses convert_batch then forward_info; this helper only
    allows tests to perturb already-converted edge_attr/RWSE inputs without
    altering graph conversion.
    """
    variant = getattr(model, "_g_variant", None)
    if variant == "G0":
        h = model.tokenizer(info)
        rwse = rwse_override if rwse_override is not None else _build_rwse_for_model(model, info)
        h = h + model.rwse_proj(rwse)
        return _forward_blocks_decoders(model, h, info)
    if variant in ("G1", "G2", "G3"):
        return model.forward_info(info)
    raise ValueError("model is not a supported G/G0 GraphGPS instance")


def parameter_report(model):
    params = list(model.named_parameters())
    buffers = list(model.named_buffers())
    frozen = [(n, int(p.numel())) for n, p in params if not p.requires_grad]
    trainable = [(n, int(p.numel())) for n, p in params if p.requires_grad]
    state_keys = list(model.state_dict().keys())
    return {
        "registered_parameter_tensors": len(params),
        "registered_parameter_elements": int(sum(p.numel() for _, p in params)),
        "trainable_parameter_tensors": len(trainable),
        "trainable_parameter_elements": int(sum(n for _, n in trainable)),
        "frozen_parameter_tensors": len(frozen),
        "frozen_parameter_elements": int(sum(n for _, n in frozen)),
        "frozen_parameter_names": [n for n, _ in frozen],
        "buffer_names": [n for n, _ in buffers],
        "buffer_elements": int(sum(int(b.numel()) for _, b in buffers)),
        "state_dict_key_count": len(state_keys),
        "variant": getattr(model, "_g_variant", None),
    }
