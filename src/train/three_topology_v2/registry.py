"""Model factory for the three-topology v2 baselines.

Gradient models reuse the verified implementations in ``src.models.baselines``.
All are constructed with ``beam_feat_dim=15`` (the v2 encoding).  Classical
ML models are handled separately in ``ml_baselines``.
"""

from __future__ import annotations

from typing import Any, Dict

GRADIENT_MODELS = {
    "mlp", "hgt_global", "hgt", "rgcn", "gcn", "gat", "graphsage", "gin",
    "edge_aware_mpnn", "spectral_lift",
    # 2026-11-26 strong-baseline / mechanism batch additions
    "hgt_global_off", "hgt_capmatch", "fullfield_mlp", "fullfield_query_mlp",
    "meshgraphnet", "transolver", "linearno",
    "meshgraphnet_explore", "transolver_plus_explore", "linearno_explore",
    # 2026-11-29 regional-context development variants
    "hgt_global_beam", "hgt_ctx_pool", "hgt_ctx_region", "hgt_ctx_entity",
    # 2026-11-30 global-path + final regional residual (two readouts)
    "hgt_global_region_uniform", "hgt_global_region_entity",
    # 2026-11-30 T3 V3 focused ablations
    "v3_constant_descriptor", "v3_random_membership",
    # 2026-12-03 stage-2 explicit load-token variants
    "v3_load_region", "v3_load_global", "v3_load_region_mesh",
}
NON_GRADIENT_MODELS = {"ridge", "hist_gb"}


def build_gradient_model(name: str, cfg: Dict[str, Any]):
    name = name.lower()
    if name == "mlp":
        from src.models.baselines.mlp_baseline import MLPBaseline
        return MLPBaseline(**cfg)
    if name == "hgt_global":
        from src.models.baselines.hgt_global import HGTGlobalBaseline
        return HGTGlobalBaseline(**cfg)
    if name == "hgt_global_off":
        from src.models.baselines.hgt_global import HGTGlobalBaseline
        cfg = dict(cfg)
        cfg["global_mode"] = "off"
        return HGTGlobalBaseline(**cfg)
    if name == "hgt_global_beam":
        from src.models.baselines.hgt_global_beam import HGTGlobalBeamBaseline
        return HGTGlobalBeamBaseline(**cfg)
    if name in ("hgt_ctx_pool", "hgt_ctx_region", "hgt_ctx_entity"):
        from src.models.baselines.hgt_regional import HGTRegionalBaseline
        return HGTRegionalBaseline(**cfg)
    if name in ("hgt_global_region_uniform", "hgt_global_region_entity"):
        from src.models.baselines.hgt_global_region import HGTGlobalRegionResidual
        return HGTGlobalRegionResidual(**cfg)
    if name in ("v3_constant_descriptor", "v3_random_membership",
                "v3_load_region", "v3_load_global",
                "v3_load_region_mesh"):
        from src.models.baselines.hgt_regional import HGTRegionalBaseline
        return HGTRegionalBaseline(**cfg)
    if name in ("hgt", "hgt_capmatch"):
        from src.models.baselines.hgt_baseline import HGTBaseline
        return HGTBaseline(**cfg)
    if name == "fullfield_mlp":
        from src.models.strong_baselines.fullfield import FullFieldMLPBaseline
        return FullFieldMLPBaseline(**cfg)
    if name == "fullfield_query_mlp":
        from src.models.strong_baselines.fullfield_query import FullFieldQueryMLPBaseline
        return FullFieldQueryMLPBaseline(**cfg)
    if name in ("meshgraphnet", "meshgraphnet_explore"):
        from src.models.strong_baselines.meshgraphnet import MeshGraphNetBaseline
        return MeshGraphNetBaseline(**cfg)
    if name in ("transolver", "transolver_plus_explore"):
        from src.models.strong_baselines.transolver import TransolverBaseline
        return TransolverBaseline(**cfg)
    if name in ("linearno", "linearno_explore"):
        from src.models.strong_baselines.linearno import LinearNOBaseline
        return LinearNOBaseline(**cfg)
    if name == "rgcn":
        from src.models.baselines.hetero_rgcn import HeteroRGCNBaseline
        return HeteroRGCNBaseline(**cfg)
    if name == "gcn":
        from src.models.baselines.homogeneous_gcn import HomogeneousGCN
        return HomogeneousGCN(**cfg)
    if name == "gat":
        from src.models.baselines.homogeneous_gat import HomogeneousGAT
        return HomogeneousGAT(**cfg)
    if name == "graphsage":
        from src.models.baselines.homogeneous_extra import GraphSAGEBaseline
        return GraphSAGEBaseline(**cfg)
    if name == "gin":
        from src.models.baselines.homogeneous_extra import GINBaseline
        return GINBaseline(**cfg)
    if name == "edge_aware_mpnn":
        from src.models.baselines.edge_aware_mpnn import EdgeAwareMPNNBaseline
        return EdgeAwareMPNNBaseline(**cfg)
    if name == "spectral_lift":
        from src.models.baselines.spectral_lift import SpectralLiftBaseline
        return SpectralLiftBaseline(**cfg)
    raise ValueError(f"unknown gradient model {name!r}; options {sorted(GRADIENT_MODELS)}")


def list_models() -> Dict[str, list]:
    return {"gradient": sorted(GRADIENT_MODELS), "non_gradient": sorted(NON_GRADIENT_MODELS)}
