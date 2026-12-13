"""Configuration loading, validation, identity hashing and model factory."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import yaml

from . import paths

DEFAULT_CONFIG = paths.MODEL_ROOT / "configs/r2_baseline/round1_r2.yaml"
NEURAL_MODELS = ("mlp", "linearno")
CONFIG_IDS = ("C1", "C2", "C3", "C4")


def load_master(path: Path | str = DEFAULT_CONFIG) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    validate_master(cfg)
    return cfg


def validate_master(cfg: Dict[str, Any]) -> None:
    for model in NEURAL_MODELS + ("ridge_pod",):
        section = cfg.get("models", {}).get(model)
        if not section:
            raise ValueError(f"missing model section {model}")
        ids = tuple(section.get("configs", {}).keys())
        if ids != CONFIG_IDS:
            raise ValueError(f"{model} must declare exactly C1..C4, got {ids}")
    seeds = tuple(int(x) for x in cfg["training"]["seeds"])
    if seeds != (20261117, 20261118, 20261119):
        raise ValueError(f"unexpected seed list {seeds}")
    if int(cfg["training"]["epochs"]) != 200:
        raise ValueError("round-1 neural epoch cap must be 200")
    if int(cfg["training"]["early_stopping_patience"]) != 15:
        raise ValueError("round-1 patience must be 15")


def resolve_neural(cfg: Dict[str, Any], model: str, config_id: str) -> Dict[str, Any]:
    if model not in NEURAL_MODELS:
        raise ValueError(model)
    if config_id not in CONFIG_IDS:
        raise ValueError(config_id)
    section = cfg["models"][model]
    item = section["configs"][config_id]
    training = deepcopy(cfg["training"])
    training.update(item.get("training_overrides", {}))
    return {
        "schema": "r2-neural-config-v1",
        "model": model,
        "display_name": section["display_name"],
        "config_id": config_id,
        "purpose": item.get("purpose"),
        "arch": deepcopy(item["arch"]),
        "training": training,
        "implementation": section["implementation"],
    }


def resolve_ridge(cfg: Dict[str, Any], config_id: str) -> Dict[str, Any]:
    section = cfg["models"]["ridge_pod"]
    item = section["configs"][config_id]
    return {
        "schema": "r2-ridge-pod-config-v1",
        "model": "ridge_pod",
        "display_name": section["display_name"],
        "config_id": config_id,
        "purpose": item.get("purpose"),
        "rank": int(item["rank"]),
        "alpha": float(item["alpha"]),
        "input": deepcopy(section["input"]),
        "solver": deepcopy(section["solver"]),
        "randomized_svd": deepcopy(section["randomized_svd"]),
        "implementation": section["implementation"],
    }


def config_hash(resolved: Dict[str, Any]) -> str:
    return paths.sha256_json(resolved)


def neural_matrix(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for model in NEURAL_MODELS:
        for cid in CONFIG_IDS:
            r = resolve_neural(cfg, model, cid)
            r["config_sha256"] = config_hash(r)
            rows.append(r)
    return rows


def ridge_matrix(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for cid in CONFIG_IDS:
        r = resolve_ridge(cfg, cid)
        r["config_sha256"] = config_hash(r)
        rows.append(r)
    return rows


def build_model(model: str, arch: Dict[str, Any]):
    if model == "mlp":
        from src.models.strong_baselines.fullfield import FullFieldMLPBaseline
        return FullFieldMLPBaseline(mesh_feat_dim=15, beam_feat_dim=18,
                                    plate_feat_dim=9, **arch)
    if model == "linearno":
        from src.models.strong_baselines.linearno import LinearNOBaseline
        return LinearNOBaseline(mesh_feat_dim=15, beam_feat_dim=18,
                                plate_feat_dim=9, **arch)
    raise ValueError(model)


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def parameter_count_trainable(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
