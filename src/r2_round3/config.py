"""Round-3 configuration resolution, validation and model factory."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml

from . import paths

DEFAULT_CONFIG = paths.CONFIG_YAML
MODELS = paths.MODELS
CONFIG_IDS = paths.CONFIG_IDS
SEEDS = paths.SEEDS


def load_master(path: Path | str = DEFAULT_CONFIG) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    validate_master(cfg)
    return cfg


def validate_master(cfg: Dict[str, Any]) -> None:
    for model in paths.MODELS:
        sec = cfg.get("models", {}).get(model)
        if not sec:
            raise ValueError(f"missing model section {model}")
        ids = tuple(sec.get("configs", {}).keys())
        if ids != paths.CONFIG_IDS:
            raise ValueError(f"{model} must declare C1..C4, got {ids}")
    tr = cfg.get("training", {})
    if tuple(tr.get("seeds", [])) != paths.SEEDS:
        raise ValueError("unexpected seeds")
    if int(tr.get("epochs", -1)) != 200 or int(tr.get("patience", -1)) != 15:
        raise ValueError("round-3 neural epoch/patience changed")
    if int(tr.get("batch_size", -1)) != 8:
        raise ValueError("effective batch size must stay 8")
    if float(tr.get("weight_decay", -1)) != 1e-5 or float(tr.get("grad_clip", -1)) != 5.0:
        raise ValueError("round-3 optimizer budget changed")
    if str(tr.get("optimizer", "")).lower() != "adam":
        raise ValueError("optimizer must be adam")
    if str(tr.get("precision", "")).lower() != "fp32":
        raise ValueError("precision must be fp32")
    if str(tr.get("loss", "")) != "normalized_mse_sum":
        raise ValueError("loss must be normalized_mse_sum")
    if int(tr.get("micro_batch_size", tr.get("batch_size", 0))) > int(tr.get("batch_size", 0)):
        raise ValueError("micro_batch_size cannot exceed batch_size")


def resolve(cfg: Dict[str, Any], model: str, config_id: str) -> Dict[str, Any]:
    if model not in paths.MODELS or config_id not in paths.CONFIG_IDS:
        raise ValueError((model, config_id))
    sec = cfg["models"][model]
    item = deepcopy(sec["configs"][config_id])
    base = deepcopy(item)
    base["fixed"] = deepcopy(sec.get("fixed", {}))
    base.update({
        "schema": "r2-round3-model-config-v1",
        "model": model,
        "config_id": config_id,
        "display_name": sec.get("display_name"),
        "implementation": sec.get("implementation"),
        "source_note": sec.get("source_note"),
        "training": deepcopy(cfg["training"]),
        "lr": float(item["lr"]),
        "batch_size": int(cfg["training"]["batch_size"]),
        "micro_batch_size": int(cfg["training"].get("micro_batch_size", cfg["training"]["batch_size"])),
        "val_batch_size": int(cfg["training"].get("val_batch_size", 8)),
        "dropout": float(sec.get("fixed", {}).get("dropout", cfg["training"].get("dropout", 0.1))),
        "mlp_ratio": float(sec.get("fixed", {}).get("mlp_ratio", 2.0)),
        "decoder_hidden_dims": list(cfg["training"].get("decoder_hidden_dims", [64, 32])),
        "decoder_norm": str(cfg["training"].get("decoder_norm", "layer")),
        "deterministic": False,
    })
    if model == "gino":
        base["grid"] = [int(x) for x in item["grid"]]
        base["fno_width"] = int(item["fno_width"])
        base["fno_layers"] = int(item["fno_layers"])
        base["modes"] = [int(x) for x in item["modes"]]
        base["hidden_dim"] = base["fno_width"]
    else:
        base["width"] = int(item["width"])
        base["hidden_dim"] = base["width"]
        base["layers"] = int(item["layers"])
        base["heads"] = int(item["heads"])
        base["slices"] = int(item["slices"])
    return base


def config_hash(resolved: Dict[str, Any]) -> str:
    return paths.sha256_json(resolved)


def matrix(cfg: Dict[str, Any]) -> list[dict]:
    rows = []
    for model in paths.MODELS:
        for cid in paths.CONFIG_IDS:
            r = resolve(cfg, model, cid)
            r["config_sha256"] = config_hash(r)
            rows.append(r)
    return rows


def validate_formal_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    for model in paths.MODELS:
        for cid in paths.CONFIG_IDS:
            r = resolve(cfg, model, cid)
            if int(r["training"]["epochs"]) != 200 or int(r["training"]["patience"]) != 15:
                raise RuntimeError(f"{model}/{cid}: formal budget mismatch")
            if model == "gino":
                if r["fno_width"] not in (32, 48) or r["fno_layers"] not in (3, 4):
                    raise RuntimeError("gino config illegal")
            else:
                if r["width"] not in (64, 128) or r["layers"] not in (4, 6):
                    raise RuntimeError("transolver config illegal")
                if r["heads"] * (r["width"] // r["heads"]) != r["width"]:
                    raise RuntimeError("heads/width mismatch")
    return {"models": list(paths.MODELS), "configs": list(paths.CONFIG_IDS),
            "n_configs": len(paths.MODELS) * len(paths.CONFIG_IDS)}


def build_model(model: str, resolved: dict, geometry=None):
    if model == "gino":
        from .gino_model import GINOBaseline
        return GINOBaseline(resolved, geometry=geometry)
    if model == "transolver":
        from .transolver_models import TransolverOriginalBaseline
        return TransolverOriginalBaseline(
            hidden_dim=resolved["width"], n_layers=resolved["layers"],
            heads=resolved["heads"], n_slices=resolved["slices"],
            dropout=resolved["dropout"], mlp_ratio=resolved["mlp_ratio"],
            decoder_hidden_dims=resolved["decoder_hidden_dims"],
            decoder_norm=resolved["decoder_norm"])
    if model == "transolver_plus":
        from .transolver_models import TransolverPlusBaseline
        return TransolverPlusBaseline(
            hidden_dim=resolved["width"], n_layers=resolved["layers"],
            heads=resolved["heads"], n_slices=resolved["slices"],
            dropout=resolved["dropout"], mlp_ratio=resolved["mlp_ratio"],
            gumbel_mode=resolved["fixed"].get("gumbel_mode", "train_only"),
            ada_temp_min=float(resolved["fixed"].get("ada_temp_min", 0.01)),
            decoder_hidden_dims=resolved["decoder_hidden_dims"],
            decoder_norm=resolved["decoder_norm"])
    raise ValueError(model)


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def parameter_stats(model) -> dict:
    params = list(model.parameters())
    complex_elems = sum(int(p.numel()) for p in params if p.is_complex())
    numel = sum(int(p.numel()) for p in params)
    real_scalars = sum(int(p.numel()) * (2 if p.is_complex() else 1) for p in params)
    bytes_ = sum(int(p.numel()) * int(p.element_size()) for p in params)
    return {"parameter_elements": numel, "complex_parameter_elements": complex_elems,
            "equivalent_real_scalars": real_scalars, "parameter_bytes_fp32_complex64": bytes_}
