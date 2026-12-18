"""Round-4 config resolution and six-model factory."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import yaml
from . import paths
DEFAULT_CONFIG = paths.CONFIG_YAML
MODELS = paths.MODELS
CONFIG_IDS = paths.CONFIG_IDS
SEEDS = paths.SEEDS

def load_master(path=DEFAULT_CONFIG):
    with Path(path).open("r", encoding="utf-8") as fh: cfg = yaml.safe_load(fh) or {}
    validate_master(cfg); return cfg

def validate_master(cfg):
    for model in MODELS:
        sec = cfg.get("models", {}).get(model)
        if not sec: raise ValueError(f"missing model section {model}")
        if tuple(sec.get("configs", {}).keys()) != CONFIG_IDS:
            raise ValueError(f"{model} must declare C1..C4")
    tr = cfg.get("training", {})
    if tuple(tr.get("seeds", [])) != SEEDS: raise ValueError("unexpected seeds")
    if int(tr.get("epochs", -1)) != 200 or int(tr.get("patience", -1)) != 15:
        raise ValueError("round-4 epoch/patience changed")
    if int(tr.get("batch_size", -1)) != 8: raise ValueError("effective batch must stay 8")
    if str(tr.get("optimizer", "")).lower() != "adam" or str(tr.get("precision", "")).lower() != "fp32":
        raise ValueError("optimizer/precision changed")
    if float(tr.get("weight_decay", -1)) != 1e-5 or float(tr.get("grad_clip", -1)) != 5.0:
        raise ValueError("optimizer budget changed")
    if str(tr.get("loss", "")) != "normalized_mse_sum": raise ValueError("loss changed")

def resolve(cfg, model, config_id):
    if model not in MODELS or config_id not in CONFIG_IDS: raise ValueError((model, config_id))
    sec = cfg["models"][model]; item = deepcopy(sec["configs"][config_id])
    fixed = deepcopy(sec.get("fixed", {}))
    base = deepcopy(item)
    base.update({"schema": "r2-round4-model-config-v1", "model": model,
                 "config_id": config_id, "display_name": sec.get("display_name"),
                 "operator": sec.get("operator"), "implementation": sec.get("implementation"),
                 "fixed": fixed, "training": deepcopy(cfg["training"]),
                 "lr": float(item["lr"]), "width": int(item["width"]),
                 "hidden_dim": int(item["width"]), "layers": int(item["layers"]),
                 "dropout": float(cfg["training"].get("dropout", 0.1)),
                 "activation": cfg["training"].get("activation", "gelu"),
                 "norm": cfg["training"].get("norm", "layer"),
                 "residual": True,
                 "head_hidden_dims": list(cfg["training"].get("head_hidden_dims", [64, 32])),
                 "batch_size": int(cfg["training"]["batch_size"]),
                 "micro_batch_size": int(fixed.get("micro_batch_size",
                                          cfg["training"].get("micro_batch_size", cfg["training"]["batch_size"]))),
                 "val_batch_size": int(cfg["training"].get("val_batch_size", 8)),
                 "deterministic": False})
    if model in ("gat", "gatv2"):
        base["heads"] = int(item["heads"]); base["head_dim"] = int(fixed.get("head_dim", 16))
        if base["heads"] * base["head_dim"] != base["width"]:
            raise ValueError("attention heads*head_dim must equal width")
    if model == "ecc_mpnn":
        base["ecc_inner"] = int(item["ecc_inner"])
        base["edge_feature_dims"] = int(fixed.get("edge_feature_dims", 4))
        base["gradient_checkpointing"] = bool(fixed.get("gradient_checkpointing", True))
    return base

def config_hash(resolved): return paths.sha256_json(resolved)

def matrix(cfg):
    rows = []
    for m in MODELS:
        for c in CONFIG_IDS:
            r = resolve(cfg, m, c); r["config_sha256"] = config_hash(r); rows.append(r)
    return rows

def validate_formal_config(cfg):
    for m in MODELS:
        for c in CONFIG_IDS:
            r = resolve(cfg, m, c)
            if int(r["training"]["epochs"]) != 200 or int(r["training"]["patience"]) != 15:
                raise RuntimeError("formal budget mismatch")
            if r["width"] not in (64, 128) or r["layers"] not in (4, 8):
                raise RuntimeError("config width/layers illegal")
    return {"models": list(MODELS), "configs": list(CONFIG_IDS), "n_configs": len(MODELS)*len(CONFIG_IDS)}

def build_model(model, resolved):
    from .models import build_model as _build
    return _build(model, resolved)

def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters()))

def parameter_stats(model):
    params = list(model.parameters())
    return {"parameter_elements": sum(int(p.numel()) for p in params),
            "complex_parameter_elements": sum(int(p.numel()) for p in params if p.is_complex()),
            "equivalent_real_scalars": sum(int(p.numel())*(2 if p.is_complex() else 1) for p in params),
            "parameter_bytes_fp32": sum(int(p.numel())*int(p.element_size()) for p in params)}
