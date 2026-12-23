"""Round-6 configuration resolution and three-model factory."""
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
    models = cfg.get("models", {})
    if set(models) != set(MODELS):
        raise ValueError(f"unexpected model set: {sorted(models)}")
    for model in MODELS:
        sec = models.get(model)
        if not sec: raise ValueError(f"missing model section {model}")
        if tuple(sec.get("configs", {}).keys()) != CONFIG_IDS:
            raise ValueError(f"{model} must declare C1..C4")
    tr = cfg.get("training", {})
    if tuple(tr.get("seeds", [])) != SEEDS: raise ValueError("unexpected seeds")
    if int(tr.get("epochs", -1)) != 200 or int(tr.get("patience", -1)) != 15:
        raise ValueError("round-6 epoch/patience changed")
    if int(tr.get("batch_size", -1)) != 8: raise ValueError("effective batch must stay 8")
    if int(tr.get("micro_batch_size", -1)) != 2: raise ValueError("round-6 micro batch must be 2")
    if int(tr.get("val_batch_size", -1)) != 8: raise ValueError("validation batch must stay 8")
    if tr.get("checkpoint_blocks") is not True: raise ValueError("checkpoint_blocks must stay true")
    if str(tr.get("optimizer", "")).lower() != "adam" or str(tr.get("precision", "")).lower() != "fp32":
        raise ValueError("optimizer/precision changed")
    if float(tr.get("weight_decay", -1)) != 1e-5 or float(tr.get("grad_clip", -1)) != 5.0:
        raise ValueError("optimizer budget changed")
    if str(tr.get("loss", "")) != "normalized_mse_sum": raise ValueError("loss changed")
    if str(tr.get("activation", "")).lower() != "relu" or str(tr.get("decoder_activation", "")).lower() != "relu":
        raise ValueError("round-6 activation must be relu")
    if tr.get("residual") is not False or tr.get("type_embedding") is not False:
        raise ValueError("round-6 external residual/type embedding must be false")

def resolve(cfg, model, config_id):
    if model not in MODELS or config_id not in CONFIG_IDS: raise ValueError((model, config_id))
    sec = cfg["models"][model]; item = deepcopy(sec["configs"][config_id])
    fixed = deepcopy(sec.get("fixed", {}))
    base = deepcopy(item)
    base.update({
        "schema": "r2-round6-model-config-v1", "model": model,
        "config_id": config_id, "display_name": sec.get("display_name"),
        "operator": sec.get("operator"), "implementation": sec.get("implementation"),
        "fixed": fixed, "training": deepcopy(cfg["training"]),
        "lr": float(item["lr"]), "width": int(item["width"]),
        "hidden_dim": int(item["width"]), "layers": int(item["layers"]),
        "dropout": float(cfg["training"].get("dropout", 0.1)),
        "activation": cfg["training"].get("activation", "relu"),
        "decoder_activation": cfg["training"].get("decoder_activation", "relu"),
        "norm": cfg["training"].get("norm", "layer"),
        "decoder_norm": cfg["training"].get("decoder_norm", "layer"),
        "residual": False,
        "type_embedding": False,
        "head_hidden_dims": list(cfg["training"].get("head_hidden_dims", [64, 32])),
        "batch_size": int(cfg["training"]["batch_size"]),
        "micro_batch_size": int(fixed.get("micro_batch_size",
                                 cfg["training"].get("micro_batch_size", 2))),
        "val_batch_size": int(cfg["training"].get("val_batch_size", 8)),
        "checkpoint_blocks": bool(fixed.get("checkpoint_blocks",
                                            cfg["training"].get("checkpoint_blocks", True))),
        "init_policy": cfg["training"].get("init_policy", "shared_hgt_fork_rng_seed_v1"),
        "deterministic": False,
    })
    if model == "rgcn":
        base.update({"num_relations": 6, "num_bases": None, "num_blocks": None,
                     "aggr": "mean", "root_weight": True, "bias": True,
                     "pyg_use_segment_matmul": False, "global_mode": "off"})
    elif model == "hgt":
        base.update({"heads": int(item["heads"]), "global_mode": "off"})
    elif model == "hgt_global":
        base.update({"heads": int(item["heads"]), "global_mode": "mesh_global",
                     "global_fusion": "gated_residual", "global_pool": "mesh_node_mean",
                     "global_gate_last_bias": -2.0})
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
            if int(r["batch_size"]) != 8 or int(r["micro_batch_size"]) != 2 or \
                    int(r["val_batch_size"]) != 8:
                raise RuntimeError("formal batch plan mismatch")
            if r["residual"] is not False or r["type_embedding"] is not False:
                raise RuntimeError("forbidden residual/type embedding")
            if r["activation"] != "relu" or r["decoder_activation"] != "relu":
                raise RuntimeError("activation mismatch")
            if not r["checkpoint_blocks"]:
                raise RuntimeError("checkpoint blocks disabled")
            if (r["width"], r["layers"]) not in ((96, 4), (128, 3), (128, 4), (128, 8)):
                raise RuntimeError("config width/layers not pre-registered")
            if m in ("hgt", "hgt_global") and int(r["heads"]) not in (4, 8):
                raise RuntimeError("HGT heads not pre-registered")
            if m == "hgt_global" and (r["global_mode"] != "mesh_global" or
                                      r["global_fusion"] != "gated_residual"):
                raise RuntimeError("HGT-global fixed mode mismatch")
    return {"models": list(MODELS), "configs": list(CONFIG_IDS), "n_configs": len(MODELS)*len(CONFIG_IDS)}

def build_model(model, resolved, init_seed=None):
    from .models import build_model as _build
    return _build(model, resolved, init_seed=init_seed)

def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters()))

def parameter_stats(model):
    params = list(model.parameters())
    return {"parameter_elements": sum(int(p.numel()) for p in params),
            "complex_parameter_elements": sum(int(p.numel()) for p in params if p.is_complex()),
            "equivalent_real_scalars": sum(int(p.numel())*(2 if p.is_complex() else 1) for p in params),
            "parameter_bytes_fp32": sum(int(p.numel())*int(p.element_size()) for p in params)}
