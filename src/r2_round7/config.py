"""Round-7 configuration resolution and two-model factory (V3, region-all)."""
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
        fixed = sec.get("fixed", {})
        if fixed.get("variant") != paths.VARIANT:
            raise ValueError("round-7 variant must be region_entity")
        if int(fixed.get("num_regions", -1)) != paths.NUM_REGIONS:
            raise ValueError("round-7 must use K=8 regions")
        if fixed.get("q_mode") != paths.Q_MODE or fixed.get("membership_mode") != paths.MEMBERSHIP_MODE:
            raise ValueError("round-7 q_mode/membership_mode changed")
        if fixed.get("load_injection_target") != paths.LOAD_INJECTION_TARGET:
            raise ValueError("round-7 load_injection_target must be all")
        if fixed.get("load_mode") != paths.MODEL_LOAD_MODE[model]:
            raise ValueError(f"{model} load_mode must be {paths.MODEL_LOAD_MODE[model]}")
        if fixed.get("type_embedding") is not False or fixed.get("external_residual") is not False:
            raise ValueError("round-7 type embedding/external residual must be false")
    tr = cfg.get("training", {})
    if tuple(tr.get("seeds", [])) != SEEDS: raise ValueError("unexpected seeds")
    if int(tr.get("epochs", -1)) != 200 or int(tr.get("patience", -1)) != 15:
        raise ValueError("round-7 epoch/patience changed")
    if int(tr.get("batch_size", -1)) != 8: raise ValueError("effective batch must stay 8")
    if int(tr.get("micro_batch_size", -1)) != 2: raise ValueError("round-7 micro batch must be 2")
    if int(tr.get("val_batch_size", -1)) != 8: raise ValueError("validation batch must stay 8")
    if tr.get("checkpoint_blocks") is not True: raise ValueError("checkpoint_blocks must stay true")
    if str(tr.get("optimizer", "")).lower() != "adam" or str(tr.get("precision", "")).lower() != "fp32":
        raise ValueError("optimizer/precision changed")
    if float(tr.get("weight_decay", -1)) != 1e-5 or float(tr.get("grad_clip", -1)) != 5.0:
        raise ValueError("optimizer budget changed")
    if str(tr.get("loss", "")) != "normalized_mse_sum": raise ValueError("loss changed")
    if str(tr.get("activation", "")).lower() != "relu" or str(tr.get("decoder_activation", "")).lower() != "relu":
        raise ValueError("round-7 activation must be relu")
    if tr.get("residual") is not False or tr.get("type_embedding") is not False:
        raise ValueError("round-7 external residual/type embedding must be false")

def resolve(cfg, model, config_id):
    if model not in MODELS or config_id not in CONFIG_IDS: raise ValueError((model, config_id))
    sec = cfg["models"][model]; item = deepcopy(sec["configs"][config_id])
    fixed = deepcopy(sec.get("fixed", {}))
    base = deepcopy(item)
    load_mode = str(fixed["load_mode"])
    base.update({
        "schema": "r2-round7-model-config-v1", "model": model,
        "config_id": config_id, "display_name": sec.get("display_name"),
        "historical_name": sec.get("historical_name"),
        "operator": sec.get("operator"), "implementation": sec.get("implementation"),
        "fixed": fixed, "training": deepcopy(cfg["training"]),
        "lr": float(item["lr"]), "width": int(item["width"]),
        "hidden_dim": int(item["width"]), "layers": int(item["layers"]),
        "heads": int(item["heads"]),
        "dropout": float(cfg["training"].get("dropout", 0.1)),
        "activation": cfg["training"].get("activation", "relu"),
        "decoder_activation": cfg["training"].get("decoder_activation", "relu"),
        "norm": cfg["training"].get("norm", "layer"),
        "decoder_norm": cfg["training"].get("decoder_norm", "layer"),
        "residual": False, "type_embedding": False,
        "head_hidden_dims": list(cfg["training"].get("head_hidden_dims", [64, 32])),
        "batch_size": int(cfg["training"]["batch_size"]),
        "micro_batch_size": int(fixed.get("micro_batch_size",
                                 cfg["training"].get("micro_batch_size", 2))),
        "val_batch_size": int(cfg["training"].get("val_batch_size", 8)),
        "checkpoint_blocks": bool(fixed.get("checkpoint_blocks",
                                            cfg["training"].get("checkpoint_blocks", True))),
        "init_policy": cfg["training"].get("init_policy", "shared_hgt_context_load_fork_rng_seed_v1"),
        "deterministic": False,
        "variant": paths.VARIANT, "num_regions": paths.NUM_REGIONS,
        "q_mode": paths.Q_MODE, "membership_mode": paths.MEMBERSHIP_MODE,
        "load_mode": load_mode,
        "load_injection_target": paths.LOAD_INJECTION_TARGET,
        "context_init_seed_offset": int(fixed.get("context_init_seed_offset", paths.CONTEXT_SEED_OFFSET)),
        "load_branch_present": load_mode == "region",
        "alpha_init": 0.0,
    })
    if load_mode == "region":
        base.update({
            "load_init_seed_offset": int(fixed.get("load_init_seed_offset", paths.LOAD_SEED_OFFSET)),
            "load_input_dim": int(fixed.get("load_input_dim", 15)),
            "alpha_shared_across_layers": True,
        })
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
            if int(r["heads"]) not in (4, 8):
                raise RuntimeError("HGT heads not pre-registered")
            if r["variant"] != "region_entity" or int(r["num_regions"]) != 8 or \
                    r["q_mode"] != "normal" or r["membership_mode"] != "fps" or \
                    r["load_injection_target"] != "all":
                raise RuntimeError("regional fixed settings mismatch")
            if m == "v3" and (r["load_mode"] != "off" or r["load_branch_present"]):
                raise RuntimeError("V3 must not instantiate load branch")
            if m == "region_all" and (r["load_mode"] != "region" or
                                      not r["load_branch_present"] or
                                      float(r["alpha_init"]) != 0.0):
                raise RuntimeError("region-all load branch settings mismatch")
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
