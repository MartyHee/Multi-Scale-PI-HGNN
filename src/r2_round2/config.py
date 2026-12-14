"""Round-2 config resolution, hashing and validation."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml

from . import paths

CONFIG_IDS = ("C1", "C2", "C3", "C4")
TREE_MODELS = ("extratrees", "xgboost", "histgb")
DEEPONET = "deeponet"
MODELS = TREE_MODELS + (DEEPONET,)
DEFAULT_CONFIG = paths.CONFIG_YAML


def load_master(path: Path | str = DEFAULT_CONFIG) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    validate_master(cfg)
    return cfg


def validate_master(cfg: Dict[str, Any]) -> None:
    for model in MODELS:
        sec = cfg.get("models", {}).get(model)
        if not sec:
            raise ValueError(f"missing model section {model}")
        ids = tuple(sec.get("configs", {}).keys())
        if ids != CONFIG_IDS:
            raise ValueError(f"{model} must declare C1..C4, got {ids}")
    if tuple(cfg["training"]["seeds"]) != (20261117, 20261118, 20261119):
        raise ValueError("unexpected seeds")
    if int(cfg["training"]["neural_epochs"]) != 200 or int(cfg["training"]["early_stopping_patience"]) != 15:
        raise ValueError("round-2 neural epoch/patience changed")


def resolve(cfg: Dict[str, Any], model: str, config_id: str) -> Dict[str, Any]:
    if model not in MODELS or config_id not in CONFIG_IDS:
        raise ValueError((model, config_id))
    sec = cfg["models"][model]
    item = sec["configs"][config_id]
    base = deepcopy(item)
    for k in ("fixed",):
        if k in sec:
            base[k] = deepcopy(sec[k])
    base.update({
        "schema": "r2-round2-model-config-v1",
        "model": model,
        "config_id": config_id,
        "display_name": sec.get("display_name"),
        "implementation": sec.get("implementation"),
        "source_note": sec.get("source_note"),
    })
    if model in TREE_MODELS:
        base["rank"] = int(item["rank"])
        base["scheme"] = item["scheme"]
        base["params"] = deepcopy(item["params"])
        base["pod"] = deepcopy(cfg["pod"])
        base["training"] = deepcopy(cfg["training"])
        if model in cfg["training"].get("deterministic_models", []):
            base["deterministic"] = True
            base["seed"] = 20261117
        else:
            base["deterministic"] = False
    elif model == DEEPONET:
        base["p"] = int(item["p"])
        base["lr"] = float(item["lr"])
        fixed = deepcopy(sec.get("fixed", {}))
        base["arch"] = fixed
        base["training"] = deepcopy(cfg["training"])
        base["training"].update(deepcopy(fixed))
        base["training"]["epochs"] = int(cfg["training"]["neural_epochs"])
    return base


def config_hash(resolved: Dict[str, Any]) -> str:
    return paths.sha256_json(resolved)


def matrix(cfg: Dict[str, Any]) -> list[dict]:
    rows = []
    for model in MODELS:
        for cid in CONFIG_IDS:
            r = resolve(cfg, model, cid)
            r["config_sha256"] = config_hash(r)
            rows.append(r)
    return rows


def validate_formal_deeponet(cfg: Dict[str, Any]) -> Dict[str, int]:
    """Formal config probe before data/output creation: no override needed."""
    out = {}
    for cid in CONFIG_IDS:
        tr = resolve(cfg, "deeponet", cid)["training"]
        if int(tr.get("epochs", -1)) != 200:
            raise RuntimeError(f"deeponet/{cid}: epochs missing/wrong: {tr.get('epochs')}")
        if int(tr.get("early_stopping_patience", -1)) != 15:
            raise RuntimeError(f"deeponet/{cid}: patience missing/wrong")
        out[cid] = {"epochs": int(tr["epochs"]), "patience": int(tr["early_stopping_patience"])}
    return out


def build_model(model: str, resolved: dict):
    if model != DEEPONET:
        raise ValueError(model)
    from .deeponet_model import DeepONetBaseline
    a = resolved["arch"]
    return DeepONetBaseline(
        p=resolved["p"],
        hidden_dim=int(a.get("hidden_dim", 128)),
        hidden_layers=int(a.get("hidden_layers", 3)),
        activation=str(a.get("activation", "gelu")),
        dropout=float(a.get("dropout", 0.0)),
    )


def parameter_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def parameter_count_trainable(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))
