"""G batch config: immutable base R5 GraphGPS C4 plus variant identities."""
from __future__ import annotations
from copy import deepcopy
from . import paths
from src.r2_round5 import config as r5cfg


def base_c4():
    master = r5cfg.load_master(paths.ROUND5_CONFIG)
    return master, r5cfg.resolve(master, "graphgps", "C4")


def validate_variant(variant):
    if variant not in paths.ALL_VARIANTS:
        raise ValueError(f"unknown G variant: {variant}")


def resolved_for(variant):
    """Return R5-compatible resolved C4 fields plus explicit G variant identity.

    The R5 base config is verified equal to the frozen G0 config hash; only
    G variant metadata is added.  No width/depth/training rule changes.
    """
    validate_variant(variant)
    _, base = base_c4()
    base_hash = r5cfg.config_hash(base)
    if base_hash != paths.G0_CONFIG_SHA256:
        raise RuntimeError(f"R5 C4 config hash drift: {base_hash}")
    meta = paths.VARIANT_META[variant]
    out = deepcopy(base)
    out.update({
        "g_schema": "ours-study1-g-paired-variant-config-v1",
        "g_batch_id": paths.BATCH_ID,
        "g_variant": variant,
        "g_variant_name": meta["variant"],
        "g_variant_source": meta["source"],
        "g_variant_action": meta["action"],
        "g_variant_description": meta["description"],
        "g_base_config_sha256": base_hash,
        "g_initial_seed": paths.INITIAL_SEED,
        "g_reserved_paired_seeds": list(paths.RESERVED_SEEDS),
        "g_training_seeds": list(paths.PAIRED_SEEDS) if variant in paths.TRAIN_VARIANTS else [],
        "g_all_reference_seeds": list(paths.ALL_SEEDS),
    })
    return out


def config_hash(variant):
    out = resolved_for(variant)
    # G0 reference keeps the frozen R5 config hash; variants get a G identity hash.
    if variant == paths.G0:
        return paths.G0_CONFIG_SHA256
    return paths.sha256_json(out)


def variant_identity(variant):
    meta = deepcopy(paths.VARIANT_META[variant])
    meta.update({
        "variant_id": variant,
        "config_hash": config_hash(variant),
        "base_config_sha256": paths.G0_CONFIG_SHA256,
    })
    return meta


def validate_formal_config(variant):
    resolved_for(variant)
    if variant == paths.G0:
        return {"variant": variant, "reference_only": True}
    r = resolved_for(variant)
    tr = r["training"]
    if int(tr["epochs"]) != 200 or int(tr["patience"]) != 15 or int(tr["batch_size"]) != 8 or \
            int(tr["micro_batch_size"]) != 2 or int(tr["val_batch_size"]) != 8:
        raise RuntimeError("G training budget changed")
    if int(r["width"]) != 128 or int(r["layers"]) != 8 or int(r["heads"]) != 8 or \
            int(r["head_channels"]) != 16 or float(r["lr"]) != 0.0005:
        raise RuntimeError("G base C4 config changed")
    if bool(r["checkpoint_blocks"]) is not True or float(r["dropout"]) != 0.1:
        raise RuntimeError("G checkpoint/dropout changed")
    return {"variant": variant, "config_hash": config_hash(variant)}


def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters()))
