"""Independent CPU-only reference for Round-7 initialization checks.

This module is intentionally independent from the production R7 model
constructors:

* the shared HGT backbone + decoders are built with the frozen Round-6
  ``config.resolve`` and ``Round6HGT`` factory on CPU;
* the expected V3 / region-all regional-context initial values are built by a
  small standalone module that follows the historical ``RegionalContext``
  construction order, gate bias (-2), independent +193/+7919 CPU seed streams
  and fixed zero alpha.  Only the CPU default generator is seeded inside
  ``fork_rng(devices=[])``; ``torch.manual_seed`` is never called, so CUDA RNG
  state cannot be touched.

Hashes are byte-compatible with the Round-7 production helpers
(``backbone_state_sha256`` / ``legacy_context_state_sha256`` /
``parameter_state_sha256``).
"""
from __future__ import annotations

import hashlib
import torch
import torch.nn as nn
from src.r2_round6 import config as r6config

from . import config as cfg_mod
from . import paths

CONTEXT_SEED_OFFSET = 193
LOAD_SEED_OFFSET = 7919
_REFERENCE_MODULUS = 2 ** 31 - 1


def _context_seed(seed: int) -> int:
    value = (int(seed) * 1000003 + CONTEXT_SEED_OFFSET) % _REFERENCE_MODULUS
    return value if value else 1


def _load_seed(seed: int) -> int:
    value = (int(seed) * 1000003 + LOAD_SEED_OFFSET) % _REFERENCE_MODULUS
    return value if value else 1


def tensor_sha256(tensor: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(str(tensor.dtype).encode())
    h.update(tuple(tensor.shape).__repr__().encode())
    h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def state_tensor_sha256_map(state_dict) -> dict:
    return {str(k): tensor_sha256(v) for k, v in sorted(state_dict.items())}


def state_sha256(state_dict, prefix: str = "") -> str:
    """Same byte convention as r2_round6/r2_round7 state hashes."""
    h = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        full = f"{prefix}{name}"
        h.update(full.encode("utf-8"))
        h.update(str(tensor.dtype).encode())
        h.update(tuple(tensor.shape).__repr__().encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def state_sha256_prefixed_subset(state_dict, prefix: str) -> str:
    return state_sha256(state_dict, prefix="" if not prefix else prefix)


def profile_sha256(rows: dict) -> str:
    """12-group summary serialization used by compare_receipts.sh."""
    import json
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class _IndependentContext(nn.Module):
    """Minimal standalone mirror of historical RegionalContext init order."""

    def __init__(self, hidden_dim: int, load: bool, seed: int):
        super().__init__()
        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(_context_seed(seed))
            self.q_mlp = nn.Sequential(
                nn.Linear(45, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.film_gamma = nn.Linear(hidden_dim, hidden_dim)
            self.film_beta = nn.Linear(hidden_dim, hidden_dim)
            self.fuse_out = nn.Linear(hidden_dim, hidden_dim)
            self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
            with torch.no_grad():
                self.gate.bias.fill_(-2.0)
            self.anchor_mlp = nn.Sequential(
                nn.Linear(3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
            self.value_proj = nn.Linear(hidden_dim, hidden_dim)
            self.out_proj = nn.Linear(hidden_dim, hidden_dim)
            self.query_proj = nn.Linear(hidden_dim, hidden_dim)
            self.key_proj = nn.Linear(hidden_dim, hidden_dim)
            if load:
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(_load_seed(seed))
                    self.load_mlp = nn.Sequential(
                        nn.Linear(15, hidden_dim), nn.ReLU(),
                        nn.Linear(hidden_dim, hidden_dim))
                    self.load_proj = nn.Linear(hidden_dim, hidden_dim)
                self.alpha = nn.Parameter(torch.zeros(1))


def build_context_state(hidden_dim: int, load: bool, seed: int) -> dict:
    mod = _IndependentContext(hidden_dim, load, seed)
    return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}


def build_backbone_state(cid: str, seed: int, r6_master=None) -> dict:
    if r6_master is None:
        r6_master = r6config.load_master()
    resolved = r6config.resolve(r6_master, "hgt", cid)
    model = r6config.build_model("hgt", resolved, init_seed=int(seed))
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


_CACHE: dict = {}


def clear_cache() -> None:
    _CACHE.clear()


def reference_case(master, cid: str, seed: int) -> dict:
    """Return same-machine independent expected states/hashes for one config/seed."""
    key = (str(cid), int(seed))
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    rv = cfg_mod.resolve(master, "v3", cid)
    rr = cfg_mod.resolve(master, "region_all", cid)
    width = int(rv["width"])
    if int(rr["width"]) != width or int(rv["layers"]) != int(rr["layers"]):
        raise RuntimeError("round-7 v3/region_all width/layers differ")
    with torch.random.fork_rng(devices=[]):
        bb = build_backbone_state(cid, seed)
        v3_ctx = build_context_state(width, False, seed)
        ra_ctx = build_context_state(width, True, seed)
    bb_map = state_tensor_sha256_map(bb)
    v3_map = state_tensor_sha256_map(v3_ctx)
    ra_map = state_tensor_sha256_map(ra_ctx)
    bb_hash = state_sha256(bb)
    v3_ctx_hash = state_sha256(v3_ctx)
    ra_ctx_hash = state_sha256(ra_ctx)
    v3_full_state = dict(bb)
    v3_full_state.update({f"context.{k}": v for k, v in v3_ctx.items()})
    ra_full_state = dict(bb)
    ra_full_state.update({f"context.{k}": v for k, v in ra_ctx.items()})
    v3_full_hash = state_sha256(v3_full_state)
    ra_full_hash = state_sha256(ra_full_state)
    v3_keys = sorted(v3_ctx)
    ra_keys = sorted(ra_ctx)
    common = sorted(set(v3_keys) & set(ra_keys))
    v3_only = sorted(set(v3_keys) - set(ra_keys))
    ra_only = sorted(set(ra_keys) - set(v3_keys))
    gate_ok = bool(
        torch.equal(v3_ctx["gate.bias"], torch.full_like(v3_ctx["gate.bias"], -2.0)) and
        torch.equal(ra_ctx["gate.bias"], torch.full_like(ra_ctx["gate.bias"], -2.0)) and
        all(torch.isfinite(v).all() for v in list(bb.values()) + list(v3_ctx.values()) + list(ra_ctx.values()))
    )
    alpha_ra = float(ra_ctx["alpha"].item()) if "alpha" in ra_ctx else None
    res = {
        "cid": str(cid), "seed": int(seed), "width": width, "layers": int(rv["layers"]),
        "backbone_sha256": bb_hash,
        "v3_context_local_sha256": v3_ctx_hash,
        "region_all_context_local_sha256": ra_ctx_hash,
        "v3_full_sha256": v3_full_hash,
        "region_all_full_sha256": ra_full_hash,
        "tensor_sha256": {
            "backbone": bb_map,
            "v3_context": v3_map,
            "region_all_context": ra_map,
        },
        "v3_context_keys": v3_keys,
        "region_all_context_keys": ra_keys,
        "common_context_keys": common,
        "v3_only_context_keys": v3_only,
        "region_all_only_context_keys": ra_only,
        "gate_bias_minus_two": gate_ok,
        "v3_alpha": None if "alpha" not in v3_ctx else float(v3_ctx["alpha"].item()),
        "region_all_alpha": alpha_ra,
        "backbone_state": bb,
        "v3_context_state": v3_ctx,
        "region_all_context_state": ra_ctx,
        "v3_full_state": v3_full_state,
        "region_all_full_state": ra_full_state,
    }
    _CACHE[key] = res
    return res


def hashes_only(case: dict) -> dict:
    """Public hashes (without in-memory tensors) for receipt serialization."""
    return {
        "schema": "r2-round7-independent-init-reference-v1",
        "ok": True,
        "backbone_sha256": case["backbone_sha256"],
        "v3_context_local_sha256": case["v3_context_local_sha256"],
        "region_all_context_local_sha256": case["region_all_context_local_sha256"],
        "v3_full_sha256": case["v3_full_sha256"],
        "region_all_full_sha256": case["region_all_full_sha256"],
        "tensor_sha256": case["tensor_sha256"],
        "v3_context_keys": case["v3_context_keys"],
        "region_all_context_keys": case["region_all_context_keys"],
        "common_context_keys": case["common_context_keys"],
        "v3_only_context_keys": case["v3_only_context_keys"],
        "region_all_only_context_keys": case["region_all_only_context_keys"],
    }


def independent_profile(master) -> dict:
    rows = {}
    for cid in paths.CONFIG_IDS:
        for seed in paths.SEEDS:
            c = reference_case(master, cid, seed)
            rows[f"{cid}_{seed}"] = {
                "hgt": c["backbone_sha256"],
                "context": c["v3_context_local_sha256"],
                "context_with_load": c["region_all_context_local_sha256"],
            }
    return rows
