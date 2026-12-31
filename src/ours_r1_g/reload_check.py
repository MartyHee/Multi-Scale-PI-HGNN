"""G checkpoint reload check using round-3 deterministic context/device checker."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from src.r2_round3 import reload_check as r3
from . import config as cfg_mod
from . import models as gmodels
from . import paths
from src.r2_baseline import data as data_mod

ReloadCheckError = r3.ReloadCheckError
RELOAD_RTOL = r3.RELOAD_RTOL; RELOAD_ATOL = r3.RELOAD_ATOL; RELOAD_ROUNDS = r3.RELOAD_ROUNDS
configure_deterministic_eval = r3.configure_deterministic_eval
deterministic_eval_context = r3.deterministic_eval_context


def check_run_checkpoint(run_dir, variant, data, devices=("cpu",), rounds=RELOAD_ROUNDS,
                         max_samples=None, batch_size=8):
    run_dir = Path(run_dir)
    resolved = cfg_mod.resolved_for(variant)
    manifest = paths.read_json(run_dir / "run_manifest.json")
    if manifest.get("identity", {}).get("variant_id") != variant:
        raise ReloadCheckError("reload variant mismatch")
    best_path = run_dir / "checkpoints/best.pt"
    val_ds = data.val_slices()["val_design"].dataset
    idx = [0] if max_samples is None else list(range(min(int(max_samples), len(val_ds))))
    batch_cpu = data_mod.R2Data.batch(val_ds, idx, device="cpu")[0]

    def factory():
        return gmodels.build_g_model(variant, resolved)

    def state_loader():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        if ck.get("identity") != manifest.get("identity"):
            raise ReloadCheckError("best checkpoint identity mismatch")
        if int(ck.get("epoch", -999)) != int(manifest.get("best_epoch", -998)):
            raise ReloadCheckError("best checkpoint epoch mismatch")
        state = ck.get("model_state")
        if not isinstance(state, dict) or not state:
            raise ReloadCheckError("model_state empty")
        return state
    results = {}; overall = True
    for dev in devices:
        if str(dev).startswith("cuda") and not torch.cuda.is_available():
            continue
        r = r3.check_device(factory, state_loader, batch_cpu, dev, rounds=rounds)
        results[str(dev)] = r; overall = overall and r["passed"]
    return {"schema": "ours-study1-g-reload-check-v1",
            "variant_id": variant,
            "sample_ids": [str(val_ds.sample_ids[i]) for i in idx],
            "n_graphs": len(idx), "rtol": RELOAD_RTOL, "atol": RELOAD_ATOL,
            "rounds": int(rounds), "devices": results,
            "overall_passed": bool(overall and results)}
