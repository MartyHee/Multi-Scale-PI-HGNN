"""Read-only reuse of old G reload check; schema string versioned."""
from src.ours_r1_g.reload_check import *
import src.ours_r1_g.reload_check as _old
from . import config as cfg_mod
from . import models as gmodels
from . import paths

def check_run_checkpoint(run_dir, variant, data, devices=("cpu",), rounds=None, max_samples=None, batch_size=8):
    import inspect
    if rounds is None:
        rounds = _old.RELOAD_ROUNDS
    res = _old.check_run_checkpoint(run_dir, variant, data, devices=devices, rounds=rounds,
                                    max_samples=max_samples, batch_size=batch_size)
    if isinstance(res, dict):
        res["schema"] = "ours-study1-g-paired-reload-check-v1"
    return res
