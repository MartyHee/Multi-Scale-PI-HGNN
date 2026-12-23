"""Round-6 reload wrapper reusing round-3 deterministic context and device checker."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from src.r2_round3 import reload_check as r3
from . import config as cfg_mod
from . import paths
from src.r2_baseline import data as data_mod
ReloadCheckError = r3.ReloadCheckError
DeterministicUnavailable = r3.DeterministicUnavailable
RELOAD_RTOL = r3.RELOAD_RTOL; RELOAD_ATOL = r3.RELOAD_ATOL; RELOAD_ROUNDS = r3.RELOAD_ROUNDS
configure_deterministic_eval = r3.configure_deterministic_eval
deterministic_eval_context = r3.deterministic_eval_context
check_device = r3.check_device
compare_pair_list = r3.compare_pair_list

def check_run_checkpoint(run_dir, master, model_name, config_id, data,
                         devices=("cpu", "cuda:0"), rounds=RELOAD_ROUNDS,
                         max_samples=None, batch_size=8):
    run_dir = Path(run_dir)
    resolved = cfg_mod.resolve(master, model_name, config_id)
    best_path = run_dir / "checkpoints/best.pt"
    manifest = paths.read_json(run_dir / "run_manifest.json")
    val_ds = data.val_slices()["val_design"].dataset
    if max_samples is None:
        idx = [0]
    else:
        idx = list(range(min(int(max_samples), len(val_ds))))
    batch_cpu = data_mod.R2Data.batch(val_ds, idx, device="cpu")[0]

    init_seed = int(manifest.get("identity", {}).get("seed", 20261117))
    def factory():
        return cfg_mod.build_model(model_name, resolved, init_seed=init_seed)

    def state_loader():
        ck = torch.load(best_path, map_location="cpu", weights_only=False)
        if ck.get("identity") != manifest.get("identity"):
            raise r3.ReloadCheckError("best checkpoint identity mismatch")
        if int(ck.get("epoch", -999)) != int(manifest.get("best_epoch", -998)):
            raise r3.ReloadCheckError("best checkpoint epoch mismatch")
        state = ck.get("model_state")
        if not isinstance(state, dict) or not state:
            raise r3.ReloadCheckError("model_state empty")
        return state
    results = {}; overall = True
    for dev in devices:
        if str(dev).startswith("cuda") and not torch.cuda.is_available(): continue
        r = check_device(factory, state_loader, batch_cpu, dev, rounds=rounds)
        results[str(dev)] = r; overall = overall and r["passed"]
    return {"schema": "r2-round6-reload-check-v1",
            "sample_ids": [str(val_ds.sample_ids[i]) for i in idx],
            "n_graphs": len(idx), "rtol": RELOAD_RTOL, "atol": RELOAD_ATOL,
            "rounds": int(rounds), "devices": results,
            "overall_passed": bool(overall and results)}

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    man = paths.read_json(Path(args.run_dir) / "run_manifest.json")
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    devices = ("cpu", "cuda:0") if args.device in ("both", "cuda:0") else (args.device,)
    res = check_run_checkpoint(Path(args.run_dir), master, man["identity"]["model"],
                               man["identity"]["config_id"], data, devices=devices)
    if args.json_out: paths.write_json_atomic(Path(args.json_out), res)
    print(json.dumps({"overall_passed": res["overall_passed"],
                      "devices": {k: v["passed"] for k, v in res["devices"].items()}},
                     ensure_ascii=False))
    return 0 if res["overall_passed"] else 2
if __name__ == "__main__": raise SystemExit(main())
