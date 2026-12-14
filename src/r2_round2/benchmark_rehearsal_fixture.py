"""Val-substitute rehearsal of round-2 benchmark using real smoke artifacts."""
from __future__ import annotations

import argparse
import json
import shutil
import time
import torch
from pathlib import Path

from . import benchmark_eval
from . import config as cfg_mod
from . import paths
from src.r2_baseline import data as data_mod

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "outputs/r2_round2_smoke/configs/smoke"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/r2_round2_smoke/benchmark_e2e")
    ap.add_argument("--max-samples", type=int, default=2)
    args = ap.parse_args(argv)
    root = Path(args.root)
    if root.exists():
        if any(root.iterdir()):
            raise SystemExit(f"rehearsal root must be new/empty: {root}")
        root.rmdir()
    root.mkdir(parents=True)
    (root / "runs").mkdir(); (root / "selection").mkdir()
    master = cfg_mod.load_master()
    cfg_sha = cfg_mod.config_hash(cfg_mod.resolve(master, "deeponet", "C4"))
    results = []
    data = data_mod.R2Data()
    roles = benchmark_eval.build_roles(data, True)
    fixt_sel = root / "selection" / "rehearsal_fixture.json"
    paths.write_json_atomic(fixt_sel, {
        "schema": "r2-round2-rehearsal-fixture-selection-v1",
        "status": "REHEARSAL_FIXTURE", "fixture": True,
        "note": "val-substitute rehearsal only; not a formal selection"})
    for model in cfg_mod.MODELS:
        cid = "C4"
        src = SMOKE / f"{model}_{cid}_s20261117"
        if not src.is_dir():
            raise RuntimeError(f"missing smoke source {src}")
        seeds = (20261117,) if model == "histgb" else (20261117, 20261118, 20261119)
        entries = []
        for seed in seeds:
            tid = f"fixture_{model}_{cid}_s{seed}"
            d = root / "runs" / tid
            shutil.copytree(src, d)
            man = paths.read_json(d / "run_manifest.json")
            # Keep smoke identity; only fixture marker/seed metadata changes.
            man["fixture"] = True
            man["identity"]["fixture"] = True
            man["identity"]["mode"] = "smoke"
            man["identity"]["task_id"] = tid
            man["identity"]["seed"] = seed
            paths.write_json_atomic(d / "run_manifest.json", man)
            entries.append((d, man))
        out = root / f"benchmark_{model}.json"
        rec = benchmark_eval.run_rehearsal_instances(
            out, model, cid, data, roles, entries, master,
            torch.device("cpu"), args.max_samples,
            paths.sha256_file(fixt_sel))
        ev_files = list((root / f"benchmark_{model}_evidence").glob("*.npz"))
        results.append({"model": model, "rc": 0,
                        "n_instances": len(rec["instances"]),
                        "n_evidence": len(ev_files),
                        "mean": rec["model_mean_three_slice"],
                        "sd": rec["model_sd_three_slice"]})
    all_ev = list(root.glob("*_evidence/*.npz"))
    res = {"schema": "r2-round2-benchmark-rehearsal-v1",
           "result": "PASS" if all(x["rc"] == 0 and x["n_instances"] > 0 and
                                   x["n_evidence"] == 3 * x["n_instances"]
                                   for x in results) and len(all_ev) == 30 else "FAIL",
           "models": results, "n_total_evidence": len(all_ev),
           "note": "val rehearsal using real smoke artifacts; no benchmark/confirmation/blocked labels",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(root / "benchmark_result.json", res)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res["result"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
