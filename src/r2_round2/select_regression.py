"""Rounding/drift/NaN regression for round-2 DeepONet selection."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from . import config as cfg_mod
from . import e2e_fixture, paths, select


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/r2_round2_smoke/select_regression.json")
    args = ap.parse_args(argv)
    master = cfg_mod.load_master()
    root = Path(tempfile.mkdtemp())
    tid = "r2_search_deeponet_C4_s20261117"
    e2e_fixture._write_run(root / "runs", master, "deeponet", "C4", 20261117, tid, 0.6)
    rd = root / "runs" / tid
    expected = select._expected_identity()

    def check():
        run = {"path": rd / "run_manifest.json",
               "manifest": paths.read_json(rd / "run_manifest.json"),
               "sha256": paths.sha256_file(rd / "run_manifest.json")}
        return select._validate(master, "deeponet", "C4", run, expected, allow_fixture=True)

    base = check()
    # Acceptable cross-forward rounding: 5e-8 at score ~0.6 is within rtol=1e-6.
    ck = torch.load(rd / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    ck["best_val"] = 0.6 + 5e-8
    torch.save(ck, rd / "checkpoints/best.pt")
    with (rd / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "val_selection", "best_val", "improved"])
        w.writerow([0, 0.6 + 5e-8, 0.6 + 5e-8, 1])
    man = paths.read_json(rd / "run_manifest.json")
    man["checkpoint_sha256"]["best"] = paths.sha256_file(rd / "checkpoints/best.pt")
    man["train_log_sha256"] = paths.sha256_file(rd / "train_log.csv")
    paths.write_json_atomic(rd / "run_manifest.json", man)
    rounded = check()
    # Material drift: 1e-3 must fail.
    ck["best_val"] = 0.6 + 1e-3
    torch.save(ck, rd / "checkpoints/best.pt")
    with (rd / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch", "val_selection", "best_val", "improved"])
        w.writerow([0, 0.6 + 1e-3, 0.6 + 1e-3, 1])
    man["checkpoint_sha256"]["best"] = paths.sha256_file(rd / "checkpoints/best.pt")
    man["train_log_sha256"] = paths.sha256_file(rd / "train_log.csv")
    man["eval_selection"] = 0.6
    paths.write_json_atomic(rd / "run_manifest.json", man)
    drift = check()
    # NaN must fail.
    man["eval_selection"] = float("nan")
    paths.write_json_atomic(rd / "run_manifest.json", man)
    nan = check()
    # Winner flip: C4 has lower reload score (0.6 vs C3 0.8) but C3 has lower best_val.
    root2 = Path(tempfile.mkdtemp())
    scores = {"C1": 0.9, "C2": 0.7, "C3": 0.6000001, "C4": 0.6}
    for cid, sc in scores.items():
        e2e_fixture._write_run(root2 / "runs", master, "deeponet", cid, 20261117,
                               f"r2_search_deeponet_{cid}_s20261117", sc)
    # Make reload best_val order opposite to score order within isclose tolerance.
    for cid, best in (("C3", 0.6), ("C4", 0.6000001)):
        d = root2 / "runs" / f"r2_search_deeponet_{cid}_s20261117"
        ck = torch.load(d / "checkpoints/best.pt", map_location="cpu", weights_only=False)
        ck["best_val"] = best
        torch.save(ck, d / "checkpoints/best.pt")
        with (d / "train_log.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["epoch", "val_selection", "best_val", "improved"])
            w.writerow([0, best, best, 1])
        m = paths.read_json(d / "run_manifest.json")
        m["checkpoint_sha256"]["best"] = paths.sha256_file(d / "checkpoints/best.pt")
        m["train_log_sha256"] = paths.sha256_file(d / "train_log.csv")
        paths.write_json_atomic(d / "run_manifest.json", m)
    flip = select.select_model(master, "deeponet", root2 / "runs", allow_fixture=True)
    flip_rejected = flip["status"] == "INCOMPLETE" and "winners disagree" in str(flip.get("reason"))
    ok = (base["ok"] and rounded["ok"] and not drift["ok"] and not nan["ok"] and flip_rejected)
    rec = {"schema": "r2-round2-select-regression-v1",
           "result": "PASS" if ok else "FAIL",
           "base": base, "acceptable_rounding": rounded,
           "drift_rejected": not drift["ok"], "drift_reason": drift.get("reason"),
           "nan_rejected": not nan["ok"], "nan_reason": nan.get("reason"),
           "winner_flip_rejected": flip_rejected, "winner_flip_status": flip.get("status"),
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    paths.write_json_atomic(Path(args.out), rec)
    print(json.dumps({"result": rec["result"], "base": base["ok"],
                      "rounded": rounded["ok"], "drift": drift["ok"],
                      "nan": nan["ok"]}, ensure_ascii=False))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
