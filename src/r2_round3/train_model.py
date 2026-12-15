"""Train one round-3 full-field baseline (GINO / Transolver / Transolver++)."""
from __future__ import annotations

import argparse
import json

from . import config as cfg_mod
from . import paths
from . import training


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--task-file")
    ap.add_argument("--model", default="transolver", choices=paths.MODELS)
    ap.add_argument("--config-id", choices=paths.CONFIG_IDS)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--out-root", default=str(paths.ROUND3_OUT))
    ap.add_argument("--run-dir")
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-train-batches", type=int)
    ap.add_argument("--max-train-samples", type=int)
    ap.add_argument("--max-val-samples", type=int)
    args = ap.parse_args(argv)
    if not args.task_file and args.config_id is None:
        ap.error("--config-id required without --task-file")
    try:
        m = training.run_train(args)
        print(json.dumps({
            "status": m["status"], "run_dir": m["identity"]["run_dir"],
            "eval_selection": m.get("eval_selection"),
            "best_epoch": m.get("best_epoch"),
            "reload_ok": m.get("reload_ok")}, ensure_ascii=False))
        return 0 if m["status"] == "COMPLETE" else 2
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "FAILED",
                          "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
