"""G smoke training CLI; formal tasks must enter via run_task with preflight checks."""
from __future__ import annotations
import argparse, json
from . import paths, training


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", required=True, choices=paths.TRAIN_VARIANTS)
    ap.add_argument("--seed", type=int, default=paths.INITIAL_SEED)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-val-samples", type=int, default=None)
    ap.add_argument("--max-train-batches", type=int, default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-root", default=str(paths.G_OUT))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--task-file", default=None)
    args = ap.parse_args(argv)
    if not args.smoke or args.task_file:
        raise SystemExit("formal G training must use src.ours_r1_g.run_task with --preflight-receipt")
    if args.seed not in (paths.INITIAL_SEED,) + paths.RESERVED_SEEDS:
        raise SystemExit(f"invalid seed {args.seed}")
    man = training.run_train(args)
    print(json.dumps({"status": man["status"], "variant_id": man["variant_id"],
                      "run_dir": man["identity"]["run_dir"],
                      "best_epoch": man.get("best_epoch"), "selection": man.get("eval_selection"),
                      "resumed": bool(man.get("resumed"))}, ensure_ascii=False))
    return 0 if man["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
