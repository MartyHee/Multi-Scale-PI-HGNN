"""Generate round-7 seed task manifests from frozen selections (2 models x 2 seeds = 4)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import config as cfg_mod
from . import paths
from . import select as select_mod

SEED_BATCH = paths.SEED_BATCH


def seed_tasks(master, selections: dict, batch: str, selection_shas: dict,
               allow_fixture: bool = False) -> list[dict]:
    tasks = []
    idx = 0
    for model in cfg_mod.MODELS:
        sel = selections[model]
        if sel.get("status") != "FROZEN" or sel.get("model") != model:
            raise RuntimeError(f"selection not FROZEN/for {model}")
        if bool(sel.get("fixture")) and not allow_fixture:
            raise RuntimeError(f"fixture selection cannot create production seed tasks: {model}")
        if bool(sel.get("fixture")) != bool(allow_fixture):
            raise RuntimeError("selection fixture flag mismatch")
        cid = sel.get("selected_config_id")
        if cid not in paths.CONFIG_IDS:
            raise RuntimeError("invalid selected config")
        r = cfg_mod.resolve(master, model, cid)
        if sel.get("selected_config_sha256") != cfg_mod.config_hash(r):
            raise RuntimeError("selection config hash mismatch")
        run_dir = Path(sel.get("selected_run_dir", ""))
        man = run_dir / "run_manifest.json"
        if not man.is_file() or paths.sha256_file(man) != sel.get("selected_run_manifest_sha256"):
            raise RuntimeError("selection source manifest missing/SHA mismatch")
        ck = run_dir / "checkpoints/best.pt"
        if not ck.is_file() or paths.sha256_file(ck) != sel.get("selected_checkpoint_sha256"):
            raise RuntimeError("selection source checkpoint missing/SHA mismatch")
        for seed in paths.SEED_SEEDS:
            gpu = idx % 7
            wave = idx // 7
            tasks.append({
                "schema": "r2-round7-task-v1",
                "task_id": f"r7_seed_{model}_{cid}_s{seed}",
                "batch_id": batch, "stage": "seed", "model": model,
                "config_id": cid, "config_sha256": cfg_mod.config_hash(r),
                "seed": int(seed), "physical_gpu": gpu, "worker_type": "gpu",
                "queue_order": wave,
                "depends_on_selection_sha256": selection_shas[model],
            })
            idx += 1
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--selection-dir", required=True)
    ap.add_argument("--runs-root", required=True)
    ap.add_argument("--out-dir", default="remote_jobs/r2_round7")
    ap.add_argument("--batch", default=SEED_BATCH)
    ap.add_argument("--allow-fixture", action="store_true")
    args = ap.parse_args(argv)
    master = cfg_mod.load_master(args.config)
    sel_dir = Path(args.selection_dir)
    selections = {}
    shas = {}
    for model in cfg_mod.MODELS:
        sp = sel_dir / f"{model}.json"
        if not sp.is_file():
            raise SystemExit(f"missing selection {sp}")
        info = select_mod.validate_selection(
            sp, master, model, Path(args.runs_root),
            allow_fixture=args.allow_fixture)
        selections[model] = info["selection"]
        shas[model] = paths.sha256_file(sp)
    tasks = seed_tasks(master, selections, args.batch, shas,
                       allow_fixture=args.allow_fixture)
    out = Path(args.out_dir)
    tdir = out / "tasks"
    tdir.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        paths.write_json_atomic(tdir / f"{t['task_id']}.json", t)
    manifest = {
        "schema": "r2-round7-batch-manifest-v1",
        "batch_id": args.batch, "stage": "seed",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection_dir": str(sel_dir),
        "selection_sha256": shas,
        "selections": selections,
        "tasks": tasks, "n_tasks": len(tasks), "n_instances_final": 6,
    }
    paths.write_json_atomic(out / f"batch_{args.batch}.json", manifest)
    print(json.dumps({"batch_id": args.batch, "n_tasks": len(tasks)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
