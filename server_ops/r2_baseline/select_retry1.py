"""Freeze R2 search results after checking epoch and reload evidence separately.

This postprocessor has its own LF digest. It does not change the training tree,
the original preflight receipt, any run, or the ordering by eval_selection.
"""
import argparse
import csv
import math
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.r2_baseline import config, data, make_tasks, package_results, paths, select


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(a, b, name):
    require(math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-9,
            f"{name}: {a} != {b}")


def check_neural(run, expected, std):
    # package_results.build already checked formal identity, config, dataset,
    # best and last checkpoint hashes, and required files.
    d = Path(run["run_dir"])
    m = paths.read_json(d / "run_manifest.json")
    ident = m["identity"]
    require(ident["code_sha256"] == paths.code_identity(), "training code mismatch")
    for key, field in (("train_sample_list_sha256", "train_hash"),
                       ("train_sample_count", "train_count"),
                       ("val_sample_list_sha256", "val_hashes"),
                       ("val_sample_counts", "val_counts")):
        require(ident[key] == expected[field], key)
    require(m["best_reload_ok"] and m["bn_eval_buffer_stable"], "reload or BN check")
    ck = torch.load(d / "checkpoints/best.pt", map_location="cpu", weights_only=False)
    require(ck["identity"] == ident and isinstance(ck["model_state"], dict)
            and ck["model_state"], "checkpoint identity or model state")
    log = d / "train_log.csv"
    require(paths.sha256_file(log) == m["train_log_sha256"], "train log hash")
    with log.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    epoch, best, score = m["best_epoch"], m["best_val"], m["eval_selection"]
    require(len(rows) == m["epochs_completed"] and 0 <= epoch < len(rows)
            and epoch == ck["epoch"] and int(rows[epoch]["epoch"]) == epoch
            and int(rows[epoch]["improved"]) == 1, "best epoch")
    for value in (ck["best_val"], float(rows[epoch]["val_selection"]),
                  float(rows[epoch]["best_val"]), float(rows[-1]["best_val"])):
        same(best, value, "saved best vs epoch log")
    vm = paths.read_json(d / "val_metrics.json")
    ev = d / "val_errors.npz"
    recomputed = data.recompute_selection_from_evidence(ev, std)
    same(score, vm["selection_metric"], "reload vs metrics")
    same(score, recomputed["selection"], "reload vs evidence")
    require(vm["best_epoch"] == epoch and set(vm["slice_selection"]) ==
            set(expected["val_counts"]) == set(vm["slices"]), "validation slices or epoch")
    for role, count in expected["val_counts"].items():
        s = vm["slices"][role]
        require(s["n_samples"] == count and all(s["metrics"][task]["n_graphs"] == count
                for task in ("disp", "force")), f"{role} graph count")
        same(ck["slice_selection"][role], float(rows[epoch][role]), role + " epoch")
        same(vm["slice_selection"][role], m["slice_selection"][role], role + " reload")
        same(vm["slice_selection"][role], recomputed[role]["selection"], role + " sums")
    same(best, sum(ck["slice_selection"].values()) / 3, "epoch slice mean")
    # Different forwards: retain both values. Stop for review on material drift.
    require(math.isclose(best, score, rel_tol=1e-6, abs_tol=1e-9),
            f"epoch/reload drift requires review: {best} vs {score}")
    return dict(status="PASS", reason=None, score=score, best_epoch=epoch, best_val=best,
                reload_abs_diff=abs(score - best), run_dir=str(d), n_params=m["n_params"],
                run_manifest_sha256=run["run_manifest_sha256"],
                checkpoint_sha256=m["checkpoint_sha256"], train_log_sha256=m["train_log_sha256"],
                val_metrics_sha256=paths.sha256_file(d / "val_metrics.json"),
                val_evidence_sha256=paths.sha256_file(ev))


def freeze(root):
    root = Path(root).resolve()
    runs, dest = root / "runs", root / "selection"
    require(not dest.exists() or (dest.is_dir() and not any(dest.iterdir())),
            f"Refusing to replace existing selection: {dest}")
    master = config.load_master()
    summary, _ = package_results.build(runs, "search", None)
    by_id = {r["task_id"]: r for r in summary["runs"]}
    expected = select._split_identity()
    std = data.R2Data().train_std()
    records = {}
    for model in config.NEURAL_MODELS:
        configs = {}
        for cid in config.CONFIG_IDS:
            tid = f"r2_search_{model}_{cid}_s20261117"
            run = by_id[tid]
            require((run["model"], run["config_id"], run["seed"]) == (model, cid, 20261117), tid)
            try:
                configs[cid] = check_neural(run, expected, std)
            except Exception as exc:
                raise RuntimeError(f"{tid}: {exc}") from exc
            print(tid, "reload_abs_diff", configs[cid]["reload_abs_diff"])
        cid = min(configs, key=lambda k: (configs[k]["score"], k))
        require(cid == min(configs, key=lambda k: (configs[k]["best_val"], k)),
                f"{model}: epoch/reload winners disagree, review required")
        winner = configs[cid]
        records[model] = dict(
            schema="r2-config-selection-v1", model=model, seed=20261117, status="FROZEN",
            configs=configs, selected_config_id=cid,
            selected_config_sha256=config.config_hash(config.resolve_neural(master, model, cid)),
            selection_metric=winner["score"],
            selection_rule="lowest validation selection; tie -> lowest config id",
            selected_run_dir=winner["run_dir"],
            selected_run_manifest_sha256=winner["run_manifest_sha256"],
            selected_checkpoint_sha256=winner["checkpoint_sha256"]["best"],
            data_identity={k: paths.EXPECTED[k] for k in ("dataset_manifest_sha256",
                "t3_stats_sha256", "loader_sha256", "data_spec_sha256")},
            code_sha256=paths.code_identity(),
            created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            verification="same pass abs < 1e-9; separate forwards isclose rtol=1e-6 "
                         "atol=1e-9 and identical winner")
    ridge = select.select_ridge(master, runs)
    require(ridge["status"] == "FROZEN", str(ridge["configs"]))
    records["ridge_pod"] = ridge
    # Validate all three records and seed dependencies before publishing any.
    with tempfile.TemporaryDirectory(dir=root) as staging:
        for model, record in records.items():
            record["selector_sha256_lf"] = paths.sha256_lf(Path(__file__))
            p = Path(staging) / (model + ".json")
            paths.write_json_atomic(p, record)
            if model in config.NEURAL_MODELS:
                make_tasks.build_seed_tasks(master, paths.read_json(p), "check", paths.sha256_file(p))
        dest.mkdir(exist_ok=True)
        for p in Path(staging).glob("*.json"):
            with (dest / p.name).open("xb") as out:
                out.write(p.read_bytes())
    for model, rec in records.items():
        print("FROZEN", model, rec["selected_config_id"], rec["selection_metric"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    freeze(parser.parse_args().root)
