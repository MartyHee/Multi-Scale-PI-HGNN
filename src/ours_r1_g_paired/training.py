"""G training loop: frozen R5 C4 budget/rules with variant model construction and frozen-branch checks."""
from __future__ import annotations
import csv, math, os, random, time, traceback
from pathlib import Path
import numpy as np
import torch

from . import config as cfg_mod
from . import data as gdata
from . import models as gmodels
from . import paths, make_tasks
from . import reload_check
from src.r2_round2 import locking as r2_locking
from src.r2_baseline import data as data_mod

TRAIN_LOG_HEADER = ["epoch", "train_loss", "val_design", "val_load", "val_joint",
                    "val_selection", "best_val", "improved", "no_improve",
                    "grad_norm", "epoch_sec"]


def _atomic_torch_save(obj, path):
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_csv_atomic(path, header, rows):
    tmp = Path(path).with_name(Path(path).name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(header)
        for r in rows:
            w.writerow(r)
        fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)


def _copy_atomic(src, dst):
    tmp = Path(dst).with_name(Path(dst).name + ".tmp")
    tmp.write_bytes(Path(src).read_bytes())
    os.replace(tmp, dst)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _capture_rng():
    st = {"torch": torch.get_rng_state(), "py": random.getstate(),
          "np": np.random.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _restore_rng(st):
    if not st:
        return
    torch.set_rng_state(st["torch"])
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _resolve_device(s):
    d = torch.device(s)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return d


def _micro_loss(model, batch):
    pd, pf = model(batch)
    if not (torch.isfinite(pd).all() and torch.isfinite(pf).all()):
        raise RuntimeError("non-finite model prediction")
    y_disp = batch["mesh_node"].y_disp
    y_force = batch["beam_element"].y_force
    if pd.shape != y_disp.shape or pf.shape != y_force.shape:
        raise RuntimeError(f"prediction/target shape mismatch {pd.shape}/{y_disp.shape} {pf.shape}/{y_force.shape}")
    loss = ((pd - y_disp) ** 2).mean() + ((pf - y_force) ** 2).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite training loss")
    return loss


def run_train(args) -> dict:
    """Run smoke or formal G training. Formal tasks require task_file + preflight via run_task."""
    variant = getattr(args, "variant", None)
    if variant not in paths.TRAIN_VARIANTS:
        raise RuntimeError(f"invalid G variant {variant!r}")
    resolved = cfg_mod.resolved_for(variant)
    c_hash = cfg_mod.config_hash(variant)
    task = None
    if getattr(args, "task_file", None):
        task = paths.read_json(Path(args.task_file))
        if task.get("variant_id") != variant or task.get("config_id") != "C4" or \
                task.get("model") != "graphgps":
            raise RuntimeError("G task variant/model/config mismatch")
        if task.get("config_sha256") != c_hash:
            raise RuntimeError("G task config hash mismatch")
    mode = "formal" if task is not None else "smoke"
    if mode == "formal" and getattr(args, "smoke", False):
        raise RuntimeError("smoke flag with formal task file")
    if mode == "formal" and any(x is not None for x in (
            getattr(args, "max_train_samples", None), getattr(args, "max_val_samples", None),
            getattr(args, "max_train_batches", None), getattr(args, "epochs", None))):
        raise RuntimeError("caps/overrides are smoke-only")
    seed = int(task["seed"] if task else getattr(args, "seed", paths.INITIAL_SEED))
    if seed not in (paths.INITIAL_SEED,) + paths.RESERVED_SEEDS:
        raise RuntimeError(f"invalid G seed {seed}")
    if task:
        expected_tid = paths.task_identity(variant, seed)
        if task.get("task_id") != expected_tid:
            raise RuntimeError(f"G task id mismatch: {task.get('task_id')} != {expected_tid}")
        if task.get("schema") != paths.SCHEMA_TASK or task.get("batch_id") != paths.BATCH_ID or \
                task.get("fixture") is not False or task.get("smoke") is not False:
            raise RuntimeError("G task schema/batch/fixture/smoke mismatch")
        if seed not in paths.PAIRED_SEEDS or task.get("stage") != "seed":
            raise RuntimeError("paired G task must use seed stage for 20261118/20261119")
        if task != make_tasks.expected_task(variant, seed, task.get("stage")):
            raise RuntimeError("G task differs from frozen paired task")
    tr = dict(resolved["training"])
    if mode == "smoke" and getattr(args, "epochs", None) is not None:
        tr["epochs"] = int(args.epochs)
    out_root = Path(getattr(args, "out_root", "") or paths.G_OUT)
    if getattr(args, "run_dir", None):
        run_dir = Path(args.run_dir)
    elif task:
        run_dir = out_root / "runs" / task["task_id"]
    else:
        run_dir = out_root / "smoke" / f"{variant}_s{seed}"
    if run_dir.exists() and any(run_dir.iterdir()) and not getattr(args, "resume", None):
        raise RuntimeError(f"run directory already exists: {run_dir}")
    device = _resolve_device(getattr(args, "device", "cpu"))
    if device.type == "cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before GPU training/reload")
    reload_check.configure_deterministic_eval()
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    lock = run_dir / ".g_lock"
    r2_locking.acquire_lock(lock, wait_sec=0.0)
    started = False
    try:
        data = data_mod.R2Data(paths.PROCESSED, verify_release=True)
        data.verify_stats_against_splits()
        for role in paths.ALL_ROLES:
            data.verify_split_ownership(role)
        train_base = data.train().dataset
        val_bundles = data.val_slices()
        val_bases = {r: val_bundles[r].dataset for r in paths.VAL_ROLES}
        train_ids = list(range(len(train_base)))
        caps = {"max_train_samples": getattr(args, "max_train_samples", None) if mode == "smoke" else None,
                "max_val_samples": getattr(args, "max_val_samples", None) if mode == "smoke" else None,
                "max_train_batches": None}
        if mode == "smoke":
            mts = getattr(args, "max_train_samples", None)
            if mts is not None:
                train_ids = train_ids[:int(mts)]
            if getattr(args, "max_train_batches", None) is not None:
                tr["max_train_batches_per_epoch"] = int(args.max_train_batches)
                caps["max_train_batches"] = int(args.max_train_batches)
        if mode == "formal":
            sids = [str(train_base.sample_ids[i]) for i in train_ids]
            try:
                gdata.validate_role_sample_ids("train", sids)
            except Exception as exc:
                raise RuntimeError(f"formal train identity mismatch: {exc}")
            for r, n in paths.VAL_COUNTS.items():
                if len(val_bases[r]) != n:
                    raise RuntimeError(f"formal {r} count mismatch")
                try:
                    gdata.validate_role_sample_ids(r, list(val_bases[r].sample_ids))
                except Exception as exc:
                    raise RuntimeError(f"formal {r} sample identity mismatch: {exc}")
        identity = {
            "schema": "ours-study1-g-paired-run-identity-v1", "mode": mode,
            "task_id": (task or {}).get("task_id"), "stage": (task or {}).get("stage"),
            "variant_id": variant, "variant_name": paths.VARIANT_META[variant]["variant"],
            "model": "graphgps", "config_id": "C4",
            "config_sha256": c_hash, "base_config_sha256": paths.G0_CONFIG_SHA256,
            "seed": seed, "run_dir": run_dir.as_posix(),
            "dataset_manifest_sha256": paths.EXPECTED_DATA["dataset_manifest_sha256"],
            "t3_stats_sha256": paths.EXPECTED_DATA["t3_stats_sha256"],
            "data_spec_sha256": paths.EXPECTED_DATA["data_spec_sha256"],
            "loader_sha256": paths.EXPECTED_DATA["loader_sha256"],
            "train_sample_list_sha256": paths.sha256_ids([train_base.sample_ids[i] for i in train_ids]),
            "train_sample_count": len(train_ids),
            "val_sample_list_sha256": {r: paths.sha256_ids(list(val_bases[r].sample_ids))
                                       for r in paths.VAL_ROLES},
            "val_sample_counts": {r: len(val_bases[r]) for r in paths.VAL_ROLES},
            "caps": caps, "code_sha256": paths.code_identity(), "fixture": False,
            "physical_gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "physical_gpu_declared": os.environ.get("OURS_G_PHYSICAL_GPU", ""),
        }
        _seed(seed)
        model = gmodels.build_g_model(variant, resolved)
        model.rwse_cache_dir = str((run_dir / "cache" / "rwse").resolve())
        Path(model.rwse_cache_dir).mkdir(parents=True, exist_ok=True)
        model = model.to(device)
        param_report = gmodels.parameter_report(model)
        n_params = int(param_report["registered_parameter_elements"])
        trainable = [p for p in model.parameters() if p.requires_grad]
        frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
        initial_frozen = {n: p.detach().cpu().clone() for n, p in frozen}
        opt = torch.optim.Adam(trainable, lr=float(resolved["lr"]),
                               weight_decay=float(tr["weight_decay"]))
        ckpt_dir = run_dir / "checkpoints"
        best_path = ckpt_dir / "best.pt"; last_path = ckpt_dir / "last.pt"
        log_path = run_dir / "train_log.csv"; manifest_path = run_dir / "run_manifest.json"
        gen_root = run_dir / "recovery"; gen_root.mkdir(exist_ok=True)
        log_rows = []; start_epoch = 0; best_val = math.inf; best_epoch = -1; no_improve = 0
        resumed = None
        if getattr(args, "resume", None):
            if not manifest_path.is_file():
                raise RuntimeError("resume requires existing manifest")
            resume_path = Path(args.resume).resolve()
            if resume_path != last_path.resolve():
                raise RuntimeError(f"resume must be {last_path}")
            prev = paths.read_json(manifest_path)
            if prev.get("status") == "COMPLETE":
                raise RuntimeError("completed run cannot be resumed")
            if prev.get("identity") != identity:
                raise RuntimeError("resume identity mismatch")
            rec = prev.get("recovery")
            if not rec or not rec.get("gen"):
                raise RuntimeError("resume manifest lacks recovery generation")
            gen_rel = rec["gen"]
            if not gen_rel.startswith("recovery/"):
                raise RuntimeError("resume generation path invalid")
            gen_dir = (run_dir / gen_rel).resolve()
            if gen_root.resolve() not in gen_dir.parents:
                raise RuntimeError("resume generation escapes recovery root")
            gen_last, gen_best, gen_log = gen_dir / "last.pt", gen_dir / "best.pt", gen_dir / "train_log.csv"
            for f in (gen_last, gen_best, gen_log):
                if not f.is_file():
                    raise RuntimeError(f"resume generation missing {f.name}")
            if paths.sha256_file(gen_log) != rec.get("log_sha256") or \
                    paths.sha256_file(gen_last) != rec.get("last_sha256") or \
                    paths.sha256_file(gen_best) != rec.get("best_sha256"):
                raise RuntimeError("resume generation hash mismatch")
            ck_sha = prev.get("checkpoint_sha256", {})
            if prev.get("train_log_sha256") != rec.get("log_sha256") or \
                    ck_sha.get("last") != rec.get("last_sha256") or ck_sha.get("best") != rec.get("best_sha256"):
                raise RuntimeError("resume manifest/generation binding mismatch")
            ck = torch.load(gen_last, map_location="cpu", weights_only=False)
            if ck.get("identity") != identity:
                raise RuntimeError("resume checkpoint identity mismatch")
            if not isinstance(ck.get("model_state"), dict) or not ck["model_state"]:
                raise RuntimeError("resume checkpoint model_state missing")
            if "optimizer_state" not in ck or "rng" not in ck:
                raise RuntimeError("resume checkpoint optimizer/RNG missing")
            next_epoch = int(ck.get("next_epoch", -1))
            if int(ck.get("epoch", -2)) != next_epoch - 1 or next_epoch != int(rec.get("epoch", -1)) + 1:
                raise RuntimeError("resume checkpoint/generation epoch mismatch")
            best_ck_epoch = int(ck.get("best_epoch", -1))
            if best_ck_epoch != int(rec.get("best_epoch", -2)):
                raise RuntimeError("resume best_epoch mismatch")
            if best_ck_epoch >= 0:
                best_ck = torch.load(gen_best, map_location="cpu", weights_only=False)
                if best_ck.get("identity") != identity or not isinstance(best_ck.get("model_state"), dict):
                    raise RuntimeError("resume best checkpoint identity mismatch")
                if abs(float(best_ck.get("best_val", float("nan"))) - float(ck.get("best_val", float("nan")))) > 1e-12:
                    raise RuntimeError("resume best_val mismatch")
            with gen_log.open(encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh); header_row = next(reader)
                if header_row != TRAIN_LOG_HEADER:
                    raise RuntimeError("resume train_log header mismatch")
                raw_rows = list(reader)
            if len(raw_rows) != next_epoch or [int(r[0]) for r in raw_rows] != list(range(next_epoch)):
                raise RuntimeError("resume train_log continuity mismatch")
            if next_epoch > int(tr["epochs"]):
                raise RuntimeError("resume next_epoch exceeds configured epochs")
            _copy_atomic(gen_last, last_path); _copy_atomic(gen_best, best_path); _copy_atomic(gen_log, log_path)
            model.load_state_dict(ck["model_state"]); model.to(device)
            opt.load_state_dict(ck["optimizer_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if torch.is_tensor(v):
                        st[k] = v.to(device)
            start_epoch = next_epoch; best_val = float(ck.get("best_val", math.inf))
            best_epoch = best_ck_epoch; no_improve = int(ck.get("no_improve", 0))
            _restore_rng(ck.get("rng")); log_rows = raw_rows
            resumed = {"from": str(args.resume), "next_epoch": start_epoch,
                       "best_val": best_val, "best_epoch": best_epoch,
                       "no_improve": no_improve, "recovery_gen": gen_rel}
            manifest = prev; manifest["status"] = "RUNNING"; manifest["resumed"] = resumed
        elif manifest_path.is_file():
            raise RuntimeError("run exists and is not resumed")
        else:
            manifest = {
                "schema": paths.SCHEMA_TRAIN_RUN, "status": "RUNNING",
                "identity": identity, "variant_id": variant,
                "resolved_config": resolved, "base_config_sha256": paths.G0_CONFIG_SHA256,
                "n_params": n_params, "param_report": param_report,
                "frozen_initial_sha256": {n: paths.sha256_json(p.detach().cpu().numpy().tolist())
                                          for n, p in frozen} if len(frozen) <= 4 else {},
                "fixture": False,
                "device_info": {"device": str(device), "torch": torch.__version__,
                                "cuda_available": torch.cuda.is_available(),
                                "cuda_device_name": torch.cuda.get_device_name(0) if (torch.cuda.is_available() and device.type == "cuda") else None},
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "resumed": resumed,
            }
        paths.write_json_atomic(manifest_path, manifest)
        started = True
        if not log_path.is_file():
            _write_csv_atomic(log_path, TRAIN_LOG_HEADER, [])
        run_wall_start = time.time()
        prior_wall = float(manifest.get("elapsed_wall_sec_so_far", 0.0) or 0.0)
        prior_peak_alloc = manifest.get("peak_allocated_mb_so_far")
        prior_peak_res = manifest.get("peak_reserved_mb_so_far")
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        bs = int(tr["batch_size"])
        micro = int(resolved.get("micro_batch_size", 2))
        vbs = int(tr.get("val_batch_size", 8))
        max_b = tr.get("max_train_batches_per_epoch")
        min_delta = float(tr.get("min_delta", 0.0)); patience = int(tr.get("patience", 15))
        completed = start_epoch
        already_stopped = bool(getattr(args, "resume", None) and no_improve >= patience)
        epochs_iter = range(start_epoch, int(tr["epochs"])) if not already_stopped else []
        for epoch in epochs_iter:
            model.train(); t_ep = time.time()
            rng = np.random.default_rng((seed * 100003 + epoch) % (2 ** 32))
            order = rng.permutation(len(train_ids)).tolist()
            loss_sum = 0.0; nb = 0; gnorm = 0.0
            for st in range(0, len(order), bs):
                if max_b is not None and nb >= int(max_b):
                    break
                chunk = [train_ids[i] for i in order[st:st + bs]]
                opt.zero_grad(set_to_none=True)
                subchunks = [chunk[i:i + micro] for i in range(0, len(chunk), micro)]
                loss_value = 0.0
                for sub in subchunks:
                    batch = data_mod.R2Data.batch(train_base, sub, device=device)[0]
                    loss = _micro_loss(model, batch)
                    weight = float(len(sub)) / float(len(chunk))
                    (loss * weight).backward()
                    loss_value += float(loss.detach()) * weight
                if any(p.grad is not None for _, p in frozen):
                    raise RuntimeError("frozen G branch received gradient")
                grads = [p.grad for p in trainable if p.grad is not None]
                if len(grads) != len(trainable) or not all(torch.isfinite(g).all() for g in grads):
                    raise RuntimeError(f"non-finite/missing gradient coverage {len(grads)}/{len(trainable)}")
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, float(tr.get("grad_clip", 5.0))))
                if not math.isfinite(gnorm):
                    raise RuntimeError("non-finite gradient norm")
                opt.step(); loss_sum += loss_value; nb += 1
            model.eval()
            with torch.no_grad():
                with reload_check.deterministic_eval_context(device):
                    val_out = data_mod.evaluate_slices(
                        data, model, val_bundles, device, batch_size=vbs,
                        max_samples=caps["max_val_samples"], collect_rows=False)
            sel = data_mod.selection_from_slices(val_out)
            if not math.isfinite(sel):
                raise RuntimeError("non-finite validation selection")
            improved = sel < best_val - min_delta
            if improved:
                best_val = sel; best_epoch = epoch; no_improve = 0
            else:
                no_improve += 1
            gen_dir = gen_root / f"epoch_{epoch:04d}"; gen_dir.mkdir(parents=True, exist_ok=True)
            if improved:
                _atomic_torch_save({"model_state": model.state_dict(), "identity": identity,
                                    "epoch": epoch, "best_val": best_val,
                                    "slice_selection": {r: float(val_out[r]["selection_metric"])
                                                        for r in val_out}}, gen_dir / "best.pt")
            else:
                _copy_atomic(best_path, gen_dir / "best.pt")
            _atomic_torch_save({
                "model_state": model.state_dict(), "optimizer_state": opt.state_dict(),
                "identity": identity, "epoch": epoch, "next_epoch": epoch + 1,
                "best_val": best_val, "best_epoch": best_epoch,
                "no_improve": no_improve, "rng": _capture_rng(),
            }, gen_dir / "last.pt")
            row = [epoch, loss_sum / max(nb, 1),
                   val_out["val_design"]["selection_metric"],
                   val_out["val_load"]["selection_metric"],
                   val_out["val_joint"]["selection_metric"],
                   sel, best_val, int(improved), no_improve, gnorm, round(time.time() - t_ep, 4)]
            log_rows = log_rows + [row]
            _write_csv_atomic(gen_dir / "train_log.csv", TRAIN_LOG_HEADER, log_rows)
            _copy_atomic(gen_dir / "last.pt", last_path)
            _copy_atomic(gen_dir / "best.pt", best_path)
            _copy_atomic(gen_dir / "train_log.csv", log_path)
            rec = {"gen": gen_dir.relative_to(run_dir).as_posix(), "epoch": epoch,
                   "log_sha256": paths.sha256_file(gen_dir / "train_log.csv"),
                   "log_bytes": (gen_dir / "train_log.csv").stat().st_size,
                   "last_sha256": paths.sha256_file(gen_dir / "last.pt"),
                   "best_sha256": paths.sha256_file(gen_dir / "best.pt"),
                   "best_epoch": best_epoch, "best_val": best_val, "no_improve": no_improve}
            cur_peak_a = cur_peak_r = None
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
                cur_peak_a = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
                cur_peak_r = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
            peak_a_so_far = max([x for x in (prior_peak_alloc, cur_peak_a) if x is not None], default=None)
            peak_r_so_far = max([x for x in (prior_peak_res, cur_peak_r) if x is not None], default=None)
            manifest.update({"status": "RUNNING", "epochs_completed": epoch + 1,
                             "next_epoch": epoch + 1, "best_epoch": best_epoch,
                             "best_val": best_val, "no_improve": no_improve,
                             "train_log_sha256": rec["log_sha256"],
                             "checkpoint_sha256": {"best": rec["best_sha256"], "last": rec["last_sha256"]},
                             "elapsed_wall_sec_so_far": round(prior_wall + (time.time() - run_wall_start), 4),
                             "peak_allocated_mb_so_far": peak_a_so_far,
                             "peak_reserved_mb_so_far": peak_r_so_far,
                             "recovery": rec})
            paths.write_json_atomic(manifest_path, manifest)
            for old_gen in sorted(gen_root.glob("epoch_*")):
                try:
                    ep = int(old_gen.name.split("_")[1])
                except Exception:
                    continue
                if ep < epoch - 1:
                    import shutil as _sh
                    _sh.rmtree(old_gen, ignore_errors=True)
            completed = epoch + 1
            if no_improve >= patience:
                break
        ck_best = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_best["model_state"]); model.to(device); model.eval()
        with torch.no_grad():
            with reload_check.deterministic_eval_context(device) as det_eval:
                ev = data_mod.evaluate_slices(data, model, val_bundles, device, batch_size=vbs,
                                              max_samples=caps["max_val_samples"], collect_rows=True)
                det_eval_settings = dict(det_eval)
        selection = data_mod.selection_from_slices(ev)
        ev_path = run_dir / "val_errors.npz"
        data_mod.export_slice_evidence(ev_path, ev)
        rec_metric = data_mod.recompute_selection_from_evidence(ev_path, data.train_std())
        recompute_diff = abs(float(rec_metric["selection"]) - float(selection))
        frozen_unchanged = all(torch.equal(initial_frozen[n], p.detach().cpu())
                               for n, p in frozen)
        reload_res = None; reload_error = None
        try:
            devices = ("cpu", "cuda:0") if device.type == "cuda" else ("cpu",)
            reload_res = reload_check.check_run_checkpoint(run_dir, variant, data, devices=devices)
            reload_ok = bool(reload_res["overall_passed"])
        except Exception as exc:
            reload_ok = False; reload_error = f"{type(exc).__name__}: {exc}"
        metrics = {
            "schema": paths.SCHEMA_VAL_METRICS, "variant_id": variant,
            "variant": paths.VARIANT_META[variant]["variant"],
            "model": "graphgps", "config_id": "C4", "seed": seed,
            "config_sha256": c_hash,
            "selection_metric": selection,
            "slice_selection": {r: float(s["selection_metric"]) for r, s in ev.items()},
            "slices": {r: {"n_samples": s["n_samples"], "metrics": s["metrics"]} for r, s in ev.items()},
            "recomputed_from_sums": rec_metric, "recompute_abs_diff": recompute_diff,
            "component_meta": data.component_meta(),
            "reload_ok": reload_ok, "reload_details": reload_res, "reload_error": reload_error,
            "best_epoch": int(ck_best["epoch"]), "n_params": n_params,
            "param_report": param_report, "frozen_params_unchanged": bool(frozen_unchanged),
            "device": str(device), "deterministic_eval": det_eval_settings,
        }
        vm_path = run_dir / "val_metrics.json"
        elapsed_this_wall = time.time() - run_wall_start
        elapsed_epochs_total = float(sum(float(r[10]) for r in log_rows))
        elapsed_epochs_before = float(sum(float(r[10]) for r in log_rows if int(r[0]) < start_epoch))
        elapsed_epochs_after = float(sum(float(r[10]) for r in log_rows if int(r[0]) >= start_epoch))
        cur_peak_a = cur_peak_r = None
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            cur_peak_a = round(torch.cuda.max_memory_allocated() / 1024 ** 2, 1)
            cur_peak_r = round(torch.cuda.max_memory_reserved() / 1024 ** 2, 1)
        peak_a = max([x for x in (prior_peak_alloc, cur_peak_a) if x is not None], default=None)
        peak_r = max([x for x in (prior_peak_res, cur_peak_r) if x is not None], default=None)
        timing = {
            "elapsed_wall_sec_total": round(prior_wall + elapsed_this_wall, 4),
            "elapsed_wall_sec_this_run": round(elapsed_this_wall, 4),
            "elapsed_wall_sec_before_resume": round(prior_wall, 4),
            "elapsed_wall_sec_after_resume": round(elapsed_this_wall, 4),
            "elapsed_sec_epochs_total": round(elapsed_epochs_total, 4),
            "elapsed_sec_epochs_before_resume": round(elapsed_epochs_before, 4),
            "elapsed_sec_epochs_after_resume": round(elapsed_epochs_after, 4),
            "peak_allocated_mb": peak_a, "peak_reserved_mb": peak_r,
            "peak_allocated_mb_this_run": cur_peak_a, "peak_reserved_mb_this_run": cur_peak_r,
            "measurement_device": str(device),
            "measurement_kind": "cuda_single_card_peak" if device.type == "cuda" else "cpu_no_gpu_peak",
        }
        metrics.update(timing)
        paths.write_json_atomic(vm_path, metrics)
        status = "COMPLETE" if (reload_ok and recompute_diff < 1e-9 and math.isfinite(float(selection))
                                and frozen_unchanged) else "FAILED_ACCEPTANCE"
        manifest.update({
            "status": status, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "eval_selection": selection, "slice_selection": metrics["slice_selection"],
            "best_epoch": int(ck_best["epoch"]), "epochs_completed": int(completed),
            "resumed": resumed, "recompute_abs_diff": recompute_diff,
            "reload_ok": reload_ok, "reload_details": reload_res, "reload_error": reload_error,
            "frozen_params_unchanged": bool(frozen_unchanged),
            "checkpoint_sha256": {"best": paths.sha256_file(best_path),
                                  "last": paths.sha256_file(last_path)},
            "train_log_sha256": paths.sha256_file(log_path),
            "val_metrics_sha256": paths.sha256_file(vm_path),
            "val_evidence_sha256": paths.sha256_file(ev_path),
            **timing,
        })
        paths.write_json_atomic(manifest_path, manifest)
        return manifest
    except Exception as exc:
        if started:
            try:
                cur = paths.read_json(run_dir / "run_manifest.json")
            except Exception:
                cur = {"schema": paths.SCHEMA_TRAIN_RUN}
            cur.update({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc()})
            paths.write_json_atomic(run_dir / "run_manifest.json", cur)
        raise
    finally:
        r2_locking.release_lock(lock)
