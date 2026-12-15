"""Independent DeepONet reload acceptance (CPU + deterministic physical GPU0).

Never trains, never re-scores the validation set and never edits the original
run directory.  On success it atomically publishes a separate supplement
record bound to the original bytes, tool identity and environment.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

from . import supplement_common as sc


class ReloadCheckError(RuntimeError):
    pass


class DeterministicUnavailable(RuntimeError):
    pass


def _require(cond, msg):
    if not cond:
        raise ReloadCheckError(msg)


def _load_best_state(best_path, core):
    import torch
    ck = torch.load(best_path, map_location="cpu", weights_only=True)
    _require(isinstance(ck, dict), "best.pt structure invalid")
    _require(ck.get("identity") == core["identity"], "best.pt identity mismatch")
    _require(ck.get("epoch") == core["best_epoch"], "best.pt epoch mismatch")
    _require(math.isclose(float(ck.get("best_val", float("nan"))),
                          float(core["best_val"]), rel_tol=0.0, abs_tol=1e-12),
             "best.pt best_val mismatch")
    state = ck.get("model_state")
    _require(isinstance(state, dict) and state, "best.pt model_state missing")
    return state


def _state_meta_equal(a, b, label):
    import torch
    _require(isinstance(a, dict) and isinstance(b, dict), f"{label} not dict")
    _require(set(a.keys()) == set(b.keys()), f"{label} keys differ")
    for k in a:
        ta, tb = a[k], b[k]
        _require(isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor),
                 f"{label} {k} not tensor")
        _require(ta.dtype == tb.dtype and tuple(ta.shape) == tuple(tb.shape),
                 f"{label} dtype/shape mismatch {k}")
        _require(bool(torch.isfinite(ta).all() and torch.isfinite(tb).all()),
                 f"{label} non-finite {k}")
        _require(torch.equal(ta.cpu(), tb.cpu()), f"{label} value mismatch {k}")


def _check_model_state(model, state, label):
    import torch
    actual = model.state_dict()
    _require(set(actual.keys()) == set(state.keys()), f"{label} keys differ")
    for k, v in actual.items():
        ref = state[k]
        _require(v.dtype == ref.dtype and tuple(v.shape) == tuple(ref.shape),
                 f"{label} dtype/shape mismatch {k}")
        _require(bool(torch.isfinite(ref).all()), f"{label} non-finite {k}")
        _require(torch.equal(v.detach().cpu(), ref.detach().cpu()),
                 f"{label} state mismatch {k}")


def compare_pair_list(xs, ys, rtol=sc.RELOAD_RTOL, atol=sc.RELOAD_ATOL):
    """Compare paired tensors with the original reload tolerance."""
    import torch
    _require(len(xs) == len(ys) and len(xs) > 0, "empty comparison")
    pairs_total = len(xs)
    failed_pairs = 0
    max_failing = 0
    max_abs = 0.0
    all_equal = True
    shapes = None
    for i, (x, y) in enumerate(zip(xs, ys)):
        _require(isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor),
                 f"pair {i} not tensor")
        _require(tuple(x.shape) == tuple(y.shape), f"pair {i} shape mismatch")
        _require(bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                 f"pair {i} non-finite")
        if shapes is None:
            shapes = [int(d) for d in x.shape]
        x64 = x.detach().cpu()
        y64 = y.detach().cpu()
        mismatch = int((~torch.isclose(x64, y64, rtol=rtol, atol=atol)).sum().item())
        if mismatch > 0:
            failed_pairs += 1
        max_failing = max(max_failing, mismatch)
        diff = float((x64 - y64).abs().max().item()) if x64.numel() else 0.0
        if not math.isfinite(diff):
            raise ReloadCheckError(f"pair {i} max diff non-finite")
        max_abs = max(max_abs, diff)
        if not torch.equal(x64, y64):
            all_equal = False
    return {
        "pairs_total": pairs_total,
        "failed_pairs": failed_pairs,
        "max_failing_elements": max_failing,
        "max_abs_diff": max_abs,
        "all_equal": bool(all_equal),
        "all_close": bool(failed_pairs == 0 and max_failing == 0),
        "shape": shapes,
    }


def _compare_outputs(a_runs, b_runs, rtol=sc.RELOAD_RTOL, atol=sc.RELOAD_ATOL):
    """a_runs/b_runs are lists of (disp, force) tensors; 6 rounds each."""
    out = {}
    for task_idx, task in enumerate(("disp", "force")):
        a = [r[task_idx] for r in a_runs]
        b = [r[task_idx] for r in b_runs]
        same_a = compare_pair_list(a[:-1], a[1:], rtol=rtol, atol=atol)
        same_b = compare_pair_list(b[:-1], b[1:], rtol=rtol, atol=atol)
        reload = compare_pair_list(a, b, rtol=rtol, atol=atol)
        out[task] = {"same_a": same_a, "same_b": same_b, "reload": reload,
                     "all_close": bool(same_a["all_close"] and same_b["all_close"]
                                       and reload["all_close"])}
    return out


def _device_check(core, ctx, cfg_mod, config, data_mod, device, deterministic=False):
    import torch
    from .deeponet_model import DeepONetDataset

    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        _require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
                 "need exactly one visible CUDA GPU (physical GPU0)")
        _require(int(torch.cuda.current_device()) == 0, "CUDA current device != 0")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise DeterministicUnavailable(
                "CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before process start")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
            raise DeterministicUnavailable("CUDA_VISIBLE_DEVICES must be exactly 0")
        if os.environ.get("R2_PHYSICAL_GPU") != "0":
            raise DeterministicUnavailable("R2_PHYSICAL_GPU must be 0")
    else:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    old_det = False
    if deterministic:
        old_det = bool(torch.are_deterministic_algorithms_enabled())
        try:
            torch.use_deterministic_algorithms(True)
            if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled"):
                _require(not bool(torch.is_deterministic_algorithms_warn_only_enabled()),
                         "warn_only must be disabled")
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except ReloadCheckError:
            torch.use_deterministic_algorithms(old_det)
            raise
        except RuntimeError as exc:
            try:
                torch.use_deterministic_algorithms(old_det)
            except Exception:
                pass
            if "deterministic" in str(exc).lower() or "not implemented" in str(exc).lower():
                raise DeterministicUnavailable(str(exc)) from exc
            raise ReloadCheckError(f"deterministic mode unavailable: {exc}") from exc
    try:
        best_path = Path(core["core_dir"]) / "checkpoints/best.pt"
        # Independent loads of the same best.pt and independent model builds.
        state1 = _load_best_state(best_path, core)
        state2 = _load_best_state(best_path, core)
        _state_meta_equal(state1, state2, "reloaded state")
        resolved = core["resolved_config"]
        model_a = config.build_model("deeponet", resolved).to(device)
        model_b = config.build_model("deeponet", resolved).to(device)
        try:
            model_a.load_state_dict(state1, strict=True)
            model_b.load_state_dict(state2, strict=True)
        except Exception as exc:  # noqa: BLE001
            raise ReloadCheckError(f"strict state load failed: {exc}") from exc
        model_a.eval(); model_b.eval()
        _check_model_state(model_a, state1, "model_a before")
        _check_model_state(model_b, state2, "model_b before")

        data = ctx["data"]
        base = data.val_slices()["val_design"].dataset
        ds = DeepONetDataset(base, core["transform"])
        _require(len(ds) == 475, "val_design count != 475")
        _require(str(ds.sample_ids[0]) == sc.EXPECTED_RELOAD_SAMPLE_ID,
                 f"val_design[0] is {ds.sample_ids[0]!r}, expected "
                 f"{sc.EXPECTED_RELOAD_SAMPLE_ID!r}")
        batch_cpu = data_mod.R2Data.batch(ds, [0], device="cpu")[0]
        batch = batch_cpu if not is_cuda else batch_cpu.to(torch.device(device))
        dc = getattr(batch, "design_code", None)
        pm = getattr(batch["mesh_node"], "plate_mean", None)
        _require(dc is not None and pm is not None, "design_code/plate_mean missing")
        _require(bool(torch.isfinite(dc).all() and torch.isfinite(pm).all()),
                 "non-finite reload input")
        input_info = {
            "sample_id": str(ds.sample_ids[0]), "index": 0,
            "design_code_abs_sum": float(dc.detach().cpu().abs().sum()),
            "plate_mean_abs_sum": float(pm.detach().cpu().abs().sum()),
            "n_graphs": 1,
        }

        seen_a, seen_b = [], []

        def hook_a(mod, args):
            seen_a.append(args[0].detach().cpu().clone())

        def hook_b(mod, args):
            seen_b.append(args[0].detach().cpu().clone())

        ha = model_a.branch.register_forward_pre_hook(hook_a)
        hb = model_b.branch.register_forward_pre_hook(hook_b)
        a_runs, b_runs = [], []
        try:
            with torch.no_grad():
                for _ in range(sc.RELOAD_ROUNDS):
                    out_a = model_a(batch)
                    out_b = model_b(batch)
                    _require(isinstance(out_a, tuple) and len(out_a) == 2
                             and isinstance(out_b, tuple) and len(out_b) == 2,
                             "model output structure invalid")
                    for t in (out_a[0], out_a[1], out_b[0], out_b[1]):
                        _require(isinstance(t, torch.Tensor) and bool(torch.isfinite(t).all()),
                                 "non-finite/non-tensor model output")
                    a_runs.append((out_a[0].detach().cpu().clone(),
                                   out_a[1].detach().cpu().clone()))
                    b_runs.append((out_b[0].detach().cpu().clone(),
                                   out_b[1].detach().cpu().clone()))
        except RuntimeError as exc:
            if deterministic and ("deterministic" in str(exc).lower()
                                  or "not implemented" in str(exc).lower()):
                raise DeterministicUnavailable(str(exc)) from exc
            raise
        finally:
            ha.remove(); hb.remove()

        _check_model_state(model_a, state1, "model_a after")
        _check_model_state(model_b, state2, "model_b after")
        outputs = _compare_outputs(a_runs, b_runs)
        input_diag = {}
        for idx, task in enumerate(("disp", "force")):
            pass
        branch_diag = {}
        try:
            same_a = compare_pair_list(seen_a[:-1], seen_a[1:])
            same_b = compare_pair_list(seen_b[:-1], seen_b[1:])
            reload = compare_pair_list(seen_a, seen_b)
            branch_diag = {"same_a": same_a, "same_b": same_b, "reload": reload}
        except Exception as exc:  # noqa: BLE001
            branch_diag = {"diagnostic_error": str(exc)}

        passed = bool(
            outputs["disp"]["all_close"] and outputs["force"]["all_close"]
            and all(outputs[t]["all_close"] for t in ("disp", "force"))
        )
        result = {
            "device": str(device),
            "physical_gpu": 0 if is_cuda else None,
            "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "models_independent": True,
            "reload_state_equal": True,
            "state_check_before_after": True,
            "finite_outputs": True,
            "models_built": 2,
            "state_loads": 2,
            "rounds": sc.RELOAD_ROUNDS,
            "input": input_info,
            "outputs": {t: {k: outputs[t][k] for k in ("same_a", "same_b", "reload")}
                        for t in ("disp", "force")},
            "passed": passed,
            "branch_input_diagnostic": branch_diag,
        }
        if deterministic:
            result.update({
                "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                "warn_only": bool(getattr(
                    torch, "is_deterministic_algorithms_warn_only_enabled",
                    lambda: False)()),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "device_name": torch.cuda.get_device_name(0),
            })
        else:
            result["torch_num_threads"] = int(torch.get_num_threads())
            result["deterministic_algorithms"] = bool(
                torch.are_deterministic_algorithms_enabled())
        return result
    finally:
        if deterministic:
            torch.use_deterministic_algorithms(old_det)


def run_reload_check(core, ctx, master, cfg_mod, config, data_mod, rounds=sc.RELOAD_ROUNDS):
    _require(int(rounds) == sc.RELOAD_ROUNDS, "reload rounds must stay 6")
    cpu = _device_check(core, ctx, cfg_mod, config, data_mod, "cpu", deterministic=False)
    cuda_det = _device_check(core, ctx, cfg_mod, config, data_mod, "cuda:0",
                             deterministic=True)
    overall = bool(cpu["passed"] and cuda_det["passed"])
    return {
        "rounds": sc.RELOAD_ROUNDS,
        "rtol": sc.RELOAD_RTOL,
        "atol": sc.RELOAD_ATOL,
        "input_sample_id": sc.EXPECTED_RELOAD_SAMPLE_ID,
        "cpu": cpu,
        "cuda_deterministic": cuda_det,
        "overall_passed": overall,
        "fallback_used": False,
        "retried_ordinary_gpu": False,
        "deterministic_unavailable": False,
    }


def _check_env_before_torch():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise DeterministicUnavailable(
            "CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before process start")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise DeterministicUnavailable("CUDA_VISIBLE_DEVICES must be exactly 0")
    if os.environ.get("R2_PHYSICAL_GPU") != "0":
        raise DeterministicUnavailable("R2_PHYSICAL_GPU must be 0")


def _build_record(core, ctx, reload_check, valid_days, review_kind):
    b = core["identity"]
    created = sc.utc_now()
    return {
        "schema": sc.SUPPLEMENT_RECORD_SCHEMA,
        "tool": sc.tool_identity(),
        "review_kind": review_kind,
        "review_status": "PASS" if reload_check["overall_passed"] else "FAIL",
        "original_status": core["original_status"],
        "original_reload_ok": bool(core["original_reload_ok"]),
        "task_id": core["task_id"],
        "model": core["model"],
        "config_id": core["config_id"],
        "seed": core["seed"],
        "stage": core["stage"],
        "fixture": bool(core["fixture"]),
        "identity": core["identity"],
        "run_dir": str(Path(core["core_dir"]).resolve()),
        "bindings": {
            "run_manifest_sha256": core["manifest_sha256"],
            "checkpoint_sha256": dict(core["checkpoint_sha256"]),
            "transform_meta_sha256": core["transform_meta_sha256"],
            "train_log_sha256": core["train_log_sha256"],
            "val_metrics_sha256": core["val_metrics_sha256"],
            "val_evidence_sha256": core["val_evidence_sha256"],
            "config_sha256": b["config_sha256"],
            "code_identity_sha256": paths_code_identity_sha(),
            "transform_key": b["transform_key"],
            "recovery_gen": core["recovery_gen"],
            "recovery_log_sha256": core["recovery"]["log_sha256"],
            "recovery_last_sha256": core["recovery"]["last_sha256"],
            "recovery_best_sha256": core["recovery"]["best_sha256"],
        },
        "reload_check": reload_check,
        "original_state_evidence": {
            "manifest_status": core["manifest"].get("status"),
            "manifest_reload_ok": core["manifest"].get("reload_ok"),
            "val_metrics_reload_ok": core["val_metrics"].get("reload_ok"),
            "recompute_abs_diff": core["recompute_abs_diff"],
            "run_manifest_sha256": core["manifest_sha256"],
            "val_metrics_sha256": core["val_metrics_sha256"],
        },
        "environment": sc.environment_info(),
        "created_utc": created,
        "expires_utc": sc.expires_utc(created, valid_days),
    }


def paths_code_identity_sha():
    from . import paths
    return paths.code_identity_sha()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--supplement-root", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--allow-fixture", action="store_true")
    ap.add_argument("--valid-days", type=int, default=sc.DEFAULT_VALID_DAYS)
    args = ap.parse_args(argv)
    try:
        _check_env_before_torch()
        from . import config as cfg_mod
        from . import paths
        from . import supplement_eligibility as elig
        from src.r2_baseline import data as data_mod
    except DeterministicUnavailable as exc:
        print(json.dumps({"status": "DETERMINISTIC_UNAVAILABLE", "error": str(exc)},
                         ensure_ascii=False))
        return 3
    run_dir = Path(args.run_dir).resolve()
    try:
        master = cfg_mod.load_master(args.config or cfg_mod.DEFAULT_CONFIG)
        ctx = elig.prepare_context()
        core = elig.validate_deeponet_core(
            run_dir, master, "deeponet", _peek_config_id(run_dir),
            _peek_seed(run_dir), _peek_stage(run_dir), ctx=ctx,
            allow_fixture=args.allow_fixture)
        status = core["original_status"]
        if status == "FAILED_ACCEPTANCE":
            elig.validate_candidate_failure_only(core)
            review_kind = sc.RECORD_KIND_SUPPLEMENT
        elif (status == "COMPLETE" and core["stage"] == "seed"
              and int(core["seed"]) in (20261118, 20261119)
              and core["model"] == "deeponet"):
            elig.validate_original_complete(core)
            review_kind = sc.RECORD_KIND_COMPLETE_SEED_REVIEW
        else:
            raise elig.EligibilityError(
                f"reload acceptance only supports unique old reload failure or "
                f"DeepONet seed 20261118/19 COMPLETE review, got status={status!r} "
                f"stage={core['stage']!r}")
        core["core_dir"] = str(run_dir)
        existing = Path(args.supplement_root) / core["task_id"]
        if existing.exists():
            sup = elig.validate_supplement_record(
                run_dir, core["task_id"], Path(args.supplement_root), core,
                ctx=ctx, allow_fixture=args.allow_fixture)
            print(json.dumps({
                "status": "EXISTING_VALID", "review_status": sup["review_status"],
                "review_kind": sup["review_kind"],
                "task_id": core["task_id"],
                "original_status": sup["original_status"],
                "original_reload_ok": sup["original_reload_ok"],
                "record_dir": sup["record_path"],
                "record_sha256": sup["record_sha256"],
                "expires_utc": sup["expires_utc"],
            }, ensure_ascii=False))
            return 0
        reload_check = run_reload_check(core, ctx, master, cfg_mod, cfg_mod,
                                        data_mod, rounds=sc.RELOAD_ROUNDS)
        if not reload_check["overall_passed"]:
            print(json.dumps({"status": "RELOAD_CHECK_FAILED",
                              "task_id": core["task_id"],
                              "cpu_passed": reload_check["cpu"]["passed"],
                              "cuda_deterministic_passed":
                                  reload_check["cuda_deterministic"]["passed"],
                              "details": reload_check}, ensure_ascii=False))
            return 2
        record = _build_record(core, ctx, reload_check, args.valid_days, review_kind)
        rec_dir = sc.publish_record_dir(Path(args.supplement_root), core["task_id"], record)
        print(json.dumps({
            "status": "PASS", "review_status": record["review_status"],
            "review_kind": record["review_kind"],
            "task_id": core["task_id"], "original_status": record["original_status"],
            "original_reload_ok": record["original_reload_ok"],
            "record_dir": str(rec_dir),
            "record_sha256": paths.sha256_file(rec_dir / "record.json"),
            "expires_utc": record["expires_utc"],
        }, ensure_ascii=False))
        return 0
    except DeterministicUnavailable as exc:
        print(json.dumps({"status": "DETERMINISTIC_UNAVAILABLE", "error": str(exc)},
                         ensure_ascii=False))
        return 3
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"},
                         ensure_ascii=False))
        return 2


def _peek_manifest(run_dir):
    from . import paths
    return paths.read_json(Path(run_dir) / "run_manifest.json")


def _peek_config_id(run_dir):
    return _peek_manifest(run_dir)["identity"]["config_id"]


def _peek_seed(run_dir):
    return int(_peek_manifest(run_dir)["identity"]["seed"])


def _peek_stage(run_dir):
    return _peek_manifest(run_dir)["identity"]["stage"]


if __name__ == "__main__":
    raise SystemExit(main())
