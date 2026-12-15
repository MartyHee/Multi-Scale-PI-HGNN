"""Strict best-checkpoint reload and same-device forward reproducibility checks."""
from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from . import config as cfg_mod
from . import paths
from src.r2_baseline import data as data_mod


class ReloadCheckError(RuntimeError):
    pass


class DeterministicUnavailable(RuntimeError):
    pass


RELOAD_RTOL = 1e-6
RELOAD_ATOL = 1e-8
RELOAD_ROUNDS = 6


def configure_deterministic_eval():
    """Deterministic math SDPA / FP32 settings for evaluation and reload."""
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _require(cond, msg):
    if not cond:
        raise ReloadCheckError(msg)


def load_best_checkpoint(path: Path):
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    _require(isinstance(ck, dict) and isinstance(ck.get("model_state"), dict),
             "best checkpoint structure invalid")
    return ck


def state_signature(state):
    return {k: (str(v.dtype), tuple(v.shape)) for k, v in state.items()}


def state_equal(a, b, label):
    _require(isinstance(a, dict) and isinstance(b, dict), f"{label} state missing")
    _require(set(a.keys()) == set(b.keys()), f"{label} state keys differ")
    for k in sorted(a):
        ta, tb = a[k], b[k]
        _require(isinstance(ta, torch.Tensor) and isinstance(tb, torch.Tensor),
                 f"{label} {k} not tensor")
        _require(ta.dtype == tb.dtype and tuple(ta.shape) == tuple(tb.shape),
                 f"{label} dtype/shape mismatch {k}")
        _require(bool(torch.isfinite(ta).all()), f"{label} non-finite {k}")
        _require(torch.equal(ta.detach().cpu(), tb.detach().cpu()),
                 f"{label} value mismatch {k}")


def check_model_state(model, state, label):
    actual = model.state_dict()
    _require(set(actual.keys()) == set(state.keys()), f"{label} model/state keys differ")
    for k, v in actual.items():
        ref = state[k]
        _require(v.dtype == ref.dtype and tuple(v.shape) == tuple(ref.shape),
                 f"{label} dtype/shape mismatch {k}")
        _require(bool(torch.isfinite(v).all()), f"{label} non-finite {k}")
        _require(torch.equal(v.detach().cpu(), ref.detach().cpu()),
                 f"{label} model state mismatch {k}")
    for name, buf in model.named_buffers():
        _require(bool(torch.isfinite(buf).all()), f"{label} non-finite buffer {name}")


def compare_pair_list(xs, ys, rtol=RELOAD_RTOL, atol=RELOAD_ATOL):
    _require(len(xs) == len(ys) and len(xs) > 0, "empty comparison")
    failed_pairs = 0
    max_failing = 0
    max_abs = 0.0
    all_equal = True
    shape = None
    for i, (x, y) in enumerate(zip(xs, ys)):
        _require(isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor),
                 f"pair {i} not tensor")
        _require(tuple(x.shape) == tuple(y.shape), f"pair {i} shape mismatch")
        _require(bool(torch.isfinite(x).all() and torch.isfinite(y).all()),
                 f"pair {i} non-finite")
        if shape is None:
            shape = [int(d) for d in x.shape]
        xa, ya = x.detach().cpu(), y.detach().cpu()
        mismatch = int((~torch.isclose(xa, ya, rtol=rtol, atol=atol)).sum().item())
        if mismatch:
            failed_pairs += 1
        max_failing = max(max_failing, mismatch)
        diff = float((xa - ya).abs().max().item()) if xa.numel() else 0.0
        if not math.isfinite(diff):
            raise ReloadCheckError("non-finite max diff")
        max_abs = max(max_abs, diff)
        if not torch.equal(xa, ya):
            all_equal = False
    return {
        "pairs_total": len(xs),
        "failed_pairs": failed_pairs,
        "max_failing_elements": max_failing,
        "max_abs_diff": max_abs,
        "all_close": bool(failed_pairs == 0 and max_failing == 0),
        "all_equal": bool(all_equal),
        "shape": shape,
    }


def _compare_output_runs(a_runs, b_runs, rtol, atol):
    out = {}
    for idx, task in enumerate(("disp", "force")):
        a = [r[idx] for r in a_runs]
        b = [r[idx] for r in b_runs]
        same_a = compare_pair_list(a[:-1], a[1:], rtol=rtol, atol=atol)
        same_b = compare_pair_list(b[:-1], b[1:], rtol=rtol, atol=atol)
        reload_cmp = compare_pair_list(a, b, rtol=rtol, atol=atol)
        out[task] = {"same_a": same_a, "same_b": same_b, "reload": reload_cmp,
                     "all_close": bool(same_a["all_close"] and same_b["all_close"]
                                       and reload_cmp["all_close"])}
    return out




@contextmanager
def deterministic_eval_context(device):
    """Unified deterministic evaluation context for val/reload/benchmark.

    CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 set before process start.
    Strictly enables torch deterministic algorithms (warn_only=False) and
    deterministic SDPA/cuDNN/FP32 settings; restores the previous training
    state on exit.  Unsupported deterministic paths raise explicitly.
    """
    dev = torch.device(device)
    old_det = bool(torch.are_deterministic_algorithms_enabled())
    old_warn = bool(getattr(torch, "is_deterministic_algorithms_warn_only_enabled",
                           lambda: False)())
    old_cudnn_det = bool(torch.backends.cudnn.deterministic)
    old_cudnn_bench = bool(torch.backends.cudnn.benchmark)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise ReloadCheckError("CUDA device requested but unavailable")
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise DeterministicUnavailable(
                "CUBLAS_WORKSPACE_CONFIG=:4096:8 must be set before process start")
    configure_deterministic_eval()
    try:
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except TypeError:
            torch.use_deterministic_algorithms(True)
        except RuntimeError as exc:
            raise DeterministicUnavailable(str(exc)) from exc
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled") and \
                bool(torch.is_deterministic_algorithms_warn_only_enabled()):
            raise DeterministicUnavailable("deterministic warn_only must be disabled")
        settings = {
            "device": str(dev),
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "warn_only": bool(getattr(
                torch, "is_deterministic_algorithms_warn_only_enabled",
                lambda: False)()),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        }
        try:
            yield settings
        except RuntimeError as exc:
            if "deterministic" in str(exc).lower() or \
                    "not implemented" in str(exc).lower():
                raise DeterministicUnavailable(str(exc)) from exc
            raise
    finally:
        try:
            if old_warn and hasattr(torch, "use_deterministic_algorithms"):
                try:
                    torch.use_deterministic_algorithms(old_det, warn_only=True)
                except TypeError:
                    torch.use_deterministic_algorithms(old_det)
            else:
                torch.use_deterministic_algorithms(old_det)
        except Exception:
            pass
        torch.backends.cudnn.deterministic = old_cudnn_det
        torch.backends.cudnn.benchmark = old_cudnn_bench


def check_device(model_factory, state_loader, batch_cpu, device,
                 rounds=RELOAD_ROUNDS, rtol=RELOAD_RTOL, atol=RELOAD_ATOL):
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    if is_cuda and not torch.cuda.is_available():
        raise ReloadCheckError("CUDA device requested but unavailable")
    if device == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    with deterministic_eval_context(dev) as det:
        # Two independent disk loads of the same best.pt
        state1 = state_loader()
        state2 = state_loader()
        state_equal(state1, state2, "reloaded")
        model_a = model_factory().to(dev)
        model_b = model_factory().to(dev)
        model_a.load_state_dict(state1, strict=True)
        model_b.load_state_dict(state2, strict=True)
        model_a.eval(); model_b.eval()
        check_model_state(model_a, state1, "model_a_before")
        check_model_state(model_b, state2, "model_b_before")
        batch = batch_cpu.to(dev)
        a_runs, b_runs = [], []
        with torch.no_grad():
            for _ in range(int(rounds)):
                oa = model_a(batch)
                ob = model_b(batch)
                _require(isinstance(oa, tuple) and len(oa) == 2
                         and isinstance(ob, tuple) and len(ob) == 2,
                         "model output must be (disp, force)")
                for t in (oa[0], oa[1], ob[0], ob[1]):
                    _require(isinstance(t, torch.Tensor)
                             and bool(torch.isfinite(t).all()),
                             "non-finite/non-tensor output")
                a_runs.append((oa[0].detach().cpu().clone(),
                               oa[1].detach().cpu().clone()))
                b_runs.append((ob[0].detach().cpu().clone(),
                               ob[1].detach().cpu().clone()))
        check_model_state(model_a, state1, "model_a_after")
        check_model_state(model_b, state2, "model_b_after")
        outputs = _compare_output_runs(a_runs, b_runs, rtol, atol)
        passed = bool(outputs["disp"]["all_close"] and outputs["force"]["all_close"])
        # Capture settings while deterministic context is still active.
        rec = {
            "device": str(device),
            "passed": passed,
            "models_built": 2,
            "state_loads": 2,
            "rounds": int(rounds),
            "rtol": float(rtol),
            "atol": float(atol),
            "reload_state_equal": True,
            "state_check_before_after": True,
            "finite_outputs": True,
            "outputs": outputs,
            "deterministic_algorithms": bool(
                torch.are_deterministic_algorithms_enabled()),
            "warn_only": bool(getattr(
                torch, "is_deterministic_algorithms_warn_only_enabled",
                lambda: False)()),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "context_settings": det,
        }
        if device == "cpu":
            rec["torch_num_threads"] = int(torch.get_num_threads())
        else:
            rec["device_name"] = torch.cuda.get_device_name(dev)
        return rec

def check_run_checkpoint(run_dir: Path, master, model_name: str, config_id: str,
                         data, devices=("cpu", "cuda:0"), rounds=RELOAD_ROUNDS):
    run_dir = Path(run_dir)
    resolved = cfg_mod.resolve(master, model_name, config_id)
    best_path = run_dir / "checkpoints/best.pt"
    manifest = paths.read_json(run_dir / "run_manifest.json")
    # Input is the original val_design[0] sample.
    val_ds = data.val_slices()["val_design"].dataset
    batch_cpu = data_mod.R2Data.batch(val_ds, [0], device="cpu")[0]

    def factory():
        return cfg_mod.build_model(model_name, resolved)

    def state_loader():
        ck = load_best_checkpoint(best_path)
        _require(ck.get("identity") == manifest.get("identity"),
                 "best checkpoint identity mismatch")
        _require(int(ck.get("epoch", -999)) == int(manifest.get("best_epoch", -998)),
                 "best checkpoint epoch mismatch")
        state = ck["model_state"]
        _require(isinstance(state, dict) and state, "model_state empty")
        return state
    results = {}
    overall = True
    for dev in devices:
        if str(dev).startswith("cuda") and not torch.cuda.is_available():
            continue
        r = check_device(factory, state_loader, batch_cpu, dev,
                         rounds=rounds)
        results[str(dev)] = r
        overall = overall and r["passed"]
    return {
        "schema": "r2-round3-reload-check-v1",
        "sample_id": str(val_ds.sample_ids[0]),
        "rtol": RELOAD_RTOL,
        "atol": RELOAD_ATOL,
        "rounds": int(rounds),
        "devices": results,
        "overall_passed": bool(overall and results),
    }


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
    model_name = man["identity"]["model"]
    config_id = man["identity"]["config_id"]
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    devices = ("cpu", "cuda:0") if args.device in ("both", "cuda:0") else (args.device,)
    res = check_run_checkpoint(Path(args.run_dir), master, model_name, config_id,
                               data, devices=devices)
    if args.json_out:
        paths.write_json_atomic(Path(args.json_out), res)
    print(json.dumps({"overall_passed": res["overall_passed"],
                      "devices": {k: v["passed"] for k, v in res["devices"].items()}},
                     ensure_ascii=False))
    return 0 if res["overall_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
