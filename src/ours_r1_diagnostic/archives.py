"""Read-only verification of frozen Round-5/Round-7 formal archives and models.

No archive script is executed and no archive member is extracted to disk.
All members are read as bytes from the tar stream, verified against the
package manifest, and checkpoints are loaded from in-memory bytes only.
"""
from __future__ import annotations
import hashlib, io, json, os, tarfile
from pathlib import Path
import numpy as np
import torch

from . import paths
from src.r2_round5 import config as r5cfg, paths as r5paths
from src.r2_round7 import config as r7cfg, paths as r7paths
from src.r2_baseline import paths as r1paths

VALIDATION_TOL = {"rtol": 1e-6, "atol": 1e-9}
RECOMPUTE_TOL = 1e-9
_ARCHIVE_CACHE = {}


def state_sha256(state_dict):
    h = hashlib.sha256()
    for k, v in sorted(state_dict.items()):
        t = v.detach().cpu() if hasattr(v, "detach") else torch.as_tensor(v)
        h.update(str(k).encode("utf-8"))
        h.update(str(t.dtype).encode())
        h.update(tuple(t.shape).__repr__().encode())
        h.update(np.ascontiguousarray(t.numpy()).tobytes())
    return h.hexdigest()


def _check_member_path(name):
    p = Path(name)
    if p.is_absolute() or ".." in p.parts or name.startswith("/") or "\\" in name:
        raise RuntimeError(f"unsafe archive member path: {name!r}")


class FrozenArchive:
    def __init__(self, key):
        if key not in paths.ARCHIVES:
            raise KeyError(key)
        self.key = key
        self.spec = paths.ARCHIVES[key]
        self.path = Path(self.spec["path"])
        if not self.path.is_file():
            raise FileNotFoundError(f"archive missing: {self.path}")
        if key in _ARCHIVE_CACHE:
            self.__dict__.update(_ARCHIVE_CACHE[key])
            return
        actual_sha = paths.sha256_file(self.path)
        if actual_sha != self.spec["sha256"]:
            raise RuntimeError(f"archive sha256 mismatch {key}: {actual_sha} != {self.spec['sha256']}")
        self.sha256 = actual_sha
        expected_path = self.path.with_name(self.path.name + ".expected.json")
        if not expected_path.is_file():
            raise FileNotFoundError(f"expected json missing: {expected_path}")
        expected = paths.read_json(expected_path)
        if expected.get("schema") != self.spec["expected_schema"] or \
                expected.get("mode") != "full" or expected.get("complete") is not True or \
                expected.get("fixture") is not False:
            raise RuntimeError(f"archive expected-json identity invalid {key}")
        expected_tasks = list(expected.get("expected_tasks", []))
        if len(expected_tasks) != 12 or len(set(expected_tasks)) != 12:
            raise RuntimeError(f"expected tasks must be 12 unique for {key}")
        # Existing offline verification records (read-only).
        offline = {}
        for fname in ("results_full.tar.gz.verify.json", "results_full.verify.json"):
            p = self.path.with_name(fname)
            if not p.is_file():
                raise RuntimeError(f"missing offline verify result: {p.name}")
            obj = paths.read_json(p)
            if obj.get("status") != "PASS" or obj.get("problems") != [] or \
                    int(obj.get("n_files", -1)) != 74 or obj.get("mode") != "full" or \
                    obj.get("fixture") is not False or obj.get("schema") != self.spec["package_schema"]:
                raise RuntimeError(f"offline verify result not PASS/consistent: {fname}")
            offline[fname] = {"sha256": paths.sha256_file(p), **obj}
        self.offline_verify = offline
        # Adjacent SHA256SUMS must bind the archive itself.
        sums_p = self.path.with_name("SHA256SUMS")
        if not sums_p.is_file():
            raise RuntimeError("adjacent SHA256SUMS missing")
        sums_entries = {}
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, rel = line.split(None, 1)
                sums_entries[rel.strip().lstrip("*")] = h
        if sums_entries.get("results_full.tar.gz") != self.spec["sha256"]:
            raise RuntimeError("adjacent SHA256SUMS does not bind expected archive sha")
        self.sums_sha256 = paths.sha256_file(sums_p)
        # Stream every member once: verify package manifest and all 74 files.
        members = {}
        with tarfile.open(self.path, "r:gz") as tf:
            for m in tf.getmembers():
                _check_member_path(m.name)
                if not m.isfile():
                    raise RuntimeError(f"non-file member in archive: {m.name}")
                if m.name in members:
                    raise RuntimeError(f"duplicate archive member: {m.name}")
                fh = tf.extractfile(m)
                if fh is None:
                    raise RuntimeError(f"cannot read archive member: {m.name}")
                members[m.name] = fh.read()
        if "PACKAGE_MANIFEST.json" not in members:
            raise RuntimeError("PACKAGE_MANIFEST.json missing")
        self.package_manifest_raw_sha256 = hashlib.sha256(members["PACKAGE_MANIFEST.json"]).hexdigest()
        man = json.loads(members["PACKAGE_MANIFEST.json"])
        if man.get("schema") != self.spec["package_schema"] or man.get("mode") != "full" or \
                man.get("complete") is not True or man.get("fixture") is not False:
            raise RuntimeError(f"package manifest identity invalid {key}")
        if man.get("expected_tasks") != expected_tasks:
            raise RuntimeError(f"package expected_tasks mismatch {key}")
        if int(man.get("n_files", -1)) != 74 or len(man.get("files", [])) != 74:
            raise RuntimeError(f"package manifest must list 74 files {key}")
        listed = {}
        for ent in man["files"]:
            rel = str(ent["path"])
            _check_member_path(rel)
            if rel in listed:
                raise RuntimeError(f"duplicate manifest file {rel}")
            listed[rel] = ent
        if set(members) != set(listed) | {"PACKAGE_MANIFEST.json"}:
            raise RuntimeError("archive member set differs from package manifest + PACKAGE_MANIFEST")
        for rel, ent in listed.items():
            raw = members[rel]
            if len(raw) != int(ent["bytes"]) or hashlib.sha256(raw).hexdigest() != ent["sha256"]:
                raise RuntimeError(f"archive member hash/size mismatch: {rel}")
        # All 12 run task directories must be present and exactly the expected task list.
        task_dirs = sorted({rel.split("/", 1)[0] for rel in listed
                            if "/" in rel and rel.split("/", 1)[0] != "selection"})
        if task_dirs != sorted(expected_tasks):
            raise RuntimeError(f"archive task dirs differ from expected tasks {key}")
        self.expected_tasks = expected_tasks
        self.members = members
        self.manifest = man
        self.listed = listed
        _ARCHIVE_CACHE[key] = {k: v for k, v in self.__dict__.items()}

    def member_bytes(self, rel):
        if rel not in self.members:
            raise KeyError(rel)
        return self.members[rel]

    def member_sha(self, rel):
        if rel not in self.listed:
            raise KeyError(rel)
        return self.listed[rel]["sha256"]

    def member_json(self, rel):
        return json.loads(self.member_bytes(rel))


def _round_module(key):
    return ("round5", r5cfg, r5paths) if key == "round5" else ("round7", r7cfg, r7paths)


def verify_selection(archive):
    key = archive.key
    rname, cfg, rpaths = _round_module(key)
    sel = archive.member_json(archive.spec["selection_member"])
    expected_identity = paths.ROUND5_CODE_IDENTITY_SHA256 if key == "round5" else \
        paths.ROUND7_CODE_IDENTITY_SHA256
    current_identity = rpaths.code_identity_sha()
    if current_identity != expected_identity:
        raise RuntimeError(f"{key} frozen code identity drift: {current_identity} != {expected_identity}")
    if sel.get("schema") != archive.spec["selection_schema"] or sel.get("status") != "FROZEN":
        raise RuntimeError(f"{key} selection schema/status invalid")
    if sel.get("model") != archive.spec["model_key"]:
        raise RuntimeError(f"{key} selection model mismatch")
    if sel.get("fixture") is not False:
        raise RuntimeError(f"{key} selection fixture flag invalid")
    cid = sel.get("selected_config_id")
    if cid != archive.spec["config_id"]:
        raise RuntimeError(f"{key} selected config differs from pre-registered {archive.spec['config_id']}")
    master = cfg.load_master()
    resolved = cfg.resolve(master, archive.spec["model_key"], cid)
    if sel.get("selected_config_sha256") != cfg.config_hash(resolved):
        raise RuntimeError(f"{key} selected config hash mismatch")
    if not isinstance(sel.get("selection_metric"), (int, float)) or \
            not np.isfinite(float(sel["selection_metric"])):
        raise RuntimeError(f"{key} selection metric invalid")
    code = sel.get("code_sha256", {})
    if code != rpaths.code_identity():
        raise RuntimeError(f"{key} selection code map differs from frozen code")
    if paths.sha256_json(code) != expected_identity:
        raise RuntimeError(f"{key} selection code map hash mismatch")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256", "data_spec_sha256"):
        if sel.get("data_identity", {}).get(k) != r1paths.EXPECTED[k]:
            raise RuntimeError(f"{key} selection data identity mismatch {k}")
    run_dir = str(sel.get("selected_run_dir", ""))
    if Path(run_dir).name not in archive.expected_tasks:
        raise RuntimeError(f"{key} selected run dir not in archive tasks")
    sm_rel = f"{Path(run_dir).name}/run_manifest.json"
    ck_rel = f"{Path(run_dir).name}/checkpoints/best.pt"
    if sel.get("selected_run_manifest_sha256") != archive.member_sha(sm_rel):
        raise RuntimeError(f"{key} selected run manifest sha mismatch")
    if sel.get("selected_checkpoint_sha256") != archive.member_sha(ck_rel):
        raise RuntimeError(f"{key} selected checkpoint sha mismatch")
    configs = sel.get("configs", {})
    if not isinstance(configs, dict) or set(configs) != {"C1", "C2", "C3", "C4"}:
        raise RuntimeError(f"{key} selection configs incomplete")
    if any(not isinstance(v, dict) or v.get("status") != "PASS" for v in configs.values()):
        raise RuntimeError(f"{key} selection has non-PASS config")
    if float(configs[cid].get("score", float("nan"))) != float(sel["selection_metric"]):
        raise RuntimeError(f"{key} selection metric differs from chosen config score")
    return dict(sel)


def _recompute_evidence(npz_bytes, train_disp_scale, train_force_scale, expected_ids):
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as z:
        roles = [str(x) for x in z["roles"]]
        if roles != ["val_design", "val_load", "val_joint"]:
            raise RuntimeError("archived evidence role order mismatch")
        out = {}
        for role in roles:
            ids = [str(x) for x in z[f"{role}_sample_ids"]]
            if ids != expected_ids[role]:
                raise RuntimeError(f"archived evidence IDs/order mismatch {role}")
            nn = z[f"{role}_n_nodes"].astype(np.int64)
            nb = z[f"{role}_n_beams"].astype(np.int64)
            if not ((nn == 4770).all() and (nb == 3477).all()):
                raise RuntimeError(f"archived entity counts mismatch {role}")
            arrs = {k: z[f"{role}_{k}"].astype(np.float64) for k in
                    ("disp_abs_sum", "disp_sq_sum", "force_abs_sum", "force_sq_sum")}
            for k, v in arrs.items():
                if v.shape[0] != len(ids) or not np.isfinite(v).all() or (v < 0).any():
                    raise RuntimeError(f"archived sums invalid {role}/{k}")
            if arrs["disp_sq_sum"].shape[1] != 6 or arrs["force_sq_sum"].shape[1] != 12:
                raise RuntimeError(f"archived component dims invalid {role}")
            d_mse = arrs["disp_sq_sum"] / nn[:, None].astype(np.float64)
            f_mse = arrs["force_sq_sum"] / nb[:, None].astype(np.float64)
            disp = float(np.mean(d_mse / (np.asarray(train_disp_scale, dtype=np.float64) ** 2)))
            force = float(np.mean(f_mse / (np.asarray(train_force_scale, dtype=np.float64) ** 2)))
            out[role] = {"disp": disp, "force": force, "selection": 0.5 * (disp + force),
                         "n_samples": len(ids)}
        out["selection"] = float(np.mean([out[r]["selection"] for r in roles]))
        return out


def verify_instance(archive, instance, validation_summary):
    """Verify selection, run manifest, checkpoint hash, original val evidence."""
    family = instance["family"]
    sel = verify_selection(archive)
    run = instance["run_task_id"]
    if run not in archive.expected_tasks:
        raise RuntimeError(f"run not in archive expected tasks: {run}")
    prefix = f"{run}/"
    for name in ("run_manifest.json", "val_metrics.json", "val_errors.npz",
                 "train_log.csv", "checkpoints/best.pt", "checkpoints/last.pt"):
        if prefix + name not in archive.listed:
            raise RuntimeError(f"required archive file missing: {prefix + name}")
    manifest = archive.member_json(prefix + "run_manifest.json")
    ident = manifest.get("identity", {})
    rname, cfg, rpaths = _round_module(archive.key)
    master = cfg.load_master()
    resolved = cfg.resolve(master, instance["model_key"], instance["config_id"])
    expected_schema = f"r2-round{rname[-1]}-run-manifest-v1"
    if manifest.get("schema") != expected_schema or manifest.get("status") != "COMPLETE" or \
            manifest.get("fixture") is not False:
        raise RuntimeError(f"{run} manifest status/schema/fixture invalid")
    if ident.get("schema") != f"r2-round{rname[-1]}-run-identity-v1" or \
            ident.get("mode") != "formal" or ident.get("task_id") != run:
        raise RuntimeError(f"{run} identity schema/mode/task mismatch")
    if ident.get("model") != instance["model_key"] or \
            ident.get("config_id") != instance["config_id"] or \
            int(ident.get("seed", -1)) != int(instance["seed"]):
        raise RuntimeError(f"{run} model/config/seed mismatch")
    if ident.get("config_sha256") != cfg.config_hash(resolved) or \
            manifest.get("resolved_config") != resolved:
        raise RuntimeError(f"{run} config hash/resolved_config mismatch")
    if paths.sha256_json(ident.get("code_sha256", {})) != \
            (paths.ROUND5_CODE_IDENTITY_SHA256 if archive.key == "round5" else paths.ROUND7_CODE_IDENTITY_SHA256):
        raise RuntimeError(f"{run} code identity map mismatch")
    if ident.get("code_sha256") != rpaths.code_identity():
        raise RuntimeError(f"{run} code map differs from frozen code")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256", "loader_sha256", "data_spec_sha256"):
        if ident.get(k) != r1paths.EXPECTED[k]:
            raise RuntimeError(f"{run} data identity mismatch {k}")
    if ident.get("train_sample_count") != 4655 or \
            ident.get("train_sample_list_sha256") != _train_list_hash(validation_summary):
        raise RuntimeError(f"{run} train sample list/count mismatch")
    if ident.get("val_sample_counts") != {r: paths.ROLE_COUNTS[r] for r in ("val_design", "val_load", "val_joint")}:
        raise RuntimeError(f"{run} val sample counts mismatch")
    caps = ident.get("caps", {})
    if any(v is not None for v in caps.values()):
        raise RuntimeError(f"{run} formal run has smoke caps")
    # member hashes vs manifest fields
    ck = manifest.get("checkpoint_sha256", {})
    if ck.get("best") != archive.member_sha(prefix + "checkpoints/best.pt") or \
            ck.get("last") != archive.member_sha(prefix + "checkpoints/last.pt"):
        raise RuntimeError(f"{run} checkpoint SHA mismatch with archive member")
    if manifest.get("val_metrics_sha256") != archive.member_sha(prefix + "val_metrics.json") or \
            manifest.get("val_evidence_sha256") != archive.member_sha(prefix + "val_errors.npz") or \
            manifest.get("train_log_sha256") != archive.member_sha(prefix + "train_log.csv"):
        raise RuntimeError(f"{run} validation/log member SHA mismatch")
    if manifest.get("reload_ok") is not True or manifest.get("reload_error") not in (None, ""):
        raise RuntimeError(f"{run} reload_ok not true")
    if not float(manifest.get("recompute_abs_diff", float("nan"))) < RECOMPUTE_TOL:
        raise RuntimeError(f"{run} manifest recompute_abs_diff invalid")
    vm = archive.member_json(prefix + "val_metrics.json")
    if vm.get("schema") != f"r2-round{rname[-1]}-val-metrics-v1" or \
            vm.get("model") != instance["model_key"] or \
            vm.get("config_id") != instance["config_id"] or \
            int(vm.get("seed", -1)) != int(instance["seed"]):
        raise RuntimeError(f"{run} val_metrics identity mismatch")
    if vm.get("reload_ok") is not True or not (vm.get("reload_details") or {}).get("overall_passed"):
        raise RuntimeError(f"{run} val_metrics reload not passed")
    stats = paths.read_json(paths.T3 / "stats/train_stats.json")
    dscale = np.asarray(stats["arrays"]["y_disp"]["scale"], dtype=np.float64)
    fscale = np.asarray(stats["arrays"]["y_force"]["scale"], dtype=np.float64)
    expected_ids = {}
    for role in ("val_design", "val_load", "val_joint"):
        expected_ids[role] = sorted(str(r["sample_id"])
                                    for r in validation_summary["rows_by_role"][role])
    rec = _recompute_evidence(archive.member_bytes(prefix + "val_errors.npz"),
                              dscale, fscale, expected_ids)
    stored = vm.get("recomputed_from_sums", {})
    max_diff = 0.0
    for role in ("val_design", "val_load", "val_joint"):
        for k in ("disp", "force", "selection"):
            a = float(rec[role][k]); b = float(stored[role][k])
            max_diff = max(max_diff, abs(a - b))
            if abs(a - b) >= RECOMPUTE_TOL:
                raise RuntimeError(f"{run} archived evidence recomputation {role}.{k} diff {abs(a-b)}")
            sl = vm.get("slices", {}).get(role, {})
            if int(sl.get("n_samples", -1)) != paths.ROLE_COUNTS[role]:
                raise RuntimeError(f"{run} {role} slice count mismatch")
            if int(sl.get("metrics", {}).get("disp", {}).get("n_graphs", -1)) != paths.ROLE_COUNTS[role] or \
                    int(sl.get("metrics", {}).get("force", {}).get("n_graphs", -1)) != paths.ROLE_COUNTS[role]:
                raise RuntimeError(f"{run} {role} slice graph count mismatch")
            vs = float(sl.get("selection_metric", float("nan")))
            if abs(vs - a) > RECOMPUTE_TOL:
                raise RuntimeError(f"{run} {role} slice selection mismatch")
        if abs(float(vm.get("slice_selection", {}).get(role, float("nan"))) - rec[role]["selection"]) > RECOMPUTE_TOL:
            raise RuntimeError(f"{run} val_metrics slice_selection mismatch {role}")
    if abs(float(rec["selection"]) - float(vm.get("selection_metric", float("nan")))) > RECOMPUTE_TOL:
        raise RuntimeError(f"{run} total selection metric mismatch")
    if not abs(float(rec["selection"]) - float(manifest.get("eval_selection", float("nan")))) < RECOMPUTE_TOL:
        raise RuntimeError(f"{run} manifest eval_selection mismatch")
    if not np.isclose(float(manifest.get("best_val", float("nan"))),
                      float(manifest.get("eval_selection", float("nan"))),
                      rtol=VALIDATION_TOL["rtol"], atol=VALIDATION_TOL["atol"]):
        raise RuntimeError(f"{run} best_val/eval_selection drift")
    for role in ("val_design", "val_load", "val_joint"):
        if abs(float(manifest.get("slice_selection", {}).get(role, float("nan"))) -
               float(vm.get("slice_selection", {}).get(role, float("nan")))) > RECOMPUTE_TOL:
            raise RuntimeError(f"{run} manifest slice_selection mismatch {role}")
    # Checkpoint metadata identity (loaded later with model).
    best = torch.load(io.BytesIO(archive.member_bytes(prefix + "checkpoints/best.pt")),
                      map_location="cpu", weights_only=False)
    if best.get("identity") != ident:
        raise RuntimeError(f"{run} best checkpoint identity mismatch")
    if int(best.get("epoch", -1)) != int(manifest.get("best_epoch", -2)):
        raise RuntimeError(f"{run} best checkpoint epoch mismatch")
    if not np.isclose(float(best.get("best_val", float("nan"))),
                      float(manifest.get("best_val", float("nan"))),
                      rtol=VALIDATION_TOL["rtol"], atol=VALIDATION_TOL["atol"]):
        raise RuntimeError(f"{run} best checkpoint best_val mismatch")
    return {
        "ok": True, "instance_id": instance["instance_id"], "task_id": run,
        "archive_sha256": archive.sha256, "package_manifest_sha256": archive.package_manifest_raw_sha256,
        "selection_sha256": hashlib.sha256(archive.member_bytes(archive.spec["selection_member"])).hexdigest(),
        "run_manifest_sha256": archive.member_sha(prefix + "run_manifest.json"),
        "checkpoint_best_sha256": archive.member_sha(prefix + "checkpoints/best.pt"),
        "checkpoint_last_sha256": archive.member_sha(prefix + "checkpoints/last.pt"),
        "val_metrics_sha256": archive.member_sha(prefix + "val_metrics.json"),
        "val_errors_sha256": archive.member_sha(prefix + "val_errors.npz"),
        "config_sha256": ident["config_sha256"],
        "n_params": int(manifest.get("n_params", -1)),
        "best_epoch": int(manifest.get("best_epoch", -1)),
        "selection_metric": float(manifest.get("eval_selection")),
        "slice_selection": manifest.get("slice_selection"),
        "recomputed_archive_evidence": rec,
        "recompute_abs_diff": float(max_diff),
        "recompute_abs_diff_manifest": float(manifest.get("recompute_abs_diff")),
    }


def _train_list_hash(validation_summary):
    train_ids = sorted(str(r["sample_id"]) for r in validation_summary["rows_by_role"]["train"])
    # matches r1paths.sha256_ids convention used in round 5/7 manifests
    return r1paths.sha256_ids(train_ids)


def set_rwse_cache(cache_dir):
    os.environ["R2_ROUND5_RWSE_CACHE"] = str(cache_dir)


def load_model(archive, instance, validation_summary, device="cpu", *, rwse_cache_dir=None):
    """Build exact frozen architecture, strict-load best.pt, verify identity/state."""
    if rwse_cache_dir is not None:
        set_rwse_cache(rwse_cache_dir)
    run = instance["run_task_id"]
    prefix = f"{run}/"
    manifest = archive.member_json(prefix + "run_manifest.json")
    ident = manifest["identity"]
    rname, cfg, rpaths = _round_module(archive.key)
    master = cfg.load_master()
    resolved = cfg.resolve(master, instance["model_key"], instance["config_id"])
    if archive.key == "round5":
        model = r5cfg.build_model("graphgps", resolved)
    else:
        model = r7cfg.build_model("v3", resolved, init_seed=int(instance["seed"]))
    params_total = int(sum(p.numel() for p in model.parameters()))
    if params_total != int(manifest.get("n_params", -1)):
        raise RuntimeError(f"{run} n_params mismatch {params_total} != {manifest.get('n_params')}")
    ck_bytes = archive.member_bytes(prefix + "checkpoints/best.pt")
    ck_sha = hashlib.sha256(ck_bytes).hexdigest()
    if ck_sha != manifest.get("checkpoint_sha256", {}).get("best"):
        raise RuntimeError(f"{run} best checkpoint sha mismatch")
    ck = torch.load(io.BytesIO(ck_bytes), map_location="cpu", weights_only=False)
    if ck.get("identity") != ident:
        raise RuntimeError(f"{run} checkpoint identity mismatch")
    state = ck.get("model_state")
    if not isinstance(state, dict):
        raise RuntimeError(f"{run} checkpoint model_state missing")
    expected_keys = set(model.state_dict().keys())
    if set(state) != expected_keys:
        raise RuntimeError(f"{run} checkpoint/state keys differ")
    # strict load and exact per-tensor equality check
    model.load_state_dict(state, strict=True)
    for k, v in model.state_dict().items():
        t = state[k]
        if v.dtype != t.dtype or tuple(v.shape) != tuple(t.shape) or not torch.equal(v.cpu(), t.cpu()):
            raise RuntimeError(f"{run} loaded state differs from checkpoint at {k}")
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    state_pre = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    buffers = [k for k, _ in model.named_buffers()]
    rwse_proj_pre = {k: state_pre[k].clone() for k in state_pre if k.startswith("rwse_proj.")}
    info = {
        "ok": True, "instance_id": instance["instance_id"], "task_id": run,
        "family": instance["family"], "display": instance["display"],
        "seed": instance["seed"], "archive": archive.key,
        "model_key": instance["model_key"], "config_id": instance["config_id"],
        "config_sha256": ident["config_sha256"],
        "checkpoint_best_sha256": ck_sha,
        "n_params": params_total,
        "state_sha256_before": state_sha256(state_pre),
        "buffer_names": buffers,
        "rwse_proj_sha256_before": state_sha256(rwse_proj_pre),
        "architecture_version": getattr(model, "version", None),
    }
    return model, info, state_pre, manifest


def finalize_model_checks(model, info, state_pre):
    state_post = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if set(state_post) != set(state_pre):
        raise RuntimeError("model state keys changed during inference")
    for k in state_pre:
        if not torch.equal(state_pre[k], state_post[k]):
            raise RuntimeError(f"model state parameter/buffer changed during inference: {k}")
    rwse_proj_post = {k: state_post[k] for k in state_post if k.startswith("rwse_proj.")}
    out = dict(info)
    out["state_sha256_after"] = state_sha256(state_post)
    out["state_unchanged"] = bool(out["state_sha256_after"] == info["state_sha256_before"])
    out["rwse_proj_sha256_after"] = state_sha256(rwse_proj_post)
    out["rwse_proj_unchanged"] = bool(out["rwse_proj_sha256_after"] == info["rwse_proj_sha256_before"])
    return out


def verify_rwse_reference(sample_batch):
    """Check T3 RWSE raw hash against frozen constant on one real graph."""
    from src.r2_round5 import graph as r5graph, rwse as rwse_mod
    info = r5graph.convert_batch(sample_batch, need_edge_attr=True)
    local_edge = info["edge_index"]
    # build_batch_rwse indexes per graph and checks frozen hash.
    rw = rwse_mod.build_batch_rwse(info, use_cache=False)
    return {
        "rwse_shape": list(rw.shape), "rwse_finite": bool(torch.isfinite(rw).all()),
        "frozen_reference_sha256": r5paths.RWSE_F32_LE_SHA256,
        "cache_bypassed": True,
    }


def compare_fresh_validation(fresh_selection, fresh_slices, archived_vm):
    """Compare fresh P0 validation metrics against archived val_metrics."""
    diffs = {}
    max_diff = 0.0
    ok = True
    for role in ("val_design", "val_load", "val_joint"):
        arch = float(archived_vm["slice_selection"][role])
        got = float(fresh_selection[role])
        d = abs(got - arch)
        tol = VALIDATION_TOL["atol"] + VALIDATION_TOL["rtol"] * abs(arch)
        diffs[role] = {"fresh": got, "archived": arch, "abs_diff": d,
                       "tolerance": tol, "ok": bool(d <= tol)}
        max_diff = max(max_diff, d)
        ok = ok and d <= tol
        for task in ("disp", "force"):
            arch_c = float(archived_vm["slices"][role]["metrics"][task]["selection_component"])
            got_c = float(fresh_slices[role]["metrics"][task]["selection_component"])
            dc = abs(got_c - arch_c)
            tol_c = VALIDATION_TOL["atol"] + VALIDATION_TOL["rtol"] * abs(arch_c)
            diffs[f"{role}_{task}"] = {"fresh": got_c, "archived": arch_c,
                                       "abs_diff": dc, "tolerance": tol_c,
                                       "ok": bool(dc <= tol_c)}
            max_diff = max(max_diff, dc)
            ok = ok and dc <= tol_c
    arch_total = float(archived_vm["selection_metric"])
    fresh_total = float(np.mean([float(fresh_selection[r]) for r in
                                 ("val_design", "val_load", "val_joint")]))
    dt = abs(fresh_total - arch_total)
    tol_t = VALIDATION_TOL["atol"] + VALIDATION_TOL["rtol"] * abs(arch_total)
    diffs["total"] = {"fresh": fresh_total, "archived": arch_total,
                      "abs_diff": dt, "tolerance": tol_t, "ok": bool(dt <= tol_t)}
    max_diff = max(max_diff, dt)
    ok = ok and dt <= tol_t
    return {"ok": bool(ok), "rtol": VALIDATION_TOL["rtol"],
            "atol": VALIDATION_TOL["atol"], "max_abs_diff": max_diff,
            "details": diffs}
