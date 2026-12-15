"""Offline verifier for v2 result packages with reload records.

Never extracts the archive to disk and never caches large weights: members are
streamed once in tar order, hashing in chunks; only small JSON/sidecar metadata
is kept in memory for semantic checks.  Formal entry rejects fixtures by
default; external .expected.json must carry and exactly match the fixture flag.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import tarfile
from pathlib import Path

from . import config as cfg_mod
from . import paths
from . import supplement_common as sc


_TASK_RE = re.compile(
    r"^r2_(search|seed)_(extratrees|xgboost|histgb|deeponet)_(C[1-4])_s(20261117|20261118|20261119)$")
_META_BYTES = {}


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _safe_member(name: str):
    if not isinstance(name, str) or not name:
        return False
    if name.startswith("/") or "\\" in name:
        return False
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    if any(x in name.lower() for x in ("benchmark", "confirmation", "blocked")):
        return False
    return True


def _cache_candidate(name: str, size: int):
    if name == "PACKAGE_MANIFEST.json" or name == "supplement/tool_manifest.json":
        return size <= 64 * 1024 ** 2
    if name.endswith(".sha256"):
        return size <= 1024
    if name.endswith(".json") and size <= 16 * 1024 ** 2:
        if (name.startswith("selection/") or name.endswith("/run_manifest.json")
                or name.endswith("/val_metrics.json")
                or name.startswith("supplement/records/")):
            return True
    return False


def _parse_json(raw: bytes, label: str, problems: list):
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        problems.append(f"{label}: invalid JSON: {exc}")
        return None


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _same_num(a, b, tol=1e-9):
    return _is_num(a) and _is_num(b) and abs(float(a) - float(b)) <= tol


def _parse_task(task_id):
    m = _TASK_RE.match(str(task_id))
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), int(m.group(4))


def _fixture_flag_manifest(m):
    return bool(m.get("fixture") or m.get("identity", {}).get("fixture"))


def _check_required_members(task, model, entry, file_hashes, problems):
    req = [f"{task}/run_manifest.json", f"{task}/val_metrics.json",
           f"{task}/val_errors.npz",
           f"{task}/checkpoints/transform.npz",
           f"{task}/checkpoints/transform_meta.json"]
    if model == "deeponet":
        req += [f"{task}/train_log.csv", f"{task}/checkpoints/best.pt",
                f"{task}/checkpoints/last.pt"]
    else:
        req += [f"{task}/checkpoints/tree_model.pkl"]
    for rel in req:
        if rel not in file_hashes:
            problems.append(f"{task}: missing required archive member {rel}")
    rec = entry.get("reload_record")
    if isinstance(rec, dict):
        rp = rec.get("path")
        if rp != f"supplement/records/{task}/record.json":
            problems.append(f"{task}: reload record path invalid")
        if rp not in file_hashes or f"supplement/records/{task}/record.sha256" not in file_hashes:
            problems.append(f"{task}: missing archived reload record/sidecar")


def _check_archived_record(entry, rm, vm, rec_entry, file_hashes, tool_manifest,
                           fixture, problems):
    task = entry.get("task_id")
    rec_name = rec_entry.get("path")
    side_name = f"supplement/records/{task}/record.sha256"
    if rec_name != f"supplement/records/{task}/record.json":
        problems.append(f"{task}: reload record archive path invalid")
        return
    if rec_name not in file_hashes or side_name not in file_hashes:
        problems.append(f"{task}: archived reload record/sidecar missing")
        return
    raw = _META_BYTES.get(rec_name)
    side_raw = _META_BYTES.get(side_name)
    if raw is None or side_raw is None:
        problems.append(f"{task}: reload record metadata not cached")
        return
    rec_sha = _sha_bytes(raw)
    if rec_sha != rec_entry.get("sha256") or rec_sha != file_hashes.get(rec_name):
        problems.append(f"{task}: reload record SHA mismatch")
    side_text = side_raw.decode("utf-8", errors="replace")
    side_lines = [ln for ln in side_text.splitlines() if ln.strip()]
    if len(side_lines) != 1 or side_lines[0].split()[0] != rec_sha:
        problems.append(f"{task}: reload record sidecar mismatch")
    if _sha_bytes(side_raw) != rec_entry.get("sidecar_sha256"):
        problems.append(f"{task}: reload record sidecar hash mismatch")
    rec = _parse_json(raw, f"{task} reload record", problems)
    if not isinstance(rec, dict):
        return
    required = {
        "schema", "tool", "review_kind", "review_status",
        "original_status", "original_reload_ok", "task_id", "model",
        "config_id", "seed", "stage", "fixture", "identity", "run_dir",
        "bindings", "reload_check", "original_state_evidence",
        "environment", "created_utc", "expires_utc",
    }
    if not required.issubset(rec.keys()):
        problems.append(f"{task}: reload record incomplete: "
                        f"{sorted(required - set(rec.keys()))}")
        return
    if rec["schema"] != sc.SUPPLEMENT_RECORD_SCHEMA:
        problems.append(f"{task}: reload record schema mismatch")
    if rec["review_status"] != "PASS":
        problems.append(f"{task}: reload record not PASS")
    if rec["tool"] != tool_manifest:
        problems.append(f"{task}: record tool identity differs from archived tool manifest")
    if rec["tool"].get("sha256") != rec_entry.get("tool_sha256"):
        problems.append(f"{task}: entry/record tool hash mismatch")
    if rec["review_kind"] != rec_entry.get("review_kind") \
            or rec["original_status"] != rec_entry.get("original_status") \
            or rec["original_reload_ok"] is not rec_entry.get("original_reload_ok"):
        problems.append(f"{task}: entry/record review metadata mismatch")
    if (rec["task_id"] != task or rec["model"] != entry.get("model")
            or rec["config_id"] != entry.get("config_id")
            or int(rec["seed"]) != int(entry.get("seed", -2))
            or rec["stage"] not in ("search", "seed")):
        problems.append(f"{task}: record task/model/config/seed mismatch")
    if rec["original_status"] != rm.get("status") \
            or rec["original_reload_ok"] is not rm.get("reload_ok"):
        problems.append(f"{task}: record original state differs from archived manifest")
    if rec["identity"] != rm.get("identity"):
        problems.append(f"{task}: record identity differs from archived manifest")
    try:
        if Path(rec["run_dir"]).name != task:
            problems.append(f"{task}: record run_dir basename mismatch")
    except Exception:
        problems.append(f"{task}: record run_dir invalid")
    if bool(rec["fixture"]) != bool(fixture):
        problems.append(f"{task}: record fixture mismatch")
    try:
        created = sc.parse_utc(rec["created_utc"])
        expires = sc.parse_utc(rec["expires_utc"])
        if expires <= created or sc.parse_utc(sc.utc_now()) > expires:
            problems.append(f"{task}: reload record expired")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"{task}: reload record timestamps invalid: {exc}")
    if not isinstance(rec["environment"], dict) or not rec["environment"]:
        problems.append(f"{task}: reload record environment missing")
    b = rec["bindings"]
    exp_binding = {
        "run_manifest_sha256": file_hashes.get(f"{task}/run_manifest.json"),
        "transform_meta_sha256": file_hashes.get(f"{task}/checkpoints/transform_meta.json"),
        "train_log_sha256": file_hashes.get(f"{task}/train_log.csv"),
        "val_metrics_sha256": file_hashes.get(f"{task}/val_metrics.json"),
        "val_evidence_sha256": file_hashes.get(f"{task}/val_errors.npz"),
    }
    for k, v in exp_binding.items():
        if b.get(k) != v:
            problems.append(f"{task}: record binding mismatch {k}")
    ck = b.get("checkpoint_sha256", {})
    for key, rel in (("best", f"{task}/checkpoints/best.pt"),
                     ("last", f"{task}/checkpoints/last.pt"),
                     ("transform", f"{task}/checkpoints/transform.npz")):
        if ck.get(key) != file_hashes.get(rel):
            problems.append(f"{task}: record checkpoint binding mismatch {key}")
    if b.get("config_sha256") != rm.get("identity", {}).get("config_sha256") \
            or b.get("code_identity_sha256") != paths.code_identity_sha() \
            or b.get("transform_key") != rm.get("identity", {}).get("transform_key"):
        problems.append(f"{task}: record config/code/transform binding mismatch")
    rrec = rm.get("recovery", {})
    if b.get("recovery_gen") != rrec.get("gen") \
            or b.get("recovery_log_sha256") != rrec.get("log_sha256") \
            or b.get("recovery_last_sha256") != rrec.get("last_sha256") \
            or b.get("recovery_best_sha256") != rrec.get("best_sha256"):
        problems.append(f"{task}: record recovery binding mismatch")
    ofe = rec["original_state_evidence"]
    if not isinstance(ofe, dict) \
            or ofe.get("manifest_status") != rm.get("status") \
            or ofe.get("manifest_reload_ok") is not rm.get("reload_ok") \
            or ofe.get("val_metrics_reload_ok") is not vm.get("reload_ok") \
            or ofe.get("run_manifest_sha256") != file_hashes.get(f"{task}/run_manifest.json") \
            or ofe.get("val_metrics_sha256") != file_hashes.get(f"{task}/val_metrics.json") \
            or not _is_num(ofe.get("recompute_abs_diff")) \
            or abs(float(ofe["recompute_abs_diff"])) >= 1e-9:
        problems.append(f"{task}: record original_state_evidence mismatch")
    rc = rec["reload_check"]
    if not isinstance(rc, dict) or rc.get("overall_passed") is not True \
            or rc.get("fallback_used") is not False \
            or rc.get("retried_ordinary_gpu") is not False \
            or rc.get("deterministic_unavailable") is not False:
        problems.append(f"{task}: record reload_check flags invalid")
    for dev in ("cpu", "cuda_deterministic"):
        if not isinstance(rc.get(dev), dict) or rc[dev].get("passed") is not True:
            problems.append(f"{task}: record {dev} not passed")
    if entry.get("eligibility") == sc.ELIG_SUPPLEMENTED:
        if rec["review_kind"] != sc.RECORD_KIND_SUPPLEMENT \
                or rec["original_status"] != "FAILED_ACCEPTANCE" \
                or rec["original_reload_ok"] is not False:
            problems.append(f"{task}: supplemented record kind/state mismatch")
    elif entry.get("eligibility") == sc.ELIG_COMPLETE_REVIEWED:
        if rec["review_kind"] != sc.RECORD_KIND_COMPLETE_SEED_REVIEW \
                or rec["original_status"] != "COMPLETE" \
                or rec["original_reload_ok"] is not True:
            problems.append(f"{task}: complete review record kind/state mismatch")


def _check_run_basics(entry, task_info, rm, vm, file_hashes, tool_manifest,
                      fixture, master, exp_identity, problems):
    if not isinstance(entry, dict):
        return
    task = entry.get("task_id")
    if task_info is None:
        problems.append(f"{task}: invalid task id")
        return
    stage, model, cid, seed = task_info
    if (entry.get("model") != model or entry.get("config_id") != cid
            or int(entry.get("seed", -1)) != seed):
        problems.append(f"{task}: entry task/model/config/seed mismatch")
    ident = rm.get("identity", {})
    if (ident.get("task_id") != task or ident.get("stage") != stage
            or ident.get("model") != model or ident.get("config_id") != cid
            or int(ident.get("seed", -1)) != seed):
        problems.append(f"{task}: archived manifest identity/task mismatch")
    if ident.get("mode") != "formal" or ident.get("schema") not in (
            "r2-round2-tree-run-identity-v1", "r2-round2-deeponet-run-identity-v1"):
        problems.append(f"{task}: archived identity not formal")
    if _fixture_flag_manifest(rm) != bool(fixture):
        problems.append(f"{task}: archived run fixture flag mismatch")
    try:
        if ident.get("config_sha256") != cfg_mod.config_hash(
                cfg_mod.resolve(master, model, cid)):
            problems.append(f"{task}: archived config hash mismatch")
    except Exception as exc:  # noqa: BLE001
        problems.append(f"{task}: config check error: {exc}")
    for k in ("dataset_manifest_sha256", "t3_stats_sha256",
              "data_spec_sha256", "loader_sha256"):
        if ident.get(k) != paths.EXPECTED[k]:
            problems.append(f"{task}: archived identity {k} mismatch")
    if ident.get("code_sha256") != paths.code_identity():
        problems.append(f"{task}: archived code identity mismatch")
    if ident.get("train_sample_list_sha256") != exp_identity["train_hash"] \
            or ident.get("train_sample_count") != exp_identity["train_count"]:
        problems.append(f"{task}: archived train sample identity mismatch")
    if ident.get("val_sample_list_sha256") != exp_identity["val_hashes"] \
            or ident.get("val_sample_counts") != exp_identity["val_counts"]:
        problems.append(f"{task}: archived val sample identity mismatch")
    if model == "deeponet":
        caps = ident.get("caps")
        if not (isinstance(caps, dict) and set(caps) == {
                "max_train_samples", "max_val_samples", "max_train_batches"}
                and all(v is None for v in caps.values())):
            problems.append(f"{task}: archived deeponet caps invalid")
        if ident.get("transform_key") != sc.FORMAL_TRANSFORM_KEY:
            problems.append(f"{task}: archived formal transform key mismatch")
    status = entry.get("original_status")
    reload_ok = entry.get("original_reload_ok")
    if rm.get("status") != status or rm.get("reload_ok") is not reload_ok:
        problems.append(f"{task}: entry/manifest original state mismatch")
    if not isinstance(status, str) or not isinstance(reload_ok, bool):
        problems.append(f"{task}: entry original state types invalid")
    if not _is_num(rm.get("eval_selection")) or not _is_num(vm.get("selection_metric")):
        problems.append(f"{task}: non-finite selection score")
    elif abs(float(rm["eval_selection"]) - float(vm["selection_metric"])) > 1e-9:
        problems.append(f"{task}: manifest/val_metrics score mismatch")
    if not isinstance(vm.get("reload_ok"), bool) or vm.get("reload_ok") is not reload_ok:
        problems.append(f"{task}: val_metrics reload_ok mismatch")
    if model == "deeponet":
        if not _is_num(vm.get("recompute_abs_diff")) \
                or abs(float(vm["recompute_abs_diff"])) >= 1e-9:
            problems.append(f"{task}: val_metrics recompute mismatch")
    elif "recompute_abs_diff" in vm:
        if not _is_num(vm.get("recompute_abs_diff")) \
                or abs(float(vm["recompute_abs_diff"])) >= 1e-9:
            problems.append(f"{task}: val_metrics recompute mismatch")
    ck = rm.get("checkpoint_sha256", {})
    if entry.get("run_manifest_sha256") != file_hashes.get(f"{task}/run_manifest.json"):
        problems.append(f"{task}: run_manifest hash differs from entry")
    if model == "deeponet":
        pairs = [
            (f"{task}/checkpoints/best.pt", ck.get("best"), entry.get("checkpoint_sha256")),
            (f"{task}/checkpoints/last.pt", ck.get("last"), None),
            (f"{task}/checkpoints/transform.npz", ck.get("transform"), None),
            (f"{task}/checkpoints/transform_meta.json", rm.get("transform_meta_sha256"), None),
            (f"{task}/train_log.csv", rm.get("train_log_sha256"), None),
            (f"{task}/val_metrics.json", rm.get("val_metrics_sha256"), entry.get("val_metrics_sha256")),
            (f"{task}/val_errors.npz", rm.get("val_evidence_sha256"), entry.get("val_evidence_sha256")),
        ]
    else:
        pairs = [
            (f"{task}/checkpoints/tree_model.pkl", ck.get("tree_model"), entry.get("checkpoint_sha256")),
            (f"{task}/checkpoints/transform.npz", ck.get("transform"), None),
            (f"{task}/checkpoints/transform_meta.json", rm.get("transform_meta_sha256"), None),
            (f"{task}/val_metrics.json", rm.get("val_metrics_sha256"), None),
            (f"{task}/val_errors.npz", rm.get("val_evidence_sha256"), None),
        ]
    for rel, manifest_exp, entry_exp in pairs:
        actual = file_hashes.get(rel)
        if not isinstance(manifest_exp, str) or actual != manifest_exp:
            problems.append(f"{task}: archived manifest hash mismatch {rel}")
        if entry_exp is not None and actual != entry_exp:
            problems.append(f"{task}: entry hash mismatch {rel}")
    if entry.get("status") not in ("COMPLETE", "SUPPLEMENTED"):
        problems.append(f"{task}: entry status invalid")
    eligv = entry.get("eligibility")
    rec = entry.get("reload_record")
    if eligv == sc.ELIG_ORIGINAL_COMPLETE:
        if entry.get("status") != "COMPLETE" or status != "COMPLETE" or reload_ok is not True:
            problems.append(f"{task}: original COMPLETE flags invalid")
        if rm.get("status") != "COMPLETE" or rm.get("reload_ok") is not True:
            problems.append(f"{task}: archived original COMPLETE state mismatch")
        if model == "deeponet" and stage == "seed":
            problems.append(f"{task}: DeepONet seed cannot use unreviewed ORIGINAL_COMPLETE")
        if rec is not None or entry.get("supplement_record") is not None \
                or entry.get("complete_review_record") is not None:
            problems.append(f"{task}: unexpected reload record on original COMPLETE")
    elif eligv == sc.ELIG_SUPPLEMENTED:
        if entry.get("status") != "SUPPLEMENTED" or status != "FAILED_ACCEPTANCE" \
                or reload_ok is not False or model != "deeponet":
            problems.append(f"{task}: supplemented flags/model invalid")
        if rm.get("status") != "FAILED_ACCEPTANCE" or rm.get("reload_ok") is not False \
                or vm.get("reload_ok") is not False:
            problems.append(f"{task}: archived original failure not preserved")
        if not isinstance(rec, dict) or entry.get("supplement_record") != rec \
                or entry.get("complete_review_record") is not None:
            problems.append(f"{task}: supplemented reload record entry invalid")
    elif eligv == sc.ELIG_COMPLETE_REVIEWED:
        if entry.get("status") != "COMPLETE" or status != "COMPLETE" or reload_ok is not True \
                or model != "deeponet" or stage != "seed" or seed not in (20261118, 20261119):
            problems.append(f"{task}: COMPLETE_RELOAD_REVIEWED flags invalid")
        if rm.get("status") != "COMPLETE" or rm.get("reload_ok") is not True \
                or vm.get("reload_ok") is not True:
            problems.append(f"{task}: archived COMPLETE seed state mismatch")
        if not isinstance(rec, dict) or entry.get("complete_review_record") != rec \
                or entry.get("supplement_record") is not None:
            problems.append(f"{task}: complete review record entry invalid")
    else:
        problems.append(f"{task}: unknown eligibility")
    if isinstance(rec, dict):
        _check_archived_record(entry, rm, vm, rec, file_hashes, tool_manifest,
                               fixture, problems)


def _check_selections(man, mode, file_hashes, run_data, fixture, master, problems):
    selections = {}
    sel_files = sorted(name for name in file_hashes if name.startswith("selection/"))
    sel_names = {Path(x).name for x in sel_files}
    if mode == "full":
        req = {"extratrees.json", "xgboost.json", "histgb.json", "deeponet.json"}
        if sel_names != req:
            problems.append(f"full package selection files mismatch: missing="
                            f"{sorted(req - sel_names)} extra={sorted(sel_names - req)}")
    elif mode == "seed":
        req = {"extratrees.json", "xgboost.json", "deeponet.json"}
        if not req.issubset(sel_names):
            problems.append(f"seed package missing selection files: {sorted(req - sel_names)}")
    for rel in sel_files:
        if not rel.endswith(".json"):
            continue
        name = Path(rel).name
        if name not in {f"{m}.json" for m in cfg_mod.MODELS}:
            problems.append(f"unexpected selection file {rel}")
            continue
        model = Path(name).stem
        sel = _parse_json(_META_BYTES.get(rel, b""), rel, problems)
        if not isinstance(sel, dict):
            continue
        if not isinstance(sel.get("fixture"), bool) or sel["fixture"] != bool(fixture):
            problems.append(f"selection {rel} fixture flag mismatch")
        if sel.get("model") != model:
            problems.append(f"selection {rel} model mismatch")
        configs = sel.get("configs")
        if not isinstance(configs, dict) or set(configs) != set(cfg_mod.CONFIG_IDS):
            problems.append(f"selection {rel} configs incomplete")
            continue
        if not all(isinstance(configs[c], dict) and configs[c].get("status") == "PASS"
                   for c in cfg_mod.CONFIG_IDS):
            problems.append(f"selection {rel} has non-PASS config")
            continue
        cid = sel.get("selected_config_id")
        if cid not in cfg_mod.CONFIG_IDS:
            problems.append(f"selection {rel} winner invalid")
            continue
        for c in cfg_mod.CONFIG_IDS:
            e = configs[c]
            if not _is_num(e.get("score")):
                problems.append(f"selection {rel}/{c} score non-finite")
            for k in ("run_manifest_sha256", "checkpoint_sha256"):
                if e.get(k) is not None and not (isinstance(e.get(k), str) and len(e[k]) == 64):
                    problems.append(f"selection {rel}/{c} {k} invalid")
        ordered = sorted(cfg_mod.CONFIG_IDS, key=lambda c: (float(configs[c]["score"]), c))
        if ordered[0] != cid or not _same_num(sel.get("selection_metric"), configs[cid]["score"]):
            problems.append(f"selection {rel} winner/score mismatch")
        try:
            if sel.get("selected_config_sha256") != cfg_mod.config_hash(
                    cfg_mod.resolve(master, model, cid)):
                problems.append(f"selection {rel} selected config hash mismatch")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"selection {rel} config hash error: {exc}")
        for k in ("dataset_manifest_sha256", "t3_stats_sha256",
                  "data_spec_sha256", "loader_sha256"):
            if sel.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
                problems.append(f"selection {rel} data identity mismatch {k}")
        if sel.get("code_sha256") != paths.code_identity():
            problems.append(f"selection {rel} code identity mismatch")
        is_v2 = sel.get("schema") == sc.SUPPLEMENT_SELECTION_SCHEMA
        if model == "deeponet":
            if not is_v2 or sel.get("status") != sc.SELECTION_FROZEN_SUPPLEMENT:
                problems.append(f"selection {rel} deeponet v2 schema/status mismatch")
            if sel.get("supplement_tool") != sc.tool_summary():
                problems.append(f"selection {rel} supplement_tool mismatch")
            if not all(_is_num(configs[c].get("best_val")) for c in cfg_mod.CONFIG_IDS):
                problems.append(f"selection {rel} deeponet best_val missing")
            else:
                ordered_best = sorted(cfg_mod.CONFIG_IDS,
                                      key=lambda c: (float(configs[c]["best_val"]), c))
                if ordered_best[0] != cid:
                    problems.append(f"selection {rel} deeponet best_val winner mismatch")
        else:
            if sel.get("schema") != "r2-round2-selection-v1" or sel.get("status") != "FROZEN":
                problems.append(f"selection {rel} tree schema/status mismatch")
        sel_run_hashes = {}
        for c in cfg_mod.CONFIG_IDS:
            e = configs[c]
            task = f"r2_search_{model}_{c}_s20261117"
            if task not in run_data:
                if mode in ("full", "search"):
                    problems.append(f"selection {rel}: missing source search run {task}")
                continue
            rd = run_data[task]
            rm = rd["rm"]
            if e.get("run_manifest_sha256") != rd["entry"].get("run_manifest_sha256") \
                    or e.get("run_manifest_sha256") != rd["file_hashes"].get(f"{task}/run_manifest.json"):
                problems.append(f"selection {rel}/{c} source manifest mismatch")
            ck_actual = rd["file_hashes"].get(
                f"{task}/checkpoints/best.pt" if model == "deeponet"
                else f"{task}/checkpoints/tree_model.pkl")
            if e.get("checkpoint_sha256") != ck_actual:
                problems.append(f"selection {rel}/{c} source checkpoint mismatch")
            if not _same_num(e.get("score"), rm.get("eval_selection")):
                problems.append(f"selection {rel}/{c} score differs from archive manifest")
            if model == "deeponet":
                if not _same_num(e.get("best_val"), rm.get("best_val")):
                    problems.append(f"selection {rel}/{c} best_val differs from archive manifest")
                if e.get("config_sha256") != rm.get("identity", {}).get("config_sha256"):
                    problems.append(f"selection {rel}/{c} config hash mismatch")
                if e.get("original_status") != rd["entry"].get("original_status") \
                        or e.get("original_reload_ok") is not rd["entry"].get("original_reload_ok") \
                        or e.get("eligibility") != rd["entry"].get("eligibility"):
                    problems.append(f"selection {rel}/{c} eligibility/state mismatch")
                rd_rec = rd["entry"].get("reload_record")
                e_rec = e.get("supplement_record")
                if rd["entry"].get("eligibility") == sc.ELIG_SUPPLEMENTED:
                    if not isinstance(e_rec, dict) or not isinstance(rd_rec, dict) \
                            or e_rec.get("sha256") != rd_rec.get("sha256") \
                            or e_rec.get("sidecar_sha256") != rd_rec.get("sidecar_sha256"):
                        problems.append(f"selection {rel}/{c} supplement record binding mismatch")
                elif e_rec is not None:
                    problems.append(f"selection {rel}/{c} unexpected supplement record")
            else:
                if e.get("best_val") is not None:
                    problems.append(f"selection {rel}/{c} tree best_val must be null")
                if rd["entry"].get("eligibility") != sc.ELIG_ORIGINAL_COMPLETE:
                    problems.append(f"selection {rel}/{c} tree source not ORIGINAL_COMPLETE")
                if e.get("val_metrics_sha256") is not None \
                        and e.get("val_metrics_sha256") != rd["file_hashes"].get(f"{task}/val_metrics.json"):
                    problems.append(f"selection {rel}/{c} val_metrics hash mismatch")
                if e.get("val_evidence_sha256") is not None \
                        and e.get("val_evidence_sha256") != rd["file_hashes"].get(f"{task}/val_errors.npz"):
                    problems.append(f"selection {rel}/{c} val_evidence hash mismatch")
            sel_run_hashes[c] = rd
        win_rd = sel_run_hashes.get(cid)
        if win_rd is not None:
            if sel.get("selected_run_manifest_sha256") != win_rd["entry"].get("run_manifest_sha256"):
                problems.append(f"selection {rel} selected manifest mismatch")
            if sel.get("selected_checkpoint_sha256") != configs[cid].get("checkpoint_sha256"):
                problems.append(f"selection {rel} selected checkpoint mismatch")
            if Path(str(sel.get("selected_run_dir", ""))).name != f"r2_search_{model}_{cid}_s20261117":
                problems.append(f"selection {rel} selected_run_dir wrong")
            if model == "deeponet":
                if sel.get("selected_original_status") != configs[cid].get("original_status") \
                        or sel.get("selected_eligibility") != configs[cid].get("eligibility") \
                        or sel.get("selected_supplement_record") != configs[cid].get("supplement_record"):
                    problems.append(f"selection {rel} selected deeponet binding mismatch")
        selections[model] = sel
    return selections


def _check_expected_tasks(man, mode, selections, problems):
    search = [f"r2_search_{m}_{c}_s20261117"
              for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS]
    if mode == "search":
        derived = search
    elif mode in ("seed", "full"):
        derived = []
        if mode == "full":
            derived += search
        for model in ("extratrees", "xgboost", "deeponet"):
            sel = selections.get(model)
            if not isinstance(sel, dict):
                problems.append(f"cannot derive seed tasks: missing selection {model}")
                continue
            cid = sel.get("selected_config_id")
            for seed in (20261118, 20261119):
                derived.append(f"r2_seed_{model}_{cid}_s{seed}")
        derived = sorted(derived)
    else:
        problems.append(f"unsupported package mode {mode!r}")
        return []
    if sorted(man.get("expected_tasks", [])) != sorted(derived):
        problems.append("manifest expected_tasks mismatch real derived task IDs")
    return derived


def verify_tar(path: Path, expected: dict | None = None):
    global _META_BYTES
    _META_BYTES = {}
    path = Path(path)
    problems = []
    actual_hashes = {}
    actual_sizes = {}
    try:
        tf = tarfile.open(path, "r:gz")
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "problems": [f"cannot open archive: {exc}"], "n_files": 0}
    with tf:
        for m in tf:
            if not m.isfile():
                problems.append(f"non-regular member {m.name}")
                continue
            if not _safe_member(m.name):
                problems.append(f"unsafe member path {m.name}")
                continue
            if m.name in actual_hashes:
                problems.append(f"duplicate archive member name {m.name}")
                continue
            fh = tf.extractfile(m)
            h = hashlib.sha256()
            chunks = []
            keep = _cache_candidate(m.name, m.size)
            total = 0
            while True:
                b = fh.read(1 << 20)
                if not b:
                    break
                h.update(b)
                if keep and total < 64 * 1024 ** 2:
                    chunks.append(b)
                    total += len(b)
            actual_hashes[m.name] = h.hexdigest()
            actual_sizes[m.name] = m.size
            if keep:
                _META_BYTES[m.name] = b"".join(chunks)
    if "PACKAGE_MANIFEST.json" not in actual_hashes:
        return {"status": "FAIL", "problems": problems + ["PACKAGE_MANIFEST.json missing"],
                "n_files": 0}
    man = _parse_json(_META_BYTES.get("PACKAGE_MANIFEST.json", b""),
                      "PACKAGE_MANIFEST.json", problems)
    if not isinstance(man, dict):
        return {"status": "FAIL", "problems": problems, "n_files": len(actual_hashes) - 1}
    if man.get("schema") != sc.PACKAGE_SCHEMA:
        problems.append("package manifest schema mismatch")
    if man.get("complete") is not True:
        problems.append("package marked incomplete")
    fixture = man.get("fixture")
    if not isinstance(fixture, bool):
        problems.append("package manifest fixture flag missing/non-bool")
        fixture = bool(fixture)
    if expected is not None:
        if "fixture" not in expected or not isinstance(expected["fixture"], bool):
            problems.append("external expectation missing bool fixture flag")
        elif expected["fixture"] != fixture:
            problems.append("fixture flag differs between package and external expectation")
        if expected.get("mode") != man.get("mode"):
            problems.append("mode mismatch against external expectation")
        if sorted(expected.get("expected_tasks", [])) != sorted(man.get("expected_tasks", [])):
            problems.append("expected task set mismatch against external expectation")
        if expected.get("mode") != "diagnostic" and not man.get("complete"):
            problems.append("package not complete against expectation")
        if expected.get("package_schema") not in (None, sc.PACKAGE_SCHEMA):
            problems.append("expected package schema mismatch")
    files = man.get("files", [])
    if man.get("n_files") != len(files):
        problems.append("n_files mismatch")
    file_hashes = {}
    for item in files:
        rel = item.get("path")
        if rel in file_hashes:
            problems.append(f"duplicate manifest file {rel}")
            continue
        if not _safe_member(str(rel)):
            problems.append(f"unsafe manifest file path {rel}")
            continue
        file_hashes[rel] = item.get("sha256")
    actual_names = set(actual_hashes) - {"PACKAGE_MANIFEST.json"}
    if actual_names != set(file_hashes):
        missing = sorted(set(file_hashes) - actual_names)
        extra = sorted(actual_names - set(file_hashes))
        if missing:
            problems.append(f"missing members {missing[:5]}")
        if extra:
            problems.append(f"unexpected members {extra[:5]}")
    item_by_path = {x.get("path"): x for x in files}
    for name in sorted(actual_names & set(file_hashes)):
        item = item_by_path.get(name, {})
        if actual_hashes[name] != file_hashes[name]:
            problems.append(f"hash mismatch {name}")
        if actual_sizes[name] != item.get("bytes"):
            problems.append(f"size mismatch {name}")
    tool_name = "supplement/tool_manifest.json"
    tool_manifest = None
    if tool_name not in file_hashes or tool_name not in _META_BYTES:
        problems.append("supplement tool manifest missing")
    else:
        tool_manifest = _parse_json(_META_BYTES[tool_name], tool_name, problems)
        try:
            if tool_manifest != sc.tool_identity():
                problems.append("archived tool manifest differs from current tool identity")
            if man.get("supplement_tool") != sc.tool_summary():
                problems.append("package supplement_tool summary mismatch")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"tool manifest error: {exc}")
    master = cfg_mod.load_master()
    try:
        from . import select as select_mod
        exp_identity = select_mod._expected_identity()
    except Exception as exc:  # noqa: BLE001
        problems.append(f"expected identity load error: {exc}")
        exp_identity = None
    runs = man.get("runs", [])
    ids = [r.get("task_id") for r in runs]
    if len(ids) != len(set(ids)):
        problems.append("duplicate task identity in package manifest")
    run_data = {}
    for r in runs:
        task = r.get("task_id")
        if not isinstance(task, str) or not task:
            problems.append("run entry missing task_id")
            continue
        task_info = _parse_task(task)
        _check_required_members(task, task_info[1] if task_info else "", r,
                                file_hashes, problems)
        rm_raw = _META_BYTES.get(f"{task}/run_manifest.json")
        vm_raw = _META_BYTES.get(f"{task}/val_metrics.json")
        if rm_raw is None or vm_raw is None:
            problems.append(f"{task}: missing run_manifest/val_metrics metadata")
            continue
        rm = _parse_json(rm_raw, f"{task} run_manifest", problems)
        vm = _parse_json(vm_raw, f"{task} val_metrics", problems)
        if not isinstance(rm, dict) or not isinstance(vm, dict):
            continue
        run_data[task] = {"entry": r, "rm": rm, "vm": vm, "file_hashes": actual_hashes}
        if exp_identity is not None and tool_manifest is not None:
            _check_run_basics(r, task_info, rm, vm, actual_hashes, tool_manifest,
                              fixture, master, exp_identity, problems)
    selections = _check_selections(man, man.get("mode"), file_hashes, run_data,
                                   fixture, master, problems)
    derived = _check_expected_tasks(man, man.get("mode"), selections, problems)
    if set(ids) != set(derived):
        problems.append("manifest runs do not match exact derived task IDs")
    for model in ("extratrees", "xgboost", "deeponet"):
        if man.get("mode") in ("seed", "full"):
            sel = selections.get(model)
            if isinstance(sel, dict):
                cid = sel.get("selected_config_id")
                for seed in (20261118, 20261119):
                    task = f"r2_seed_{model}_{cid}_s{seed}"
                    r = next((x for x in runs if x.get("task_id") == task), None)
                    if r is None:
                        continue
                    if r.get("config_id") != cid:
                        problems.append(f"{task}: cross-config seed not selected config")
                    if model == "deeponet":
                        if r.get("eligibility") not in (sc.ELIG_SUPPLEMENTED,
                                                         sc.ELIG_COMPLETE_REVIEWED):
                            problems.append(f"{task}: DeepONet seed lacks reload evidence")
                        if not isinstance(r.get("reload_record"), dict):
                            problems.append(f"{task}: DeepONet seed reload record missing")
                    else:
                        if r.get("eligibility") != sc.ELIG_ORIGINAL_COMPLETE:
                            problems.append(f"{task}: tree seed not original complete")
    return {
        "status": "PASS" if not problems else "FAIL",
        "problems": problems,
        "n_files": len(file_hashes),
        "schema": sc.PACKAGE_SCHEMA,
        "mode": man.get("mode"),
        "fixture": fixture,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--expected", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8")) \
        if args.expected else None
    res = verify_tar(Path(args.tar), expected)
    if args.json_out:
        paths.write_json_atomic(Path(args.json_out), res)
    print(json.dumps({"status": res["status"], "n_files": res.get("n_files"),
                      "problems": res["problems"][:5]}, ensure_ascii=False))
    return 0 if res["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
