"""Offline verifier for round-5 train/val result packages."""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

from . import config as cfg_mod
from . import paths

_META = {}


def _safe(name: str):
    if not isinstance(name, str) or not name or name.startswith("/") or "\\" in name:
        return False
    if any(p in ("", ".", "..") for p in name.split("/")):
        return False
    if any(x in name.lower() for x in ("benchmark", "confirmation", "blocked")):
        return False
    return True


def _cache(name: str, size: int):
    if name in ("PACKAGE_MANIFEST.json",):
        return size <= 64 * 1024 ** 2
    if name.endswith(".json") and size <= 16 * 1024 ** 2:
        return name.startswith("selection/") or name.endswith("/run_manifest.json")
    return False


def verify_tar(path: Path, expected: dict | None = None):
    global _META
    _META = {}
    path = Path(path)
    problems = []
    actual = {}
    sizes = {}
    try:
        tf = tarfile.open(path, "r:gz")
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "problems": [f"cannot open archive: {exc}"], "n_files": 0}
    with tf:
        for m in tf:
            if not m.isfile():
                problems.append(f"non-regular member {m.name}")
                continue
            if not _safe(m.name):
                problems.append(f"unsafe member {m.name}")
                continue
            if m.name in actual:
                problems.append(f"duplicate member {m.name}")
                continue
            fh = tf.extractfile(m)
            h = hashlib.sha256()
            keep = _cache(m.name, m.size)
            chunks = []
            total = 0
            while True:
                b = fh.read(1 << 20)
                if not b:
                    break
                h.update(b)
                if keep and total < 64 * 1024 ** 2:
                    chunks.append(b); total += len(b)
            actual[m.name] = h.hexdigest()
            sizes[m.name] = m.size
            if keep:
                _META[m.name] = b"".join(chunks)
    if "PACKAGE_MANIFEST.json" not in actual:
        return {"status": "FAIL", "problems": problems + ["PACKAGE_MANIFEST.json missing"],
                "n_files": 0}
    try:
        man = json.loads(_META["PACKAGE_MANIFEST.json"].decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {"status": "FAIL", "problems": problems + [f"manifest JSON invalid: {exc}"],
                "n_files": 0}
    if man.get("schema") != "r2-round5-package-v1":
        problems.append("manifest schema mismatch")
    if man.get("complete") is not True:
        problems.append("package marked incomplete")
    fixture = man.get("fixture")
    if not isinstance(fixture, bool):
        problems.append("package fixture flag missing/non-bool")
        fixture = bool(fixture)
    if man.get("code_sha256") != paths.code_identity():
        problems.append("package code identity mismatch")
    if expected is not None:
        if "fixture" not in expected or not isinstance(expected["fixture"], bool):
            problems.append("external expectation missing bool fixture flag")
        elif expected["fixture"] != fixture:
            problems.append("fixture flag differs between package and expectation")
        if expected.get("mode") != man.get("mode"):
            problems.append("mode mismatch against external expectation")
        if sorted(expected.get("expected_tasks", [])) != sorted(man.get("expected_tasks", [])):
            problems.append("expected task set mismatch against external expectation")
    files = man.get("files", [])
    if man.get("n_files") != len(files):
        problems.append("n_files mismatch")
    file_hashes = {}
    item_by_path = {}
    for item in files:
        rel = item.get("path")
        if rel in file_hashes:
            problems.append(f"duplicate manifest file {rel}")
            continue
        if not _safe(str(rel)):
            problems.append(f"unsafe manifest file {rel}")
            continue
        file_hashes[rel] = item.get("sha256")
        item_by_path[rel] = item
    actual_names = set(actual) - {"PACKAGE_MANIFEST.json"}
    if actual_names != set(file_hashes):
        problems.append(f"members mismatch missing={sorted(set(file_hashes)-actual_names)[:5]} "
                        f"extra={sorted(actual_names-set(file_hashes))[:5]}")
    for name in sorted(actual_names & set(file_hashes)):
        if actual[name] != file_hashes[name]:
            problems.append(f"hash mismatch {name}")
        if sizes[name] != item_by_path[name].get("bytes"):
            problems.append(f"size mismatch {name}")
    runs = man.get("runs", [])
    ids = [r.get("task_id") for r in runs]
    if len(ids) != len(set(ids)):
        problems.append("duplicate task identity in package manifest")
    derived_expected = man.get("expected_tasks", [])
    if set(ids) != set(derived_expected):
        problems.append("runs do not match expected_tasks")
    mode = man.get("mode")
    search_tasks = [f"r5_search_{m}_{c}_s20261117"
                    for m in cfg_mod.MODELS for c in cfg_mod.CONFIG_IDS]
    sel_files = sorted(x for x in file_hashes if x.startswith("selection/"))
    sel_names = {Path(x).name for x in sel_files}
    if mode == "search":
        if sorted(derived_expected) != sorted(search_tasks):
            problems.append("search expected_tasks mismatch")
        if sel_files:
            problems.append("unexpected selection in search package")
    else:
        if sel_names != {f"{m}.json" for m in cfg_mod.MODELS}:
            problems.append(f"selection files incomplete: {sorted(sel_names)}")
        selections = {}
        for rel in sel_files:
            model = Path(rel).stem
            try:
                sel = json.loads(_META[rel].decode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                problems.append(f"selection {rel} invalid: {exc}")
                continue
            selections[model] = sel
            if sel.get("status") != "FROZEN" or sel.get("model") != model:
                problems.append(f"selection {rel} status/model mismatch")
            if not isinstance(sel.get("fixture"), bool) or sel["fixture"] != fixture:
                problems.append(f"selection {rel} fixture mismatch")
            if sel.get("code_sha256") != paths.code_identity():
                problems.append(f"selection {rel} code identity mismatch")
            for k in ("dataset_manifest_sha256", "t3_stats_sha256",
                      "data_spec_sha256", "loader_sha256"):
                if sel.get("data_identity", {}).get(k) != paths.EXPECTED[k]:
                    problems.append(f"selection {rel} data identity mismatch")
        expected_seed = []
        for model in cfg_mod.MODELS:
            sel = selections.get(model)
            if not isinstance(sel, dict):
                problems.append(f"cannot derive seeds for {model}")
                continue
            cid = sel.get("selected_config_id")
            if sel.get("selected_config_sha256") != cfg_mod.config_hash(
                    cfg_mod.resolve(cfg_mod.load_master(), model, cid)):
                problems.append(f"selection {model} config hash mismatch")
            cfgs = sel.get("configs", {})
            if set(cfgs) != set(paths.CONFIG_IDS) or not all(
                    isinstance(cfgs[c], dict) and cfgs[c].get("status") == "PASS"
                    for c in paths.CONFIG_IDS):
                problems.append(f"selection {model} configs incomplete/non-PASS")
            else:
                ordered = sorted(paths.CONFIG_IDS,
                                 key=lambda c: (float(cfgs[c]["score"]), c))
                if ordered[0] != cid or abs(float(cfgs[cid]["score"]) -
                                            float(sel.get("selection_metric", float("nan")))) > 1e-9:
                    problems.append(f"selection {model} winner/score mismatch")
                for c in paths.CONFIG_IDS:
                    tid = f"r5_search_{model}_{c}_s20261117"
                    src = next((r for r in runs if r.get("task_id") == tid), None)
                    if src is None:
                        problems.append(f"selection {model}/{c} source run missing")
                        continue
                    e = cfgs[c]
                    if e.get("run_manifest_sha256") != src.get("run_manifest_sha256") or \
                            e.get("checkpoint_sha256") != src.get("checkpoint_sha256"):
                        problems.append(f"selection {model}/{c} source hash mismatch")
                    rm_rel = f"{tid}/run_manifest.json"
                    if rm_rel in _META:
                        try:
                            rm2 = json.loads(_META[rm_rel].decode("utf-8"))
                            if abs(float(e.get("score", float("nan"))) -
                                   float(rm2.get("eval_selection", float("nan")))) > 1e-9:
                                problems.append(f"selection {model}/{c} score mismatch")
                        except Exception:
                            pass
            src = next((r for r in runs if r.get("task_id") ==
                        f"r5_search_{model}_{cid}_s20261117"), None)
            if src is None:
                problems.append(f"selection {model} selected search run missing")
            else:
                if sel.get("selected_run_manifest_sha256") != src.get("run_manifest_sha256"):
                    problems.append(f"selection {model} source manifest mismatch")
                if sel.get("selected_checkpoint_sha256") != src.get("checkpoint_sha256"):
                    problems.append(f"selection {model} source checkpoint mismatch")
            for seed in paths.SEED_SEEDS:
                expected_seed.append(f"r5_seed_{model}_{cid}_s{seed}")
        derived = sorted(expected_seed + (search_tasks if mode == "full" else []))
        if sorted(derived_expected) != derived:
            problems.append("derived expected_tasks mismatch selections")
        for model in cfg_mod.MODELS:
            sel = selections.get(model)
            if not isinstance(sel, dict):
                continue
            cid = sel.get("selected_config_id")
            for seed in paths.SEED_SEEDS:
                tid = f"r5_seed_{model}_{cid}_s{seed}"
                r = next((x for x in runs if x.get("task_id") == tid), None)
                if r is None:
                    problems.append(f"missing seed run {tid}")
                elif r.get("config_id") != cid or r.get("model") != model:
                    problems.append(f"cross-config seed {tid}")
    runs_by_id = {r.get("task_id"): r for r in runs}
    for r in runs:
        task = r.get("task_id")
        model, cid, seed = r.get("model"), r.get("config_id"), int(r.get("seed", -1))
        if model not in cfg_mod.MODELS or cid not in paths.CONFIG_IDS:
            problems.append(f"{task}: run model/config invalid")
            continue
        if task != (f"r5_search_{model}_{cid}_s{seed}" if seed == 20261117 else
                    f"r5_seed_{model}_{cid}_s{seed}"):
            problems.append(f"{task}: task id identity mismatch")
        if r.get("status") != "COMPLETE":
            problems.append(f"{task}: run status not COMPLETE")
        if bool(r.get("fixture")) != bool(fixture):
            problems.append(f"{task}: run fixture mismatch")
        required = [f"{task}/run_manifest.json", f"{task}/val_metrics.json",
                    f"{task}/val_errors.npz", f"{task}/train_log.csv",
                    f"{task}/checkpoints/best.pt", f"{task}/checkpoints/last.pt"]
        for rel in required:
            if rel not in file_hashes:
                problems.append(f"{task}: missing member {rel}")
        rm_rel = f"{task}/run_manifest.json"
        if rm_rel not in _META:
            continue
        try:
            rm = json.loads(_META[rm_rel].decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{task}: run_manifest invalid: {exc}")
            continue
        ident = rm.get("identity", {})
        if rm.get("status") != "COMPLETE" or ident.get("mode") != "formal":
            problems.append(f"{task}: archived run not formal COMPLETE")
        if ident.get("model") != model or ident.get("config_id") != cid or \
                int(ident.get("seed", -1)) != seed or ident.get("task_id") != task:
            problems.append(f"{task}: archived identity mismatch")
        if ident.get("code_sha256") != paths.code_identity():
            problems.append(f"{task}: archived code identity mismatch")
        for k in ("dataset_manifest_sha256", "t3_stats_sha256",
                  "data_spec_sha256", "loader_sha256"):
            if ident.get(k) != paths.EXPECTED[k]:
                problems.append(f"{task}: archived data identity mismatch {k}")
        caps = ident.get("caps", {})
        if caps and any(v is not None for v in caps.values()):
            problems.append(f"{task}: archived smoke caps")
        if _sha_bytes(_META[rm_rel]) != r.get("run_manifest_sha256"):
            problems.append(f"{task}: run manifest entry hash mismatch")
        if rm.get("val_metrics_sha256") != file_hashes.get(f"{task}/val_metrics.json"):
            problems.append(f"{task}: val_metrics hash mismatch")
        if rm.get("val_evidence_sha256") != file_hashes.get(f"{task}/val_errors.npz"):
            problems.append(f"{task}: val evidence hash mismatch")
        if rm.get("train_log_sha256") != file_hashes.get(f"{task}/train_log.csv"):
            problems.append(f"{task}: train_log hash mismatch")
        ck = rm.get("checkpoint_sha256", {})
        if ck.get("best") != file_hashes.get(f"{task}/checkpoints/best.pt") or \
                ck.get("best") != r.get("checkpoint_sha256"):
            problems.append(f"{task}: best checkpoint hash mismatch")
        if ck.get("last") != file_hashes.get(f"{task}/checkpoints/last.pt"):
            problems.append(f"{task}: last checkpoint hash mismatch")
        if not rm.get("reload_ok"):
            problems.append(f"{task}: reload_ok false")
        if not (rm.get("reload_details") or {}).get("overall_passed"):
            problems.append(f"{task}: reload details not passed")
    return {"status": "PASS" if not problems else "FAIL", "problems": problems,
            "n_files": len(file_hashes), "mode": mode, "fixture": fixture,
            "schema": "r2-round5-package-v1"}


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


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
