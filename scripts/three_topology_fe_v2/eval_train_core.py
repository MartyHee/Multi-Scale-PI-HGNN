#!/usr/bin/env python
"""Prepared eval-only entry for split1 training-core 1360 with 9 frozen checkpoints.

Default is a dry plan. --execute runs eval/no_grad with model.eval() (BN buffers
frozen), loads frozen stats, and never selects or modifies checkpoints. No A/B,
no old dev_test/blocked, no training/optimizer/stat fitting.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

MODEL = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(MODEL))
from src.data.three_topology_fe_v2 import index as index_mod, paths, protocol, schema, stats as stats_mod  # noqa: E402
from src.data.three_topology_fe_v2.dataset import FeV2Dataset  # noqa: E402
from src.data.three_topology_fe_v2.shared_cache import SharedCache  # noqa: E402
from src.data.three_topology_v2 import stats as stats_v2  # noqa: E402
from src.train.three_topology_v2 import engine, registry  # noqa: E402

PROC = Path(os.environ.get("THREE_TOPO_PROCESSED_ROOT") or paths.PROCESSED_ROOT)

DISP = ["dx", "dy", "dz", "rx", "ry", "rz"]
FORCE = ["I_Fx", "I_Fy", "I_Fz", "I_Mx", "I_My", "I_Mz",
         "J_Fx", "J_Fy", "J_Fz", "J_Mx", "J_My", "J_Mz"]
UNITS = {c: "m" for c in DISP}
UNITS.update({c: "rad" for c in DISP[3:]})
UNITS.update({c: ("N*m" if "_M" in c else "N") for c in FORCE})
ALIASES = {"hgt_global": "global", "hgt_ctx_entity": "V3", "v3_load_region": "region"}
EXPECTED = {(m, str(seed)) for m in ALIASES for seed in ("20261117", "20261118", "20261119")}
EXPECTED_STATS_SHA = "0e026f6523b0aceb94bc928025b063f424816b42df3342c1ad00e86cbd4707ee"
EXPECTED_PROTOCOL_SHA = "57e4b7aa69df92fee7c414c5cfcd13a663e6cd3fabceecc720d585de64d45481"


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve(row, field, path_root):
    p = Path(row[field])
    if not p.is_absolute():
        p = Path(path_root) / p
    return p


def validate_rows(rows):
    ids = [(r["model"], str(r["seed"])) for r in rows]
    if len(rows) != 9 or len(set(ids)) != 9 or set(ids) != EXPECTED:
        raise SystemExit(f"split1 whitelist must be exactly 3 internal models x 3 seeds; got {ids}")
    if any(r["model"] not in ALIASES for r in rows):
        raise SystemExit("unknown internal model in whitelist")
    return True


def comp_metrics(pred_d, pred_f, td, tf, st):
    sd = np.asarray([c["effective_std"] for c in st["columns"]["y_disp"]], float)
    sf = np.asarray([c["effective_std"] for c in st["columns"]["y_force"]], float)
    de = pred_d - td; fe = pred_f - tf
    nd = (de ** 2).mean(axis=0) / sd ** 2
    nf = (fe ** 2).mean(axis=0) / sf ** 2
    md = np.abs(de).mean(axis=0); rd = np.sqrt((de ** 2).mean(axis=0))
    mf = np.abs(fe).mean(axis=0); rf = np.sqrt((fe ** 2).mean(axis=0))
    out = {"selection": 0.5 * (float(nd.mean()) + float(nf.mean()))}
    for i, c in enumerate(DISP):
        out[c] = {"norm": float(nd[i]), "mae": float(md[i]), "rmse": float(rd[i]),
                  "bias": float(de[:, i].mean()),
                  "pred_rms": float(np.sqrt((pred_d[:, i] ** 2).mean())),
                  "target_rms": float(np.sqrt((td[:, i] ** 2).mean()))}
    for i, c in enumerate(FORCE):
        out[c] = {"norm": float(nf[i]), "mae": float(mf[i]), "rmse": float(rf[i]),
                  "bias": float(fe[:, i].mean()),
                  "pred_rms": float(np.sqrt((pred_f[:, i] ** 2).mean())),
                  "target_rms": float(np.sqrt((tf[:, i] ** 2).mean()))}
    return out


def aggregate(rows, c):
    rs = [r[c] for r in rows]
    return {"norm_mse": float(np.mean([x["norm"] for x in rs])),
            "mae": float(np.mean([x["mae"] for x in rs])),
            "rmse": float(np.sqrt(np.mean([x["rmse"] ** 2 for x in rs]))),
            "bias": float(np.mean([x["bias"] for x in rs])),
            "pred_rms": float(np.sqrt(np.mean([x["pred_rms"] ** 2 for x in rs]))),
            "target_rms": float(np.sqrt(np.mean([x["target_rms"] ** 2 for x in rs])))}


def build_model(row, device):
    ck = torch.load(row["_path"], map_location="cpu", weights_only=False)
    cfg = ck.get("config") or {}
    mc = schema.task_model_cfg(row["model"], cfg, "topology3", int(row["seed"]))
    m = registry.build_gradient_model(row["model"], mc).to(device)
    m.load_state_dict(ck["model_state"], strict=True)
    m.eval()
    if m.training:
        raise RuntimeError(f"model did not enter eval mode {row['model']}/{row['seed']}")
    ident = ck.get("identity") or {}
    if ident.get("model_name") != row["model"] or str(ident.get("seed")) != str(row["seed"]):
        raise RuntimeError(f"checkpoint identity mismatch {row['model']}/{row['seed']}")
    if ident.get("stats_sha256") != row["_stats_sha"]:
        raise RuntimeError(f"checkpoint stats mismatch {row['model']}/{row['seed']}")
    return m, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whitelist", type=Path, default=MODEL / "scripts/three_topology_fe_v2/checkpoint_whitelist_server.json")
    ap.add_argument("--path-field", choices=["local_review_path", "server_path"], default="local_review_path")
    ap.add_argument("--path-root", type=Path, default=MODEL.parent,
                    help="explicit root for relative local_review_path; server_path should be absolute")
    ap.add_argument("--out", type=Path, default=MODEL / "outputs/train_core_component_eval_20261207")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--execute", action="store_true", help="actually run eval/no_grad; default is dry plan")
    args = ap.parse_args()
    rows = [r for r in jload(args.whitelist) if r.get("split") == "split1"]
    validate_rows(rows)
    stats_path = PROC / "dev_v2_split1/stats/topology3.json"
    proto_path = PROC / "dev_v2_split1/protocol.json"
    if sha(stats_path) != EXPECTED_STATS_SHA:
        raise SystemExit(f"frozen stats SHA mismatch: {sha(stats_path)}")
    if sha(proto_path) != EXPECTED_PROTOCOL_SHA:
        raise SystemExit(f"frozen protocol SHA mismatch: {sha(proto_path)}")
    stats = stats_mod.load_stats(stats_path)
    stats_sha = stats["_file_sha256"]
    for r in rows:
        p = resolve(r, args.path_field, args.path_root)
        if not p.is_file():
            raise SystemExit(f"missing checkpoint {p}")
        if sha(p) != r["sha256"]:
            raise SystemExit(f"checkpoint SHA mismatch {p}")
        r["_path"] = p; r["_stats_sha"] = stats_sha; r["_display"] = ALIASES[r["model"]]
    if not args.execute:
        print(json.dumps({"mode": "dry_plan", "n_checkpoints": len(rows), "split": "split1",
                          "train_core": 1360, "stats_sha256": stats_sha,
                          "out": str(args.out),
                          "runs": [{"model": r["model"], "display_model": r["_display"],
                                    "seed": r["seed"], "path": str(r["_path"])} for r in rows]}, indent=2))
        return 0
    if args.out.exists():
        raise SystemExit(f"refusing existing output {args.out}")
    args.out.mkdir(parents=True)
    split1_prot = jload(PROC / "dev_v2_split1/protocol.json")
    idx = index_mod.load_index(paths.PACKAGE_ROOT)
    train_ids = protocol.ids_for(idx, split1_prot, "topology3", "A", "train")
    val_ids = set(protocol.ids_for(idx, split1_prot, "topology3", "A", "val"))
    test_ids = set(protocol.ids_for(idx, split1_prot, "topology3", "A", "test"))
    if len(train_ids) != 1360 or len(set(train_ids)) != 1360:
        raise SystemExit(f"train core IDs {len(train_ids)} != 1360 unique")
    if set(train_ids) & (val_ids | test_ids):
        raise SystemExit("train core overlaps val/test")
    shared = SharedCache(idx, "topology3", verify=False)
    ds = FeV2Dataset(idx, train_ids, stats, dtype=torch.float32, normalize=True,
                     use_shared=True, shared=shared, topology="topology3")
    device = torch.device(args.device)
    all_component = []
    summaries = []
    runs_root = args.out / "runs"
    runs_root.mkdir(parents=True)
    (args.out / "status.json").write_text(json.dumps({"state": "RUNNING", "split": "split1",
                                                      "n_train_core": len(train_ids)}, indent=2), encoding="utf-8")
    for r in rows:
        run_dir = runs_root / f"{r['model']}__{r['seed']}"
        run_dir.mkdir(parents=True)
        try:
            m, ck = build_model(r, device)
            # Evaluation must not update BN buffers.
            before = {n: b.detach().cpu().clone() for n, b in m.named_buffers()}
            records = []
            for start in range(0, len(ds), args.batch_size):
                idxs = list(range(start, min(start + args.batch_size, len(ds))))
                batch, _ = engine._batch_from(ds, idxs, device)
                with torch.no_grad():
                    pd, pf = m(batch)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                pdi = stats_v2.inverse_transform_disp(pd, stats).cpu().numpy()
                pfi = stats_v2.inverse_transform_force(pf, stats).cpu().numpy()
                tdi = stats_v2.inverse_transform_disp(batch["mesh_node"].y_disp, stats).cpu().numpy()
                tfi = stats_v2.inverse_transform_force(batch["beam_element"].y_force, stats).cpu().numpy()
                mp = batch["mesh_node"].ptr.cpu().numpy()
                bp = batch["beam_element"].ptr.cpu().numpy()
                for j in range(len(idxs)):
                    records.append(comp_metrics(pdi[mp[j]:mp[j + 1]], pfi[bp[j]:bp[j + 1]],
                                                tdi[mp[j]:mp[j + 1]], tfi[bp[j]:bp[j + 1]], stats))
            after = {n: b.detach().cpu().clone() for n, b in m.named_buffers()}
            bn_frozen = all(torch.equal(before[n], after[n]) for n in before) and before.keys() == after.keys()
            if not bn_frozen:
                raise RuntimeError(f"BN buffers changed for {r['model']}/{r['seed']}")
            summary = {"domain": "split1_train_core", "split": "split1",
                       "model": r["model"], "display_model": r["_display"], "seed": r["seed"],
                       "checkpoint": str(r["_path"]), "checkpoint_sha256": r["sha256"],
                       "stats_sha256": stats_sha, "n_samples": len(records),
                       "bn_buffers_frozen": bn_frozen,
                       "selection": float(np.mean([x["selection"] for x in records]))}
            run_component = []
            for c in DISP + FORCE:
                a = aggregate(records, c)
                run_component.append({"domain": "split1_train_core", "split": "split1",
                                      "model": r["model"], "display_model": r["_display"],
                                      "seed": r["seed"], "component": c, "unit": UNITS[c],
                                      "n_samples": len(records), **a})
            with (run_dir / "component_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(run_component[0])); w.writeheader(); w.writerows(run_component)
            (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (run_dir / "status.json").write_text(json.dumps({"state": "COMPLETE"}), encoding="utf-8")
            summaries.append(summary)
            all_component.extend(run_component)
            # Preserve completed results if a later run fails.
            with (args.out / "component_metrics.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(all_component[0])); w.writeheader(); w.writerows(all_component)
            with (args.out / "run_summary.json").open("w", encoding="utf-8") as fh:
                json.dump({"mode": "split1_train_core_eval_no_grad", "n_train_core": len(train_ids),
                           "stats_sha256": stats_sha, "runs": summaries}, fh, indent=2)
            del m, ck
        except Exception:
            (run_dir / "status.json").write_text(json.dumps({"state": "FAILED",
                "traceback": traceback.format_exc()}), encoding="utf-8")
            (args.out / "status.json").write_text(json.dumps({"state": "FAILED",
                "completed_runs": len(summaries), "failed_run": f"{r['model']}__{r['seed']}"}, indent=2), encoding="utf-8")
            raise
    (args.out / "status.json").write_text(json.dumps({"state": "COMPLETE", "completed_runs": len(summaries),
                                                      "n_train_core": len(train_ids)}, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(args.out), "runs": len(summaries),
                      "bn_frozen_all": all(x["bn_buffers_frozen"] for x in summaries)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
