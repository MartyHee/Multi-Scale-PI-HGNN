from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
from pathlib import Path
from . import config as cfg_mod, paths, pod as pod_mod
from src.r2_baseline import data as data_mod

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(cfg_mod.DEFAULT_CONFIG))
    ap.add_argument("--out-root", default="outputs/r2_round2")
    ap.add_argument("--processed-root", default=str(paths.PROCESSED))
    ap.add_argument("--preflight-receipt", default=os.environ.get("R2_PREFLIGHT_JSON", ""))
    ap.add_argument("--batch", default="remote_jobs/r2_round2/batch_search.json")
    ap.add_argument("--origin-batch", default="remote_jobs/r2_round2/batch_search.json")
    args = ap.parse_args(argv)
    if not args.preflight_receipt or not Path(args.preflight_receipt).is_file():
        raise SystemExit("missing preflight receipt; refusing full transform build")
    import subprocess, sys
    rc = subprocess.run([sys.executable, "-m", "src.r2_round2.preflight",
                         "--validate-receipt", args.preflight_receipt,
                         "--batch", str(Path(args.batch).resolve()),
                         "--origin-batch", str(Path(args.origin_batch).resolve()),
                         "--sync-manifest", os.environ.get(
                             "R2_SYNC_MANIFEST",
                             "remote_jobs/r2_round2/sync_manifest.json"),
                         "--selection-dir", os.environ.get(
                             "R2_SELECTION_DIR", "outputs/r2_round2/selection")],
                        cwd=str(paths.MODEL_ROOT)).returncode
    if rc != 0:
        raise SystemExit("preflight receipt rejected before full transform build")
    master = cfg_mod.load_master(args.config)
    data = data_mod.R2Data(args.processed_root, verify_release=True)
    data.verify_stats_against_splits()
    tr_ds = data.train().dataset
    ids = list(range(len(tr_ds)))
    if len(ids) != 4655 or paths.sha256_ids([tr_ds.sample_ids[i] for i in ids]) != paths.EXPECTED["train_sample_list_sha256"]:
        raise RuntimeError("formal train IDs mismatch")
    cache = Path(args.out_root) / "cache/pod_transform"
    tr = pod_mod.PodTransform.fit(data, ids, cache, max_rank=64, load_rank=48,
                                  design_rank=12, svd_cfg=master["pod"]["randomized_svd"],
                                  smoke=False)
    print({"status": "READY", "transform_key": tr.key,
           "actual_rank": {t: tr.actual_rank(t) for t in ("disp", "force")}})
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
