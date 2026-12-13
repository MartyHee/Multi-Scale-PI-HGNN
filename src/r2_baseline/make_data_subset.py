"""Build the single manual-upload train/val data subset archive."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import tarfile
import time
from pathlib import Path

from . import paths


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="remote_jobs/r2_baseline/sync_manifest.json")
    ap.add_argument("--out", default="remote_jobs/r2_baseline/packages/r2_t3_trainval_20261213.tar.gz")
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args(argv)
    man = paths.read_json(Path(args.manifest))
    root = paths.MODEL_ROOT
    out = Path(args.out)
    if out.exists() and not args.replace:
        raise SystemExit(f"archive exists; refusing to overwrite: {out}")
    subset = {
        "schema": "r2-server-sync-manifest-v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_root": man["target_root"],
        "data_identity": man["data_identity"],
        "manual_data_subset": man["manual_data_subset"],
        "frozen_artifacts": man.get("frozen_artifacts", []),
        "note": "train + three validation slices only; no benchmark/confirmation/blocked; no T1/T2/raw",
    }
    payload = json.dumps(subset, ensure_ascii=False, indent=2).encode("utf-8")
    sums = "\n".join(f'{f["sha256"]}  {f["source"]}'
                     for f in man["manual_data_subset"]["files"]) + "\n"
    tmp = out.with_name(out.name + ".tmp")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp, "w:gz") as tf:
        for name, data in (("SUBSET_MANIFEST.json", payload),
                           ("SUBSET_SHA256SUMS.txt", sums.encode("utf-8"))):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = int(time.time())
            tf.addfile(info, io.BytesIO(data))
        for item in man["manual_data_subset"]["files"]:
            src = root / item["source"]
            if not src.is_file() or _sha(src) != item["sha256"]:
                raise SystemExit(f"source missing/changed: {src}")
            tf.add(src, arcname=item["target"], recursive=False)
    # Internal verification before publish.
    with tarfile.open(tmp, "r:gz") as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
        expected = {f["target"]: f for f in man["manual_data_subset"]["files"]}
        if len(names) != len(expected) + 2:
            raise SystemExit(f"member count {len(names)} != {len(expected) + 2}")
        for name, item in expected.items():
            fh = tf.extractfile(name)
            h = hashlib.sha256()
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
            if h.hexdigest() != item["sha256"]:
                raise SystemExit(f"internal hash mismatch: {name}")
    os.replace(tmp, out)
    result = {
        "schema": "r2-upload-package-v1",
        "absolute_path": str(out.resolve()),
        "bytes": out.stat().st_size,
        "gib": round(out.stat().st_size / 1024 ** 3, 3),
        "sha256": _sha(out),
        "n_data_files": len(man["manual_data_subset"]["files"]),
        "n_archive_members": len(man["manual_data_subset"]["files"]) + 2,
        "server_target": "/home/miniconda/Bishe/Multi-Scale-PI-HGNN",
        "extract": f"tar -xzf {out.name} -C /home/miniconda/Bishe/Multi-Scale-PI-HGNN",
        "verify": ("python -m src.r2_baseline.verify_sync --manifest "
                   "SUBSET_MANIFEST.json --target-root /home/miniconda/Bishe/Multi-Scale-PI-HGNN "
                   "--data-only"),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    paths.write_json_atomic(out.with_suffix(out.suffix + ".json"), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
