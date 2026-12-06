#!/usr/bin/env python
"""Integrity-gated packaging of confirmation evaluation results.

Checks the frozen 18 identities from the whitelist/contract (not merely a
directory count), mode, contract, sample count, artifact SHA list and file
content before creating a tar.  The archive carries a PACKAGE_MANIFEST.json
that explicitly marks drill vs confirmation packages.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np

REQ = ("status.json", "run_manifest.json", "predictions.npz", "errors.csv",
       "metrics.json", "cost.json", "drill_check.json", "artifacts_sha256.json")
ARTIFACTS = ("run_manifest.json", "predictions.npz", "errors.csv",
             "metrics.json", "cost.json", "drill_check.json")
EXPECTED = {(s, m, str(seed)) for s in ("split1", "split2_rotated")
            for m in ("hgt_global", "hgt_ctx_entity", "v3_load_region")
            for seed in ("20261117", "20261118", "20261119")}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def jload(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def contract_map(contract):
    out = {}
    for x in contract["checkpoints"]:
        key = (x["split"], x["model"], str(x["seed"]))
        if key in out:
            raise SystemExit(f'duplicate contract checkpoint {key}')
        out[key] = x["sha256"]
    if set(out) != EXPECTED:
        raise SystemExit('contract checkpoint matrix is not the frozen 3x2x3')
    return out


def package_manifest_bytes(pkg):
    return json.dumps(pkg, ensure_ascii=False, indent=2).encode()


def add_bytes(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    ti.mtime = int(time.time())
    tf.addfile(ti, io.BytesIO(data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--archive', type=Path, required=True)
    ap.add_argument('--whitelist', type=Path, required=True)
    ap.add_argument('--contract', type=Path, required=True)
    ap.add_argument('--mode', choices=['confirmation_A', 'drill_dev_val'], required=True)
    ap.add_argument('--expect', type=int, default=18)
    args = ap.parse_args()
    out = args.out.resolve(); arc = args.archive.resolve()
    if not out.is_dir():
        raise SystemExit('missing out dir')
    if arc.exists():
        print('REFUSED existing archive', arc, file=sys.stderr); return 3
    contract = jload(args.contract)
    cmap = contract_map(contract)
    if args.expect != 18 or len(cmap) != 18:
        raise SystemExit(f'frozen identity count {len(cmap)} != 18')
    if sha(args.whitelist) != contract.get("whitelist_sha256"):
        raise SystemExit('whitelist SHA does not match contract')
    rows = jload(args.whitelist)
    row_ids = [(r["split"], r["model"], str(r["seed"])) for r in rows]
    if len(rows) != 18 or len(set(row_ids)) != 18 or set(row_ids) != EXPECTED:
        raise SystemExit('whitelist is not the frozen 18 unique identities')
    for r in rows:
        if r.get("sha256") != cmap[(r["split"], r["model"], str(r["seed"]))]:
            raise SystemExit('whitelist checkpoint SHA != contract mapping')

    dirs = {p.name: p for p in out.iterdir() if p.is_dir()}
    expected_dirs = {f"{s}__{m}__{seed}" for (s, m, seed) in EXPECTED}
    extra = sorted(set(dirs) - expected_dirs)
    missing = sorted(expected_dirs - set(dirs))
    if extra:
        raise SystemExit(f'extra task directories: {extra}')
    if missing:
        raise SystemExit(f'missing task directories: {missing}')
    if len(dirs) != 18:
        raise SystemExit(f'run directory count {len(dirs)} != 18')

    pkg_runs = []
    seen_identity = set()
    for s, m, seed in sorted(EXPECTED):
        key = f"{s}__{m}__{seed}"
        d = dirs[key]
        miss = [f for f in REQ if not (d / f).is_file()]
        if miss:
            raise SystemExit(f'missing {miss} in {d}')
        st = jload(d / 'status.json')
        if st.get('state') != 'COMPLETE':
            raise SystemExit(f'not complete: {d}')
        man = jload(d / 'run_manifest.json')
        if man.get('mode') != args.mode or man.get('data_mode') != args.mode:
            raise SystemExit(f'mode mismatch in {d}')
        if man.get('contract') != contract:
            raise SystemExit(f'contract mismatch in {d}')
        ident = (man.get('split'), man.get('model'), str(man.get('seed')))
        if ident != (s, m, seed) or ident in seen_identity:
            raise SystemExit(f'duplicate/wrong manifest identity in {d}: {ident}')
        seen_identity.add(ident)
        if man.get('checkpoint_sha256') != cmap[ident]:
            raise SystemExit(f'checkpoint SHA mismatch in {d}')
        art = jload(d / 'artifacts_sha256.json')
        if art.get('algorithm') != 'sha256_raw' or set(art.get('files') or {}) != set(ARTIFACTS):
            raise SystemExit(f'bad artifact SHA list in {d}')
        for f, expected_sha in art['files'].items():
            if sha(d / f) != expected_sha:
                raise SystemExit(f'corrupt artifact {d / f}')
        cost = jload(d / 'cost.json')
        metrics = jload(d / 'metrics.json')
        n = int(cost.get('n_samples', -1))
        if n <= 0 or int(metrics.get('n_samples', -1)) != n or int(st.get('n_samples', -1)) != n:
            raise SystemExit(f'n_samples inconsistent in {d}')
        if args.mode == 'confirmation_A' and n != 576:
            raise SystemExit(f'confirmation run {d} has {n} samples != 576')
        with np.load(d / 'predictions.npz') as z:
            ids = [str(x) for x in z['sample_id']]
            if len(ids) != n or len(set(ids)) != n:
                raise SystemExit(f'prediction sample count/duplicates mismatch in {d}')
            if not (np.isfinite(z['pred_disp']).all() and np.isfinite(z['pred_force']).all()):
                raise SystemExit(f'non-finite predictions in {d}')
            pred_mode = str(np.asarray(z['mode']).reshape(-1)[0])
            if pred_mode != args.mode:
                raise SystemExit(f'prediction mode mismatch in {d}')
            expected_ids_sha = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            if man.get('sample_ids_sha256') != expected_ids_sha:
                raise SystemExit(f'sample ID SHA mismatch in {d}')
        with (d / 'errors.csv').open(newline='', encoding='utf-8') as fh:
            n_err = sum(1 for _ in csv.DictReader(fh))
        if n_err != n * 18:
            raise SystemExit(f'errors.csv rows {n_err} != {n * 18} in {d}')
        pkg_runs.append({"key": key, "n_samples": n,
                         "run_manifest_sha256": sha(d / 'run_manifest.json'),
                         "predictions_sha256": sha(d / 'predictions.npz')})

    files = sum(1 for p in out.rglob('*') if p.is_file())
    pkg = {"kind": args.mode, "mode": args.mode,
           "drill": args.mode == 'drill_dev_val',
           "contract_sha256": sha(args.contract),
           "whitelist_sha256": sha(args.whitelist),
           "created_utc": time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
           "runs": pkg_runs}
    marker = package_manifest_bytes(pkg)
    arc.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + arc.name + '.tmp.', dir=str(arc.parent)); os.close(fd)
    tmp = Path(tmp)
    try:
        with tarfile.open(tmp, 'w:gz') as tf:
            for p in sorted(out.rglob('*')):
                tf.add(p, arcname=str(p.relative_to(out)), recursive=False)
            add_bytes(tf, 'PACKAGE_MANIFEST.json', marker)
        subprocess.run(['gzip', '-t', str(tmp)], check=True)
        with tarfile.open(tmp, 'r:gz') as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            names = {m.name for m in members}
        if len(members) != files + 1 or 'PACKAGE_MANIFEST.json' not in names:
            raise RuntimeError(f'tar files {len(members)} != {files + 1}')
        h = sha(tmp)
        os.replace(tmp, arc)
        print(json.dumps({'archive': str(arc), 'bytes': arc.stat().st_size,
                          'sha256': h, 'files': files + 1, 'runs': len(pkg_runs),
                          'mode': args.mode, 'drill': pkg['drill'],
                          'complete': True}, indent=2))
        return 0
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


if __name__ == '__main__':
    raise SystemExit(main())
