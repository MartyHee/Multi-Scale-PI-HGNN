#!/usr/bin/env python
"""Read-only SHA check for the 18 frozen confirmation checkpoints.

No torch import, no model load, no forward, no labels. Reads the whitelist JSON
and hashes the listed files. Separate from response-value QC.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

def sha(p: Path) -> str:
    h = hashlib.sha256()
    with Path(p).open('rb') as fh:
        for b in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--whitelist', type=Path, default=Path(__file__).with_name('checkpoint_whitelist_server.json'))
    ap.add_argument('--contract', type=Path, default=Path(__file__).with_name('confirmation_eval_contract.json'))
    ap.add_argument('--allow-missing', action='store_true')
    args = ap.parse_args()
    rows = json.loads(Path(args.whitelist).read_text(encoding='utf-8'))
    contract = json.loads(Path(args.contract).read_text(encoding='utf-8'))
    if sha(args.whitelist) != contract['whitelist_sha256']:
        raise SystemExit('whitelist SHA does not match contract')
    cmap = {(x['split'], x['model'], str(x['seed'])): x['sha256']
            for x in contract['checkpoints']}
    if len(cmap) != 18 or len(rows) != 18:
        raise SystemExit(f'not 18 unique rows/contract entries: {len(rows)}/{len(cmap)}')
    seen = set()
    for r in rows:
        key = (r['split'], r['model'], str(r['seed']))
        if key in seen or cmap.get(key) != r['sha256']:
            raise SystemExit(f'whitelist row/contract mismatch: {key}')
        seen.add(key)
    if seen != set(cmap):
        raise SystemExit('whitelist matrix != contract matrix')
    bad = []; missing = []
    for r in rows:
        p = Path(r['server_path'])
        if not p.is_file():
            missing.append(str(p)); continue
        h = sha(p)
        if h != r['sha256']:
            bad.append({'path': str(p), 'expected': r['sha256'], 'actual': h})
    out = {'n': len(rows), 'ok': len(rows) - len(bad) - len(missing),
           'missing': missing, 'bad': bad,
           'note': 'read-only SHA check; no model load/forward/labels'}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if missing and not args.allow_missing:
        return 2
    return 0 if not bad and not missing else 1

if __name__ == '__main__':
    raise SystemExit(main())
