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
    ap.add_argument('--allow-missing', action='store_true')
    args = ap.parse_args()
    rows = json.loads(Path(args.whitelist).read_text(encoding='utf-8'))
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
