"""Staged capacity gate for round-2 formal runs (no training, read-only)."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from . import paths

PLAN = paths.MODEL_ROOT.parent / "docs/research_reset_20261209/baseline_round2_prelaunch_fix_20261214/capacity_plan.json"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("S0", "S1", "S2", "S3", "S4", "S5"), required=True)
    ap.add_argument("--root", default=str(paths.MODEL_ROOT))
    ap.add_argument("--resident-bytes", type=int, default=0)
    ap.add_argument("--archive-temp-bytes", type=int, default=0)
    ap.add_argument("--et-c4-model-bytes", type=int, default=0)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    free = shutil.disk_usage(Path(args.root)).free
    reserve = 16 * 1024 ** 3
    upload = 8 * 1024 ** 3
    problems = []
    if args.stage == "S0":
        if free < reserve + upload:
            problems.append("free disk below 16GB checkpoint + 8GB upload reserves")
    elif args.stage == "S1":
        if args.resident_bytes <= 0:
            problems.append("S1 requires measured --resident-bytes")
        elif args.resident_bytes > 200 * 1024 ** 2:
            problems.append("shared transform unexpectedly large")
    elif args.stage == "S2":
        if args.et_c4_model_bytes == 0:
            problems.append("S2 requires measured --et-c4-model-bytes")
        elif args.et_c4_model_bytes > 2.3 * 1024 ** 3:
            problems.append("ET C4 measured model exceeds 2.3GB stop point")
        if free < reserve:
            problems.append("free disk below 16GB checkpoint reserve")
    elif args.stage in ("S3", "S4"):
        limit = 15.0 * 1024 ** 3 if args.stage == "S3" else 15.5 * 1024 ** 3
        if args.resident_bytes <= 0:
            problems.append(f"{args.stage} requires measured --resident-bytes")
        elif args.resident_bytes > limit:
            problems.append(f"resident bytes exceed stage limit {limit/1024**3:.1f}GB")
        if free < reserve:
            problems.append("free disk below 16GB checkpoint reserve")
    elif args.stage == "S5":
        if args.resident_bytes <= 0 or args.archive_temp_bytes <= 0:
            problems.append("S5 requires measured resident and archive-temp bytes")
        if args.resident_bytes > reserve:
            problems.append("resident model/checkpoint exceeds 16GB reserve")
        if args.archive_temp_bytes > upload:
            problems.append("archive temp exceeds 8GB upload/temp reserve")
        if free < args.archive_temp_bytes:
            problems.append("free disk below archive temp estimate")
    rec = {"schema": "r2-round2-capacity-check-v1", "stage": args.stage,
           "root": args.root, "free_bytes": free,
           "resident_bytes": args.resident_bytes,
           "archive_temp_bytes": args.archive_temp_bytes,
           "result": "PASS" if not problems else "STOP", "problems": problems}
    if args.json_out:
        paths.write_json_atomic(Path(args.json_out), rec)
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if not problems else 2


if __name__ == "__main__":
    raise SystemExit(main())
