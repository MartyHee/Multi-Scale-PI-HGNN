"""Verify a result archive without extracting files."""
from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from typing import Any


def _sha_member(tf, name):
    fh = tf.extractfile(name)
    h = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
        size += len(chunk)
    return h.hexdigest(), size


def verify(path: Path, expected: dict | None = None) -> dict:
    path = Path(path)
    with tarfile.open(path, "r:gz") as tf:
        names = [m.name for m in tf.getmembers() if m.isfile()]
        if "PACKAGE_MANIFEST.json" not in names:
            return {"status": "FAIL", "reason": "PACKAGE_MANIFEST.json missing"}
        man = json.loads(tf.extractfile("PACKAGE_MANIFEST.json").read().decode("utf-8"))
        problems = []
        if man.get("schema") != "r2-results-package-v1":
            problems.append("manifest schema")
        if expected is not None:
            if expected.get("mode") != man.get("mode"):
                problems.append("mode mismatch against external expectation")
            if sorted(expected.get("expected_tasks", [])) != sorted(man.get("expected_tasks", [])):
                problems.append("expected task set mismatch against external expectation")
            if expected.get("mode") != "diagnostic" and not man.get("complete"):
                problems.append("package is not a complete batch")
        if man.get("mode") != "diagnostic" and not man.get("complete"):
            problems.append("complete package marked incomplete")
        expected_files = {x["path"]: x for x in man.get("files", [])}
        if man.get("n_files") != len(expected_files):
            problems.append("n_files mismatch")
        for name in names:
            if name == "PACKAGE_MANIFEST.json":
                continue
            if name not in expected_files:
                problems.append(f"unexpected member {name}")
                continue
            digest, size = _sha_member(tf, name)
            if digest != expected_files[name]["sha256"] or size != expected_files[name]["bytes"]:
                problems.append(f"hash/size mismatch {name}")
        missing = sorted(set(expected_files) - set(names))
        if missing:
            problems.append(f"missing members {missing[:5]}")
        runs = man.get("runs", [])
        ids = [r.get("task_id") for r in runs]
        if len(ids) != len(set(ids)):
            problems.append("duplicate task identity in manifest")
        if man.get("mode") != "diagnostic":
            if set(ids) != set(man.get("expected_tasks", [])):
                problems.append("manifest runs do not match expected tasks")
            if any(r.get("status") != "COMPLETE" for r in runs):
                problems.append("non-COMPLETE run in complete package")
            if any(not r.get("checkpoint_sha256") for r in runs):
                problems.append("missing checkpoint record")
        return {"status": "PASS" if not problems else "FAIL",
                "n_files": len(expected_files), "problems": problems,
                "manifest": man}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--expected", default=None,
                    help="JSON with mode and expected_tasks for external batch checking")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8")) \
        if args.expected else None
    result = verify(Path(args.tar), expected)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    print(json.dumps({"status": result["status"], "n_files": result.get("n_files"),
                      "problems": result.get("problems", [])[:5]}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
