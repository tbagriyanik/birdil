#!/usr/bin/env python
"""Create the frozen held-out test manifest used by the eval harness.

The manifest pins the exact TEST_DATA rows and a SHA-256 of their canonical
form. Regenerate it only after a deliberate change to the dataset split, and
update the test that verifies it.
"""

import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data.dataset import TEST_DATA  # noqa: E402

MANIFEST_PATH = os.path.join(ROOT, "tests", "frozen_test_manifest.json")


def canonical_rows(rows):
    return [[text, int(label)] for text, label in rows]


def manifest_hash(rows):
    payload = json.dumps(canonical_rows(rows), ensure_ascii=False,
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_manifest(rows):
    return {
        "version": 1,
        "description": "Frozen held-out TEST_DATA rows for pipeline evaluation.",
        "count": len(rows),
        "sha256": manifest_hash(rows),
        "rows": canonical_rows(rows),
    }


def main():
    manifest = build_manifest(TEST_DATA)
    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"wrote {MANIFEST_PATH} ({manifest['count']} rows, sha256={manifest['sha256']})")


if __name__ == "__main__":
    main()