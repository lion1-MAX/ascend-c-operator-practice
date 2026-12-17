#!/usr/bin/env python3
"""Verify byte-for-byte source preservation; not a numerical or NPU test."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
manifest = json.loads((root / "source-manifest.json").read_text(encoding="utf-8"))
expected = {item["path"]: item for item in manifest["files"]}
errors = []
for name, item in expected.items():
    p = root / name
    if not p.is_file():
        errors.append(f"Missing: {name}")
        continue
    b = p.read_bytes()
    if len(b) != item["bytes"] or hashlib.sha256(b).hexdigest() != item["sha256"]:
        errors.append(f"Changed: {name}")
if errors:
    print("\n".join(errors))
    raise SystemExit(1)
print(f"Verified {len(expected)} source files from {len(manifest['archives'])} archives.")
