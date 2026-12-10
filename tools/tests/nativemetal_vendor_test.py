#!/usr/bin/env python3
"""Verify the vendored NativeMetal snapshot is complete and unmodified.

Phase 0.3 of docs/NATIVE-METAL-ROADMAP.md. The A830 support lives in local
commits absent from the public upstream, so the snapshot must stay exact.
"""
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party/nativemetal"
PROVENANCE = VENDOR / "PROVENANCE.md"
SUMS = VENDOR / "SHA256SUMS"


def main():
    if not VENDOR.is_dir() or not SUMS.is_file() or not PROVENANCE.is_file():
        print("FAIL  vendored snapshot missing (third_party/nativemetal)")
        return 1

    expected = {}
    for line in SUMS.read_text().splitlines():
        digest, _, path = line.partition("  ")
        expected[path] = digest
    print(f"snapshot entries: {len(expected)}")

    bad = []
    for path, digest in expected.items():
        target = VENDOR / path
        if not target.is_file():
            bad.append(f"missing: {path}")
            continue
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != digest:
            bad.append(f"changed: {path}")
    for path in bad[:10]:
        print("FAIL ", path)
    if bad:
        print(f"FAIL  {len(bad)} entries differ; re-export the snapshot")
        return 1
    print("PASS  all snapshot files match SHA256SUMS")

    text = PROVENANCE.read_text()
    required = [
        "5de5cba7a8d7367870c7fcce4ab95bdfe13bd539",
        "f657970caaee293ed7b8d12e1dc1a29c2889b0d3",
        "e6fc48081f8ccf01c17d11fe4aabb98128549158",
        "SPDX-License-Identifier: MIT",
    ]
    for token in required:
        if token not in text:
            print(f"FAIL  PROVENANCE.md missing {token}")
            return 1
    print("PASS  provenance records source HEAD, tree id, upstream base and licence")

    for path in ("cpp/pm4-a830/src/pm4_a830.cpp",
                 "rust/backend-xnu-adreno/src/abi.rs",
                 "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm",
                 "schema/rust/src/resource.rs"):
        if not (VENDOR / path).is_file():
            print(f"FAIL  expected component missing: {path}")
            return 1
    print("PASS  key Route 3 components present")

    src = (VENDOR / "rust/backend-xnu-adreno/src/chip.rs").read_text()
    if "pm4_backend_ready: false" not in src:
        print("FAIL  A830 profile gate changed in the vendored snapshot")
        return 1
    print("PASS  vendored A830 profile keeps pm4_backend_ready=false (stage 2 work)")

    print("TEST NATIVEMETAL_VENDOR: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
