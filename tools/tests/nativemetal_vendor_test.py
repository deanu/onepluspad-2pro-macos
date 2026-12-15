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
        "3a575da53b288105b7d0a343c5b1cd00a9d8b354",
        "c86cd27e365e9ff095fad232933653829ac55c07",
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

    # Stage 2: the device-proven A830 emitter is enabled in this vendored snapshot. The gate is
    # still a single bit, so a future snapshot with it cleared is not a silent regression here.
    src = (VENDOR / "rust/backend-xnu-adreno/src/chip.rs").read_text()
    if "pm4_backend_ready: false" in src:
        print("FAIL  vendored A830 profile gate is closed again")
        return 1
    if "pm4_backend_ready: true" not in src or "A830 live A8XX submission" not in src:
        print("FAIL  A830 profile gate or its invariant is missing")
        return 1
    print("PASS  vendored A830 profile has pm4_backend_ready=true and asserts it")
    ffi = (VENDOR / "rust/native-metal-v2-ffi/src/lib.rs").read_text()
    for token in ("assert_eq!(pm4_route_for_chip(0x4405_0000), Pm4Route::A8xx)",
                  "assert_eq!(pm4_route_for_chip(0x4405_0001), Pm4Route::A8xx)",
                  "assert!(backend_xnu_adreno::chip::ADRENO830_PROFILE.pm4_backend_ready)"):
        if token not in ffi:
            print(f"FAIL  route assertion missing: {token}")
            return 1
    print("PASS  both A830 chip ids route to the A8XX emitter")

    print("TEST NATIVEMETAL_VENDOR: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
