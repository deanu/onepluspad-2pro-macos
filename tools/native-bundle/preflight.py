#!/usr/bin/env python3
"""Preflight for the native (Route 3) Metal bundle build — phase 0.4.

Runs on any host and checks that every pinned input for build-native-bundle.sh
is present and consistent, without needing Xcode or Apple SDK. The full build
runs on a macOS runner (macos-26, Xcode, arm64e-apple-macos27.0) and is invoked
separately; see tools/native-bundle/README.md.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "third_party/nativemetal"
REFS = ROOT / "references/iceland-route3"
OUT = ROOT / "build/native-bundle"


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + (f": {detail}" if detail else ""))
    return ok


def main():
    ok = True

    # 1. Vendored userland snapshot must be exact.
    sums = VENDOR / "SHA256SUMS"
    if sums.is_file():
        bad = 0
        entries = 0
        for line in sums.read_text().splitlines():
            digest, _, rel = line.partition("  ")
            target = VENDOR / rel
            entries += 1
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                bad += 1
        ok &= check("vendored snapshot", bad == 0, f"{entries} files, {bad} bad")
    else:
        ok &= check("vendored snapshot", False, "SHA256SUMS missing")

    # 2. The source commit / tree id must match what the roadmap records.
    prov = (VENDOR / "PROVENANCE.md").read_text() if (VENDOR / "PROVENANCE.md").is_file() else ""
    for token in ("5de5cba7a8d7367870c7fcce4ab95bdfe13bd539",
                  "f657970caaee293ed7b8d12e1dc1a29c2889b0d3",
                  "e6fc48081f8ccf01c17d11fe4aabb98128549158"):
        ok &= check(f"provenance token {token[:12]}", token in prov)

    # 3. Route 3 components needed by the build must exist.
    for path in ("cpp/pm4-a830/src/pm4_a830.cpp",
                 "cpp/air-to-nir/src/ir3_pipeline.cpp",
                 "rust/backend-xnu-adreno/src/chip.rs",
                 "rust/native-metal-v2-ffi/src/lib.rs",
                 "objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm",
                 "Cargo.toml", "Cargo.lock"):
        ok &= check(f"component {path}", (VENDOR / path).is_file())

    # 4. A830 gate state: stage 2 owns this, the snapshot must not have flipped it.
    chip = (VENDOR / "rust/backend-xnu-adreno/src/chip.rs").read_text()
    ok &= check("A830 pm4_backend_ready still false", "pm4_backend_ready: false" in chip)

    # 5. Reference material from the Actions artifact must be pinned here.
    ok &= check("Iceland golden A830 log", (REFS / "a8xx-host-tests.txt").is_file())
    ok &= check("Iceland nmm5 source (MIT)", (REFS / "clients/nmm5.m").is_file())

    # 6. Build script and runner requirements are documented, not silently assumed.
    script = ROOT / "tools/native-bundle/build-native-bundle.sh"
    readme = ROOT / "tools/native-bundle/README.md"
    ok &= check("build script present", script.is_file() and bool(script.stat().st_mode & 0o111))
    ok &= check("runner requirements documented", readme.is_file() and "arm64e-apple-macos27.0" in readme.read_text())

    # 7. The backend switch (phase 0.2) must still be wired before a native build is useful.
    src = (ROOT / "drivers/soc/gpu/PianoA830/board/PianoA830.cpp").read_text()
    ok &= check("backend switch wired", src.count("backendProperty(") >= 4)

    print(f"\nTEST NATIVE_BUNDLE_PREFLIGHT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
