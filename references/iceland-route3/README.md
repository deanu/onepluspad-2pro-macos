# Iceland Route 3 — reference material

Reference material from `mzakamin-hub/iceland-gpu-userland`, branch `nm-a840-up12`,
GitHub Actions run **48461691516** (`nm-a840-bundle`, 2026-12-10 03:05 UTC,
build tag `543ac1eaadd9`). Kept for the A830 NativeMetal (Route 3) bring-up on
this device. **Nothing here is built into the shipped product and no binary is
vendored** — the sources and logs are read-only references.

## Provenance and licence

| Item | Origin | Licence |
|---|---|---|
| `clients/nmm5.m` | `userland/nm-m5/nmm5.m` at `nm-a840-up12` | MIT (`// SPDX-License-Identifier: MIT` in the file) |
| `clients/clients.json` | same Actions artifact (`nm-m5-clients.tar.gz`) | build metadata; source points at MIT files |
| `a8xx-host-tests.txt` | same Actions artifact | CI log, plain text |
| `objc-test-a740.txt`, `objc-test-a840.txt` | same Actions artifact | CI log, plain text |
| `sha256.txt` | same Actions artifact | build metadata |
| `nm-m5-clients.tar.gz` | same Actions artifact | contains ad-hoc-signed arm64e binaries plus their build logs; **not unpacked into the tree** |
| `NMAdrenoMetal` binary | same Actions artifact, sha256 `5b725a98a30eacff8393a5bfcc2c4d0d5e85934299e39f0eba55e90ccb61fc8b` | **not** vendored (different bundle id `org.iceland.NMAdrenoMetal`, A840-oriented; see below) |

Upstream attribution: `mzakamin-hub/iceland-gpu-userland` `NOTICE` and
`LICENSE-BASIS.md` at `nm-a840-up12`. The NativeMetal-derived material there is
MIT, derived from `UniXNU/NativeMetal` (also MIT).

## What each file is for

- **`a8xx-host-tests.txt`** — the useful one. It records the expected PM4 output
  of iceland's `pm4-a830` emitter on A830, e.g.:

  ```
  A830 256x256 1 draw load       gmem=1 sysmem=0 ... first=0 scis=0
  A830 linear 3392x2400 9 draws  mode=1 ... words=1126
  A830 sysmem 256x256            words=977 wait_for_idle=5 one-wait=0 two-wait=1
  PASS: A7XX routing identical; 14 A8XX textures equal the pm4-a830 packer
  ```

  Use these as a golden reference when validating our own `pm4-a830` emitter:
  matching word counts / wait counts / descriptor bytes means our stream is
  byte-identical to a known-good A830 implementation.

- **`clients/nmm5.m`** — the M5 Metal test client (device / buffer / blit /
  compute / queue / optional CAMetalLayer window). It is how iceland verifies a
  Route 3 bundle. Our local `build/nmm5/nmm5` is an older build (115 KiB,
  sha256 `efbacfb2…`); the artifact's is 133 KiB (`3dfbf55c…`). Build from
  source rather than shipping the binary:

  ```sh
  xcrun clang -target arm64e-apple-macos27.0 -isysroot "$SDK_PATH" \
    -std=c11 -O2 -fobjc-arc -Wall -Werror -Wno-deprecated-declarations \
    -framework Foundation -framework Metal -framework QuartzCore \
    -framework AppKit -framework IOSurface -framework CoreGraphics \
    clients/nmm5.m -o nmm5
  ```

  Note the client only gets the native plugin when the kernel is told so:
  nmm5's process name is passed as `agx-nmv2=nmm5`, and `AGXAccelerator` then
  answers `MetalPluginName=NMAdrenoMetal` / `MetalPluginClassName=NMAdrenoMetalDevice`
  to that process alone. Every other process (WindowServer included) keeps the
  current `NativeAdrenoMetal` plugin. This is the mechanism that makes
  side-by-side testing possible without replacing the shipped plugin.

- **`objc-test-*.txt`** — host runtime test results showing what a healthy
  Route 3 stack passes (47 PASS lines in the a840 run).

- **`nm-m5-clients.tar.gz`** — kept as the exact downloaded artifact so the
  build metadata (CDHash, sha256, codesign commands) stays verifiable. Do not
  add its binaries to the tree.

## What is deliberately NOT here

The `NMAdrenoMetal.bundle` binary itself. It is a compiled artifact with a
different bundle identifier (`org.iceland.NMAdrenoMetal`) from the one installed
on the device (`org.droidvm.NativeAdrenoMetal`), it is A840-oriented, and this
device's kernel ABI stops at method 16 while Route 3 needs 17–20. It cannot be
installed as-is. Our own bundle must be built from source after the ABI work.

## Refreshing

`fetch.sh` re-downloads the artifact listing via the public GitHub API and
checks that every recorded sha256 still matches. GitHub requires authentication
to download artifact *contents*; the reference files above are already pinned
here, so a refresh is only needed if the upstream run is regenerated.
