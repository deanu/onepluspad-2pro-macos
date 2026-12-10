# Building the native (Route 3) Metal bundle

Phase 0.4 of `docs/NATIVE-METAL-ROADMAP.md`. This builds `NMAdrenoMetal.bundle`
from the vendored, pinned NativeMetal snapshot — not from `/tmp` and not from a
public upstream that has no A830 support.

## Where it runs

The full build needs Apple tooling and runs on a **macOS runner** (`macos-26`,
Xcode with the macOS 27 SDK). Target: `arm64e-apple-macos27.0`, minos 27.0,
matching the device's macOS 27.3. It produces a bundle that is installed into
an **independent directory**, never over `/System/Library/Extensions/NativeAdrenoMetal.bundle`.

Local hosts can run `preflight.py` (no Xcode needed) to verify that every pinned
input is present and unmodified:

```sh
python3 tools/native-bundle/preflight.py
```

## Pinned inputs

| Input | Pin / check |
|---|---|
| NativeMetal userland | `third_party/nativemetal/` snapshot, 227 files, `SHA256SUMS` (source HEAD `5de5cba7…`, tree `f657970c…`) |
| Mesa compiler libraries | arm64e archive at the commit in `PINS` below; verified by tree id after checkout |
| PAC rewriter | `UniXNU/UniXNU` `scripts/rust-pac-rewrite.py` at the commit in `PINS` |
| A830 golden reference | `references/iceland-route3/a8xx-host-tests.txt` |
| nmm5 test client | `references/iceland-route3/clients/nmm5.m` (MIT) |

`PINS` values are kept in `build-native-bundle.sh`. Updating a pin is a separate,
reviewable change — the script refuses to build with an unpinned input.

## Build stages (mirrors iceland `nm.yml`, minus its patch-application phase)

1. **Verify inputs** — snapshot hashes, provenance tokens, mesa tree id, PAC script hash.
2. **Mesa static compiler libraries** — `libnir.a`, `libfreedreno_ir3.a`, etc. for arm64e; cached by tree id + options + Xcode.
3. **Rust FFI staticlib** — `cargo build -Z build-std` for `arm64e-apple-macos27.0`, producing `libnative_metal_v2_ffi.a`.
4. **C++ objects** — pm4 A7XX + **A830** instances, compiler shim, air-to-nir. Compiled with the pinned generated Mesa register headers from the snapshot.
5. **Link** — `clang++ -bundle -Wl,-undefined,error -Wl,-dead_strip -Wl,-map,link.map`, frameworks IOGPU / Metal / IOSurface / IOKit / Foundation.
6. **PAC rewrite** — `rust-pac-rewrite.py`, then **assert `0 x30 left`** (a dense jump table would leave indirect branches that the trampoline clobbers; see iceland patch 0069).
7. **Hygiene gates** — `lipo -archs` == `arm64e`; `vtool -show-build` minos 27.0; no Vulkan/Turnip/LLVM libs or symbols (`vk*`, `tu_*`, LLVM); `codesign --verify --strict` after ad-hoc signing with 4 KiB pages.
8. **Record** — `build-tag.txt` (sha256-12 over pins + script), `sha256.txt`, `link.map`, `nm-all.txt`, and the hygiene logs, all written next to the bundle.

The Mesa library build is the slowest step and is cached; the cache key includes
the Mesa tree id, the patch/options set and the Xcode version, following the
same rule as iceland's `nm.yml`.

## Important: the build does not flip `pm4_backend_ready`

The vendored snapshot intentionally keeps `ADRENO830_PROFILE.pm4_backend_ready =
false`. Stage 2 of the roadmap owns that decision, in the source tree that is
snapshotted here — **never by editing files under `third_party/`**. A common
workflow is: make the stage 1/2 changes in `NativeMetal-a8xx`, then cut a new
snapshot with a fresh provenance record, then run this script.

## Installing and testing

Install to an independent location (e.g. `/Library/GPUBundles/NMAdrenoMetal.bundle`
only when the backend switch is enabled) and keep the shipped plugin in place.
Use the `agx-nmv2=<process>` boot argument so only the test client sees the new
plugin. See `docs/NATIVE-METAL-ROADMAP.md` §1.4 and the nmm5 header comment in
`references/iceland-route3/clients/nmm5.m`.

## Status

This script and preflight are the scaffolding for phase 0.4. The first full
build is expected to happen on a macOS runner once phase 1 (kernel ABI) and
stage 2 (`pm4_backend_ready`) are in place; the preflight runs on every host.
