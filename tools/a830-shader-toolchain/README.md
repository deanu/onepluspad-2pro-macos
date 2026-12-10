# A830 (gen8, 0x44050001) Shader Compiler Toolchain

Status (2026-12-10): **toolchain built and verified; final IR3 emission blocked on a
`.metallib` input containing real shader entry points** (no `metal` compiler available
on host / container / device).

## What works

- Linux (ELF) Mesa compiler libraries built from `erhai-output/turnip/mesa` (the pinned
  `85fda3b36405`-era tree, mesa 27.0.0-devel) with A830 dev_info + ir3 backend:
  `libfreedreno_ir3.a`, `libir3encode.a`, `libir3decode.a`, `libfreedreno_common.a`,
  `libnir.a`, `libvtn.a`, `libisaspec.a`, `libcompiler.a`, `libmesa_util*.a`, `libblake3.a`.
- `glslang` (GLSL -> SPIR-V) obtained without root via `apt-get download glslang-tools`.
- `compiler-shim-a830`: A830-patched `nm_compiler_create` (accepts 0x44050000/1, no
  gen==7 check) — builds and links; `nm_air_compiler_create(A830)` + Mesa backend verified
  (`mesa=1`).
- `air-to-nir-a830`: the AIR->NIR->IR3 compiler with 2 local-only compatibility patches
  (A840 `imm_consts_via_preamble` field absent from pinned Mesa headers; A830 does not use
  it). Builds and links into `compile_any_a830` / `test_air_a830`.

## Build prerequisites (no sudo)

```bash
pip3 install meson ninja mako packaging pyyaml
# tools via apt-get download + dpkg-deb -x (no install):
apt-get download glslang-tools libdrm-dev libdrm2 bison flex libfl-dev m4 zlib1g-dev
# extract under /tmp/{glslang-bin,libdrm,parser-tools,zlib-dev}; patch libdrm*.pc prefix
```

Configure + build Mesa (Linux host):

```bash
export PATH="/tmp/glslang-bin/root/usr/bin:/tmp/parser-tools/usr/bin:$PATH"
export BISON_PKGDATADIR=/tmp/parser-tools/usr/share/bison
export PKG_CONFIG_PATH=/tmp/libdrm/root/usr/lib/x86_64-linux-gnu/pkgconfig
meson setup /tmp/mesa-linux-build erhai-output/turnip/mesa \
  -Dbuildtype=release -Db_ndebug=true -Dgallium-drivers= -Dvulkan-drivers=freedreno \
  -Dtools= -Dllvm=disabled -Dplatforms=
ninja -C /tmp/mesa-linux-build \
  src/freedreno/ir3/libfreedreno_ir3.a src/freedreno/isa/libir3encode.a \
  src/freedreno/isa/libir3decode.a src/freedreno/common/libfreedreno_common.a \
  src/compiler/nir/libnir.a src/compiler/spirv/libvtn.a \
  src/compiler/isaspec/libisaspec.a src/compiler/libcompiler.a \
  src/util/libmesa_util.a src/c11/impl/libmesa_util_c11.a \
  src/util/libmesa_util_simd.a src/util/blake3/libblake3.a
```

Build the A830 tools:

```bash
bash compiler-shim-a830/build_linux.sh     # -> /tmp/a830shader/spirv2ir3_a830
bash air-to-nir-a830/build_linux.sh        # -> /tmp/a830shader/test_air_a830_linux
# compile_any_a830 built via the command recorded in memory/notes
```

## The remaining blocker

Real IR3 codegen requires a `.metallib` containing vertex/fragment/compute **entry
functions** (e.g. the iceland suite functions `a830_compute_fp16_fma`,
`a830_vertex_lit`, ...). Neither host, container (`gunyahvm-macos-kit-build`), nor
device has a working Apple `metal` compiler:
- host: no `metal`/`xcrun`;
- container: only clang/ld64.lld (and ld64.lld cannot link the arm64e ptrauth Mesa libs);
- device: `xcrun` present but `xcode-select` has no active developer dir, no `metal` binary.

SDK `.metallib` files (`CoreImage.framework/.../CoreImage.metallib`, 47 KB) contain only
`!air.visible`/helper functions (no entry metadata), so `nm_air_compile` rejects them
(`AIR entry metadata not found`).

## Options to finish IR3 emission

1. Obtain the iceland `a830_suite.metallib` (the one used by `test_air_a830.cpp`) from
   the asset owner / golden-capture archive, drop it in, run `test_air_a830_linux`.
2. Add a real `metal` toolchain (Xcode Command Line Tools with `metal`) to any build
   host, compile the iceland `shaders/*.metal` into a suite `.metallib`.
3. Extend `compiler-shim-a830` with turnip-style `lower_vulkan_resource_index` /
   `lower_load_vulkan_descriptor` (descriptor-set-layout aware) so plain GLSL->SPIR-V
   works without AIR/metallib. Higher effort; needs descriptor layout plumbing.
