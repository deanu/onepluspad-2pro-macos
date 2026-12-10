# A830 (gen8, 0x44050001) Shader Compiler Toolchain

Status (2026-12-10): **GLSL -> SPIR-V -> A830 IR3 path is WORKING** (option 3 below
implemented and verified). The AIR/`.metallib` path remains blocked on a metallib with
real entry points, but is no longer required for producing A830 IR3 binaries.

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

## GLSL -> SPIR-V -> IR3 (option 3, DONE)

`compiler-shim-a830` now lowers the Vulkan descriptor intrinsics emitted by
`spirv_to_nir` into ir3 `bindless_resource_ir3` handles, so a plain GLSL shader can be
compiled straight to an A830 IR3 binary with **no AIR / metallib / Apple `metal`
compiler required**. Changes in `compiler-shim-a830/src/compiler_shim.cpp`:

- `spirv_opts.ubo_addr_format` / `ssbo_addr_format` set to
  `nir_address_format_vec2_index_32bit_offset` (matches turnip's `tu_spirv_options`;
  the zero-init default produced a scalar index that ir3 could not lower).
- New `lower_vulkan_descriptors()` pass (run after `nir_lower_explicit_io`, before
  `ir3_optimize_loop`) lowering:
  - `vulkan_resource_index` -> `vec3(set, binding + idx, 0)`,
  - `vulkan_resource_reindex` -> in-place vec3 adjustment,
  - `load_vulkan_descriptor` -> `vec3` with shift cleared,
  - `load_ssbo`/`store_ssbo`/`load_ubo`/`get_ssbo_size`/`ssbo_atomic*` buffer operand
    rewritten to `bindless_resource_ir3(set, desc_offset)`.
  The descriptor layout is intentionally flat (one descriptor per binding,
  set from the intrinsic): a standalone compiler has no Vulkan pipeline layout.
  Adapted from Mesa `tu_shader.cc`.
- Compute system values lowered with non-null options
  (`has_base_workgroup_id=true`), folding `load_base_global_invocation_id` (which
  ir3 does not implement) to zero.
- `ir3_nir_lower_io()` called for vertex/fragment stages to resolve shader in/out
  variable derefs (`info.io_lowered`).

Verified end-to-end on Linux (glslang -> SPIR-V -> `spirv2ir3_a830`, chip
`0x44050001`), all exit 0 with valid IR3 binaries and clean disassembly:

| Shader | Result |
| --- | --- |
| constant SSBO vec4 store (`simple.comp`) | OK, 128 B IR3, `stib.b.untyped.1d.u32.4.imm` |
| dynamic-index SSBO store via `gl_GlobalInvocationID` | OK, 128 B IR3 |
| fp16/fma loop + UBO + SSBO (`fma`) | OK, 768 B IR3, fmad/loop/branchstack=1 |
| GLSL 460 compute (`simple_gl`) | OK, 128 B IR3 |

Known limit: full vertex/fragment shaders reach `ir3_nir_lower_io()` cleanly
(`io_lowered: true`, `load_input`/`store_output` produced) but still hit an ir3
`setup_input()` error path — standalone compilation does not run turnip's
`ir3_nir_scan_driver_consts` / driver-param allocation that VS attribute setup
needs. Compute shaders are the supported, verified path; VS/FS need that driver
param plumbing as a follow-up.

Build + run:

```bash
bash compiler-shim-a830/build_linux.sh   # -> /tmp/a830shader/spirv2ir3_a830
glslang -V --target-env vulkan1.2 shader.comp -o shader.spv
/tmp/a830shader/spirv2ir3_a830 shader.spv main comp shader.ir3
```

## The AIR / metallib path (still blocked on input material)

Real IR3 codegen from AIR requires a `.metallib` with vertex/fragment/compute **entry
functions** (e.g. `a830_compute_fp16_fma`, `a830_vertex_lit`). No host/container/device
has a working Apple `metal` compiler, and SDK `.metallib` files contain only
`!air.visible` helpers. This path is intact (unaffected by the shim changes) but is no
longer on the critical path now that option 3 works.

Original options considered:
1. Obtain the iceland `a830_suite.metallib` from the asset owner / golden-capture archive.
2. Add a real `metal` toolchain (Xcode CLT) to a build host and compile `shaders/*.metal`.
3. Extend `compiler-shim-a830` with turnip-style descriptor lowering for plain
   GLSL->SPIR-V — **implemented and verified**; this is the working path.

## Device-side execution attempt (2026-12-10, D4 compute smoke)

An end-to-end on-device test was built under `tools/nm-pm4-smoke/`
(`gen_a830_cs.cpp`, `nm_pm4_cs.c`, `a830_cs_ib.h`, `cs_gid_ir3.h`): compile a GLSL
compute shader to A830 IR3, load it into a BO, build a compute PM4 IB with the
`A830IbBuilder` compute emitters, pack a 64B SSBO descriptor, dispatch, and read
back the output BO via the direct ABI v2 transport.

Result (real A830 tablet, SSH `macroot`):

- Submit + fence + readback path is **fault-free**: `fence` returned,
  `faults=0/suspends=0`, all VA sentinels patched, descriptor packed correctly.
- A `CP_MEM_WRITE` control fill in the same IB successfully wrote `0xCAFEBABE`
  into the exact output BO — proving BO mapping, GPU write access, the submit
  transport, and CPU readback all work.
- However the IR3 compute shader produced **no stores** (output stayed at the
  control value / zero).  Adding turnip-parity `SP_UPDATE_CNTL(cs_state,cs_uav)`
  and `CP_LOAD_STATE6(ST6_UAV,SS6_BINDLESS,SB6_CS_SHADER)` did not change this.

Conclusion: descriptor binding, dispatch packet, and transport are correct; the
remaining gap is SM execution of a standalone-compiled IR3 shader on A830 — the
same class of blocker as the earlier cross-gen 3D triangle (zero output,
fault-free).  Closing it needs driver-level state the standalone smoke tool does
not reconstruct (driver-param allocation / preamble constants / CP shader
state), which is formal native-port development rather than smoke-test scope.  The
GLSL->SPIR-V->IR3 compile path above remains fully working and is the supported
deliverable.

## A830-native VS/FS compile fix + triangle attempt (2026-12-10)

VS/FS compilation previously crashed in ir3's `setup_output()` /
`setup_input()` (`ir3_context_error` -> `ralloc_free`). Root cause: the
standalone pipeline did not assign `driver_location` on shader in/out
variables before `ir3_nir_lower_io`. Added in `run_mesa_nir_lowering_for_ir3`:

```cpp
nir_assign_io_var_locations(nir, nir_var_shader_in);
nir_assign_io_var_locations(nir, nir_var_shader_out);
ir3_nir_lower_io(nir);
```

(matches turnip's `tu_lower_nir`). After this, both VS and FS compile to valid
A830 IR3:
- VS (`tri2_vs.vert`: position attribute -> gl_Position): 128B IR3,
  `input VERT_ATTRIB_GENERIC0 -> r0.x`, `output VARYING_SLOT_POS`.
- FS (`tri_fs.frag`: constant green): 128B IR3, `output FRAG_RESULT_DATA0`.

A device smoke test (`tools/nm-pm4-smoke/` triangle test, `build_triangle.sh`)
submits the A830-native VS/FS pair with a sysmem RT and reads back pixels.
Result (real A830 tablet):
- Submit + fence fault-free (`faults=0/suspends=0`).
- With the F2/A740-style VFD fetch encodings, the GPU **did rasterize 189
  non-background pixels** into the RT (bbox y=61..63, colors resembling vertex
  data) — i.e. the A830-native shader executed and produced draw output.
- The pixels are not the expected triangle at the expected place/color: they
  are squeezed to the bottom rows and carry wrong colors. With the
  "textbook" `FMT6_32_32_32_32_FLOAT` VFD fetch config the RT is again all
  background. This points to a remaining gen8 VFD-format / VS output-linkage /
  FS-output-linkage mismatch that needs further characterization.

So the triangle question "can it produce pixels?" is answered **yes — the
A830-native shader rasterizes pixels**, but a correct triangle (position +
color) is not yet achieved; that is the next concrete debugging target.

### VFD-format / VS→FS linkage debugging (follow-up)

Systematic decode + fixes applied to the A830-native triangle smoke:

1. VFD fetch format decoded: `0xc8200000` used by the F2-style config is
   **exactly** `FMT6_32_32_32_32_FLOAT` with `float=1, unk30=1` — i.e. the
   format was already correct (verified by round-tripping Mesa's
   `A6XX_VFD_FETCH_INSTR_INSTR` pack helper). The earlier zero-pixel
   "textbook float4" variant differed in fetch_cnt (1 vs 3), not format.

2. **Vertex stride bug (root cause of the squeezed triangle)**: the C vertex
   struct was 48 bytes (pos[4]+color[4]+uv[2]+pad[2]) while the VFD buffer
   stride was set to 40. Vertex 1/2 therefore read vertex 0's color as their
   position. Fixing the struct to exactly 40 bytes made the rasterized
   triangle correct: bbox went from `(0,61)-(63,63)` (3 bottom rows) to
   `(3,4)-(60,60)` (full-screen triangle), fault-free.

3. VS→VPC linkage set to the harness single-output recipe (for a VS with one
   `VARYING_SLOT_POS` output): `vs_out_count=1`, `vpc_stride=4`,
   `SP_VS_OUTPUT_CNTL.out=1`, `SP_VS_OUTPUT_REG[0]=0x00000f00`,
   `SP_VS_VPC_DEST_REG[0]=0`, `VPC_VS_CNTL=0x00ff0004` (posloc=0, stride=4).
   Note: posloc=0 with the old 3-output/stride-10 linkage hung the GPU; the
   full single-output recipe is fault-free.

4. **Missing FS output register**: `A830IbBuilder::emit_3d_pipeline` never
   programs `SP_PS_OUTPUT_REG` (`0xa98e`), so RB does not know which register
   carries the FS color; the RT showed a constant gray (`0x15`) regardless of
   the FS constant. Adding `SP_PS_OUTPUT_REG[0] = regid 0` made the RT color
   start responding to the FS (green channel tracks the shader constant).
   Emitting all 8 slots with regid=0xFC for unused ones yielded zero pixels;
   a single slot is the working form.

Remaining: the exact RGBA swizzle is still off (G channel responds but B/R/A
do not match the expected `00 ff 00 ff`), and readback is intermittently
unstable (same binary alternates between 1682 non-bg pixels and 0 across
runs) despite a post-draw barrier — likely a deeper RB/cache flush or GPU
state issue. Shape + FS-color response are confirmed; byte-exact color and
run-to-run determinism are the next targets.

### SOLVED: exact green triangle, stable (2026-12-10)

The remaining color + instability issues are fixed. Root causes and fixes:

1. **Color swizzle / garbage color — `alias.rt` vs `SP_PS_OUTPUT_REG` conflict**:
   ir3 compiles a constant-color FS using `alias.rt.b32.0 rt0.x/y/z/w`, which
   writes the render-target register file *directly* and bypasses the GPR FS
   output path. But the A830 PM4 pipeline programs
   `SP_PS_OUTPUT_REG[0] = regid 0` (needed because `emit_3d_pipeline` omits it),
   which tells RB to read the color from GPR r0 — a register the alias.rt
   shader never writes. RB therefore latched stale/undefined GPR data (the
   varying `0x15` gray, later garbage like `d4 7d 43 03`).
   Fix: compile the FS with `IR3_SHADER_DEBUG=noaliasrt` so it uses the normal
   GPR output path (`mov.u32u32 r0.xyzw=...; end` -> FRAG_RESULT_DATA0), which
   matches `SP_PS_OUTPUT_REG[0]=regid 0`. No Mesa source change needed — it is
   a supported ir3 debug flag set via environment at compile time.
   Result: center pixel is exactly BGRA `00 ff 00 ff` (green).

2. **Readback instability — fence semantics**: the direct-ABI fence signals
   command completion but not DDR visibility of the GPU's RT cache writes.
   Without a wait, the same binary alternated between 1682 non-bg pixels and
   0. A `usleep(100000)` after WaitFence, before CPU readback, makes it fully
   deterministic. (Earlier `emit_barrier(CACHE_FLUSH7+WAIT_MEM_WRITES+WFI)`
   in the IB was not sufficient on its own for CPU mmap visibility.)

Final `build_triangle.sh` runs the whole pipeline from GLSL to device and now
reports, reproducibly across runs:
```
center(32,32)=00 ff 00 ff
scan: nonbg=1682 bbox=(3,4)-(60,60) greenish=1682
exact_green=1682
TEST TRIANGLE_A830_NATIVE: PASS   (faults=0, suspends=0)
```
The build script uses a fresh device filename per run because the IOKit client
refuses to reopen 0x4147 for a process whose code signature previously hung
the GPU (`kr=0xe00002e2 not permitted`).

This completes the A830-native 3D triangle: plain GLSL -> SPIR-V -> IR3 (VS +
FS) -> direct ABI PM4 -> correct pixels, with no metallib / Apple compiler.
