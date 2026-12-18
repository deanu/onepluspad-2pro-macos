// SPDX-License-Identifier: MIT
// Host-side generator for the A830-native 3D triangle smoke test.
// Uses IR3 VS/FS compiled from GLSL by spirv2ir3_a830 (no metallib / no
// cross-gen assets). The VS reads one vec4 position attribute (location 0)
// and writes gl_Position; the FS outputs a constant green (no varyings).
//
// Shader GLSL:
//   VS: layout(location=0) in vec4 pos; void main(){ gl_Position = pos; }
//       IR3: 128B, instrlen=1, constlen=8, full_regs=1, branchstack=0,
//            input VERT_ATTRIB_GENERIC0 -> r0.x, output VARYING_SLOT_POS.
//   FS: layout(location=0) out vec4 c; void main(){ c=vec4(0,1,0,1); }
//       IR3: 128B, instrlen=1, constlen=0, full_regs=0, branchstack=1,
//            output FRAG_RESULT_DATA0, writes rt0 via alias.
//
// VA sentinels: shader BO lo 0x56000000 hi 0x12000001 (VS @ +0, FS @ +0x100),
//              vertex BO lo 0x57000000 hi 0x12000002,
//              RT BO     lo 0x58000000 hi 0x12000003.
#include "pm4_a830/pm4_a830.hpp"
#include <cstdio>

using namespace nm::pm4_a830;

static void dump(const char *name, const A830IbBuilder &ib)
{
    const auto &w = ib.words();
    std::printf("/* %s: %zu dwords */\n", name, w.size());
    std::printf("static const uint32_t %s[] = {\n", name);
    for (size_t i = 0; i < w.size(); ++i)
        std::printf("    0x%08xu,%s\n", w[i], (i + 1) % 6 == 0 ? "\n" : "");
    std::printf("};\n#define %s_COUNT %zuu\n\n", name, w.size());
    std::fprintf(stderr, "%s dwords=%zu bytes=%zu\n", name, w.size(), w.size() * 4);
}

int main()
{
    const uint64_t shader_va = 0x1200000156000000ULL; // VS base; FS = +0x100
    const uint64_t vtx_va    = 0x1200000257000000ULL;
    const uint64_t rt_va     = 0x1200000358000000ULL;

    A830IbBuilder ib;
    if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 20;
    auto R = [&](uint32_t reg, uint32_t val) -> NmEmitStatus {
        return ib.emit_pkt4(reg, &val, 1u);
    };

    // Blue background clear before the direct render pass.
    A830A2dSurfaceDesc bg{};
    bg.gpu_va = rt_va; bg.width = 64; bg.height = 64; bg.stride_bytes = 256;
    bg.pixel_format = NM_FMT_BGRA8_UNORM; bg.layout = NM_LAYOUT_LINEAR;
    const uint32_t bgclear[4] = {0u, 0u, 255u, 255u};
    if (ib.emit_a2d_clear(bg, bgclear) != NM_EMIT_OK) return 21;
    if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 22;

    A830RenderTargetDesc rt0{};
    rt0.gpu_va = rt_va; rt0.stride_bytes = 256;
    rt0.pixel_format = NM_FMT_BGRA8_UNORM; rt0.layout = NM_LAYOUT_LINEAR;
    rt0.sample_count = 1; rt0.blend_enable = false; rt0.write_mask = 0xFu;
    if (ib.emit_sysmem_pass_begin(64u, 64u, &rt0, 1u) != NM_EMIT_OK) return 23;

    // Pipeline from the A830-native shader reflections.
    A830Pipeline3dDesc p{};
    p.vs_va = shader_va; p.vs_instrlen = 1; p.vs_constlen = 8;
    p.vs_full_regs = 3; p.vs_branchstack = 0; p.vs_attr_in = 3;
    p.vs_sideband_cnt = 0; p.vs_out_count = 1; p.stride_in_vpc = 4;
    p.ps_va = shader_va + 0x100ULL; p.ps_instrlen = 1; p.ps_constlen = 4;
    p.ps_full_regs = 2; p.ps_half_regs = 0; p.ps_branchstack = 0;
    p.ps_total_in = 4; p.mrt_count = 1;
    p.depth_test_enable = false; p.depth_write_enable = false;
    p.cull_back = false; p.front_cw = false;
    if (ib.emit_3d_pipeline(p, &rt0, 1u) != NM_EMIT_OK) return 24;

    // A830IbBuilder::emit_3d_pipeline does not program SP_PS_OUTPUT_REG; without
    // it RB does not know which register holds the FS color and writes garbage
    // (observed 0x15 gray regardless of the FS constant). Point MRT0 at regid 0,
    // matching the FS's alias.rt.b32.0 output.
    if (ib.emit_reg32(A6XX_SP_PS_OUTPUT_REG(0u, .regid = 0u, .half_precision = false)) != NM_EMIT_OK) return 25;

    // VFD vertex input: one vec4 position attribute at offset 0, stride 16.
    {
        const uint32_t vb[4] = {
            (uint32_t)vtx_va, (uint32_t)(vtx_va >> 32),
            4096u, 40u }; // VFD_VERTEX_BUFFER_BASE(0), SIZE, STRIDE @0xa010..0xa013
        if (ib.emit_pkt4(0xa010u, vb, 4) != NM_EMIT_OK) return 25;
    }
    // VFD vertex fetch: use the proven F2/A740 fetch encodings. On A830 with
    // the A830-native VS these produce actual rasterized pixels (see README);
    // the "textbook" FMT6_32_32_32_32_FLOAT pack yields zero pixels, indicating
    // an A830 gen8 VFD-interpretation difference still to be characterized.
    {
        const uint32_t f0[2] = {0xc8200000u, 1u};
        const uint32_t f1[2] = {0xc8200200u, 1u};
        const uint32_t f2[2] = {0xc6700400u, 1u};
        if (ib.emit_pkt4(0xa090u, f0, 2) != NM_EMIT_OK) return 26;
        if (ib.emit_pkt4(0xa092u, f1, 2) != NM_EMIT_OK) return 26;
        if (ib.emit_pkt4(0xa094u, f2, 2) != NM_EMIT_OK) return 26;
    }
    {
        const uint32_t dest[3] = {0x0000000fu, 0x0000004fu, 0x00000083u};
        if (ib.emit_pkt4(0xa0d0u, dest, 3) != NM_EMIT_OK) return 27;
    }
    if (R(0xa000u, 0x00000303u) != NM_EMIT_OK) return 30; // VFD_CNTL_0 fetch/decode=3
    if (R(0x9b0cu, 0x00000003u) != NM_EMIT_OK) return 31; // PC_VS_INPUT_CNTL

    // VS output linkage: T5-proven values (fault-free on A830).
    if (R(0xa802u, 0x00000001u) != NM_EMIT_OK) return 32;  // SP_VS_OUTPUT_CNTL.out=1
    if (R(0xa803u, 0x00000f00u) != NM_EMIT_OK) return 33;  // SP_VS_OUTPUT_REG[0] = vs_out_reg0
    if (R(0xa804u, 0x00000000u) != NM_EMIT_OK) return 34;
    if (R(0xa813u, 0x00000000u) != NM_EMIT_OK) return 35;  // SP_VS_VPC_DEST_REG[0]
    if (R(0x9300u, 0x00ff0004u) != NM_EMIT_OK) return 36;  // VPC_VS_CNTL posloc=0, stride=4
    {
        const uint32_t lm[4] = {~0x0fu, ~0u, ~0u, ~0u};
        if (ib.emit_pkt4(0x9252u, lm, 4) != NM_EMIT_OK) return 37;
    }
    if (R(0x8080u, 0x00000001u) != NM_EMIT_OK) return 38;
    if (R(0x8809u, 0x00000401u) != NM_EMIT_OK) return 39;

    if (ib.emit_viewport_scissor(0u, 0.f, 0.f, 64.f, 64.f, 0.f, 1.f, 0u, 0u, 64u, 64u) != NM_EMIT_OK) return 40;
    if (ib.emit_draw_direct(DI_PT_TRILIST, 3u, 1u) != NM_EMIT_OK) return 41;
    if (ib.emit_sysmem_pass_end() != NM_EMIT_OK) return 42;
    // Flush RT writes to DDR before fence completes so CPU readback is stable.
    if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 43;

    dump("g_ib_triangle_native", ib);
    return 0;
}
