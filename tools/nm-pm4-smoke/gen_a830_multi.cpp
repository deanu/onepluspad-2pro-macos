// SPDX-License-Identifier: MIT
// Host-side generator for the D4 multi-primitive PM4 smoke test.
// Emits several INDEPENDENT A830 IB templates, each with a unique 64-bit VA
// sentinel (split into two distinct 32-bit dwords) that the device-side
// submitter patches with real BO IOVAs. All emitters here need NO shader.
//
// Build: g++ -std=c++20 -O1 \
//   -DCP_REG_TO_MEM_0_64B=CP_REG_TO_MEM_0_IS_64B \
//   -I<schema>/include -I<pm4-a740>/include -I<mesa>/generated \
//   -I<pm4-a8xx>/include -I<pm4-a830>/include ...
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

// Sentinel VA low/high dwords must be unique across all VAs in ALL IBs so the
// submitter can patch by value without ambiguity. emit_copy_buffer expands the
// src/dst address per dword (lo increments by 4 each dword), so LOW sentinels
// are spaced 0x01000000 apart (>> 64-dword copy span) and HIGH sentinels are in
// a disjoint 0x1100000x range. The submitter patches scalar VAs by exact value
// and the copy VA pair by (lo_base + k*4) range replacement.
//   fb (clear)   : lo 0x50000000 hi 0x11000001
//   fill dst     : lo 0x51000000 hi 0x11000002
//   copy src     : lo 0x52000000 hi 0x11000003
//   copy dst     : lo 0x53000000 hi 0x11000004
//   timestamp dst: lo 0x54000000 hi 0x11000005

int main()
{
    // ---- TEST 1: A2D clear (regression baseline, identical to D2) ----
    {
        A830IbBuilder ib;
        if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 1;
        A830A2dSurfaceDesc s{};
        s.gpu_va = 0x1100000150000000ULL;
        s.width = 64; s.height = 64; s.stride_bytes = 256;
        s.pixel_format = NM_FMT_BGRA8_UNORM;
        s.layout = NM_LAYOUT_LINEAR;
        const uint32_t c[4] = {0x20u, 0x40u, 0x80u, 0xFFu};
        if (ib.emit_a2d_clear(s, c) != NM_EMIT_OK) return 2;
        if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 3;
        dump("g_ib_clear", ib);
    }

    // ---- TEST 2: CP_MEM_WRITE fill (no shader) ----
    {
        A830IbBuilder ib;
        if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 4;
        // 64 dwords = 256 B; value chosen to be distinct from all sentinels.
        if (ib.emit_fill_buffer_u32(0x1100000251000000ULL, 0xDEADBEEFu, 64u) != NM_EMIT_OK) return 5;
        if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 6;
        dump("g_ib_fill", ib);
    }

    // ---- TEST 3: CP_MEM_TO_MEM copy 256 B (no shader) ----
    {
        A830IbBuilder ib;
        if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 7;
        if (ib.emit_copy_buffer(0x1100000352000000ULL, 0x1100000453000000ULL, 256u) != NM_EMIT_OK) return 8;
        if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 9;
        dump("g_ib_copy", ib);
    }

    // ---- TEST 4: CP_REG_TO_MEM timestamp write (no shader) ----
    {
        A830IbBuilder ib;
        if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 10;
        if (ib.emit_timestamp_write(0x1100000554000000ULL) != NM_EMIT_OK) return 11;
        if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 12;
        dump("g_ib_timestamp", ib);
    }

    // ---- TEST 5: sysmem 3D single triangle (cross-gen F2 IR3 shaders) ----
    // Sentinels: shader BO lo 0x56000000 hi 0x12000001 (VS @ +0, PS @ +0x100),
    //           vertex BO lo 0x57000000 hi 0x12000002,
    //           RT BO     lo 0x58000000 hi 0x12000003.
    // Raw register values are from A740 harness golden (sysmem_3d.cpp / smoke_frame2.rs).
    {
        const uint64_t shader_va = 0x1200000156000000ULL; // VS base; PS = +0x100
        const uint64_t vtx_va    = 0x1200000257000000ULL;
        const uint64_t rt_va     = 0x1200000358000000ULL;

        A830IbBuilder ib;
        if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 20;
        auto R = [&](uint32_t reg, uint32_t val) -> NmEmitStatus {
            return ib.emit_pkt4(reg, &val, 1u);
        };

        // Background clear (blue) before the direct render pass.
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

        A830Pipeline3dDesc p{};
        p.vs_va = shader_va; p.vs_instrlen = 1; p.vs_constlen = 8;
        p.vs_full_regs = 3; p.vs_branchstack = 0; p.vs_attr_in = 3;
        p.vs_sideband_cnt = 0; p.vs_out_count = 3; p.stride_in_vpc = 10;
        p.ps_va = shader_va + 0x100ULL; p.ps_instrlen = 1; p.ps_constlen = 4;
        p.ps_full_regs = 2; p.ps_half_regs = 0; p.ps_branchstack = 0;
        p.ps_total_in = 4; p.mrt_count = 1;
        p.depth_test_enable = false; p.depth_write_enable = false;
        p.cull_back = false; p.front_cw = false;
        if (ib.emit_3d_pipeline(p, &rt0, 1u) != NM_EMIT_OK) return 24;

        // --- VFD vertex input (PKT4), emitted manually (emit_3d_pipeline omits) ---
        {
            const uint32_t vb[4] = {
                (uint32_t)vtx_va, (uint32_t)(vtx_va >> 32),
                4096u, 40u }; // VFD_VERTEX_BUFFER_BASE(0), SIZE, STRIDE @0xa010..0xa013
            if (ib.emit_pkt4(0xa010u, vb, 4) != NM_EMIT_OK) return 25;
        }
        {
            const uint32_t f0[2] = {0xc8200000u, 1u}; // pos, off0, FMT130, unk30
            const uint32_t f1[2] = {0xc8200200u, 1u}; // col, off16
            const uint32_t f2[2] = {0xc6700400u, 1u}; // uv,  off32, FMT103
            if (ib.emit_pkt4(0xa090u, f0, 2) != NM_EMIT_OK) return 26;
            if (ib.emit_pkt4(0xa092u, f1, 2) != NM_EMIT_OK) return 27;
            if (ib.emit_pkt4(0xa094u, f2, 2) != NM_EMIT_OK) return 28;
        }
        {
            const uint32_t dest[3] = {0x0000000fu, 0x0000004fu, 0x00000083u};
            if (ib.emit_pkt4(0xa0d0u, dest, 3) != NM_EMIT_OK) return 29;
        }
        // Re-assert inline after pipeline (gen8).
        if (R(0xa000u, 0x00000303u) != NM_EMIT_OK) return 30; // VFD_CNTL_0 fetch/decode=3
        if (R(0x9b0cu, 0x00000003u) != NM_EMIT_OK) return 31; // PC_VS_INPUT_CNTL

        // --- VS output linkage / varyings / interpolation (manually) ---
        if (R(0xa802u, 0x00000003u) != NM_EMIT_OK) return 32; // SP_VS_OUTPUT_CNTL out=3
        if (R(0xa803u, 0x03080f04u) != NM_EMIT_OK) return 33;
        if (R(0xa804u, 0x00000f00u) != NM_EMIT_OK) return 34;
        if (R(0xa813u, 0x00060400u) != NM_EMIT_OK) return 35;
        if (R(0x9300u, 0x00ff060au) != NM_EMIT_OK) return 36; // VPC_VS_CNTL posloc=6,stride=10
        {
            const uint32_t lm[4] = {~0x0fu, ~0u, ~0u, ~0u};
            if (ib.emit_pkt4(0x9252u, lm, 4) != NM_EMIT_OK) return 37; // VPC_VARYING_LM_DISABLE
        }
        if (R(0x8080u, 0x00000001u) != NM_EMIT_OK) return 38; // GRAS_CL_INTERP_CNTL ij
        if (R(0x8809u, 0x00000401u) != NM_EMIT_OK) return 39; // RB_INTERP_CNTL

        if (ib.emit_viewport_scissor(0u, 0.f, 0.f, 64.f, 64.f, 0.f, 1.f, 0u, 0u, 64u, 64u) != NM_EMIT_OK) return 40;
        if (ib.emit_draw_direct(DI_PT_TRILIST, 3u, 1u) != NM_EMIT_OK) return 41;
        if (ib.emit_sysmem_pass_end() != NM_EMIT_OK) return 42;

        dump("g_ib_triangle", ib);
    }

    return 0;
}
