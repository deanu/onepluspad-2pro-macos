// SPDX-License-Identifier: MIT
// Host-side generator for the A830-native compute shader PM4 smoke test.
// Emits one IB template. VA sentinels (shader BO, bindless descriptor table)
// are patched on-device with real BO IOVAs before submit.
//
// Shader: cs_gid.comp (GLSL 460 -> glslang -> spirv2ir3_a830):
//   layout(local_size_x = 64) in;
//   layout(set=0, binding=0) buffer OutBuf { uint data[]; } out_buf;
//   void main() { uint gid = gl_GlobalInvocationID.x;
//                 out_buf.data[gid] = 0x10000000u + gid; }
// IR3 reflection: instrlen=1 block, constlen=4 vec4, full_regs=1, branchstack=1.
// The shader self-loads its immediate (0x10000000) via the IR3 preamble
// (stc.u32 c[4], ...), so no external constant upload is needed.
//
// Build: g++ -std=c++20 -O1 \
//   -DCP_REG_TO_MEM_0_64B=CP_REG_TO_MEM_0_IS_64B \
//   -I<schema>/include -I<pm4-a830>/include -I<pm4-a740>/include \
//   -I<mesa-registers>/generated ...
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
    // VA sentinels — unique 64-bit values patched by the device submitter.
    //   shader BO   : lo 0x61000000 hi 0x13000001
    //   desc table  : lo 0x62000000 hi 0x13000002
    const uint64_t shader_va = 0x1300000161000000ULL;
    const uint64_t desc_va   = 0x1300000262000000ULL;

    A830IbBuilder ib;
    if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 1;

    A830ComputePipelineDesc cs{};
    cs.shader_va = shader_va;
    cs.instrlen_blocks = 1;
    cs.constlen_vec4s = 4;
    cs.full_regs = 1;
    cs.half_regs = 0;
    cs.branchstack = 1;
    cs.shared_size_bytes = 0;
    cs.early_preamble = false;
    cs.bindless_tex = true;
    cs.bindless_samp = true;
    cs.bindless_uav = true;
    cs.bindless_ubo = true;
    cs.local_id_regid = 0x0;    // r0.x, matches IR3 input
    cs.wgid_constid = 0xC0;     // r48.x, matches IR3 input
    // No private memory (pvtmem_va=0, per_fiber=0).
    if (ib.emit_compute_pipeline(cs) != NM_EMIT_OK) return 2;

    // Latch compute state + UAV config into the SP (the working A740 harness
    // emits this after the pipeline config; without it the SP keeps stale CS
    // config and the dispatch produces no stores).
    if (ib.emit_reg32(SP_UPDATE_CNTL(A8XX, .cs_state = true, .cs_uav = true)) != NM_EMIT_OK) return 6;

    // Bindless base slot 0 -> descriptor table. Flat layout: binding 0 -> slot 0.
    if (ib.emit_compute_bindless_base(0u, desc_va) != NM_EMIT_OK) return 3;

    // Turnip-style CP_LOAD_STATE6: load the compute UAV descriptor (bindless
    // slot 0) into SB6_CS_SHADER/ST6_UAV.  A830 uses this packet to make an
    // SSBO visible to the SP; SP_CS_BINDLESS_BASE alone is not sufficient.
    //   payload[0] = CP_LOAD_STATE6_0(STATE_TYPE=ST6_UAV, STATE_SRC=SS6_BINDLESS,
    //                                 STATE_BLOCK=SB6_CS_SHADER, NUM_UNIT=1)
    //   payload[1..2] = qword(offset | (base << 28)), base = bindless slot 0.
    {
        const uint32_t ls0 =
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_UAV) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_BINDLESS) |
            CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
            CP_LOAD_STATE6_0_NUM_UNIT(1u);
        const uint32_t payload[3] = {ls0, 0x00000000u, 0x00000000u};
        if (ib.emit_pkt7(CP_LOAD_STATE6_FRAG, payload, 3u) != NM_EMIT_OK) return 7;
    }

    // Dispatch 1 workgroup of 64 threads = 64 output elements.
    if (ib.emit_compute_dispatch(1u, 1u, 1u, 64u, 1u, 1u) != NM_EMIT_OK) return 4;

    // Flush writes + invalidate reads so CPU readback sees shader stores.
    if (ib.emit_barrier(true, true, false) != NM_EMIT_OK) return 5;

    dump("g_ib_cs", ib);
    return 0;
}
