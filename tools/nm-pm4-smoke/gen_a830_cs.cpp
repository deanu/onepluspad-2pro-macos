// SPDX-License-Identifier: MIT
// Host-side generator for the A830-native compute shader PM4 smoke test.
//
// The packet sequence mirrors Mesa 85fda3b36405 turnip exactly:
//   tu_CmdBindPipeline(COMPUTE)  -> tu6_emit_cs_config()          (2 x CP_CONTEXT_REG_BUNCH)
//   tu_dispatch()                -> tu6_emit_descriptor_sets()    (SP_CS_BINDLESS_BASE)
//                                -> tu_cs_emit_state_ib(compute_load_state)
//                                                               (CP_LOAD_STATE6_FRAG ST6_UAV)
//                                -> tu_set_render_mode(RM6_COMPUTE)
//                                -> SP_CS_NDRANGE_0..7
//                                -> CP_EXEC_CS
//                                -> tu_emit_cache_flush()        (CACHE_CLEAN + CACHE_INVALIDATE7)
//
// One IB is emitted: g_ib_cs, for cs_imm.comp (out_buf.data[0] = 0xCAFEBABE).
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

// IR3 reflection of one compute variant (from spirv2ir3_a830's report).
struct CsRefl {
    uint32_t instrlen_blocks;   // v->instrlen
    uint32_t constlen_vec4s;    // v->constlen
    uint32_t max_full_reg;      // v->info.max_reg   -> footprint = +1
    int32_t  max_half_reg;      // v->info.max_half_reg -> footprint = +1
    uint32_t branchstack;       // v->branchstack -> align(MIN2(.., max), 2)
    uint32_t local_size[3];
};

static uint32_t hw_branchstack(uint32_t bs) { return (bs > 2u ? 2u : bs + (bs & 1u)); }

static int build(const char *name, const CsRefl &r)
{
    // VA sentinels — unique 64-bit values patched by the device submitter.
    //   shader BO    : lo 0x61000000 hi 0x13000001
    //   desc table   : lo 0x62000003 hi 0x13000002  (lo already ORed with
    //                  BINDLESS_DESCRIPTOR_64B = 0x3 by the emitter below)
    // The out BO is reached through the descriptor, so it has no sentinel.
    const uint64_t shader_va = 0x1300000161000000ULL;
    const uint64_t desc_va   = 0x1300000262000000ULL;

    A830IbBuilder ib;
    if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 1;

    // ------------------------------------------------------------------
    // tu_CmdBindPipeline(VK_PIPELINE_BIND_POINT_COMPUTE) -> tu6_emit_cs_config()
    // ------------------------------------------------------------------
    A830ComputePipelineDesc cs{};
    cs.shader_va = shader_va;
    cs.instrlen_blocks = r.instrlen_blocks;
    cs.constlen_vec4s = r.constlen_vec4s;
    cs.full_regs = r.max_full_reg + 1u;
    cs.half_regs = (r.max_half_reg < 0) ? 0u : static_cast<uint32_t>(r.max_half_reg + 1);
    cs.branchstack = hw_branchstack(r.branchstack);
    cs.shared_size_bytes = 0;      // -> SP_CS_CNTL_1.shared_size = MAX2(..., 1) = 1
    cs.early_preamble = false;
    // sp_xs_config(v): only the resource classes the variant actually uses.
    cs.bindless_tex = false;       // v->bindless_tex
    cs.bindless_samp = false;      // v->bindless_samp
    cs.bindless_uav = true;        // v->bindless_ibo  (ir3_ssbo_to_ibo -> true)
    cs.bindless_ubo = false;       // v->bindless_ubo
    cs.nuav = 1;                   // v->num_uavs = info.num_ssbos + info.num_images
    cs.ntex = 0;                   // v->num_samp
    cs.nsamp = 0;                  // v->num_samp
    cs.local_id_regid = 0xFC;      // ir3_find_sysval_regid(LOCAL_INVOCATION_ID) -> r63.x (unused)
    cs.wgid_constid = 0xFC;        // ir3_find_sysval_regid(WORKGROUP_ID)       -> r63.x (unused)
    // tu6_emit_cs_config(): tile height from local_size[1]
    cs.wgtile_height = (r.local_size[1] % 8 == 0) ? 3u
                     : (r.local_size[1] % 4 == 0) ? 5u
                     : (r.local_size[1] % 2 == 0) ? 9u : 17u;
    cs.push_consts_shared_preamble = false; // IR3_PUSH_CONSTS_NONE
    cs.round_robin_mode = false;
    cs.merged_regs = true;         // compiler->mergedregs (gen >= 7)
    // No private memory (pvtmem_va=0, per_fiber=0).
    if (ib.emit_compute_pipeline(cs) != NM_EMIT_OK) return 2;

    // ------------------------------------------------------------------
    // tu6_emit_descriptor_sets(COMPUTE): SP_CS_BINDLESS_BASE[0] = set_iova[0]
    //   set_iova = set->va | BINDLESS_DESCRIPTOR_64B
    //
    // turnip also writes SP_UPDATE_CNTL(.cs_bindless) right after this, but on
    // A8XX __SP_UPDATE_CNTL<A8XX> only keeps the *_STATE bits (no CS_BINDLESS),
    // so that write degenerates to a no-op and is omitted here. A8XX instead
    // invalidates the bindless descriptor cache with SP_CS_BINDLESS_INVALIDATE
    // (0xa9c0), which tu_emit_cache_flush() only emits for a barrier carrying
    // TU_ACCESS_BINDLESS_DESCRIPTOR_READ — a plain first dispatch does not.
    // ------------------------------------------------------------------
    {
        const uint32_t bl[2] = {
            static_cast<uint32_t>(desc_va & 0xFFFFFFFFULL) | 0x3u,
            static_cast<uint32_t>(desc_va >> 32u),
        };
        if (ib.emit_pkt4(0xa9e8u, bl, 2u) != NM_EMIT_OK) return 3;
    }

    // ------------------------------------------------------------------
    // tu6_emit_load_state(): CP_LOAD_STATE6_FRAG, ST6_UAV, SB6_CS_SHADER,
    //   SS6_BINDLESS, num_unit = array_size * (binding->size / 64) = 1,
    //   qw = offset | (base << 28) with offset = binding->offset / 4 = 0, base = set 0.
    // This is a descriptor *prefetch*: the shader still fetches the descriptor
    // itself through the .b instruction, so correctness does not depend on it.
    // ------------------------------------------------------------------
    {
        const uint32_t ls0 =
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_UAV) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_BINDLESS) |
            CP_LOAD_STATE6_0_STATE_BLOCK(SB6_CS_SHADER) |
            CP_LOAD_STATE6_0_NUM_UNIT(1u);
        const uint32_t payload[3] = {ls0, 0x00000000u, 0x00000000u};
        if (ib.emit_pkt7(CP_LOAD_STATE6_FRAG, payload, 3u) != NM_EMIT_OK) return 7;
    }

    // ------------------------------------------------------------------
    // tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE})
    // ------------------------------------------------------------------
    if (ib.emit_set_marker(RM6_COMPUTE, false) != NM_EMIT_OK) return 22;

    // ------------------------------------------------------------------
    // tu_dispatch(): NDRANGE (globalsize = local_size * num_groups) + CP_EXEC_CS
    // ------------------------------------------------------------------
    if (ib.emit_compute_dispatch(1u, 1u, 1u,
                                 r.local_size[0], r.local_size[1], r.local_size[2]) != NM_EMIT_OK) return 4;

    // ------------------------------------------------------------------
    // tu_emit_cache_flush() after a UAV write, exactly as turnip emits it on
    // A7XX+/A8XX (see tu_cmd_buffer.cc tu_emit_cache_flush):
    //
    //   if (flushes & TU_CMD_FLAG_CACHE_CLEAN)      -> CACHE_CLEAN      (49)
    //   if (flushes & TU_CMD_FLAG_CACHE_INVALIDATE) -> CACHE_INVALIDATE7 (51)
    //   if (flushes & TU_CMD_FLAG_WAIT_MEM_WRITES)  -> CP_WAIT_MEM_WRITES
    //   if (flushes & TU_CMD_FLAG_WAIT_FOR_IDLE)    -> CP_WAIT_FOR_IDLE
    //
    // A UAV store lands in UCHE, which is write-back. Without CACHE_CLEAN the
    // dirty line never reaches DDR and the CPU readback sees nothing even
    // though the shader ran. Mesa never emits CACHE_FLUSH7 (50) on a7xx+.
    // ------------------------------------------------------------------
    {
        auto emit_event = [&](enum vgt_event_type ev) -> NmEmitStatus {
            const uint32_t dw = static_cast<uint32_t>(CP_EVENT_WRITE7_0(
                .event = ev,
                .write_src = EV_WRITE_USER_32B,
                .write_dst = EV_DST_RAM,
            ).value);
            return ib.emit_pkt7(CP_EVENT_WRITE7, &dw, 1u);
        };
        if (emit_event(CACHE_CLEAN) != NM_EMIT_OK) return 23;
        if (emit_event(CACHE_INVALIDATE7) != NM_EMIT_OK) return 24;
        if (ib.emit_pkt7(CP_WAIT_MEM_WRITES, nullptr, 0u) != NM_EMIT_OK) return 25;
        if (ib.emit_wfi() != NM_EMIT_OK) return 26;
    }

    dump(name, ib);
    return 0;
}

int main()
{
    // cs_imm.comp: bytes=128 sizedwords=32 instrlen=1 constlen=0 full_regs=0 half_regs=-1 branchstack=1
    const CsRefl imm{ 1u, 0u, 0u, -1, 1u, { 64u, 1u, 1u } };

    if (build("g_ib_cs", imm) != 0) return 10;
    return 0;
}
