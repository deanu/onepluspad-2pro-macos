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

    return 0;
}
