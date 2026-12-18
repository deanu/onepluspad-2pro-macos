#include "pm4_a830/pm4_a830.hpp"
#include <cstdio>

int main() {
    using namespace nm::pm4_a830;
    A830IbBuilder ib;
    if (ib.emit_ib1_preamble() != NM_EMIT_OK) return 1;

    A830A2dSurfaceDesc surf;
    surf.gpu_va = 0x1122334455667700ULL;
    surf.flag_va = 0;
    surf.width = 64;
    surf.height = 64;
    surf.stride_bytes = 256;
    surf.flag_pitch = 0;
    surf.flag_array_pitch = 0;
    surf.pixel_format = NM_FMT_BGRA8_UNORM;
    surf.layout = NM_LAYOUT_LINEAR;

    const uint32_t clear_dw[4] = {0x20u, 0x40u, 0x80u, 0xFFu};
    if (ib.emit_a2d_clear(surf, clear_dw) != NM_EMIT_OK) return 2;
    if (ib.emit_barrier(true, true, true) != NM_EMIT_OK) return 3;

    const auto &w = ib.words();
    std::printf("// A830 clear-only IB, %zu dwords\n", w.size());
    std::printf("static const uint32_t g_a830_clear_ib[] = {\n");
    for (size_t i = 0; i < w.size(); ++i)
        std::printf("    0x%08xu,%s\n", w[i], (i + 1) % 6 == 0 ? "\n" : "");
    std::printf("};\n");
    std::fprintf(stderr, "IB dwords=%zu bytes=%zu\n", w.size(), w.size() * 4);
    return 0;
}
