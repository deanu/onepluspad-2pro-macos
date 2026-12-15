// CLI: compile a SPIR-V binary to A830 IR3 via the (A830-patched) compiler-shim.
// Usage: spirv2ir3_a830 <input.spv> <entry_point> <stage: vert|frag|comp> <out.ir3.bin>
#include "compiler_shim/compiler_shim_cabi.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

static std::vector<uint32_t> read_spirv(const char *path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamsize sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return {};
    f.seekg(0, std::ios::beg);
    std::vector<uint32_t> w(static_cast<size_t>(sz / 4));
    if (!f.read(reinterpret_cast<char *>(w.data()), sz)) return {};
    return w;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        std::fprintf(stderr,
            "Usage: %s <in.spv> <entry> <vert|frag|comp> <out.ir3.bin>\n", argv[0]);
        return 2;
    }
    auto words = read_spirv(argv[1]);
    if (words.empty()) { std::fprintf(stderr, "FAIL: read/parse SPIR-V\n"); return 3; }
    if (words[0] != NM_SPIRV_MAGIC) { std::fprintf(stderr, "FAIL: bad SPIR-V magic\n"); return 3; }

    uint32_t stage;
    if (!std::strcmp(argv[3], "vert")) stage = NM_SHADER_STAGE_VERTEX;
    else if (!std::strcmp(argv[3], "frag")) stage = NM_SHADER_STAGE_FRAGMENT;
    else if (!std::strcmp(argv[3], "comp")) stage = NM_SHADER_STAGE_COMPUTE;
    else { std::fprintf(stderr, "FAIL: bad stage %s\n", argv[3]); return 2; }

    const uint32_t chip = 0x44050001u;  // A830 (KGSL alias)
    NmCompilerContext *ctx = nullptr;
    NmCompilerStatus st = nm_compiler_create(chip, &ctx);
    if (st != NM_COMPILER_OK || !ctx) {
        std::fprintf(stderr, "FAIL: nm_compiler_create(A830) status=%d\n", (int)st);
        return 4;
    }
    std::printf("compiler create OK: chip=0x%08x\n", chip);

    NmSpirvCompileRequest req{};
    req.spirv_words = words.data();
    req.spirv_word_count = words.size();
    req.entry_point = argv[2];
    req.stage = stage;
    req.flags = NM_COMPILE_FLAG_ALLOW_FP16 | NM_COMPILE_FLAG_CAPTURE_DISASM;

    NmCompiledShader out{};
    st = nm_compiler_compile_spirv_to_ir3(ctx, &req, &out);
    if (st != NM_COMPILER_OK) {
        std::fprintf(stderr, "FAIL: compile_spirv_to_ir3 status=%d\n", (int)st);
        nm_compiler_destroy(ctx);
        return 5;
    }

    const NmIr3Reflection &r = out.reflection;
    std::printf("compile OK: stage=%u chip=0x%08x bytes=%u sizedwords=%u "
                "instrlen_blocks=%u constlen=%u full_regs=%d half_regs=%d branchstack=%u\n",
                r.stage, r.chip_id, r.binary_bytes, r.sizedwords, r.instrlen_blocks,
                r.constlen_vec4s, r.max_full_reg, r.max_half_reg, r.branchstack);
    if (out.disasm_utf8) {
        std::printf("--- disasm (first 1200 chars) ---\n%.1200s\n", out.disasm_utf8);
    }

    std::ofstream of(argv[4], std::ios::binary | std::ios::trunc);
    if (!of) { std::fprintf(stderr, "FAIL: open out\n"); return 6; }
    of.write(reinterpret_cast<const char *>(out.ir3_bytes), out.ir3_byte_count);
    of.close();
    std::printf("wrote %s (%u bytes)\n", argv[4], out.ir3_byte_count);

    nm_compiler_shader_free(&out);
    nm_compiler_destroy(ctx);
    return 0;
}
