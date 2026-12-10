// Compile real functions from a .metallib with the A830 AIR->NIR->IR3 backend.
// Usage: compile_any_a830 <in.metallib> <out_dir> [max_functions]
#include "air_to_nir/air_to_nir_cabi.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::vector<uint8_t> read_file(const char *p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return {};
    auto sz = f.tellg();
    if (sz <= 0) return {};
    f.seekg(0);
    std::vector<uint8_t> b((size_t)sz);
    if (!f.read((char*)b.data(), sz)) return {};
    return b;
}
static void write_file(const std::string &p, const uint8_t *d, size_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write((const char*)d, (std::streamsize)n);
}

int main(int argc, char **argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <in.metallib> <out_dir> [max]\n", argv[0]); return 2; }
    auto lib = read_file(argv[1]);
    if (lib.empty()) { std::fprintf(stderr, "FAIL read metallib\n"); return 3; }
    std::string outdir = argv[2];
    int maxf = argc > 3 ? std::atoi(argv[3]) : 10;

    NmAirFunctionDesc *funcs = nullptr; uint32_t nfunc = 0;
    NmAirStatus st = nm_air_metallib_list_functions(lib.data(), lib.size(), 0, &funcs, &nfunc);
    if (st != NM_AIR_OK || !funcs) { std::fprintf(stderr, "FAIL list functions status=%d\n", (int)st); return 4; }
    std::printf("metallib functions: %u\n", nfunc);

    NmAirCompiler *comp = nullptr;
    st = nm_air_compiler_create(0x44050001u, &comp); // A830 KGSL
    if (st != NM_AIR_OK || !comp) { std::fprintf(stderr, "FAIL A830 compiler status=%d\n", (int)st); return 5; }
    std::printf("A830 compiler: mesa=%d rev=%s\n", nm_air_compiler_has_mesa_backend(comp), nm_air_compiler_revision());

    int attempted = 0, ok = 0, fail = 0;
    for (uint32_t i = 0; i < nfunc && attempted < maxf; ++i) {
        const char *stage = "?";
        if (funcs[i].stage == NM_AIR_STAGE_COMPUTE) stage = "comp";
        else if (funcs[i].stage == NM_AIR_STAGE_VERTEX) stage = "vert";
        else if (funcs[i].stage == NM_AIR_STAGE_FRAGMENT) stage = "frag";
        else stage = "helper"; // stage 3/4/5: visible/extern helpers, try as compute
        ++attempted;
        std::printf("[%u/%u] %s stage=%s ... ", i, nfunc, funcs[i].name, stage);
        NmAirCompileRequest req{};
        req.metallib_bytes = lib.data();
        req.metallib_size = lib.size();
        req.function_name = funcs[i].name;
        req.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_DISASM;
        req.local_size_override[0] = 64; req.local_size_override[1] = 1; req.local_size_override[2] = 1;
        NmAirCompiledShader sh{};
        st = nm_air_compile(comp, &req, &sh);
        if (st != NM_AIR_OK) {
            std::printf("FAIL status=%d", (int)st);
            if (sh.error_detail_utf8) std::printf(" detail=%.120s", sh.error_detail_utf8);
            std::printf("\n");
            ++fail;
            nm_air_shader_free(&sh);
            continue;
        }
        const NmAirReflection &r = sh.reflection;
        std::printf("OK bytes=%u instrlen=%u full=%d half=%d\n", r.binary_bytes, r.instrlen_blocks, r.max_full_reg, r.max_half_reg);
        std::string fn = outdir + "/" + std::string(funcs[i].name) + "." + stage + ".a830.ir3.bin";
        // sanitize name
        for (char &c : fn) if (c=='/'||c==' '||c=='<') c='_';
        write_file(fn, sh.ir3_bytes, sh.ir3_byte_count);
        if (sh.disasm_utf8) {
            std::string dfn = fn + ".disasm";
            std::ofstream df(dfn, std::ios::trunc);
            df << sh.disasm_utf8;
        }
        ++ok;
        nm_air_shader_free(&sh);
    }
    std::printf("SUMMARY: attempted=%d ok=%d fail=%d\n", attempted, ok, fail);
    nm_air_metallib_free_functions(funcs);
    nm_air_compiler_destroy(comp);
    return ok > 0 ? 0 : 1;
}
