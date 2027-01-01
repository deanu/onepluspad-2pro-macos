/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Host ASan/UBSan test for erhai_mil_graph (Espresso JSON / MIL text / MIL bin
 * parsing, malformed input rejection, subgraph partitioning, all 13 core ops,
 * accuracy-gated automatic fallback) and --mock erhai-npud graph lifecycle.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../erhai_llm_ref.h"
#include "../erhai_mil_graph.h"
#include "../erhai_npud_proto.h"

extern int erhai_ml_skel_handle_invoke(erhai_u64_t h, erhai_u32_t sc, erhai_ml_remote_arg_t *pra);

static uint16_t mil_test_f32_to_fp16(float f) {
    uint32_t x; memcpy(&x, &f, 4u);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static void sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
}

static void test_malformed_inputs(void) {
    erhai_mil_graph_t *g = NULL;
    erhai_mil_compile_desc_t d;
    memset(&d, 0, sizeof(d));
    d.gate = erhai_mil_gate_default();

    /* 1. NULL / empty */
    assert(erhai_mil_compile(NULL, &g, NULL) == EINVAL);
    assert(erhai_mil_compile(&d, &g, NULL) == EINVAL);
    d.ir_data = "";
    d.ir_len = 0u;
    assert(erhai_mil_compile(&d, &g, NULL) == EINVAL);

    /* 2. Oversized IR */
    d.ir_data = "{}";
    d.ir_len = ERHAI_MIL_MAX_IR_BYTES + 1u;
    assert(erhai_mil_compile(&d, &g, NULL) == EINVAL);

    /* 3. Truncated JSON & bad syntax */
    const char *bad_jsons[] = {
        "{",
        "{\"inputs\":[",
        "{\"inputs\":[{\"name\":\"x\",\"dtype\":\"f32\",\"shape\":[1,4]}],\"layers\":[],\"outputs\":[\"x\"]}",
        "{\"inputs\":[{\"name\":\"x\",\"dtype\":\"bogus\",\"shape\":[1,4]}],\"layers\":[{\"type\":\"relu\",\"bottom\":\"x\",\"top\":\"y\"}],\"outputs\":[\"y\"]}",
        "{\"inputs\":[{\"name\":\"x\",\"dtype\":\"f32\",\"shape\":[65536,65536,65536]}],\"layers\":[{\"type\":\"relu\",\"bottom\":\"x\",\"top\":\"y\"}],\"outputs\":[\"y\"]}",
        "{\"inputs\":[{\"name\":\"x\",\"dtype\":\"f32\",\"shape\":[1,4]}],\"layers\":[{\"type\":\"relu\",\"bottom\":\"missing\",\"top\":\"y\"}],\"outputs\":[\"y\"]}",
        "{\"inputs\":[{\"name\":\"x\",\"dtype\":\"f32\",\"shape\":[1,4]}],\"layers\":[{\"type\":\"relu\",\"bottom\":\"x\",\"top\":\"y\"}],\"outputs\":[\"nonexistent\"]}",
        "{\"inputs\":[{\"name\":\"x\",\"dtype\":\"i8\",\"shape\":[8,8,8]}],\"layers\":[{\"type\":\"depthwise_conv\",\"bottom\":\"x\",\"top\":\"y\",\"H\":8,\"W\":8,\"C\":8,\"w_off\":99999,\"b_off\":0}],\"outputs\":[\"y\"]}",
    };
    for (size_t i = 0; i < sizeof(bad_jsons) / sizeof(bad_jsons[0]); ++i) {
        memset(&d, 0, sizeof(d));
        d.ir_data = bad_jsons[i];
        d.ir_len = (uint32_t)strlen(bad_jsons[i]);
        d.ir_format = ERHAI_MIL_FMT_ESPRESSO_JSON;
        d.gate = erhai_mil_gate_default();
        assert(erhai_mil_compile(&d, &g, NULL) != 0);
        assert(g == NULL);
    }

    /* 4. Deeply nested JSON (> ERHAI_MIL_MAX_JSON_DEPTH) */
    {
        char deep[128];
        size_t pos = 0u;
        pos += (size_t)snprintf(deep + pos, sizeof(deep) - pos, "{\"extra\":");
        for (int i = 0; i < 24; ++i) deep[pos++] = '[';
        for (int i = 0; i < 24; ++i) deep[pos++] = ']';
        deep[pos++] = '}';
        deep[pos] = '\0';
        memset(&d, 0, sizeof(d));
        d.ir_data = deep;
        d.ir_len = (uint32_t)pos;
        d.ir_format = ERHAI_MIL_FMT_ESPRESSO_JSON;
        d.gate = erhai_mil_gate_default();
        assert(erhai_mil_compile(&d, &g, NULL) != 0);
    }

    /* 5. Bad MIL text */
    const char *bad_mil = "input %x : f32[1,4]\n%y = relu(%missing)\noutput %y\n";
    memset(&d, 0, sizeof(d));
    d.ir_data = bad_mil;
    d.ir_len = (uint32_t)strlen(bad_mil);
    d.ir_format = ERHAI_MIL_FMT_MIL_TEXT;
    d.gate = erhai_mil_gate_default();
    assert(erhai_mil_compile(&d, &g, NULL) != 0);

    /* 6. Bad Binary MIL (wrong magic / truncated) */
    erhai_mil_bin_hdr_t bh;
    memset(&bh, 0, sizeof(bh));
    bh.magic = 0x12345678u;
    bh.version = ERHAI_MIL_ABI_VERSION;
    d.ir_data = &bh;
    d.ir_len = (uint32_t)sizeof(bh);
    d.ir_format = ERHAI_MIL_FMT_MIL_BIN;
    assert(erhai_mil_compile(&d, &g, NULL) != 0);

    bh.magic = ERHAI_MIL_BIN_MAGIC;
    bh.num_tensors = 1u;
    bh.num_nodes = 1u;
    bh.num_inputs = 1u;
    bh.num_outputs = 1u;
    /* Truncated: missing tensor and node payloads */
    assert(erhai_mil_compile(&d, &g, NULL) != 0);
}

static void test_all_13_ops_and_binary_ir(void) {
    /* Exercise layer_norm, rms_norm, softmax, silu, gelu, relu, relu6, add, mul in MIL text */
    const char *mil =
        "input %x : f32[1,8]\n"
        "%a = rms_norm(%x, eps=1e-5)\n"
        "%b = layer_norm(%a, eps=1e-5)\n"
        "%c = silu(%b)\n"
        "%d = gelu(%c)\n"
        "%e = relu(%d)\n"
        "%f = relu6(%e)\n"
        "%g = add(%f, %x)\n"
        "%h = mul(%g, %a)\n"
        "%y = softmax(%h)\n"
        "output %y\n";

    erhai_mil_compile_desc_t cd;
    memset(&cd, 0, sizeof(cd));
    cd.ir_data = mil;
    cd.ir_len = (uint32_t)strlen(mil);
    cd.ir_format = ERHAI_MIL_FMT_AUTO;
    cd.gate = erhai_mil_gate_default();

    erhai_mil_graph_t *g = NULL;
    erhai_mil_compile_report_t rep;
    assert(erhai_mil_compile(&cd, &g, &rep) == 0);
    assert(rep.num_nodes == 9u);
    assert(rep.cpu_nodes == 9u);
    assert(rep.unsupported_nodes == 0u);

    float in[8] = { -2.0f, -0.5f, 0.0f, 0.25f, 1.0f, 2.5f, 4.0f, 8.0f };
    float out[8] = { 0 };
    erhai_mil_eval_desc_t ed;
    memset(&ed, 0, sizeof(ed));
    ed.num_inputs = 1u; ed.num_outputs = 1u;
    ed.inputs[0].host_ptr = in; ed.inputs[0].len = sizeof(in);
    ed.outputs[0].host_ptr = out; ed.outputs[0].len = sizeof(out);
    erhai_mil_eval_stats_t st;
    assert(erhai_mil_eval(g, &ed, NULL, &st) == 0);
    assert(st.cpu_nodes_run == 9u);

    /* Softmax outputs must sum to 1.0 and all be finite positive */
    float sum = 0.0f;
    for (int i = 0; i < 8; ++i) {
        assert(isfinite(out[i]) && out[i] > 0.0f);
        sum += out[i];
    }
    assert(fabsf(sum - 1.0f) < 1e-5f);
    erhai_mil_destroy(g);

    /* Binary MIL IR ("EMIL") with i8 matmul -> relu */
    struct {
        erhai_mil_bin_hdr_t    hdr;
        erhai_mil_bin_tensor_t tensors[3];
        erhai_mil_bin_node_t   nodes[2];
    } bin;
    memset(&bin, 0, sizeof(bin));
    bin.hdr.magic = ERHAI_MIL_BIN_MAGIC;
    bin.hdr.version = ERHAI_MIL_ABI_VERSION;
    bin.hdr.num_tensors = 3u;
    bin.hdr.num_nodes = 2u;
    bin.hdr.num_inputs = 1u;
    bin.hdr.num_outputs = 1u;
    bin.hdr.input_ids[0] = 0u;
    bin.hdr.output_ids[0] = 2u;

    snprintf(bin.tensors[0].name, ERHAI_MIL_MAX_NAME, "x");
    bin.tensors[0].dtype = ERHAI_MIL_DTYPE_I8;
    bin.tensors[0].ndims = 2u;
    bin.tensors[0].shape[0] = 4u; bin.tensors[0].shape[1] = 16u;

    snprintf(bin.tensors[1].name, ERHAI_MIL_MAX_NAME, "mm");
    bin.tensors[1].dtype = ERHAI_MIL_DTYPE_I32;
    bin.tensors[1].ndims = 2u;
    bin.tensors[1].shape[0] = 4u; bin.tensors[1].shape[1] = 8u;

    snprintf(bin.tensors[2].name, ERHAI_MIL_MAX_NAME, "y");
    bin.tensors[2].dtype = ERHAI_MIL_DTYPE_I32;
    bin.tensors[2].ndims = 2u;
    bin.tensors[2].shape[0] = 4u; bin.tensors[2].shape[1] = 8u;

    snprintf(bin.nodes[0].name, ERHAI_MIL_MAX_NAME, "mm0");
    bin.nodes[0].op = ERHAI_MIL_OP_MATMUL;
    bin.nodes[0].in0 = 0u; bin.nodes[0].in1 = UINT32_MAX; bin.nodes[0].out = 1u;
    bin.nodes[0].M = 4u; bin.nodes[0].N = 8u; bin.nodes[0].K = 16u;
    bin.nodes[0].quant_type = ERHAI_QUANT_I8;
    bin.nodes[0].weights_offset = 0u; bin.nodes[0].weights_len = 8u * 16u;

    snprintf(bin.nodes[1].name, ERHAI_MIL_MAX_NAME, "relu0");
    bin.nodes[1].op = ERHAI_MIL_OP_RELU;
    bin.nodes[1].in0 = 1u; bin.nodes[1].in1 = UINT32_MAX; bin.nodes[1].out = 2u;

    int8_t w[8 * 16];
    int8_t x[4 * 16];
    int32_t y[4 * 8];
    for (size_t i = 0; i < sizeof(w); ++i) w[i] = (int8_t)((int)(i % 7u) - 3);
    for (size_t i = 0; i < sizeof(x); ++i) x[i] = (int8_t)((int)(i % 5u) - 2);

    memset(&cd, 0, sizeof(cd));
    cd.ir_data = &bin;
    cd.ir_len = (uint32_t)sizeof(bin);
    cd.ir_format = ERHAI_MIL_FMT_AUTO;
    cd.weights_data = w;
    cd.weights_len = (uint32_t)sizeof(w);
    cd.gate = erhai_mil_gate_default();

    assert(erhai_mil_compile(&cd, &g, &rep) == 0);
    assert(rep.cdsp_ml_nodes == 1u && rep.cpu_nodes == 1u);

    memset(&ed, 0, sizeof(ed));
    ed.num_inputs = 1u; ed.num_outputs = 1u;
    ed.inputs[0].host_ptr = x; ed.inputs[0].len = sizeof(x);
    ed.outputs[0].host_ptr = y; ed.outputs[0].len = sizeof(y);
    assert(erhai_mil_eval(g, &ed, NULL, &st) == 0);
    for (size_t i = 0; i < 32u; ++i) assert(y[i] >= 0);
    erhai_mil_destroy(g);
}

/* Mock backend to test accuracy-gated fallback (normal / NaN / err / backend failure) */
typedef struct {
    const uint8_t *weights;
    int            force_fail;
} mock_be_t;

static int mock_run_llm_gemv(void *ctx, const erhai_llm_gemv_cfg_t *cfg,
                             uint32_t w_off, uint32_t w_len,
                             const erhai_mil_tensor_view_t *x_t,
                             const erhai_mil_tensor_view_t *y_t,
                             uint64_t *out_dsp_us) {
    (void)w_len;
    mock_be_t *b = (mock_be_t *)ctx;
    if (out_dsp_us) *out_dsp_us = 42u;
    if (b->force_fail) return EIO;
    erhai_llm_ref_gemv_q4_0(b->weights + w_off, (const float *)x_t->host_ptr,
                            (float *)y_t->host_ptr, cfg->N, cfg->K);
    return 0;
}

static void test_accuracy_gate_and_fallback(void) {
    const uint32_t D = 64u;
    size_t w_sz = erhai_llm_matrix_bytes(D, D, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
    uint8_t *w = (uint8_t *)calloc(1u, w_sz);
    float x[64], y_ref[64], y_got[64];
    uint32_t seed = 0x999u;
    for (uint32_t i = 0; i < D; ++i) x[i] = erhai_llm_rand_f32(&seed, 0.5f);
    erhai_llm_fill_q4_0_matrix(w, D, D, &seed, 0.05f);

    char ir[256];
    int ir_len = snprintf(ir, sizeof(ir),
                          "input %%x : f32[1,%u]\n"
                          "%%y = linear(%%x, M=1, N=%u, K=%u, quant=q4_0, w_off=0, w_len=%zu)\n"
                          "output %%y\n", D, D, D, w_sz);

    erhai_mil_compile_desc_t cd = { ir, (uint32_t)ir_len, ERHAI_MIL_FMT_MIL_TEXT,
                                    w, (uint32_t)w_sz, 0u, erhai_mil_gate_default() };
    erhai_mil_graph_t *g = NULL;
    erhai_mil_compile_report_t rep;
    assert(erhai_mil_compile(&cd, &g, &rep) == 0);
    assert(rep.cdsp_llm_nodes == 1u);

    erhai_mil_eval_desc_t ed;
    memset(&ed, 0, sizeof(ed));
    ed.num_inputs = 1u; ed.num_outputs = 1u;
    ed.inputs[0].host_ptr = x; ed.inputs[0].len = sizeof(x);
    ed.outputs[0].host_ptr = y_ref; ed.outputs[0].len = sizeof(y_ref);
    ed.flags = ERHAI_MIL_EVAL_FLAG_FORCE_CPU;
    assert(erhai_mil_eval(g, &ed, NULL, NULL) == 0);

    mock_be_t mctx = { w, 0 };
    erhai_mil_backend_t be = { &mctx, NULL, mock_run_llm_gemv, NULL };
    erhai_mil_eval_stats_t st;

    /* 1. Normal CDSP pass */
    ed.outputs[0].host_ptr = y_got;
    ed.flags = 0u;
    assert(erhai_mil_eval(g, &ed, &be, &st) == 0);
    assert(st.cdsp_nodes_run == 1u && st.gate_fallbacks == 0u && st.worst_cos > 0.9999f);

    /* 2. NaN injection -> automatic CPU fallback */
    ed.flags = ERHAI_MIL_EVAL_FLAG_INJECT_NAN;
    assert(erhai_mil_eval(g, &ed, &be, &st) == 0);
    assert(st.gate_fallbacks == 1u && st.last_fallback_reason == ERHAI_MIL_FALLBACK_NAN_INF);
    for (uint32_t i = 0; i < D; ++i) assert(fabsf(y_got[i] - y_ref[i]) < 1e-6f);

    /* 3. Error injection -> automatic CPU fallback */
    ed.flags = ERHAI_MIL_EVAL_FLAG_INJECT_ERR;
    assert(erhai_mil_eval(g, &ed, &be, &st) == 0);
    assert(st.gate_fallbacks == 1u && st.last_fallback_reason == ERHAI_MIL_FALLBACK_ACCURACY);
    for (uint32_t i = 0; i < D; ++i) assert(fabsf(y_got[i] - y_ref[i]) < 1e-6f);

    /* 4. Backend failure -> automatic CPU fallback */
    mctx.force_fail = 1;
    ed.flags = 0u;
    assert(erhai_mil_eval(g, &ed, &be, &st) == 0);
    assert(st.backend_fallbacks == 1u && st.last_fallback_reason == ERHAI_MIL_FALLBACK_BACKEND_ERR);
    for (uint32_t i = 0; i < D; ++i) assert(fabsf(y_got[i] - y_ref[i]) < 1e-6f);

    erhai_mil_destroy(g);
    free(w);
}

int main(int argc, char **argv) {
    test_malformed_inputs();
    test_all_13_ops_and_binary_ir();
    test_accuracy_gate_and_fallback();

    /* If daemon & bench binaries are supplied, run full --mock daemon graph lifecycle test. */
    if (argc >= 4) {
        const char *npud_bin = argv[1];
        const char *bench_bin = argv[2];
        const char *sock = argv[3];

        unlink(sock);
        pid_t dpid = fork();
        assert(dpid >= 0);
        if (dpid == 0) {
            execl(npud_bin, npud_bin, "--mock", "--socket", sock, "--idle-ms", "5000", (char *)NULL);
            _exit(127);
        }

        int ready = 0;
        for (int i = 0; i < 60; ++i) {
            int fd = erhai_npud_connect(sock);
            if (fd >= 0) { close(fd); ready = 1; break; }
            sleep_ms(50u);
        }
        assert(ready == 1);

        pid_t bpid = fork();
        assert(bpid >= 0);
        if (bpid == 0) {
            execl(bench_bin, bench_bin,
                  "--socket", sock,
                  "--rounds", "2",
                  "--iters", "3",
                  "--dim", "256",
                  "--clients", "2",
                  "--inline",
                  (char *)NULL);
            _exit(127);
        }
        int bst = 0;
        assert(waitpid(bpid, &bst, 0) == bpid);
        assert(WIFEXITED(bst) && WEXITSTATUS(bst) == 0);

        assert(kill(dpid, SIGTERM) == 0);
        int dst = 0;
        assert(waitpid(dpid, &dst, 0) == dpid);
        assert(WIFEXITED(dst) && WEXITSTATUS(dst) == 0);

        struct stat sb;
        assert(stat(sock, &sb) != 0);
    }

    /* Test Core ML MLProgram (model.mil + weight.bin BLOBFILE) FP16 linear/relu parser */
    {
        const char *mil_ok =
            "program(1.0)\n"
            "{\n"
            "    func main<ios16>(tensor<fp16, [64, 256]> image) {\n"
            "        tensor<fp16, [256, 256]> fc_0_w = const()[name = tensor<string, []>(\"fc_0_w\"), val = tensor<fp16, [256, 256]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), offset = tensor<uint64, []>(64)))];\n"
            "        tensor<fp16, [256]> fc_0_b = const()[name = tensor<string, []>(\"fc_0_b\"), val = tensor<fp16, [256]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), offset = tensor<uint64, []>(131200)))];\n"
            "        tensor<fp16, [64, 256]> fc_0 = linear(bias = fc_0_b, weight = fc_0_w, x = image)[name = tensor<string, []>(\"fc_0\")];\n"
            "        tensor<fp16, [64, 256]> act_0 = relu(x = fc_0)[name = tensor<string, []>(\"act_0\")];\n"
            "        tensor<fp16, [128, 256]> feat_w = const()[name = tensor<string, []>(\"feat_w\"), val = tensor<fp16, [128, 256]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), offset = tensor<uint64, []>(131776)))];\n"
            "        tensor<fp16, [128]> feat_b = const()[name = tensor<string, []>(\"feat_b\"), val = tensor<fp16, [128]>(BLOBFILE(path = tensor<string, []>(\"@model_path/weights/weight.bin\"), offset = tensor<uint64, []>(197376)))];\n"
            "        tensor<fp16, [64, 128]> features = linear(bias = feat_b, weight = feat_w, x = act_0)[name = tensor<string, []>(\"features\")];\n"
            "    } -> (features);\n"
            "}\n";

        /* Validate-only mode (weight_bin == NULL, used by SEL17) */
        erhai_ml_mlp_plan_t plan;
        erhai_mil_mlprogram_info_t info;
        assert(erhai_mil_parse_mlprogram_mlp(mil_ok, strlen(mil_ok), NULL, 0u,
                                             &plan, NULL, NULL, &info) == 0);
        assert(plan.M == 64u && plan.num_layers == 2u);
        assert(plan.layers[0].K == 256u && plan.layers[0].N == 256u &&
               plan.layers[0].fused_relu == 1u && plan.layers[0].has_bias == 1u);
        assert(plan.layers[1].K == 256u && plan.layers[1].N == 128u &&
               plan.layers[1].fused_relu == 0u && plan.layers[1].has_bias == 1u);
        assert(info.num_linear_ops == 2u && info.num_relu_ops == 1u && info.num_total_ops == 3u);
        assert(strcmp(info.in_name, "image") == 0 && strcmp(info.out_name, "features") == 0);

        /* Full BLOBFILE extraction + HMX Croton packing */
        const size_t wbin_len = 197376u + 64u + 128u * 2u;
        uint8_t *wbin = (uint8_t *)calloc(1u, wbin_len);
        assert(wbin != NULL);
        const uint64_t offs[4] = { 64u, 131200u, 131776u, 197376u };
        const uint64_t szs[4]  = { 256u * 256u * 2u, 256u * 2u, 128u * 256u * 2u, 128u * 2u };
        for (int i = 0; i < 4; ++i) {
            uint32_t sentinel = 0xDEADBEEFu;
            uint64_t dsz = szs[i];
            uint64_t doff = offs[i] + 64u;
            memcpy(wbin + offs[i], &sentinel, 4u);
            memcpy(wbin + offs[i] + 8u, &dsz, 8u);
            memcpy(wbin + offs[i] + 16u, &doff, 8u);
            /* Fill with FP16 0.25 (0x3400) */
            uint16_t *dst = (uint16_t *)(wbin + doff);
            for (size_t e = 0; e < dsz / 2u; ++e) dst[e] = 0x3400u;
        }

        uint8_t *packed = NULL;
        uint32_t packed_len = 0u;
        assert(erhai_mil_parse_mlprogram_mlp(mil_ok, strlen(mil_ok), wbin, wbin_len,
                                             &plan, &packed, &packed_len, &info) == 0);
        assert(packed != NULL && packed_len > 0u);
        assert(plan.layers[0].w_off != 0u && plan.layers[0].w_hmx_off != 0u && plan.layers[0].b_off != 0u);
        assert(plan.layers[1].w_off != 0u && plan.layers[1].w_hmx_off != 0u && plan.layers[1].b_off != 0u);
        free(packed);
        free(wbin);

        /* Unsupported op must fail-closed with -ENOTSUP */
        const char *mil_bad =
            "program(1.0) { func main<ios16>(tensor<fp16, [64, 256]> x) { "
            "tensor<fp16, [64, 256]> y = softmax(x = x)[name = tensor<string, []>(\"y\")]; "
            "} -> (y); }";
        assert(erhai_mil_parse_mlprogram_mlp(mil_bad, strlen(mil_bad), NULL, 0u,
                                             &plan, NULL, NULL, &info) == -ENOTSUP);

        /* Core ML / Espresso program(1.3) with tensor_buffer + inline BLOBFILE */
        const char *mil_v13 =
            "program(1.3)\n"
            "{\n"
            "    func main<ios17>(tensor_buffer<fp16, shape=[64, 256]> image) {\n"
            "        tensor<fp16, [64, 256]> image_t = tensor_buffer_to_tensor<ios17>(input = image)[name = string(\"in_t\")];\n"
            "        tensor<fp16, [64, 256]> fc_0 = linear(bias = tensor<fp16, [256]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(131200))), weight = tensor<fp16, [256, 256]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64))), x = image_t)[name = string(\"fc_0\")];\n"
            "        tensor<fp16, [64, 256]> act_0 = relu(x = fc_0)[name = string(\"act_0\")];\n"
            "        tensor<fp16, [64, 128]> feat_t = linear(bias = tensor<fp16, [128]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(197376))), weight = tensor<fp16, [128, 256]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(131776))), x = act_0)[name = string(\"features\")];\n"
            "        tensor_buffer<fp16, shape=[64, 128]> features = tensor_to_tensor_buffer<ios17>(input = feat_t)[name = string(\"out_t\")];\n"
            "    } -> (features);\n"
            "}\n";

        assert(erhai_mil_parse_mlprogram_mlp(mil_v13, strlen(mil_v13), NULL, 0u,
                                             &plan, NULL, NULL, &info) == 0);
        assert(plan.M == 64u && plan.num_layers == 2u);
        assert(plan.layers[0].K == 256u && plan.layers[0].N == 256u &&
               plan.layers[0].fused_relu == 1u && plan.layers[0].has_bias == 1u);
        assert(plan.layers[1].K == 256u && plan.layers[1].N == 128u &&
               plan.layers[1].fused_relu == 0u && plan.layers[1].has_bias == 1u);
        assert(strcmp(info.in_name, "image") == 0 && strcmp(info.out_name, "features") == 0);
    }

    /* MLProgram Vision DAG parser tests (MobileNetV2 inverted residual + BN fold + U-Net ops) */
    {
        /* Build a BLOBFILE with weights for:
         * 0: conv3x3 w [8, 3, 3, 3] = 216 elems (432 B)
         * 1: bn gamma/beta/mean/var [8] each (16 B each)
         * 2: pw1 w [16, 8, 1, 1] = 128 elems (256 B)
         * 3: dw w [16, 1, 3, 3] = 144 elems (288 B)
         * 4: pw2 w [8, 16, 1, 1] = 128 elems (256 B)
         * 5: fc w [4, 8] = 32 elems (64 B)
         * 6: fc b [4] = 4 elems (8 B)
         */
        const size_t wbin_len = 65536u;
        uint8_t *wbin = (uint8_t *)calloc(1u, wbin_len);
        assert(wbin != NULL);
        const uint64_t offs[10] = {
            64u, 1024u, 1280u, 1536u, 1792u, 2048u, 3072u, 4096u, 5120u, 5376u
        };
        const uint64_t szs[10] = {
            216u * 2u, 8u * 2u, 8u * 2u, 8u * 2u, 8u * 2u,
            128u * 2u, 144u * 2u, 128u * 2u, 32u * 2u, 4u * 2u
        };
        const uint16_t vals[10] = {
            0x3000u, /* 0.125 */
            0x3C00u, /* bn gamma = 1.0 */
            0x2E66u, /* bn beta = ~0.1 */
            0x0000u, /* bn mean = 0.0 */
            0x3C00u, /* bn var = 1.0 */
            0x3000u, /* pw1 w */
            0x3000u, /* dw w */
            0x3000u, /* pw2 w */
            0x3000u, /* fc w */
            0x0000u  /* fc b */
        };
        for (int i = 0; i < 10; ++i) {
            uint32_t sentinel = 0xDEADBEEFu;
            uint64_t dsz = szs[i];
            uint64_t doff = offs[i] + 64u;
            memcpy(wbin + offs[i], &sentinel, 4u);
            memcpy(wbin + offs[i] + 8u, &dsz, 8u);
            memcpy(wbin + offs[i] + 16u, &doff, 8u);
            uint16_t *dst = (uint16_t *)(wbin + doff);
            for (size_t e = 0; e < dsz / 2u; ++e) dst[e] = vals[i];
        }

        const char *mil_vis =
            "program(1.3)\n"
            "{\n"
            "    func main<ios17>(tensor<fp16, [1, 3, 16, 16]> x) {\n"
            "        tensor<fp16, [1, 8, 8, 8]> c0 = conv(dilations = [1, 1], groups = 1, pad = [1, 1, 1, 1], pad_type = \"custom\", strides = [2, 2], weight = tensor<fp16, [8, 3, 3, 3]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(64))), x = x)[name = \"c0\"];\n"
            "        tensor<fp16, [1, 8, 8, 8]> bn0 = batch_norm(beta = tensor<fp16, [8]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1280))), epsilon = fp16(0.001), gamma = tensor<fp16, [8]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1024))), mean = tensor<fp16, [8]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1536))), variance = tensor<fp16, [8]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1792))), x = c0)[name = \"bn0\"];\n"
            "        tensor<fp16, [1, 8, 8, 8]> a0 = clip(alpha = fp16(0.0), beta = fp16(6.0), x = bn0)[name = \"a0\"];\n"
            "        tensor<fp16, [1, 16, 8, 8]> pw1 = conv(dilations = [1, 1], groups = 1, pad = [0, 0, 0, 0], pad_type = \"valid\", strides = [1, 1], weight = tensor<fp16, [16, 8, 1, 1]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(2048))), x = a0)[name = \"pw1\"];\n"
            "        tensor<fp16, [1, 16, 8, 8]> a1 = relu6(x = pw1)[name = \"a1\"];\n"
            "        tensor<fp16, [1, 16, 8, 8]> dw = conv(dilations = [1, 1], groups = 16, pad = [1, 1, 1, 1], pad_type = \"custom\", strides = [1, 1], weight = tensor<fp16, [16, 1, 3, 3]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(3072))), x = a1)[name = \"dw\"];\n"
            "        tensor<fp16, [1, 16, 8, 8]> a2 = relu6(x = dw)[name = \"a2\"];\n"
            "        tensor<fp16, [1, 8, 8, 8]> pw2 = conv(dilations = [1, 1], groups = 1, pad = [0, 0, 0, 0], pad_type = \"valid\", strides = [1, 1], weight = tensor<fp16, [8, 16, 1, 1]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(4096))), x = a2)[name = \"pw2\"];\n"
            "        tensor<fp16, [1, 8, 8, 8]> res = add(x = a0, y = pw2)[name = \"res\"];\n"
            "        tensor<fp16, [1, 8, 1, 1]> gap = reduce_mean(axes = [2, 3], keep_dims = true, x = res)[name = \"gap\"];\n"
            "        tensor<fp16, [1, 8]> flat = reshape(shape = [1, 8], x = gap)[name = \"flat\"];\n"
            "        tensor<fp16, [1, 4]> logits = linear(bias = tensor<fp16, [4]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(5376))), weight = tensor<fp16, [4, 8]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(5120))), x = flat)[name = \"logits\"];\n"
            "        tensor<fp16, [1, 4]> probs = softmax(axis = -1, x = logits)[name = \"probs\"];\n"
            "    } -> (probs);\n"
            "}\n";

        erhai_ml_vis_plan_t vplan;
        erhai_mil_vision_info_t vinfo;
        uint8_t *vpacked = NULL;
        uint32_t vpacked_len = 0u;
        assert(erhai_mil_parse_mlprogram_vision(mil_vis, strlen(mil_vis), wbin, wbin_len,
                                                &vplan, &vpacked, &vpacked_len, &vinfo) == 0);
        assert(vpacked != NULL && vpacked_len > 0u);
        assert(vplan.in_C == 3u && vplan.in_H == 16u && vplan.in_W == 16u);
        assert(vplan.out_C == 4u && vplan.out_H == 1u && vplan.out_W == 1u);
        /* BN folded into c0, clip/relu6 fused into c0/pw1/dw, reshape aliased:
         * ops = c0(CONV3X3+RELU6), pw1(PW1X1+RELU6), dw(DW3X3+RELU6), pw2(PW1X1),
         *       res(ADD), gap(GAP), logits(LINEAR), probs(SOFTMAX) = 8 ops */
        assert(vplan.num_ops == 8u);
        assert(vplan.ops[0].op == ERHAI_ML_VIS_OP_CONV3X3 && vplan.ops[0].act == ERHAI_ML_VIS_ACT_RELU6 && vplan.ops[0].has_bias == 1u);
        assert(vplan.ops[1].op == ERHAI_ML_VIS_OP_PW1X1 && vplan.ops[1].act == ERHAI_ML_VIS_ACT_RELU6);
        assert(vplan.ops[2].op == ERHAI_ML_VIS_OP_DW3X3 && vplan.ops[2].act == ERHAI_ML_VIS_ACT_RELU6);
        assert(vplan.ops[3].op == ERHAI_ML_VIS_OP_PW1X1);
        assert(vplan.ops[4].op == ERHAI_ML_VIS_OP_ADD);
        assert(vplan.ops[5].op == ERHAI_ML_VIS_OP_GAP);
        assert(vplan.ops[6].op == ERHAI_ML_VIS_OP_LINEAR);
        assert(vplan.ops[7].op == ERHAI_ML_VIS_OP_SOFTMAX);
        assert(vplan.num_slots <= ERHAI_ML_VIS_MAX_TENSORS);
        assert(strcmp(vinfo.in_name, "x") == 0 && strcmp(vinfo.out_name, "probs") == 0);
        free(vpacked);

        /* Vision U-Net foreground matting ops (upsample + concat + resize_bilinear + sigmoid) */
        const char *mil_unet =
            "program(1.3)\n"
            "{\n"
            "    func main<ios17>(tensor<fp16, [1, 3, 16, 16]> img) {\n"
            "        tensor<fp16, [1, 8, 8, 8]> enc = conv(dilations = [1, 1], groups = 1, pad = [1, 1, 1, 1], pad_type = \"custom\", strides = [2, 2], weight = tensor<fp16, [8, 3, 3, 3]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(64))), x = img)[name = \"enc\"];\n"
            "        tensor<fp16, [1, 8, 8, 8]> enc_a = silu(x = enc)[name = \"enc_a\"];\n"
            "        tensor<fp16, [1, 8, 16, 16]> up1 = upsample_nearest_neighbor(scale_factor_height = 2, scale_factor_width = 2, x = enc_a)[name = \"up1\"];\n"
            "        tensor<fp16, [1, 16, 16, 16]> cat = concat(axis = 1, values = (up1, up1))[name = \"cat\"];\n"
            "        tensor<fp16, [1, 8, 16, 16]> dec = conv(dilations = [1, 1], groups = 1, pad = [0, 0, 0, 0], pad_type = \"valid\", strides = [1, 1], weight = tensor<fp16, [8, 16, 1, 1]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(4096))), x = cat)[name = \"dec\"];\n"
            "        tensor<fp16, [1, 8, 32, 32]> up2 = resize_bilinear(target_size_height = 32, target_size_width = 32, x = dec)[name = \"up2\"];\n"
            "        tensor<fp16, [1, 8, 32, 32]> mask = sigmoid(x = up2)[name = \"mask\"];\n"
            "    } -> (mask);\n"
            "}\n";

        vpacked = NULL; vpacked_len = 0u;
        assert(erhai_mil_parse_mlprogram_vision(mil_unet, strlen(mil_unet), wbin, wbin_len,
                                                &vplan, &vpacked, &vpacked_len, &vinfo) == 0);
        assert(vpacked != NULL && vpacked_len > 0u);
        assert(vplan.out_C == 8u && vplan.out_H == 32u && vplan.out_W == 32u);
        assert(vplan.ops[1].op == ERHAI_ML_VIS_OP_UPSAMPLE_NEAREST);
        assert(vplan.ops[2].op == ERHAI_ML_VIS_OP_CONCAT_C);
        assert(vplan.ops[4].op == ERHAI_ML_VIS_OP_RESIZE_BILINEAR);
        assert(vplan.ops[5].op == ERHAI_ML_VIS_OP_ACT && vplan.ops[5].act == ERHAI_ML_VIS_ACT_SIGMOID);
        free(vpacked);

        /* Fail-closed on unsupported op */
        const char *mil_vis_bad =
            "program(1.3)\n"
            "{\n"
            "    func main<ios17>(tensor<fp16, [1, 3, 8, 8]> img) {\n"
            "        tensor<fp16, [1, 3, 8, 8]> y = sin(x = img)[name = \"y\"];\n"
            "    } -> (y);\n"
            "}\n";
        assert(erhai_mil_parse_mlprogram_vision(mil_vis_bad, strlen(mil_vis_bad), wbin, wbin_len,
                                                &vplan, NULL, NULL, &vinfo) == -ENOTSUP);

        /* PR #6: Transformer Block MIL (layer_norm, linear, reshape, transpose, matmul, scalar mul, softmax, add, gelu) */
        {
            const size_t tw_len = 65536u;
            uint8_t *tw = (uint8_t *)calloc(1u, tw_len);
            assert(tw != NULL);
            /* Pack blob headers at offsets 64, 1024, 2048, 8192, 16384, 24576 */
            const uint32_t toffs[6] = { 64u, 1024u, 2048u, 8192u, 16384u, 24576u };
            const uint32_t tszs[6]  = { 800u, 800u, 2048u, 2048u, 2048u, 2048u };
            for (int i = 0; i < 6; ++i) {
                uint32_t sentinel = 0xDEADBEEFu;
                uint64_t dsz = tszs[i];
                uint64_t doff = toffs[i] + 64u;
                memcpy(tw + toffs[i], &sentinel, 4u);
                memcpy(tw + toffs[i] + 8u, &dsz, 8u);
                memcpy(tw + toffs[i] + 16u, &doff, 8u);
                uint16_t *dst = (uint16_t *)(tw + doff);
                for (size_t e = 0; e < dsz / 2u; ++e) dst[e] = (i == 0) ? 0x3C00u : 0x2C00u;
            }
            const char *mil_vit =
                "program(1.3)\n"
                "{\n"
                "    func main<ios17>(tensor<fp16, [1, 16, 32]> x) {\n"
                "        tensor<fp16, [1, 16, 32]> ln1 = layer_norm(axes = [-1], beta = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1024))), epsilon = fp16(1e-05), gamma = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(64))), x = x)[name = \"ln1\"];\n"
                "        tensor<fp16, [1, 16, 32]> q = linear(bias = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), weight = tensor<fp16, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(2048))), x = ln1)[name = \"q\"];\n"
                "        tensor<fp16, [1, 16, 32]> k = linear(bias = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), weight = tensor<fp16, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(2048))), x = ln1)[name = \"k\"];\n"
                "        tensor<fp16, [1, 16, 32]> v = linear(bias = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), weight = tensor<fp16, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(2048))), x = ln1)[name = \"v\"];\n"
                "        tensor<fp16, [1, 16, 2, 16]> qr = reshape(shape = [1, 16, 2, 16], x = q)[name = \"qr\"];\n"
                "        tensor<fp16, [1, 16, 2, 16]> kr = reshape(shape = [1, 16, 2, 16], x = k)[name = \"kr\"];\n"
                "        tensor<fp16, [1, 16, 2, 16]> vr = reshape(shape = [1, 16, 2, 16], x = v)[name = \"vr\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> qt = transpose(perm = [0, 2, 1, 3], x = qr)[name = \"qt\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> kt = transpose(perm = [0, 2, 1, 3], x = kr)[name = \"kt\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> vt = transpose(perm = [0, 2, 1, 3], x = vr)[name = \"vt\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> sc = matmul(transpose_x = false, transpose_y = true, x = qt, y = kt)[name = \"sc\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> scs = mul(x = sc, y = fp16(0.25))[name = \"scs\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> pr = softmax(axis = -1, x = scs)[name = \"pr\"];\n"
                "        tensor<fp16, [1, 2, 16, 16]> av = matmul(transpose_x = false, transpose_y = false, x = pr, y = vt)[name = \"av\"];\n"
                "        tensor<fp16, [1, 16, 2, 16]> avt = transpose(perm = [0, 2, 1, 3], x = av)[name = \"avt\"];\n"
                "        tensor<fp16, [1, 16, 32]> avf = reshape(shape = [1, 16, 32], x = avt)[name = \"avf\"];\n"
                "        tensor<fp16, [1, 16, 32]> proj = linear(bias = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), weight = tensor<fp16, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(2048))), x = avf)[name = \"proj\"];\n"
                "        tensor<fp16, [1, 16, 32]> r1 = add(x = x, y = proj)[name = \"r1\"];\n"
                "        tensor<fp16, [1, 16, 32]> ln2 = layer_norm(axes = [-1], beta = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1024))), epsilon = fp16(1e-05), gamma = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(64))), x = r1)[name = \"ln2\"];\n"
                "        tensor<fp16, [1, 16, 32]> fc1 = linear(bias = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), weight = tensor<fp16, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(16384))), x = ln2)[name = \"fc1\"];\n"
                "        tensor<fp16, [1, 16, 32]> ge = gelu(mode = \"EXACT\", x = fc1)[name = \"ge\"];\n"
                "        tensor<fp16, [1, 16, 32]> fc2 = linear(bias = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), weight = tensor<fp16, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(16384))), x = ge)[name = \"fc2\"];\n"
                "        tensor<fp16, [1, 16, 32]> out = add(x = r1, y = fc2)[name = \"out\"];\n"
                "    } -> (out);\n"
                "}\n";

            vpacked = NULL; vpacked_len = 0u;
            assert(erhai_mil_parse_mlprogram_vision(mil_vit, strlen(mil_vit), tw, tw_len,
                                                    &vplan, &vpacked, &vpacked_len, &vinfo) == 0);
            assert(vpacked != NULL && vpacked_len > 0u);
            assert(vplan.in_is_nchw == 0u && vplan.out_is_nchw == 0u);
            assert(vplan.in_C == 32u && vplan.in_W == 16u && vplan.out_C == 32u && vplan.out_W == 16u);
            assert(vplan.ops[0].op == ERHAI_ML_VIS_OP_LAYER_NORM);
            assert(vplan.ops[1].op == ERHAI_ML_VIS_OP_LINEAR && vplan.ops[1].w_hmx_off > 0u);
            free(vpacked);

            /* PR #6: UNet Decoder MIL with conv_transpose(2x2 s=2) + BN folding + concat + resize_nearest_neighbor */
            const char *mil_unet_dec =
                "program(1.3)\n"
                "{\n"
                "    func main<ios17>(tensor<fp16, [1, 3, 16, 16]> img) {\n"
                "        tensor<fp16, [1, 8, 16, 16]> c1 = conv(dilations = [1, 1], groups = 1, pad = [1, 1, 1, 1], pad_type = \"custom\", strides = [1, 1], weight = tensor<fp16, [8, 3, 3, 3]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(64))), x = img)[name = \"c1\"];\n"
                "        tensor<fp16, [1, 8, 16, 16]> s1 = silu(x = c1)[name = \"s1\"];\n"
                "        tensor<fp16, [1, 8, 8, 8]> dn = conv(dilations = [1, 1], groups = 1, pad = [1, 1, 1, 1], pad_type = \"custom\", strides = [2, 2], weight = tensor<fp16, [8, 8, 3, 3]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(8192))), x = s1)[name = \"dn\"];\n"
                "        tensor<fp16, [1, 8, 8, 8]> s2 = silu(x = dn)[name = \"s2\"];\n"
                "        tensor<fp16, [1, 8, 16, 16]> ct = conv_transpose(dilations = [1, 1], groups = 1, pad = [0, 0, 0, 0], pad_type = \"valid\", strides = [2, 2], weight = tensor<fp16, [8, 8, 2, 2]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(16384))), x = s2)[name = \"ct\"];\n"
                "        tensor<fp16, [1, 16, 16, 16]> cat = concat(axis = 1, values = (ct, s1))[name = \"cat\"];\n"
                "        tensor<fp16, [1, 16, 32, 32]> rnn = resize_nearest_neighbor(target_size_height = 32, target_size_width = 32, x = cat)[name = \"rnn\"];\n"
                "        tensor<fp16, [1, 8, 32, 32]> out = conv(dilations = [1, 1], groups = 1, pad = [0, 0, 0, 0], pad_type = \"valid\", strides = [1, 1], weight = tensor<fp16, [8, 16, 1, 1]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(24576))), x = rnn)[name = \"out\"];\n"
                "        tensor<fp16, [1, 8, 32, 32]> outs = silu(x = out)[name = \"outs\"];\n"
                "    } -> (outs);\n"
                "}\n";
            vpacked = NULL; vpacked_len = 0u;
            assert(erhai_mil_parse_mlprogram_vision(mil_unet_dec, strlen(mil_unet_dec), tw, tw_len,
                                                    &vplan, &vpacked, &vpacked_len, &vinfo) == 0);
            assert(vpacked != NULL && vpacked_len > 0u);
            assert(vplan.in_is_nchw == 1u && vplan.out_is_nchw == 1u);
            assert(vplan.ops[2].op == ERHAI_ML_VIS_OP_CONV_TRANSPOSE && vplan.ops[2].w_hmx_off > 0u);
            assert(vplan.ops[3].op == ERHAI_ML_VIS_OP_CONCAT_C);
            assert(vplan.ops[4].op == ERHAI_ML_VIS_OP_UPSAMPLE_NEAREST);
            assert(vplan.ops[5].op == ERHAI_ML_VIS_OP_PW1X1 && vplan.ops[5].act == ERHAI_ML_VIS_ACT_SILU);
            free(vpacked);

            /* Fail-closed MIL tests: bad softmax axis, bad concat axis, bad transpose perm */
            const char *mil_bad_sm =
                "program(1.3)\n{\n func main<ios17>(tensor<fp16, [1, 8, 16]> x) {\n"
                "  tensor<fp16, [1, 8, 16]> y = softmax(axis = 1, x = x)[name = \"y\"];\n"
                " } -> (y);\n}\n";
            assert(erhai_mil_parse_mlprogram_vision(mil_bad_sm, strlen(mil_bad_sm), tw, tw_len,
                                                    &vplan, NULL, NULL, &vinfo) == -ENOTSUP);

            const char *mil_bad_perm =
                "program(1.3)\n{\n func main<ios17>(tensor<fp16, [1, 4, 8, 16]> x) {\n"
                "  tensor<fp16, [1, 4, 8, 16]> y = transpose(perm = [0, 1, 1, 3], x = x)[name = \"y\"];\n"
                " } -> (y);\n}\n";
            assert(erhai_mil_parse_mlprogram_vision(mil_bad_perm, strlen(mil_bad_perm), tw, tw_len,
                                                    &vplan, NULL, NULL, &vinfo) == -EINVAL);

            /* PR #9: Apple Intelligence ios18 quantized Transformer Block:
             * 4-bit constexpr_lut_to_dense + 4-bit constexpr_blockwise_shift_scale +
             * ios18 decomposed RMSNorm fusion + native SDPA + cast + expand_dims + squeeze +
             * slice_by_size + 2 inputs (x, attn_mask) + 2 outputs (out, out_slice) */
            {
                const size_t qlen = 65536u;
                uint8_t *qw = (uint8_t *)calloc(1u, qlen);
                assert(qw != NULL);
                /* Blob 0 @ 64: LUT indices [32, 32] uint4 -> 512 bytes (data_type=11) */
                uint8_t *b0 = qw + 64u;
                *(uint32_t *)(b0 + 0) = 0xDEADBEEFu;
                *(uint32_t *)(b0 + 4) = 11u;
                *(uint64_t *)(b0 + 8) = 512u;
                *(uint64_t *)(b0 + 16) = 64u + 64u;
                for (uint32_t i = 0u; i < 512u; ++i) b0[64u + i] = (uint8_t)(((i * 3u) & 0xFu) | ((((i * 5u + 1u) & 0xFu) << 4)));
                /* Blob 1 @ 1024: LUT table [1, 1, 16, 1] fp16 -> 32 bytes (data_type=1) */
                uint8_t *b1 = qw + 1024u;
                *(uint32_t *)(b1 + 0) = 0xDEADBEEFu;
                *(uint32_t *)(b1 + 4) = 1u;
                *(uint64_t *)(b1 + 8) = 32u;
                *(uint64_t *)(b1 + 16) = 1024u + 64u;
                uint16_t *lut_tbl = (uint16_t *)(b1 + 64u);
                for (uint32_t i = 0u; i < 16u; ++i) lut_tbl[i] = mil_test_f32_to_fp16(-0.15f + 0.02f * (float)i);
                /* Blob 2 @ 2048: Blockwise uint4 data [32, 32] -> 512 bytes (data_type=11) */
                uint8_t *b2 = qw + 2048u;
                *(uint32_t *)(b2 + 0) = 0xDEADBEEFu;
                *(uint32_t *)(b2 + 4) = 11u;
                *(uint64_t *)(b2 + 8) = 512u;
                *(uint64_t *)(b2 + 16) = 2048u + 64u;
                for (uint32_t i = 0u; i < 512u; ++i) b2[64u + i] = (uint8_t)(((i + 2u) & 0xFu) | ((((i + 7u) & 0xFu) << 4)));
                /* Blob 3 @ 3072: Blockwise scale [32, 2] fp16 -> 128 bytes */
                uint8_t *b3 = qw + 3072u;
                *(uint32_t *)(b3 + 0) = 0xDEADBEEFu;
                *(uint32_t *)(b3 + 4) = 1u;
                *(uint64_t *)(b3 + 8) = 128u;
                *(uint64_t *)(b3 + 16) = 3072u + 64u;
                uint16_t *sc_tbl = (uint16_t *)(b3 + 64u);
                for (uint32_t i = 0u; i < 64u; ++i) sc_tbl[i] = mil_test_f32_to_fp16(0.02f + 0.001f * (float)(i & 7u));
                /* Blob 4 @ 4096: Blockwise offset [32, 2] uint4 -> 32 bytes */
                uint8_t *b4 = qw + 4096u;
                *(uint32_t *)(b4 + 0) = 0xDEADBEEFu;
                *(uint32_t *)(b4 + 4) = 11u;
                *(uint64_t *)(b4 + 8) = 32u;
                *(uint64_t *)(b4 + 16) = 4096u + 64u;
                for (uint32_t i = 0u; i < 32u; ++i) b4[64u + i] = 0x88u;
                /* Blob 5 @ 5120: RMSNorm weight [32] fp16 -> 64 bytes */
                uint8_t *b5 = qw + 5120u;
                *(uint32_t *)(b5 + 0) = 0xDEADBEEFu;
                *(uint32_t *)(b5 + 4) = 1u;
                *(uint64_t *)(b5 + 8) = 64u;
                *(uint64_t *)(b5 + 16) = 5120u + 64u;
                uint16_t *rn_w = (uint16_t *)(b5 + 64u);
                for (uint32_t i = 0u; i < 32u; ++i) rn_w[i] = mil_test_f32_to_fp16(0.9f + 0.005f * (float)i);

                const char *mil_ai =
                    "program(1.3)\n"
                    "{\n"
                    "    func main<ios18>(tensor<fp16, [1, 8, 32]> x, tensor<fp16, [1, 1, 8, 8]> attn_mask) {\n"
                    "        tensor<uint4, [32, 32]> lut_idx = const()[val = tensor<uint4, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(64)))];\n"
                    "        tensor<fp16, [1, 1, 16, 1]> lut_tab = const()[val = tensor<fp16, [1, 1, 16, 1]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(1024)))];\n"
                    "        tensor<fp16, [32, 32]> w_lut = constexpr_lut_to_dense(indices = lut_idx, lut = lut_tab)[groupId = dict<uint32, uint64>({{2, 0}, {3, 1}}), name = \"w_lut\"];\n"
                    "        tensor<uint4, [32, 32]> bw_dat = const()[val = tensor<uint4, [32, 32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(2048)))];\n"
                    "        tensor<fp16, [32, 2]> bw_sc = const()[val = tensor<fp16, [32, 2]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(3072)))];\n"
                    "        tensor<uint4, [32, 2]> bw_off = const()[val = tensor<uint4, [32, 2]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(4096)))];\n"
                    "        tensor<fp16, [32, 32]> w_bw = constexpr_blockwise_shift_scale(data = bw_dat, offset = bw_off, scale = bw_sc)[name = \"w_bw\"];\n"
                    "        tensor<fp16, [32]> rn_gamma = const()[val = tensor<fp16, [32]>(BLOBFILE(path = \"@model_path/weights/weight.bin\", offset = uint64(5120)))];\n"
                    "        tensor<fp16, [1, 8, 32]> x_sq = mul(x = x, y = x)[name = \"x_sq\"];\n"
                    "        tensor<fp16, [1, 8, 1]> x_mean = reduce_mean(axes = [-1], keep_dims = true, x = x_sq)[name = \"x_mean\"];\n"
                    "        tensor<fp16, [1, 8, 1]> x_rsq = rsqrt(epsilon = fp16(1e-05), x = x_mean)[name = \"x_rsq\"];\n"
                    "        tensor<fp16, [1, 8, 32]> x_n = mul(x = x, y = x_rsq)[name = \"x_n\"];\n"
                    "        tensor<fp16, [1, 8, 32]> rn = mul(x = x_n, y = rn_gamma)[name = \"rn\"];\n"
                    "        tensor<fp16, [1, 8, 32]> qv = linear(weight = w_lut, x = rn)[name = \"qv\"];\n"
                    "        tensor<fp16, [1, 8, 2, 16]> q4 = reshape(shape = [1, 8, 2, 16], x = qv)[name = \"q4\"];\n"
                    "        tensor<fp16, [1, 2, 8, 16]> qt = transpose(perm = [0, 2, 1, 3], x = q4)[name = \"qt\"];\n"
                    "        tensor<fp16, [1, 2, 8, 16]> att = scaled_dot_product_attention(attn_mask = attn_mask, key = qt, query = qt, value = qt)[name = \"att\"];\n"
                    "        tensor<fp16, [1, 8, 2, 16]> at = transpose(perm = [0, 2, 1, 3], x = att)[name = \"at\"];\n"
                    "        tensor<fp16, [1, 8, 32]> af = reshape(shape = [1, 8, 32], x = at)[name = \"af\"];\n"
                    "        tensor<fp16, [1, 8, 32]> proj = linear(weight = w_bw, x = af)[name = \"proj\"];\n"
                    "        tensor<fp16, [1, 8, 32]> act = silu(x = proj)[name = \"act\"];\n"
                    "        tensor<fp16, [1, 8, 32]> out = add(x = x, y = act)[name = \"out\"];\n"
                    "        tensor<fp16, [1, 8, 32]> out_c = cast(dtype = \"fp16\", x = out)[name = \"out_c\"];\n"
                    "        tensor<fp16, [1, 1, 8, 32]> out_e = expand_dims(axes = [1], x = out_c)[name = \"out_e\"];\n"
                    "        tensor<fp16, [1, 8, 32]> out_sq = squeeze(axes = [1], x = out_e)[name = \"out_sq\"];\n"
                    "        tensor<fp16, [1, 4, 16]> out_sl = slice_by_size(begin = [0, 2, 8], size = [1, 4, 16], x = out_sq)[name = \"out_sl\"];\n"
                    "    } -> (out_sq, out_sl);\n"
                    "}\n";

                vpacked = NULL; vpacked_len = 0u;
                assert(erhai_mil_parse_mlprogram_vision(mil_ai, strlen(mil_ai), qw, qlen,
                                                        &vplan, &vpacked, &vpacked_len, &vinfo) == 0);
                assert(vpacked != NULL && vpacked_len > 0u);
                assert(vinfo.num_inputs == 2u && vinfo.num_outputs == 2u);
                assert(vinfo.num_quant_decompressed == 2u);
                assert(vinfo.num_rmsnorm_ops == 1u);
                assert(vinfo.num_sdpa_ops == 1u);
                assert(vplan.num_inputs == 2u && vplan.num_outputs == 2u);
                assert(vplan.ops[0].op == ERHAI_ML_VIS_OP_RMS_NORM);
                assert(vplan.ops[1].op == ERHAI_ML_VIS_OP_LINEAR && vplan.ops[1].w_hmx_off > 0u);

                /* Execute the parsed plan end-to-end on erhai_ml_skel_handle_invoke */
                vplan.in_row_strides[0] = 32u; vplan.in_plane_strides[0] = 256u; vplan.in_byte_offsets[0] = 0u;
                vplan.in_row_strides[1] = 8u;  vplan.in_plane_strides[1] = 64u;  vplan.in_byte_offsets[1] = 1024u;
                vplan.out_row_strides[0] = 32u; vplan.out_plane_strides[0] = 256u; vplan.out_byte_offsets[0] = 0u;
                vplan.out_row_strides[1] = 16u; vplan.out_plane_strides[1] = 64u;  vplan.out_byte_offsets[1] = 1024u;
                vplan.in_row_stride_elems = 32u; vplan.in_plane_stride_elems = 256u;
                vplan.out_row_stride_elems = 32u; vplan.out_plane_stride_elems = 256u;

                uint8_t *in_b = (uint8_t *)calloc(1u, 2048u);
                uint8_t *out_b = (uint8_t *)calloc(1u, 2048u);
                uint8_t *scr = (uint8_t *)calloc(1u, 65536u);
                erhai_ml_stats_t st;
                memset(&st, 0, sizeof(st));
                uint16_t *xin = (uint16_t *)in_b;
                uint16_t *min = (uint16_t *)(in_b + 1024u);
                for (uint32_t i = 0u; i < 256u; ++i) xin[i] = mil_test_f32_to_fp16(sinf((float)i * 0.17f) * 0.5f);
                for (uint32_t r = 0u; r < 8u; ++r)
                    for (uint32_t c = 0u; c < 8u; ++c)
                        min[r * 8u + c] = mil_test_f32_to_fp16((c <= r) ? 0.0f : -1e4f);

                erhai_ml_remote_arg_t bufs[6] = {
                    { .buf = { &vplan, (uint32_t)sizeof(vplan) } },
                    { .buf = { in_b, 2048u } },
                    { .buf = { vpacked, vpacked_len } },
                    { .buf = { scr, 65536u } },
                    { .buf = { out_b, 2048u } },
                    { .buf = { &st, (uint32_t)sizeof(st) } },
                };
                uint32_t sc = erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3u, 3u);
                assert(erhai_ml_skel_handle_invoke(1u, sc, bufs) == 0);
                /* Verify out_sl matches slice [0, 2:6, 8:24] of out_sq bit-exact */
                const uint16_t *o0 = (const uint16_t *)(out_b + 0u);
                const uint16_t *o1 = (const uint16_t *)(out_b + 1024u);
                for (uint32_t r = 0u; r < 4u; ++r)
                    for (uint32_t c = 0u; c < 16u; ++c)
                        assert(o1[r * 16u + c] == o0[(r + 2u) * 32u + (c + 8u)]);
                free(in_b); free(out_b); free(scr); free(vpacked); free(qw);
            }
            free(tw);
        }
        free(wbin);
    }

    printf("erhai_mil_host: ALL PASS\n");
    return 0;
}
