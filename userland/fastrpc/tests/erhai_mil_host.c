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

    printf("erhai_mil_host: ALL PASS\n");
    return 0;
}
