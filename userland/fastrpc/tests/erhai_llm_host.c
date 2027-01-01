/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Host ASan/UBSan unit tests for N2-3 clean-room Hexagon v79 LLM skel,
 * Q4_0/Q8_0 quantization, fused Transformer Decode/Prefill, and GGUF v3 parser.
 */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../erhai_llm_abi.h"
#include "../erhai_llm_ref.h"
#include "../erhai_gguf.h"

/* Include skel directly as host C11 for in-process verification */
#include "../erhai_llm_skel.c"

static uint32_t make_sc(uint32_t method, uint32_t in_n, uint32_t out_n) {
    return (method << 24) | (in_n << 16) | (out_n << 8);
}

static void test_fp16_and_math(void) {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, -12.5f, 0.0009765625f, 65504.0f};
    for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); ++i) {
        uint16_t h = erhai_fp32_to_fp16(vals[i]);
        float r = erhai_fp16_to_fp32(h);
        assert(fabsf(r - vals[i]) <= fabsf(vals[i]) * 2e-3f + 1e-6f);
    }

    for (int i = 1; i <= 20; ++i) {
        float x = (float)i * 0.37f;
        assert(fabsf(erhai_rcpf_pos(x) - (1.0f / x)) < 1e-5f);
        assert(fabsf(erhai_rsqrtf(x) - (1.0f / sqrtf(x))) < 1e-5f);
    }
    for (int i = -20; i <= 20; ++i) {
        float x = (float)i * 0.45f;
        float e_ref = expf(x);
        float e_got = erhai_expf(x);
        assert(fabsf(e_got - e_ref) <= e_ref * 1e-5f + 1e-6f);
    }
}

static void test_gemv_q4_q8_i8(void) {
    const uint32_t N = 64, K = 256;
    uint32_t seed = 0xCAFEBABEu;

    uint64_t h = 0;
    erhai_remote_arg_t open_args[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), open_args) == 0);
    assert(h != 0);

    /* Power probe */
    erhai_llm_power_in_t pin = {1u, 1024u, {0, 0}};
    erhai_llm_power_out_t pout;
    erhai_remote_arg_t pargs[2] = {
        {.buf = {&pin, sizeof(pin)}},
        {.buf = {&pout, sizeof(pout)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_POWER_CTRL, 1, 1), pargs) == 0);
    assert(pout.abi_version == ERHAI_LLM_ABI_VERSION);
    assert(pout.boost_active == 1u);

    /* 1. Raw I8 GEMV bit-exact */
    int8_t *Wi8 = (int8_t *)malloc((size_t)N * K);
    int8_t *xi8 = (int8_t *)malloc(K);
    int32_t *y_ref_i32 = (int32_t *)malloc(N * sizeof(int32_t));
    int32_t *y_got_i32 = (int32_t *)malloc(N * sizeof(int32_t));
    for (uint32_t i = 0; i < N * K; ++i) Wi8[i] = (int8_t)((int32_t)(erhai_llm_xorshift32(&seed) % 251u) - 125);
    for (uint32_t i = 0; i < K; ++i)     xi8[i] = (int8_t)((int32_t)(erhai_llm_xorshift32(&seed) % 251u) - 125);
    erhai_llm_ref_gemv_i8(Wi8, xi8, y_ref_i32, N, K);

    erhai_llm_gemv_cfg_t gcfg = {K, N, ERHAI_QUANT_I8, 4u, 1u, 1u, ERHAI_LAYOUT_PLANAR, 0u};
    erhai_llm_gemv_stats_t gst;
    erhai_remote_arg_t gargs[5] = {
        {.buf = {&gcfg, sizeof(gcfg)}},
        {.buf = {Wi8, N * K}},
        {.buf = {xi8, K}},
        {.buf = {y_got_i32, N * sizeof(int32_t)}},
        {.buf = {&gst, sizeof(gst)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    for (uint32_t i = 0; i < N; ++i) assert(y_got_i32[i] == y_ref_i32[i]);

    /* 2. Q4_0 GEMV */
    float *xf = (float *)malloc(K * sizeof(float));
    float *yf_ref = (float *)malloc(N * sizeof(float));
    float *yf_got = (float *)malloc(N * sizeof(float));
    for (uint32_t i = 0; i < K; ++i) xf[i] = erhai_llm_rand_f32(&seed, 1.5f);

    size_t wq4_bytes = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_0);
    uint8_t *Wq4 = (uint8_t *)malloc(wq4_bytes);
    erhai_llm_fill_q4_0_matrix(Wq4, N, K, &seed, 0.05f);
    erhai_llm_ref_gemv_q4_0(Wq4, xf, yf_ref, N, K);

    gcfg.quant_type = ERHAI_QUANT_Q4_0;
    gargs[1].buf.pv = Wq4; gargs[1].buf.nLen = (uint32_t)wq4_bytes;
    gargs[2].buf.pv = xf;  gargs[2].buf.nLen = K * sizeof(float);
    gargs[3].buf.pv = yf_got; gargs[3].buf.nLen = N * sizeof(float);
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    erhai_llm_accuracy_t acc4 = erhai_llm_compare_f32(yf_ref, yf_got, N);
    assert(acc4.cosine_sim > 0.999999);
    assert(acc4.max_abs_err < 1e-4);

    /* 3. Q8_0 GEMV */
    size_t wq8_bytes = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q8_0);
    uint8_t *Wq8 = (uint8_t *)malloc(wq8_bytes);
    erhai_llm_fill_q8_0_matrix(Wq8, N, K, &seed, 0.01f);
    erhai_llm_ref_gemv_q8_0(Wq8, xf, yf_ref, N, K);

    gcfg.quant_type = ERHAI_QUANT_Q8_0;
    gargs[1].buf.pv = Wq8; gargs[1].buf.nLen = (uint32_t)wq8_bytes;
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    erhai_llm_accuracy_t acc8 = erhai_llm_compare_f32(yf_ref, yf_got, N);
    assert(acc8.cosine_sim > 0.999999);
    assert(acc8.max_abs_err < 1e-4);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);

    free(Wi8); free(xi8); free(y_ref_i32); free(y_got_i32);
    free(xf); free(yf_ref); free(yf_got); free(Wq4); free(Wq8);
}

static void test_transformer_fused_prefill_and_decode(uint32_t quant_type) {
    const uint32_t dim = 128, hidden = 256, n_heads = 4, n_kv = 2, hd = 32;
    const uint32_t kv_dim = n_kv * hd, max_seq = 16, n_layers = 2;
    uint32_t seed = 0x13572468u + quant_type;

    size_t row_dim = erhai_llm_row_bytes(dim, quant_type);
    size_t row_hid = erhai_llm_row_bytes(hidden, quant_type);
    size_t sz_wq = dim * row_dim;
    size_t sz_wk = kv_dim * row_dim;
    size_t sz_wv = kv_dim * row_dim;
    size_t sz_wo = dim * row_dim;
    size_t attn_sz = sz_wq + sz_wk + sz_wv + sz_wo;

    size_t sz_wg = hidden * row_dim;
    size_t sz_wu = hidden * row_dim;
    size_t sz_wd = dim * row_hid;
    size_t ffn_sz = sz_wg + sz_wu + sz_wd;

    uint8_t *attn_w = (uint8_t *)malloc(attn_sz);
    uint8_t *ffn_w  = (uint8_t *)malloc(ffn_sz);
    if (quant_type == ERHAI_QUANT_Q4_0) {
        erhai_llm_fill_q4_0_matrix(attn_w, dim + 2u * kv_dim + dim, dim, &seed, 0.02f);
        erhai_llm_fill_q4_0_matrix(ffn_w, 2u * hidden, dim, &seed, 0.02f);
        erhai_llm_fill_q4_0_matrix(ffn_w + sz_wg + sz_wu, dim, hidden, &seed, 0.02f);
    } else {
        erhai_llm_fill_q8_0_matrix(attn_w, dim + 2u * kv_dim + dim, dim, &seed, 0.004f);
        erhai_llm_fill_q8_0_matrix(ffn_w, 2u * hidden, dim, &seed, 0.004f);
        erhai_llm_fill_q8_0_matrix(ffn_w + sz_wg + sz_wu, dim, hidden, &seed, 0.004f);
    }

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
    float *norms = (float *)malloc(norms_cnt * sizeof(float));
    for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) {
        norms[i] = 0.8f + 0.4f * (float)(erhai_llm_xorshift32(&seed) & 0xFFu) / 255.0f;
    }
    float *rcos = norms + (size_t)2u * n_layers * dim;
    float *rsin = rcos + (size_t)max_seq * (hd / 2u);
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, 500000.0f);

    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));

    /* Prefill 4 tokens */
    const uint32_t n_prefill = 4;
    float *x_ref = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    float *x_got = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    for (uint32_t i = 0; i < n_prefill * dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.5f);
    memcpy(x_got, x_ref, (size_t)n_prefill * dim * sizeof(float));

    erhai_llm_step_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = dim;
    cfg.hidden_dim = hidden;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = n_kv;
    cfg.head_dim = hd;
    cfg.max_seq_len = max_seq;
    cfg.n_layers = n_layers;
    cfg.layer_start = 0;
    cfg.layer_count = n_layers;
    cfg.seq_pos = 0;
    cfg.n_tokens = n_prefill;
    cfg.weight_quant = quant_type;
    cfg.phase_mask = ERHAI_LLM_PHASE_ALL;
    cfg.shared_layer_weights = 1u;
    cfg.n_threads = 4u;
    cfg.use_vtcm = 1u;
    cfg.rms_eps = 1e-5f;
    cfg.off_wq = 0;
    cfg.off_wk = (uint32_t)sz_wq;
    cfg.off_wv = (uint32_t)(sz_wq + sz_wk);
    cfg.off_wo = (uint32_t)(sz_wq + sz_wk + sz_wv);
    cfg.off_wgate = 0;
    cfg.off_wup   = (uint32_t)sz_wg;
    cfg.off_wdown = (uint32_t)(sz_wg + sz_wu);

    assert(erhai_llm_ref_transformer_step(&cfg, attn_w, ffn_w, norms, x_ref, kv_ref) == 0);

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    erhai_llm_step_stats_t st;
    erhai_remote_arg_t sargs[7] = {
        {.buf = {&cfg, sizeof(cfg)}},
        {.buf = {attn_w, (uint32_t)attn_sz}},
        {.buf = {ffn_w, (uint32_t)ffn_sz}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {x_got, (uint32_t)(n_prefill * dim * sizeof(float))}},
        {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
    assert(st.layers_executed == n_prefill * n_layers);
    assert(st.tokens_executed == n_prefill);

    erhai_llm_accuracy_t acc_pre = erhai_llm_compare_f32(x_ref, x_got, n_prefill * dim);
    assert(acc_pre.cosine_sim > 0.9999);
    assert(acc_pre.rmse < 5e-2);

    /* Decode 2 tokens sequentially using populated KV-cache */
    for (uint32_t t = 0; t < 2u; ++t) {
        cfg.seq_pos = n_prefill + t;
        cfg.n_tokens = 1u;
        float *dx_ref = x_ref;
        float *dx_got = x_got;
        for (uint32_t i = 0; i < dim; ++i) dx_ref[i] = erhai_llm_rand_f32(&seed, 0.5f);
        memcpy(dx_got, dx_ref, dim * sizeof(float));

        assert(erhai_llm_ref_transformer_step(&cfg, attn_w, ffn_w, norms, dx_ref, kv_ref) == 0);
        sargs[4].buf.nLen = dim * sizeof(float);
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
        erhai_llm_accuracy_t acc_dec = erhai_llm_compare_f32(dx_ref, dx_got, dim);
        assert(acc_dec.cosine_sim > 0.9999);
        assert(acc_dec.rmse < 5e-2);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(attn_w); free(ffn_w); free(norms); free(kv_ref); free(kv_got); free(x_ref); free(x_got);
}

static void append_bytes(uint8_t *buf, size_t *pos, const void *src, size_t n) {
    memcpy(buf + *pos, src, n);
    *pos += n;
}
static void append_u32(uint8_t *buf, size_t *pos, uint32_t v) { append_bytes(buf, pos, &v, 4u); }
static void append_u64(uint8_t *buf, size_t *pos, uint64_t v) { append_bytes(buf, pos, &v, 8u); }
static void append_f32(uint8_t *buf, size_t *pos, float v)    { append_bytes(buf, pos, &v, 4u); }
static void append_str(uint8_t *buf, size_t *pos, const char *s) {
    uint64_t n = (uint64_t)strlen(s);
    append_u64(buf, pos, n);
    append_bytes(buf, pos, s, (size_t)n);
}

static void test_gguf_v3_parser(void) {
    uint8_t img[1024];
    memset(img, 0, sizeof(img));
    size_t pos = 0;

    append_u32(img, &pos, ERHAI_GGUF_MAGIC);
    append_u32(img, &pos, 3u); /* version 3 */
    append_u64(img, &pos, 1u); /* 1 tensor */
    append_u64(img, &pos, 6u); /* 6 KV metadata entries */

    append_str(img, &pos, "llama.embedding_length");    append_u32(img, &pos, ERHAI_GGUF_TYPE_UINT32); append_u32(img, &pos, 2048u);
    append_str(img, &pos, "llama.feed_forward_length"); append_u32(img, &pos, 8192u);
    /* Rewind: write type before value properly */
    pos = 0;
    append_u32(img, &pos, ERHAI_GGUF_MAGIC);
    append_u32(img, &pos, 3u);
    append_u64(img, &pos, 1u);
    append_u64(img, &pos, 6u);

    append_str(img, &pos, "llama.embedding_length");    append_u32(img, &pos, ERHAI_GGUF_TYPE_UINT32);  append_u32(img, &pos, 2048u);
    append_str(img, &pos, "llama.feed_forward_length"); append_u32(img, &pos, ERHAI_GGUF_TYPE_UINT32);  append_u32(img, &pos, 8192u);
    append_str(img, &pos, "llama.block_count");         append_u32(img, &pos, ERHAI_GGUF_TYPE_UINT32);  append_u32(img, &pos, 16u);
    append_str(img, &pos, "llama.attention.head_count");append_u32(img, &pos, ERHAI_GGUF_TYPE_UINT32);  append_u32(img, &pos, 32u);
    append_str(img, &pos, "llama.attention.head_count_kv"); append_u32(img, &pos, ERHAI_GGUF_TYPE_UINT32); append_u32(img, &pos, 8u);
    append_str(img, &pos, "llama.rope.freq_base");      append_u32(img, &pos, ERHAI_GGUF_TYPE_FLOAT32); append_f32(img, &pos, 500000.0f);

    /* 1 tensor entry */
    append_str(img, &pos, "blk.0.attn_q.weight");
    append_u32(img, &pos, 2u);
    append_u64(img, &pos, 2048u);
    append_u64(img, &pos, 2048u);
    append_u32(img, &pos, ERHAI_QUANT_Q4_0);
    append_u64(img, &pos, 0u);

    erhai_gguf_t g;
    assert(erhai_gguf_parse(img, sizeof(img), &g) == 0);
    assert(g.version == 3u);
    assert(g.dim == 2048u);
    assert(g.hidden_dim == 8192u);
    assert(g.n_layers == 16u);
    assert(g.n_heads == 32u);
    assert(g.n_kv_heads == 8u);
    assert(fabsf(g.rope_theta - 500000.0f) < 1.0f);
    assert(g.tensor_count == 1u);
    const erhai_gguf_tensor_t *t = erhai_gguf_find_tensor(&g, "blk.0.attn_q.weight");
    assert(t != NULL);
    assert(t->ggml_type == ERHAI_QUANT_Q4_0);
    assert(t->dims[0] == 2048u && t->dims[1] == 2048u);
    erhai_gguf_free(&g);

    /* Truncated / bad magic must fail cleanly */
    assert(erhai_gguf_parse(img, 16u, &g) != 0);
    img[0] = 'X';
    assert(erhai_gguf_parse(img, sizeof(img), &g) != 0);
}

static void test_ggml_to_planar_repack(void) {
    const uint32_t N = 4, K = 64, nb = K / 32u;
    erhai_block_q4_0_t src4[8];
    for (uint32_t i = 0; i < N * nb; ++i) {
        src4[i].d = erhai_fp32_to_fp16(0.125f * (float)(i + 1u));
        for (uint32_t j = 0; j < 16u; ++j) src4[i].qs[j] = (uint8_t)((i * 17u + j * 3u) & 0xFFu);
    }
    uint8_t dst4[4 * 36];
    erhai_llm_repack_q4_0_ggml_to_planar(src4, dst4, N, K);
    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t *row_qs = dst4 + (size_t)r * 36u;
        const uint16_t *row_d = (const uint16_t *)(row_qs + 32u);
        for (uint32_t b = 0; b < nb; ++b) {
            assert(row_d[b] == src4[r * nb + b].d);
            assert(memcmp(row_qs + b * 16u, src4[r * nb + b].qs, 16u) == 0);
        }
    }

    erhai_block_q8_0_t src8[8];
    for (uint32_t i = 0; i < N * nb; ++i) {
        src8[i].d = erhai_fp32_to_fp16(0.0625f * (float)(i + 1u));
        for (uint32_t j = 0; j < 32u; ++j) src8[i].qs[j] = (int8_t)((int32_t)((i * 13u + j * 5u) & 0x7Fu) - 64);
    }
    uint8_t dst8[4 * 68];
    erhai_llm_repack_q8_0_ggml_to_planar(src8, dst8, N, K);
    for (uint32_t r = 0; r < N; ++r) {
        const int8_t *row_qs = (const int8_t *)(dst8 + (size_t)r * 68u);
        const uint16_t *row_d = (const uint16_t *)((const uint8_t *)row_qs + 64u);
        for (uint32_t b = 0; b < nb; ++b) {
            assert(row_d[b] == src8[r * nb + b].d);
            assert(memcmp(row_qs + b * 32u, src8[r * nb + b].qs, 32u) == 0);
        }
    }
}

static void test_large_k4096_q4_q8_and_fp16_edges(void) {
    /* Verify bit-exact IEEE-754 fp16->fp32 edge patterns used by HVX qf32 */
    const uint16_t h_edges[] = {
        0x0000u, /* +0.0 */
        0x8000u, /* -0.0 */
        0x3c00u, /* +1.0 */
        0xbc00u, /* -1.0 */
        0x0400u, /* min normal 2^-14 */
        0x8400u, /* -2^-14 */
        0x7bffu, /* max normal 65504.0 */
        0xfbffu  /* -65504.0 */
    };
    const float f_expect[] = {
        0.0f, -0.0f, 1.0f, -1.0f,
        6.103515625e-5f, -6.103515625e-5f,
        65504.0f, -65504.0f
    };
    for (size_t i = 0; i < sizeof(h_edges) / sizeof(h_edges[0]); ++i) {
        float got = erhai_fp16_to_fp32(h_edges[i]);
        assert(got == f_expect[i]);
    }

    /* Verify K=4096 planar Q4_0 and Q8_0 GEMV matches reference */
    const uint32_t N = 16, K = 4096;
    uint32_t seed = 0x20261230u;
    uint64_t h = 0;
    erhai_remote_arg_t open_args[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), open_args) == 0);

    float *xf = (float *)malloc(K * sizeof(float));
    float *yf_ref = (float *)malloc(N * sizeof(float));
    float *yf_got = (float *)malloc(N * sizeof(float));
    for (uint32_t i = 0; i < K; ++i) xf[i] = erhai_llm_rand_f32(&seed, 1.0f);

    size_t wq4_bytes = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_0);
    uint8_t *Wq4 = (uint8_t *)malloc(wq4_bytes);
    erhai_llm_fill_q4_0_matrix(Wq4, N, K, &seed, 0.03f);
    erhai_llm_ref_gemv_q4_0(Wq4, xf, yf_ref, N, K);

    erhai_llm_gemv_cfg_t gcfg = {K, N, ERHAI_QUANT_Q4_0, 4u, 1u, 1u, ERHAI_LAYOUT_PLANAR, 0u};
    erhai_llm_gemv_stats_t gst;
    erhai_remote_arg_t gargs[5] = {
        {.buf = {&gcfg, sizeof(gcfg)}},
        {.buf = {Wq4, (uint32_t)wq4_bytes}},
        {.buf = {xf, K * sizeof(float)}},
        {.buf = {yf_got, N * sizeof(float)}},
        {.buf = {&gst, sizeof(gst)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    erhai_llm_accuracy_t acc4 = erhai_llm_compare_f32(yf_ref, yf_got, N);
    assert(acc4.cosine_sim > 0.999999);
    assert(acc4.max_abs_err < 1e-3);

    size_t wq8_bytes = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q8_0);
    uint8_t *Wq8 = (uint8_t *)malloc(wq8_bytes);
    erhai_llm_fill_q8_0_matrix(Wq8, N, K, &seed, 0.01f);
    erhai_llm_ref_gemv_q8_0(Wq8, xf, yf_ref, N, K);

    gcfg.quant_type = ERHAI_QUANT_Q8_0;
    gargs[1].buf.pv = Wq8;
    gargs[1].buf.nLen = (uint32_t)wq8_bytes;
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    erhai_llm_accuracy_t acc8 = erhai_llm_compare_f32(yf_ref, yf_got, N);
    assert(acc8.cosine_sim > 0.999999);
    assert(acc8.max_abs_err < 1e-3);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(xf); free(yf_ref); free(yf_got); free(Wq4); free(Wq8);
}

static void test_v128_4row_gemv(void) {
    const uint32_t N = 64, K = 1024;
    uint32_t seed = 0x51525354u;

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    float *xf = (float *)malloc(K * sizeof(float));
    float *yf_ref = (float *)malloc(N * sizeof(float));
    float *yf_got = (float *)malloc(N * sizeof(float));
    for (uint32_t i = 0; i < K; ++i) xf[i] = erhai_llm_rand_f32(&seed, 1.25f);

    /* Q4_0 V128_4ROW */
    size_t wq4_bytes = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_0);
    uint8_t *Wq4_planar = (uint8_t *)malloc(wq4_bytes);
    uint8_t *Wq4_v128   = (uint8_t *)malloc(wq4_bytes);
    erhai_llm_fill_q4_0_matrix(Wq4_planar, N, K, &seed, 0.04f);
    erhai_llm_repack_q4_0_planar_to_v128(Wq4_planar, Wq4_v128, N, K);
    erhai_llm_ref_gemv_q4_0(Wq4_planar, xf, yf_ref, N, K);

    erhai_llm_gemv_cfg_t gcfg = {K, N, ERHAI_QUANT_Q4_0, 4u, 1u, 1u, ERHAI_LAYOUT_V128_4ROW, 0u};
    erhai_llm_gemv_stats_t gst;
    erhai_remote_arg_t gargs[5] = {
        {.buf = {&gcfg, sizeof(gcfg)}},
        {.buf = {Wq4_v128, (uint32_t)wq4_bytes}},
        {.buf = {xf, K * sizeof(float)}},
        {.buf = {yf_got, N * sizeof(float)}},
        {.buf = {&gst, sizeof(gst)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    erhai_llm_accuracy_t acc4 = erhai_llm_compare_f32(yf_ref, yf_got, N);
    assert(acc4.nonfinite_count == 0u);
    assert(acc4.cosine_sim > 0.999999);
    assert(acc4.max_abs_err < 1e-3);

    /* Q8_0 V128_4ROW */
    size_t wq8_bytes = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q8_0);
    uint8_t *Wq8_planar = (uint8_t *)malloc(wq8_bytes);
    uint8_t *Wq8_v128   = (uint8_t *)malloc(wq8_bytes);
    erhai_llm_fill_q8_0_matrix(Wq8_planar, N, K, &seed, 0.01f);
    erhai_llm_repack_q8_0_planar_to_v128(Wq8_planar, Wq8_v128, N, K);
    erhai_llm_ref_gemv_q8_0(Wq8_planar, xf, yf_ref, N, K);

    gcfg.quant_type = ERHAI_QUANT_Q8_0;
    gargs[1].buf.pv = Wq8_v128;
    gargs[1].buf.nLen = (uint32_t)wq8_bytes;
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
    erhai_llm_accuracy_t acc8 = erhai_llm_compare_f32(yf_ref, yf_got, N);
    assert(acc8.nonfinite_count == 0u);
    assert(acc8.cosine_sim > 0.999999);
    assert(acc8.max_abs_err < 1e-3);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(xf); free(yf_ref); free(yf_got);
    free(Wq4_planar); free(Wq4_v128); free(Wq8_planar); free(Wq8_v128);
}

static void test_v128_4row_batched_prefill(uint32_t quant_type) {
    const uint32_t dim = 1024, hidden = 1024, n_heads = 16, n_kv = 4, hd = 64;
    const uint32_t kv_dim = n_kv * hd, max_seq = 16, n_layers = 2;
    uint32_t seed = 0x2468ACE0u + quant_type;

    size_t row_dim = erhai_llm_row_bytes(dim, quant_type);
    size_t row_hid = erhai_llm_row_bytes(hidden, quant_type);
    size_t sz_wq = dim * row_dim;
    size_t sz_wk = kv_dim * row_dim;
    size_t sz_wv = kv_dim * row_dim;
    size_t sz_wo = dim * row_dim;
    size_t attn_sz = sz_wq + sz_wk + sz_wv + sz_wo;

    size_t sz_wg = hidden * row_dim;
    size_t sz_wu = hidden * row_dim;
    size_t sz_wd = dim * row_hid;
    size_t ffn_sz = sz_wg + sz_wu + sz_wd;

    uint8_t *attn_planar = (uint8_t *)malloc(attn_sz);
    uint8_t *ffn_planar  = (uint8_t *)malloc(ffn_sz);
    uint8_t *attn_v128   = (uint8_t *)malloc(attn_sz);
    uint8_t *ffn_v128    = (uint8_t *)malloc(ffn_sz);
    if (quant_type == ERHAI_QUANT_Q4_0) {
        erhai_llm_fill_q4_0_matrix(attn_planar, dim + 2u * kv_dim + dim, dim, &seed, 0.01f);
        erhai_llm_fill_q4_0_matrix(ffn_planar, 2u * hidden, dim, &seed, 0.01f);
        erhai_llm_fill_q4_0_matrix(ffn_planar + sz_wg + sz_wu, dim, hidden, &seed, 0.01f);
        erhai_llm_repack_q4_0_planar_to_v128(attn_planar, attn_v128, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_planar + sz_wq, attn_v128 + sz_wq, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_planar + sz_wq + sz_wk, attn_v128 + sz_wq + sz_wk, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_planar + sz_wq + sz_wk + sz_wv, attn_v128 + sz_wq + sz_wk + sz_wv, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_planar, ffn_v128, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_planar + sz_wg, ffn_v128 + sz_wg, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_planar + sz_wg + sz_wu, ffn_v128 + sz_wg + sz_wu, dim, hidden);
    } else {
        erhai_llm_fill_q8_0_matrix(attn_planar, dim + 2u * kv_dim + dim, dim, &seed, 0.002f);
        erhai_llm_fill_q8_0_matrix(ffn_planar, 2u * hidden, dim, &seed, 0.002f);
        erhai_llm_fill_q8_0_matrix(ffn_planar + sz_wg + sz_wu, dim, hidden, &seed, 0.002f);
        erhai_llm_repack_q8_0_planar_to_v128(attn_planar, attn_v128, dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(attn_planar + sz_wq, attn_v128 + sz_wq, kv_dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(attn_planar + sz_wq + sz_wk, attn_v128 + sz_wq + sz_wk, kv_dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(attn_planar + sz_wq + sz_wk + sz_wv, attn_v128 + sz_wq + sz_wk + sz_wv, dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(ffn_planar, ffn_v128, hidden, dim);
        erhai_llm_repack_q8_0_planar_to_v128(ffn_planar + sz_wg, ffn_v128 + sz_wg, hidden, dim);
        erhai_llm_repack_q8_0_planar_to_v128(ffn_planar + sz_wg + sz_wu, ffn_v128 + sz_wg + sz_wu, dim, hidden);
    }

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
    float *norms = (float *)malloc(norms_cnt * sizeof(float));
    for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) {
        norms[i] = 0.85f + 0.3f * (float)(erhai_llm_xorshift32(&seed) & 0xFFu) / 255.0f;
    }
    float *rcos = norms + (size_t)2u * n_layers * dim;
    float *rsin = rcos + (size_t)max_seq * (hd / 2u);
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, 500000.0f);

    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));

    /* Prefill 5 tokens: exercises 1 full 4-token batch + 1 remainder token */
    const uint32_t n_prefill = 5u;
    float *x_ref = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    float *x_got = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    for (uint32_t i = 0; i < n_prefill * dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.4f);
    memcpy(x_got, x_ref, (size_t)n_prefill * dim * sizeof(float));

    erhai_llm_step_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = dim;
    cfg.hidden_dim = hidden;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = n_kv;
    cfg.head_dim = hd;
    cfg.max_seq_len = max_seq;
    cfg.n_layers = n_layers;
    cfg.layer_start = 0;
    cfg.layer_count = n_layers;
    cfg.seq_pos = 0;
    cfg.n_tokens = n_prefill;
    cfg.weight_quant = quant_type;
    cfg.weight_layout = ERHAI_LAYOUT_PLANAR;
    cfg.phase_mask = ERHAI_LLM_PHASE_ALL;
    cfg.shared_layer_weights = 1u;
    cfg.n_threads = 4u;
    cfg.use_vtcm = 1u;
    cfg.rms_eps = 1e-5f;
    cfg.off_wq = 0;
    cfg.off_wk = (uint32_t)sz_wq;
    cfg.off_wv = (uint32_t)(sz_wq + sz_wk);
    cfg.off_wo = (uint32_t)(sz_wq + sz_wk + sz_wv);
    cfg.off_wgate = 0;
    cfg.off_wup   = (uint32_t)sz_wg;
    cfg.off_wdown = (uint32_t)(sz_wg + sz_wu);

    assert(erhai_llm_ref_transformer_step(&cfg, attn_planar, ffn_planar, norms, x_ref, kv_ref) == 0);

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    cfg.weight_layout = ERHAI_LAYOUT_V128_4ROW;
    erhai_llm_step_stats_t st;
    erhai_remote_arg_t sargs[7] = {
        {.buf = {&cfg, sizeof(cfg)}},
        {.buf = {attn_v128, (uint32_t)attn_sz}},
        {.buf = {ffn_v128, (uint32_t)ffn_sz}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {x_got, (uint32_t)(n_prefill * dim * sizeof(float))}},
        {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
    assert(st.layers_executed == n_prefill * n_layers);
    assert(st.tokens_executed == n_prefill);

    erhai_llm_accuracy_t acc_pre = erhai_llm_compare_f32(x_ref, x_got, n_prefill * dim);
    assert(acc_pre.nonfinite_count == 0u);
    assert(acc_pre.cosine_sim > 0.9999);
    assert(acc_pre.rmse < 5e-2);

    /* Follow-up decode token using KV-cache populated by 4-token batched prefill */
    cfg.seq_pos = n_prefill;
    cfg.n_tokens = 1u;
    for (uint32_t i = 0; i < dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.4f);
    memcpy(x_got, x_ref, dim * sizeof(float));

    cfg.weight_layout = ERHAI_LAYOUT_PLANAR;
    assert(erhai_llm_ref_transformer_step(&cfg, attn_planar, ffn_planar, norms, x_ref, kv_ref) == 0);
    cfg.weight_layout = ERHAI_LAYOUT_V128_4ROW;
    sargs[4].buf.nLen = dim * sizeof(float);
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
    erhai_llm_accuracy_t acc_dec = erhai_llm_compare_f32(x_ref, x_got, dim);
    assert(acc_dec.nonfinite_count == 0u);
    assert(acc_dec.cosine_sim > 0.9999);
    assert(acc_dec.rmse < 0.25);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(attn_planar); free(ffn_planar); free(attn_v128); free(ffn_v128);
    free(norms); free(kv_ref); free(kv_got); free(x_ref); free(x_got);
}

static void test_compare_nonfinite_rejection(void) {
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b_nan[4] = {1.0f, NAN, 3.0f, 4.0f};
    float b_inf[4] = {1.0f, 2.0f, INFINITY, 4.0f};
    float b_ninf[4] = {1.0f, 2.0f, 3.0f, -INFINITY};

    erhai_llm_accuracy_t r1 = erhai_llm_compare_f32(a, b_nan, 4u);
    assert(r1.nonfinite_count == 1u);
    assert(r1.cosine_sim < 0.0);
    assert(isnan(r1.rmse));
    assert(isnan(r1.max_abs_err));

    erhai_llm_accuracy_t r2 = erhai_llm_compare_f32(a, b_inf, 4u);
    assert(r2.nonfinite_count == 1u);
    assert(r2.cosine_sim < 0.0);
    assert(isnan(r2.rmse));

    erhai_llm_accuracy_t r3 = erhai_llm_compare_f32(b_ninf, a, 4u);
    assert(r3.nonfinite_count == 1u);
    assert(r3.cosine_sim < 0.0);
    assert(isnan(r3.rmse));
}

static void test_q4_128_superblock_and_k1024(void) {
    /* 1. Single-chunk K=1024 V128_4ROW regression for Q4_0, Q4_128, Q8_0 */
    const uint32_t N = 64u, K = 1024u;
    uint32_t seed = 0x51510001u;
    float *x = (float *)malloc(K * sizeof(float));
    float *y_ref = (float *)malloc(N * sizeof(float));
    float *y_got = (float *)malloc(N * sizeof(float));
    for (uint32_t i = 0; i < K; ++i) x[i] = erhai_llm_rand_f32(&seed, 1.0f);

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    /* Q4_128 quantize round-trip + Planar & V128_4ROW GEMV */
    size_t p_sz = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_128);
    size_t v_sz = erhai_llm_matrix_bytes(N, K, ERHAI_QUANT_Q4_128, ERHAI_LAYOUT_V128_4ROW);
    uint8_t *w_planar = (uint8_t *)malloc(p_sz);
    uint8_t *w_v128   = (uint8_t *)malloc(v_sz);
    float *w_f32 = (float *)malloc((size_t)N * K * sizeof(float));
    for (size_t i = 0; i < (size_t)N * K; ++i) w_f32[i] = erhai_llm_rand_f32(&seed, 0.2f);
    for (uint32_t r = 0; r < N; ++r) {
        erhai_llm_quantize_q4_128_planar(w_f32 + (size_t)r * K,
                                         w_planar + (size_t)r * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_128), K);
    }
    erhai_llm_repack_q4_128_planar_to_v128(w_planar, w_v128, N, K);
    erhai_llm_ref_gemv_q4_128(w_planar, x, y_ref, N, K);

    erhai_llm_gemv_cfg_t gc;
    memset(&gc, 0, sizeof(gc));
    gc.K = K; gc.N = N; gc.quant_type = ERHAI_QUANT_Q4_128;
    gc.n_threads = 4u; gc.use_vtcm = 1u; gc.iters_inside_dsp = 1u;
    erhai_llm_gemv_stats_t gst;

    /* Planar fallback check */
    gc.weight_layout = ERHAI_LAYOUT_PLANAR;
    erhai_remote_arg_t gargs_p[5] = {
        {.buf = {&gc, sizeof(gc)}}, {.buf = {w_planar, (uint32_t)p_sz}},
        {.buf = {x, K * sizeof(float)}}, {.buf = {y_got, N * sizeof(float)}},
        {.buf = {&gst, sizeof(gst)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs_p) == 0);
    erhai_llm_accuracy_t acc_p = erhai_llm_compare_f32(y_ref, y_got, N);
    assert(acc_p.nonfinite_count == 0u && acc_p.cosine_sim > 0.99999);

    /* V128_4ROW K=1024 single-chunk check */
    gc.weight_layout = ERHAI_LAYOUT_V128_4ROW;
    erhai_remote_arg_t gargs_v[5] = {
        {.buf = {&gc, sizeof(gc)}}, {.buf = {w_v128, (uint32_t)v_sz}},
        {.buf = {x, K * sizeof(float)}}, {.buf = {y_got, N * sizeof(float)}},
        {.buf = {&gst, sizeof(gst)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs_v) == 0);
    erhai_llm_accuracy_t acc_v = erhai_llm_compare_f32(y_ref, y_got, N);
    assert(acc_v.nonfinite_count == 0u && acc_v.cosine_sim > 0.99999);

    /* 2. Q4_128 V128_4ROW 4-token Prefill + Decode with head_dim=128 (3B head shape) */
    const uint32_t dim = 1024u, hidden = 1024u, n_layers = 2u, n_heads = 8u, n_kv = 2u;
    const uint32_t hd = dim / n_heads; /* 128 */
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t n_prefill = 6u, max_seq = 16u;
    size_t sz_wq_p = dim * erhai_llm_row_bytes(dim, ERHAI_QUANT_Q4_128);
    size_t sz_wk_p = kv_dim * erhai_llm_row_bytes(dim, ERHAI_QUANT_Q4_128);
    size_t attn_p_sz = sz_wq_p * 2u + sz_wk_p * 2u;
    size_t sz_wg_p = hidden * erhai_llm_row_bytes(dim, ERHAI_QUANT_Q4_128);
    size_t sz_wd_p = dim * erhai_llm_row_bytes(hidden, ERHAI_QUANT_Q4_128);
    size_t ffn_p_sz = sz_wg_p * 2u + sz_wd_p;

    size_t sz_wq_v = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_128, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wk_v = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_128, ERHAI_LAYOUT_V128_4ROW);
    size_t attn_v_sz = sz_wq_v * 2u + sz_wk_v * 2u;
    size_t sz_wg_v = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_128, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wd_v = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_128, ERHAI_LAYOUT_V128_4ROW);
    size_t ffn_v_sz = sz_wg_v * 2u + sz_wd_v;

    uint8_t *attn_p = (uint8_t *)malloc(attn_p_sz);
    uint8_t *ffn_p  = (uint8_t *)malloc(ffn_p_sz);
    uint8_t *attn_v = (uint8_t *)malloc(attn_v_sz);
    uint8_t *ffn_v  = (uint8_t *)malloc(ffn_v_sz);
    erhai_llm_fill_q4_128_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.005f);
    erhai_llm_fill_q4_128_matrix(ffn_p, 2u * hidden, dim, &seed, 0.005f);
    erhai_llm_fill_q4_128_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.005f);
    erhai_llm_repack_q4_128_planar_to_v128(attn_p, attn_v, dim, dim);
    erhai_llm_repack_q4_128_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
    erhai_llm_repack_q4_128_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
    erhai_llm_repack_q4_128_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
    erhai_llm_repack_q4_128_planar_to_v128(ffn_p, ffn_v, hidden, dim);
    erhai_llm_repack_q4_128_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
    erhai_llm_repack_q4_128_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    float *norms = (float *)malloc(norms_cnt * sizeof(float));
    for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 1.0f;
    erhai_llm_precompute_rope(norms + 2u * n_layers * dim,
                              norms + 2u * n_layers * dim + max_seq * (hd / 2u),
                              max_seq, hd, 500000.0f);
    uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    float *tx_ref = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    float *tx_got = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    for (uint32_t i = 0; i < n_prefill * dim; ++i) tx_ref[i] = erhai_llm_rand_f32(&seed, 0.3f);
    memcpy(tx_got, tx_ref, (size_t)n_prefill * dim * sizeof(float));

    erhai_llm_step_cfg_t cfg_v, cfg_p;
    memset(&cfg_v, 0, sizeof(cfg_v));
    cfg_v.dim = dim; cfg_v.hidden_dim = hidden;
    cfg_v.n_heads = n_heads; cfg_v.n_kv_heads = n_kv; cfg_v.head_dim = hd;
    cfg_v.max_seq_len = max_seq; cfg_v.n_layers = n_layers; cfg_v.layer_count = n_layers;
    cfg_v.n_tokens = n_prefill; cfg_v.weight_quant = ERHAI_QUANT_Q4_128;
    cfg_v.weight_layout = ERHAI_LAYOUT_V128_4ROW; cfg_v.phase_mask = ERHAI_LLM_PHASE_ALL;
    cfg_v.shared_layer_weights = 1u; cfg_v.n_threads = 4u; cfg_v.use_vtcm = 1u; cfg_v.rms_eps = 1e-5f;
    cfg_v.off_wq = 0u; cfg_v.off_wk = (uint32_t)sz_wq_v;
    cfg_v.off_wv = (uint32_t)(sz_wq_v + sz_wk_v); cfg_v.off_wo = (uint32_t)(sz_wq_v + 2u * sz_wk_v);
    cfg_v.off_wgate = 0u; cfg_v.off_wup = (uint32_t)sz_wg_v; cfg_v.off_wdown = (uint32_t)(2u * sz_wg_v);

    cfg_p = cfg_v;
    cfg_p.weight_layout = ERHAI_LAYOUT_PLANAR;
    cfg_p.off_wk = (uint32_t)sz_wq_p; cfg_p.off_wv = (uint32_t)(sz_wq_p + sz_wk_p);
    cfg_p.off_wo = (uint32_t)(sz_wq_p + 2u * sz_wk_p);
    cfg_p.off_wup = (uint32_t)sz_wg_p; cfg_p.off_wdown = (uint32_t)(2u * sz_wg_p);

    assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, tx_ref, kv_ref) == 0);
    erhai_llm_step_stats_t st;
    erhai_remote_arg_t sargs[7] = {
        {.buf = {&cfg_v, sizeof(cfg_v)}},
        {.buf = {attn_v, (uint32_t)attn_v_sz}},
        {.buf = {ffn_v, (uint32_t)ffn_v_sz}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {tx_got, (uint32_t)(n_prefill * dim * sizeof(float))}},
        {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
    erhai_llm_accuracy_t acc_t = erhai_llm_compare_f32(tx_ref, tx_got, n_prefill * dim);
    assert(acc_t.nonfinite_count == 0u && acc_t.cosine_sim > 0.9999);

    /* Verify optional 5th input buffer (split ffn_down_w, off_wdown=0) matches 4-buffer output */
    float *tx_split = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    uint16_t *kv_split = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    for (uint32_t i = 0; i < n_prefill * dim; ++i) tx_split[i] = tx_got[i];
    /* Re-init tx_split from a fresh deterministic seed and compare 4-buf vs 5-buf */
    uint32_t seed2 = 0x778899AAu;
    for (uint32_t i = 0; i < n_prefill * dim; ++i) {
        tx_ref[i] = erhai_llm_rand_f32(&seed2, 0.3f);
        tx_split[i] = tx_ref[i];
    }
    memset(kv_ref, 0, kv_cnt * sizeof(uint16_t));
    assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, tx_ref, kv_ref) == 0);
    erhai_llm_step_cfg_t cfg_split = cfg_v;
    cfg_split.off_wdown = 0u;
    erhai_remote_arg_t sargs5[8] = {
        {.buf = {&cfg_split, sizeof(cfg_split)}},
        {.buf = {attn_v, (uint32_t)attn_v_sz}},
        {.buf = {ffn_v, (uint32_t)(2u * sz_wg_v)}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {ffn_v + 2u * sz_wg_v, (uint32_t)sz_wd_v}},
        {.buf = {tx_split, (uint32_t)(n_prefill * dim * sizeof(float))}},
        {.buf = {kv_split, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 5, 3), sargs5) == 0);
    erhai_llm_accuracy_t acc_sp = erhai_llm_compare_f32(tx_ref, tx_split, n_prefill * dim);
    assert(acc_sp.nonfinite_count == 0u && acc_sp.cosine_sim > 0.9999);
    /* Also verify 1-token Decode path with 5th input buffer */
    cfg_p.seq_pos = n_prefill; cfg_p.n_tokens = 1u;
    cfg_split.seq_pos = n_prefill; cfg_split.n_tokens = 1u;
    assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, tx_ref, kv_ref) == 0);
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 5, 3), sargs5) == 0);
    erhai_llm_accuracy_t acc_spd = erhai_llm_compare_f32(tx_ref, tx_split, dim);
    assert(acc_spd.nonfinite_count == 0u && acc_spd.cosine_sim > 0.9999);
    free(tx_split); free(kv_split);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(x); free(y_ref); free(y_got); free(w_planar); free(w_v128); free(w_f32);
    free(attn_p); free(ffn_p); free(attn_v); free(ffn_v);
    free(norms); free(kv_ref); free(kv_got); free(tx_ref); free(tx_got);
}

static void test_hmx_bench_and_32tok_prefill_and_multistep_decode(uint32_t quant_type) {
    const uint32_t dim = 1024, hidden = 1024, n_heads = 8, n_kv = 2, hd = 128;
    const uint32_t kv_dim = n_kv * hd, n_prefill = 32, n_decode = 4;
    const uint32_t max_seq = n_prefill + n_decode + 16u, n_layers = 2;
    uint32_t seed = 0x52B00001u + quant_type;

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    /* 1. HMX Turbo Bench method */
    erhai_llm_hmx_bench_in_t bin = { 100u, 0u, {0u, 0u} };
    erhai_llm_hmx_bench_out_t bout;
    erhai_remote_arg_t bargs[2] = {
        {.buf = {&bin, sizeof(bin)}},
        {.buf = {&bout, sizeof(bout)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_HMX_BENCH, 1, 1), bargs) == 0);
    assert(bout.status == 0 && bout.hmx_ready == 1u && bout.bit_mismatches == 0u);

    /* 2. 32-Token Batched HMX Prefill (V128_4ROW) */
    size_t sz_wq_p = erhai_llm_matrix_bytes(dim, dim, quant_type, ERHAI_LAYOUT_PLANAR);
    size_t sz_wk_p = erhai_llm_matrix_bytes(kv_dim, dim, quant_type, ERHAI_LAYOUT_PLANAR);
    size_t sz_wg_p = erhai_llm_matrix_bytes(hidden, dim, quant_type, ERHAI_LAYOUT_PLANAR);
    size_t sz_wd_p = erhai_llm_matrix_bytes(dim, hidden, quant_type, ERHAI_LAYOUT_PLANAR);
    size_t attn_p_sz = 2u * sz_wq_p + 2u * sz_wk_p;
    size_t ffn_p_sz  = 2u * sz_wg_p + sz_wd_p;

    size_t sz_wq_v = erhai_llm_matrix_bytes(dim, dim, quant_type, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wk_v = erhai_llm_matrix_bytes(kv_dim, dim, quant_type, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wg_v = erhai_llm_matrix_bytes(hidden, dim, quant_type, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wd_v = erhai_llm_matrix_bytes(dim, hidden, quant_type, ERHAI_LAYOUT_V128_4ROW);
    size_t attn_v_sz = 2u * sz_wq_v + 2u * sz_wk_v;
    size_t ffn_v_sz  = 2u * sz_wg_v + sz_wd_v;

    uint8_t *attn_p = (uint8_t *)malloc(attn_p_sz);
    uint8_t *ffn_p  = (uint8_t *)malloc(ffn_p_sz);
    uint8_t *attn_v = (uint8_t *)malloc(attn_v_sz);
    uint8_t *ffn_v  = (uint8_t *)malloc(ffn_v_sz);

    if (quant_type == ERHAI_QUANT_Q4_0) {
        erhai_llm_fill_q4_0_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.01f);
        erhai_llm_fill_q4_0_matrix(ffn_p, 2u * hidden, dim, &seed, 0.01f);
        erhai_llm_fill_q4_0_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.01f);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p, attn_v, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_p, ffn_v, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);
    } else if (quant_type == ERHAI_QUANT_Q4_128) {
        erhai_llm_fill_q4_128_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.01f);
        erhai_llm_fill_q4_128_matrix(ffn_p, 2u * hidden, dim, &seed, 0.01f);
        erhai_llm_fill_q4_128_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.01f);
        erhai_llm_repack_q4_128_planar_to_v128(attn_p, attn_v, dim, dim);
        erhai_llm_repack_q4_128_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_q4_128_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_q4_128_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
        erhai_llm_repack_q4_128_planar_to_v128(ffn_p, ffn_v, hidden, dim);
        erhai_llm_repack_q4_128_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
        erhai_llm_repack_q4_128_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);
    } else if (quant_type == ERHAI_QUANT_LUT2) {
        erhai_llm_fill_lut2_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.012f);
        erhai_llm_fill_lut2_matrix(ffn_p, 2u * hidden, dim, &seed, 0.012f);
        erhai_llm_fill_lut2_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.012f);
        erhai_llm_repack_lut2_planar_to_v128(attn_p, attn_v, dim, dim);
        erhai_llm_repack_lut2_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_lut2_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_lut2_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
        erhai_llm_repack_lut2_planar_to_v128(ffn_p, ffn_v, hidden, dim);
        erhai_llm_repack_lut2_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
        erhai_llm_repack_lut2_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);
    } else if (quant_type == ERHAI_QUANT_LUT4) {
        erhai_llm_fill_lut4_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.012f);
        erhai_llm_fill_lut4_matrix(ffn_p, 2u * hidden, dim, &seed, 0.012f);
        erhai_llm_fill_lut4_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.012f);
        erhai_llm_repack_lut4_planar_to_v128(attn_p, attn_v, dim, dim);
        erhai_llm_repack_lut4_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_lut4_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_lut4_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
        erhai_llm_repack_lut4_planar_to_v128(ffn_p, ffn_v, hidden, dim);
        erhai_llm_repack_lut4_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
        erhai_llm_repack_lut4_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);
    } else {
        erhai_llm_fill_q8_0_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.00025f);
        erhai_llm_fill_q8_0_matrix(ffn_p, 2u * hidden, dim, &seed, 0.00025f);
        erhai_llm_fill_q8_0_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.00025f);
        erhai_llm_repack_q8_0_planar_to_v128(attn_p, attn_v, dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
        erhai_llm_repack_q8_0_planar_to_v128(ffn_p, ffn_v, hidden, dim);
        erhai_llm_repack_q8_0_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
        erhai_llm_repack_q8_0_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);
    }

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
    float *norms = (float *)malloc(norms_cnt * sizeof(float));
    for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 0.9f + 0.2f * (float)(i & 15u) / 15.0f;
    float *rcos = norms + (size_t)2u * n_layers * dim;
    float *rsin = rcos + (size_t)max_seq * (hd / 2u);
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, 500000.0f);

    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    float *x_ref = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    float *x_got = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    for (uint32_t i = 0; i < n_prefill * dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.25f);
    memcpy(x_got, x_ref, (size_t)n_prefill * dim * sizeof(float));

    erhai_llm_step_cfg_t cfg_v, cfg_p;
    memset(&cfg_v, 0, sizeof(cfg_v));
    cfg_v.dim = dim; cfg_v.hidden_dim = hidden;
    cfg_v.n_heads = n_heads; cfg_v.n_kv_heads = n_kv; cfg_v.head_dim = hd;
    cfg_v.max_seq_len = max_seq; cfg_v.n_layers = n_layers; cfg_v.layer_count = n_layers;
    cfg_v.n_tokens = n_prefill; cfg_v.weight_quant = quant_type;
    cfg_v.weight_layout = ERHAI_LAYOUT_V128_4ROW; cfg_v.phase_mask = ERHAI_LLM_PHASE_ALL;
    cfg_v.shared_layer_weights = 1u; cfg_v.n_threads = 4u; cfg_v.use_vtcm = 1u; cfg_v.rms_eps = 1e-5f;
    cfg_v.off_wq = 0u; cfg_v.off_wk = (uint32_t)sz_wq_v;
    cfg_v.off_wv = (uint32_t)(sz_wq_v + sz_wk_v); cfg_v.off_wo = (uint32_t)(sz_wq_v + 2u * sz_wk_v);
    cfg_v.off_wgate = 0u; cfg_v.off_wup = (uint32_t)sz_wg_v; cfg_v.off_wdown = (uint32_t)(2u * sz_wg_v);
    cfg_v.decode_steps = 1u;

    cfg_p = cfg_v;
    cfg_p.weight_layout = ERHAI_LAYOUT_PLANAR;
    cfg_p.off_wk = (uint32_t)sz_wq_p; cfg_p.off_wv = (uint32_t)(sz_wq_p + sz_wk_p);
    cfg_p.off_wo = (uint32_t)(sz_wq_p + 2u * sz_wk_p);
    cfg_p.off_wup = (uint32_t)sz_wg_p; cfg_p.off_wdown = (uint32_t)(2u * sz_wg_p);

    assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, x_ref, kv_ref) == 0);

    erhai_llm_step_stats_t st;
    erhai_remote_arg_t sargs[7] = {
        {.buf = {&cfg_v, sizeof(cfg_v)}},
        {.buf = {attn_v, (uint32_t)attn_v_sz}},
        {.buf = {ffn_v, (uint32_t)ffn_v_sz}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {x_got, (uint32_t)(n_prefill * dim * sizeof(float))}},
        {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
    assert(st.tokens_executed == n_prefill);
    erhai_llm_accuracy_t acc_hmx = erhai_llm_compare_f32(x_ref, x_got, n_prefill * dim);
    assert(acc_hmx.nonfinite_count == 0u && acc_hmx.cosine_sim > 0.999);

    /* 3. Multi-Step Autoregressive Decode (decode_steps = 4 in 1 INVOKE) */
    float *dx_ref = (float *)malloc(dim * sizeof(float));
    float *dx_got = (float *)malloc(dim * sizeof(float));
    for (uint32_t i = 0; i < dim; ++i) dx_ref[i] = erhai_llm_rand_f32(&seed, 0.25f);
    memcpy(dx_got, dx_ref, dim * sizeof(float));

    for (uint32_t d = 0; d < n_decode; ++d) {
        cfg_p.seq_pos = n_prefill + d;
        cfg_p.n_tokens = 1u;
        assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, dx_ref, kv_ref) == 0);
    }

    cfg_v.seq_pos = n_prefill;
    cfg_v.n_tokens = 1u;
    cfg_v.decode_steps = n_decode;
    sargs[4].buf.pv = dx_got;
    sargs[4].buf.nLen = dim * sizeof(float);
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
    assert(st.tokens_executed == n_decode);
    assert(st.layers_executed == n_decode * n_layers);
    erhai_llm_accuracy_t acc_m = erhai_llm_compare_f32(dx_ref, dx_got, dim);
    assert(acc_m.nonfinite_count == 0u && acc_m.cosine_sim > 0.999);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(attn_p); free(ffn_p); free(attn_v); free(ffn_v);
    free(norms); free(kv_ref); free(kv_got); free(x_ref); free(x_got); free(dx_ref); free(dx_got);
}

static void test_n6_4_lut2_lut4_gemv_and_prefill(void) {
    const uint32_t N = 64u, K = 1024u;
    uint32_t seed = 0x64012345u;

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    float *xf = (float *)malloc(K * sizeof(float));
    float *yf_ref = (float *)malloc(N * sizeof(float));
    float *yf_got = (float *)malloc(N * sizeof(float));
    for (uint32_t i = 0; i < K; ++i) xf[i] = erhai_llm_rand_f32(&seed, 1.0f);

    const uint32_t quants[2] = { ERHAI_QUANT_LUT2, ERHAI_QUANT_LUT4 };
    for (int qi = 0; qi < 2; ++qi) {
        uint32_t qt = quants[qi];
        size_t p_sz = erhai_llm_matrix_bytes(N, K, qt, ERHAI_LAYOUT_PLANAR);
        size_t v_sz = erhai_llm_matrix_bytes(N, K, qt, ERHAI_LAYOUT_V128_4ROW);
        uint8_t *Wp = (uint8_t *)malloc(p_sz);
        uint8_t *Wv = (uint8_t *)malloc(v_sz);
        if (qt == ERHAI_QUANT_LUT2) {
            erhai_llm_fill_lut2_matrix(Wp, N, K, &seed, 0.04f);
            erhai_llm_repack_lut2_planar_to_v128(Wp, Wv, N, K);
            erhai_llm_ref_gemv_lut2(Wp, xf, yf_ref, N, K);
        } else {
            erhai_llm_fill_lut4_matrix(Wp, N, K, &seed, 0.04f);
            erhai_llm_repack_lut4_planar_to_v128(Wp, Wv, N, K);
            erhai_llm_ref_gemv_lut4(Wp, xf, yf_ref, N, K);
        }

        /* Planar GEMV */
        erhai_llm_gemv_cfg_t gcfg = {K, N, qt, 4u, 1u, 1u, ERHAI_LAYOUT_PLANAR, 0u};
        erhai_llm_gemv_stats_t gst;
        erhai_remote_arg_t gargs[5] = {
            {.buf = {&gcfg, sizeof(gcfg)}},
            {.buf = {Wp, (uint32_t)p_sz}},
            {.buf = {xf, K * sizeof(float)}},
            {.buf = {yf_got, N * sizeof(float)}},
            {.buf = {&gst, sizeof(gst)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
        erhai_llm_accuracy_t acc_p = erhai_llm_compare_f32(yf_ref, yf_got, N);
        assert(acc_p.nonfinite_count == 0u && acc_p.cosine_sim > 0.99999);

        /* V128_4ROW GEMV */
        gcfg.weight_layout = ERHAI_LAYOUT_V128_4ROW;
        gargs[1].buf.pv = Wv;
        gargs[1].buf.nLen = (uint32_t)v_sz;
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
        erhai_llm_accuracy_t acc_v = erhai_llm_compare_f32(yf_ref, yf_got, N);
        assert(acc_v.nonfinite_count == 0u && acc_v.cosine_sim > 0.99999);

        free(Wp);
        free(Wv);
    }

    /* LUT2 & LUT4 8-token HMX Prefill + 1-token Decode Transformer step */
    for (int qi = 0; qi < 2; ++qi) {
        uint32_t qt = quants[qi];
        const uint32_t dim = 1024u, hidden = 1024u, n_heads = 16u, n_kv = 4u, hd = 64u;
        const uint32_t kv_dim = n_kv * hd, max_seq = 32u, n_layers = 2u, n_pre = 8u;

        size_t p_wq = erhai_llm_matrix_bytes(dim, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t p_wk = erhai_llm_matrix_bytes(kv_dim, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t p_wg = erhai_llm_matrix_bytes(hidden, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t p_wd = erhai_llm_matrix_bytes(dim, hidden, qt, ERHAI_LAYOUT_PLANAR);
        size_t v_wq = erhai_llm_matrix_bytes(dim, dim, qt, ERHAI_LAYOUT_V128_4ROW);
        size_t v_wk = erhai_llm_matrix_bytes(kv_dim, dim, qt, ERHAI_LAYOUT_V128_4ROW);
        size_t v_wg = erhai_llm_matrix_bytes(hidden, dim, qt, ERHAI_LAYOUT_V128_4ROW);
        size_t v_wd = erhai_llm_matrix_bytes(dim, hidden, qt, ERHAI_LAYOUT_V128_4ROW);

        uint8_t *ap = (uint8_t *)malloc(2u * p_wq + 2u * p_wk);
        uint8_t *fp = (uint8_t *)malloc(2u * p_wg + p_wd);
        uint8_t *av = (uint8_t *)malloc(2u * v_wq + 2u * v_wk);
        uint8_t *fv = (uint8_t *)malloc(2u * v_wg + v_wd);

        if (qt == ERHAI_QUANT_LUT2) {
            erhai_llm_fill_lut2_matrix(ap, dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut2_matrix(ap + p_wq, kv_dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut2_matrix(ap + p_wq + p_wk, kv_dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut2_matrix(ap + p_wq + 2u * p_wk, dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut2_matrix(fp, hidden, dim, &seed, 0.015f);
            erhai_llm_fill_lut2_matrix(fp + p_wg, hidden, dim, &seed, 0.015f);
            erhai_llm_fill_lut2_matrix(fp + 2u * p_wg, dim, hidden, &seed, 0.015f);

            erhai_llm_repack_lut2_planar_to_v128(ap, av, dim, dim);
            erhai_llm_repack_lut2_planar_to_v128(ap + p_wq, av + v_wq, kv_dim, dim);
            erhai_llm_repack_lut2_planar_to_v128(ap + p_wq + p_wk, av + v_wq + v_wk, kv_dim, dim);
            erhai_llm_repack_lut2_planar_to_v128(ap + p_wq + 2u * p_wk, av + v_wq + 2u * v_wk, dim, dim);
            erhai_llm_repack_lut2_planar_to_v128(fp, fv, hidden, dim);
            erhai_llm_repack_lut2_planar_to_v128(fp + p_wg, fv + v_wg, hidden, dim);
            erhai_llm_repack_lut2_planar_to_v128(fp + 2u * p_wg, fv + 2u * v_wg, dim, hidden);
        } else {
            erhai_llm_fill_lut4_matrix(ap, dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut4_matrix(ap + p_wq, kv_dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut4_matrix(ap + p_wq + p_wk, kv_dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut4_matrix(ap + p_wq + 2u * p_wk, dim, dim, &seed, 0.015f);
            erhai_llm_fill_lut4_matrix(fp, hidden, dim, &seed, 0.015f);
            erhai_llm_fill_lut4_matrix(fp + p_wg, hidden, dim, &seed, 0.015f);
            erhai_llm_fill_lut4_matrix(fp + 2u * p_wg, dim, hidden, &seed, 0.015f);

            erhai_llm_repack_lut4_planar_to_v128(ap, av, dim, dim);
            erhai_llm_repack_lut4_planar_to_v128(ap + p_wq, av + v_wq, kv_dim, dim);
            erhai_llm_repack_lut4_planar_to_v128(ap + p_wq + p_wk, av + v_wq + v_wk, kv_dim, dim);
            erhai_llm_repack_lut4_planar_to_v128(ap + p_wq + 2u * p_wk, av + v_wq + 2u * v_wk, dim, dim);
            erhai_llm_repack_lut4_planar_to_v128(fp, fv, hidden, dim);
            erhai_llm_repack_lut4_planar_to_v128(fp + p_wg, fv + v_wg, hidden, dim);
            erhai_llm_repack_lut4_planar_to_v128(fp + 2u * p_wg, fv + 2u * v_wg, dim, hidden);
        }

        size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
        float *norms = (float *)malloc(norms_cnt * sizeof(float));
        for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 1.0f;
        erhai_llm_precompute_rope(norms + (size_t)2u * n_layers * dim,
                                  norms + (size_t)2u * n_layers * dim + (size_t)max_seq * (hd / 2u),
                                  max_seq, hd, 500000.0f);

        size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
        uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
        uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
        float *xr = (float *)malloc((size_t)n_pre * dim * sizeof(float));
        float *xg = (float *)malloc((size_t)n_pre * dim * sizeof(float));
        for (uint32_t i = 0; i < n_pre * dim; ++i) xr[i] = erhai_llm_rand_f32(&seed, 0.25f);
        memcpy(xg, xr, (size_t)n_pre * dim * sizeof(float));

        erhai_llm_step_cfg_t cp, cv;
        memset(&cp, 0, sizeof(cp));
        cp.dim = dim; cp.hidden_dim = hidden; cp.n_heads = n_heads; cp.n_kv_heads = n_kv;
        cp.head_dim = hd; cp.max_seq_len = max_seq; cp.n_layers = n_layers;
        cp.layer_count = n_layers; cp.seq_pos = 0u; cp.n_tokens = n_pre;
        cp.weight_quant = qt; cp.weight_layout = ERHAI_LAYOUT_PLANAR;
        cp.phase_mask = ERHAI_LLM_PHASE_ALL; cp.shared_layer_weights = 1u;
        cp.n_threads = 4u; cp.use_vtcm = 1u; cp.rms_eps = 1e-5f;
        cp.off_wq = 0u; cp.off_wk = (uint32_t)p_wq;
        cp.off_wv = (uint32_t)(p_wq + p_wk); cp.off_wo = (uint32_t)(p_wq + 2u * p_wk);
        cp.off_wgate = 0u; cp.off_wup = (uint32_t)p_wg; cp.off_wdown = (uint32_t)(2u * p_wg);

        cv = cp;
        cv.weight_layout = ERHAI_LAYOUT_V128_4ROW;
        cv.off_wq = 0u; cv.off_wk = (uint32_t)v_wq;
        cv.off_wv = (uint32_t)(v_wq + v_wk); cv.off_wo = (uint32_t)(v_wq + 2u * v_wk);
        cv.off_wgate = 0u; cv.off_wup = (uint32_t)v_wg; cv.off_wdown = (uint32_t)(2u * v_wg);

        assert(erhai_llm_ref_transformer_step(&cp, ap, fp, norms, xr, kv_ref) == 0);
        erhai_llm_step_stats_t st;
        erhai_remote_arg_t sargs[7] = {
            {.buf = {&cv, sizeof(cv)}},
            {.buf = {av, (uint32_t)(2u * v_wq + 2u * v_wk)}},
            {.buf = {fv, (uint32_t)(2u * v_wg + v_wd)}},
            {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
            {.buf = {xg, (uint32_t)(n_pre * dim * sizeof(float))}},
            {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
            {.buf = {&st, sizeof(st)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
        erhai_llm_accuracy_t acc_pre = erhai_llm_compare_f32(xr, xg, n_pre * dim);
        assert(acc_pre.nonfinite_count == 0u && acc_pre.cosine_sim > 0.9999);

        /* Follow-up decode token */
        cp.seq_pos = n_pre; cp.n_tokens = 1u;
        cv.seq_pos = n_pre; cv.n_tokens = 1u;
        assert(erhai_llm_ref_transformer_step(&cp, ap, fp, norms, xr, kv_ref) == 0);
        sargs[4].buf.nLen = dim * sizeof(float);
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
        erhai_llm_accuracy_t acc_dec = erhai_llm_compare_f32(xr, xg, dim);
        assert(acc_dec.nonfinite_count == 0u && acc_dec.cosine_sim > 0.9999);

        free(ap); free(fp); free(av); free(fv);
        free(norms); free(kv_ref); free(kv_got); free(xr); free(xg);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(xf); free(yf_ref); free(yf_got);
}

static void test_n6_4_lora_hot_switch_and_bounds(void) {
    const uint32_t N = 128u, K = 1024u;
    uint32_t seed = 0x77112233u;

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    size_t p_sz = erhai_llm_matrix_bytes(N, K, ERHAI_QUANT_LUT4, ERHAI_LAYOUT_PLANAR);
    size_t v_sz = erhai_llm_matrix_bytes(N, K, ERHAI_QUANT_LUT4, ERHAI_LAYOUT_V128_4ROW);
    uint8_t *Wp = (uint8_t *)malloc(p_sz);
    uint8_t *Wv = (uint8_t *)malloc(v_sz);
    erhai_llm_fill_lut4_matrix(Wp, N, K, &seed, 0.03f);
    erhai_llm_repack_lut4_planar_to_v128(Wp, Wv, N, K);

    float *xf = (float *)malloc(K * sizeof(float));
    float *y_ref = (float *)malloc(N * sizeof(float));
    float *y_got = (float *)malloc(N * sizeof(float));
    float *y_prev = (float *)calloc(N, sizeof(float));
    for (uint32_t i = 0; i < K; ++i) xf[i] = erhai_llm_rand_f32(&seed, 0.8f);

    const uint32_t ranks[3] = { 8u, 16u, 32u };
    for (uint32_t ai = 0u; ai < 3u; ++ai) {
        uint32_t rank = ranks[ai];
        size_t lbytes = erhai_lora_buffer_bytes(N, K, rank, NULL, NULL);
        uint8_t *lbuf = (uint8_t *)calloc(1u, lbytes);
        erhai_llm_fill_lora_adapter(lbuf, ai + 1u, N, K, rank, 2.0f / (float)rank, &seed);

        assert(erhai_llm_ref_lora_gemv(Wp, xf, lbuf, lbytes, y_ref, N, K, ERHAI_QUANT_LUT4, 1u) == 0);

        erhai_llm_lora_gemv_cfg_t lcfg = {K, N, ERHAI_QUANT_LUT4, ERHAI_LAYOUT_V128_4ROW, 4u, 1u, 1u, 1u};
        erhai_llm_gemv_stats_t gst;
        erhai_remote_arg_t largs[6] = {
            {.buf = {&lcfg, sizeof(lcfg)}},
            {.buf = {Wv, (uint32_t)v_sz}},
            {.buf = {xf, K * sizeof(float)}},
            {.buf = {lbuf, (uint32_t)lbytes}},
            {.buf = {y_got, N * sizeof(float)}},
            {.buf = {&gst, sizeof(gst)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_LORA_GEMV, 4, 2), largs) == 0);
        erhai_llm_accuracy_t acc = erhai_llm_compare_f32(y_ref, y_got, N);
        assert(acc.nonfinite_count == 0u && acc.cosine_sim > 0.99999);
        if (ai > 0u) {
            erhai_llm_accuracy_t diff = erhai_llm_compare_f32(y_prev, y_got, N);
            assert(diff.max_abs_err > 1e-2);
        }
        memcpy(y_prev, y_got, N * sizeof(float));

        /* Invalid LoRA header / bounds rejection checks */
        if (ai == 1u) {
            erhai_lora_hdr_t *bad = (erhai_lora_hdr_t *)lbuf;
            bad->magic = 0xDEADBEEFu;
            assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_LORA_GEMV, 4, 2), largs) == -22);
            bad->magic = ERHAI_LORA_MAGIC;
            bad->rank = ERHAI_LORA_MAX_RANK + 1u;
            assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_LORA_GEMV, 4, 2), largs) == -22);
            bad->rank = rank;
            largs[3].buf.nLen = (uint32_t)(lbytes - 16u);
            assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_LORA_GEMV, 4, 2), largs) == -22);
        }
        free(lbuf);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(Wp); free(Wv); free(xf); free(y_ref); free(y_got); free(y_prev);
}

static void test_n6_4_paged_kv_2k_4k_and_bounds(void) {
    const uint32_t dim = 1024u, hidden = 1024u, n_heads = 16u, n_kv = 4u, hd = 64u;
    const uint32_t kv_dim = n_kv * hd, n_layers = 2u;
    uint32_t seed = 0x99887766u;

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    size_t p_wq = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_PLANAR);
    size_t p_wk = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_PLANAR);
    size_t p_wg = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_PLANAR);
    size_t p_wd = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_PLANAR);
    size_t v_wq = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_V128_4ROW);
    size_t v_wk = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_V128_4ROW);
    size_t v_wg = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_V128_4ROW);
    size_t v_wd = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_LUT2, ERHAI_LAYOUT_V128_4ROW);

    uint8_t *ap = (uint8_t *)malloc(2u * p_wq + 2u * p_wk);
    uint8_t *fp = (uint8_t *)malloc(2u * p_wg + p_wd);
    uint8_t *av = (uint8_t *)malloc(2u * v_wq + 2u * v_wk);
    uint8_t *fv = (uint8_t *)malloc(2u * v_wg + v_wd);

    erhai_llm_fill_lut2_matrix(ap, dim, dim, &seed, 0.015f);
    erhai_llm_fill_lut2_matrix(ap + p_wq, kv_dim, dim, &seed, 0.015f);
    erhai_llm_fill_lut2_matrix(ap + p_wq + p_wk, kv_dim, dim, &seed, 0.015f);
    erhai_llm_fill_lut2_matrix(ap + p_wq + 2u * p_wk, dim, dim, &seed, 0.015f);
    erhai_llm_fill_lut2_matrix(fp, hidden, dim, &seed, 0.015f);
    erhai_llm_fill_lut2_matrix(fp + p_wg, hidden, dim, &seed, 0.015f);
    erhai_llm_fill_lut2_matrix(fp + 2u * p_wg, dim, hidden, &seed, 0.015f);
    erhai_llm_repack_lut2_planar_to_v128(ap, av, dim, dim);
    erhai_llm_repack_lut2_planar_to_v128(ap + p_wq, av + v_wq, kv_dim, dim);
    erhai_llm_repack_lut2_planar_to_v128(ap + p_wq + p_wk, av + v_wq + v_wk, kv_dim, dim);
    erhai_llm_repack_lut2_planar_to_v128(ap + p_wq + 2u * p_wk, av + v_wq + 2u * v_wk, dim, dim);
    erhai_llm_repack_lut2_planar_to_v128(fp, fv, hidden, dim);
    erhai_llm_repack_lut2_planar_to_v128(fp + p_wg, fv + v_wg, hidden, dim);
    erhai_llm_repack_lut2_planar_to_v128(fp + 2u * p_wg, fv + 2u * v_wg, dim, hidden);

    const uint32_t seq_lens[2] = { 2048u, 4096u };
    for (int si = 0; si < 2; ++si) {
        uint32_t max_seq = seq_lens[si];
        uint32_t max_lp = max_seq / ERHAI_KV_PAGE_TOKENS;
        uint32_t num_pp = max_lp;
        size_t kv_bytes = erhai_kv_paged_buffer_bytes(n_layers, max_lp, num_pp, kv_dim, 1u, NULL);
        uint8_t *kv_ref = (uint8_t *)calloc(1u, kv_bytes);
        uint8_t *kv_got = (uint8_t *)calloc(1u, kv_bytes);
        erhai_kv_paged_init(kv_ref, n_layers, max_seq, num_pp, kv_dim, 1u, 37u);
        /* Permute physical page table (reverse mapping) to prove true indirect lookup */
        int32_t *pt_ref = (int32_t *)(kv_ref + sizeof(erhai_kv_paged_hdr_t));
        for (uint32_t lp = 0u; lp < max_lp; ++lp) pt_ref[lp] = (int32_t)(num_pp - 1u - lp);
        memcpy(kv_got, kv_ref, kv_bytes);

        size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
        float *norms = (float *)malloc(norms_cnt * sizeof(float));
        for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 1.0f;
        erhai_llm_precompute_rope(norms + (size_t)2u * n_layers * dim,
                                  norms + (size_t)2u * n_layers * dim + (size_t)max_seq * (hd / 2u),
                                  max_seq, hd, 500000.0f);

        float *xr = (float *)malloc(dim * sizeof(float));
        float *xg = (float *)malloc(dim * sizeof(float));
        for (uint32_t i = 0; i < dim; ++i) xr[i] = erhai_llm_rand_f32(&seed, 0.25f);
        memcpy(xg, xr, dim * sizeof(float));

        erhai_llm_step_cfg_t cp, cv;
        memset(&cp, 0, sizeof(cp));
        cp.dim = dim; cp.hidden_dim = hidden; cp.n_heads = n_heads; cp.n_kv_heads = n_kv;
        cp.head_dim = hd; cp.max_seq_len = max_seq; cp.n_layers = n_layers;
        cp.layer_count = n_layers; cp.seq_pos = max_seq - 4u; cp.n_tokens = 1u;
        cp.weight_quant = ERHAI_QUANT_LUT2; cp.weight_layout = ERHAI_LAYOUT_PLANAR;
        cp.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_PAGED_KV;
        cp.shared_layer_weights = 1u; cp.n_threads = 4u; cp.use_vtcm = 1u; cp.rms_eps = 1e-5f;
        cp.off_wq = 0u; cp.off_wk = (uint32_t)p_wq;
        cp.off_wv = (uint32_t)(p_wq + p_wk); cp.off_wo = (uint32_t)(p_wq + 2u * p_wk);
        cp.off_wgate = 0u; cp.off_wup = (uint32_t)p_wg; cp.off_wdown = (uint32_t)(2u * p_wg);

        cv = cp;
        cv.weight_layout = ERHAI_LAYOUT_V128_4ROW;
        cv.off_wq = 0u; cv.off_wk = (uint32_t)v_wq;
        cv.off_wv = (uint32_t)(v_wq + v_wk); cv.off_wo = (uint32_t)(v_wq + 2u * v_wk);
        cv.off_wgate = 0u; cv.off_wup = (uint32_t)v_wg; cv.off_wdown = (uint32_t)(2u * v_wg);

        assert(erhai_llm_ref_transformer_step(&cp, ap, fp, norms, xr, (uint16_t *)kv_ref) == 0);
        erhai_llm_step_stats_t st;
        erhai_remote_arg_t sargs[7] = {
            {.buf = {&cv, sizeof(cv)}},
            {.buf = {av, (uint32_t)(2u * v_wq + 2u * v_wk)}},
            {.buf = {fv, (uint32_t)(2u * v_wg + v_wd)}},
            {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
            {.buf = {xg, (uint32_t)(dim * sizeof(float))}},
            {.buf = {kv_got, (uint32_t)kv_bytes}},
            {.buf = {&st, sizeof(st)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
        erhai_llm_accuracy_t acc = erhai_llm_compare_f32(xr, xg, dim);
        assert(acc.nonfinite_count == 0u && acc.cosine_sim > 0.9999);

        /* Boundary checks: unmapped page (-1) and out-of-range physical page must return -22 */
        int32_t *pt_got = (int32_t *)(kv_got + sizeof(erhai_kv_paged_hdr_t));
        pt_got[max_lp - 1u] = -1;
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == -22);
        pt_got[max_lp - 1u] = (int32_t)num_pp;
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == -22);

        free(kv_ref); free(kv_got); free(norms); free(xr); free(xg);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(ap); free(fp); free(av); free(fv);
}

static void test_pr07_hmx_prefill_128_tails_planar_and_tok1(void) {
    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    /* 1. V128_4ROW Q4_0 with P=128 (6 threads) and non-32-aligned P=37 + FORCE_TOK1 comparison */
    {
        const uint32_t dim = 1024u, hidden = 1024u, n_heads = 8u, n_kv = 2u, hd = 128u;
        const uint32_t kv_dim = n_kv * hd, n_layers = 1u, max_seq = 144u;
        uint32_t seed = 0x07071280u;
        size_t sz_wq_p = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
        size_t sz_wk_p = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
        size_t sz_wg_p = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
        size_t sz_wd_p = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
        size_t sz_wq_v = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        size_t sz_wk_v = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        size_t sz_wg_v = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        size_t sz_wd_v = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);

        uint8_t *attn_p = (uint8_t *)malloc(2u * sz_wq_p + 2u * sz_wk_p);
        uint8_t *ffn_p  = (uint8_t *)malloc(2u * sz_wg_p + sz_wd_p);
        uint8_t *attn_v = (uint8_t *)malloc(2u * sz_wq_v + 2u * sz_wk_v);
        uint8_t *ffn_v  = (uint8_t *)malloc(2u * sz_wg_v + sz_wd_v);
        erhai_llm_fill_q4_0_matrix(attn_p, 2u * dim + 2u * kv_dim, dim, &seed, 0.01f);
        erhai_llm_fill_q4_0_matrix(ffn_p, 2u * hidden, dim, &seed, 0.01f);
        erhai_llm_fill_q4_0_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.01f);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p, attn_v, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_p, ffn_v, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);

        size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
        size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
        float *norms = (float *)malloc(norms_cnt * sizeof(float));
        for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 1.0f;
        erhai_llm_precompute_rope(norms + 2u * n_layers * dim,
                                  norms + 2u * n_layers * dim + max_seq * (hd / 2u),
                                  max_seq, hd, 500000.0f);

        uint32_t test_ps[2] = { 128u, 37u };
        for (uint32_t pi = 0; pi < 2u; ++pi) {
            uint32_t P = test_ps[pi];
            float *x_in  = (float *)malloc((size_t)P * dim * sizeof(float));
            float *x_ref = (float *)malloc((size_t)P * dim * sizeof(float));
            float *x_hmx = (float *)malloc((size_t)P * dim * sizeof(float));
            float *x_tk1 = (float *)malloc((size_t)P * dim * sizeof(float));
            uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
            uint16_t *kv_hmx = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
            uint16_t *kv_tk1 = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
            for (uint32_t i = 0; i < P * dim; ++i) x_in[i] = erhai_llm_rand_f32(&seed, 0.25f);
            memcpy(x_ref, x_in, (size_t)P * dim * sizeof(float));
            memcpy(x_hmx, x_in, (size_t)P * dim * sizeof(float));
            memcpy(x_tk1, x_in, (size_t)P * dim * sizeof(float));

            erhai_llm_step_cfg_t cfg_p, cfg_v;
            memset(&cfg_p, 0, sizeof(cfg_p));
            cfg_p.dim = dim; cfg_p.hidden_dim = hidden;
            cfg_p.n_heads = n_heads; cfg_p.n_kv_heads = n_kv; cfg_p.head_dim = hd;
            cfg_p.max_seq_len = max_seq; cfg_p.n_layers = n_layers; cfg_p.layer_count = n_layers;
            cfg_p.n_tokens = P; cfg_p.weight_quant = ERHAI_QUANT_Q4_0;
            cfg_p.weight_layout = ERHAI_LAYOUT_PLANAR; cfg_p.phase_mask = ERHAI_LLM_PHASE_ALL;
            cfg_p.shared_layer_weights = 1u; cfg_p.n_threads = 6u; cfg_p.use_vtcm = 1u; cfg_p.rms_eps = 1e-5f;
            cfg_p.off_wq = 0u; cfg_p.off_wk = (uint32_t)sz_wq_p;
            cfg_p.off_wv = (uint32_t)(sz_wq_p + sz_wk_p); cfg_p.off_wo = (uint32_t)(sz_wq_p + 2u * sz_wk_p);
            cfg_p.off_wgate = 0u; cfg_p.off_wup = (uint32_t)sz_wg_p; cfg_p.off_wdown = (uint32_t)(2u * sz_wg_p);

            cfg_v = cfg_p;
            cfg_v.weight_layout = ERHAI_LAYOUT_V128_4ROW;
            cfg_v.off_wk = (uint32_t)sz_wq_v; cfg_v.off_wv = (uint32_t)(sz_wq_v + sz_wk_v);
            cfg_v.off_wo = (uint32_t)(sz_wq_v + 2u * sz_wk_v);
            cfg_v.off_wup = (uint32_t)sz_wg_v; cfg_v.off_wdown = (uint32_t)(2u * sz_wg_v);

            assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, x_ref, kv_ref) == 0);
            erhai_llm_step_stats_t st;
            erhai_remote_arg_t sargs[7] = {
                {.buf = {&cfg_v, sizeof(cfg_v)}},
                {.buf = {attn_v, (uint32_t)(2u * sz_wq_v + 2u * sz_wk_v)}},
                {.buf = {ffn_v, (uint32_t)(2u * sz_wg_v + sz_wd_v)}},
                {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
                {.buf = {x_hmx, (uint32_t)((size_t)P * dim * sizeof(float))}},
                {.buf = {kv_hmx, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
                {.buf = {&st, sizeof(st)}}
            };
            assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
            erhai_llm_accuracy_t acc_hmx = erhai_llm_compare_f32(x_ref, x_hmx, P * dim);
            assert(acc_hmx.nonfinite_count == 0u && acc_hmx.cosine_sim >= 0.999);

            if (P == 37u) {
                cfg_v.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_FORCE_TOK1;
                sargs[4].buf.pv = x_tk1;
                sargs[5].buf.pv = kv_tk1;
                assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
                erhai_llm_accuracy_t acc_tk1 = erhai_llm_compare_f32(x_ref, x_tk1, P * dim);
                assert(acc_tk1.nonfinite_count == 0u && acc_tk1.cosine_sim >= 0.9995);
            }

            free(x_in); free(x_ref); free(x_hmx); free(x_tk1);
            free(kv_ref); free(kv_hmx); free(kv_tk1);
        }
        free(attn_p); free(ffn_p); free(attn_v); free(ffn_v); free(norms);
    }

    /* 2. PLANAR Q4_0 & Q8_0 HMX Prefill with non-32-aligned P=71 and dim=128 (non-1024 K) */
    uint32_t quants[2] = { ERHAI_QUANT_Q4_0, ERHAI_QUANT_Q8_0 };
    for (uint32_t qi = 0; qi < 2u; ++qi) {
        uint32_t qt = quants[qi];
        const uint32_t dim = 128u, hidden = 256u, n_heads = 4u, n_kv = 2u, hd = 32u;
        const uint32_t kv_dim = n_kv * hd, n_layers = 1u, P = 71u, max_seq = 96u;
        uint32_t seed = 0x07070071u + qt;
        size_t sz_wq = erhai_llm_matrix_bytes(dim, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t sz_wk = erhai_llm_matrix_bytes(kv_dim, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t sz_wg = erhai_llm_matrix_bytes(hidden, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t sz_wd = erhai_llm_matrix_bytes(dim, hidden, qt, ERHAI_LAYOUT_PLANAR);
        uint8_t *attn_p = (uint8_t *)malloc(2u * sz_wq + 2u * sz_wk);
        uint8_t *ffn_p  = (uint8_t *)malloc(2u * sz_wg + sz_wd);
        if (qt == ERHAI_QUANT_Q4_0) {
            erhai_llm_fill_q4_0_matrix(attn_p, 2u * dim + 2u * kv_dim, dim, &seed, 0.02f);
            erhai_llm_fill_q4_0_matrix(ffn_p, 2u * hidden, dim, &seed, 0.02f);
            erhai_llm_fill_q4_0_matrix(ffn_p + 2u * sz_wg, dim, hidden, &seed, 0.02f);
        } else {
            erhai_llm_fill_q8_0_matrix(attn_p, 2u * dim + 2u * kv_dim, dim, &seed, 0.001f);
            erhai_llm_fill_q8_0_matrix(ffn_p, 2u * hidden, dim, &seed, 0.001f);
            erhai_llm_fill_q8_0_matrix(ffn_p + 2u * sz_wg, dim, hidden, &seed, 0.001f);
        }

        size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
        size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
        float *norms = (float *)malloc(norms_cnt * sizeof(float));
        for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 1.0f;
        erhai_llm_precompute_rope(norms + 2u * n_layers * dim,
                                  norms + 2u * n_layers * dim + max_seq * (hd / 2u),
                                  max_seq, hd, 500000.0f);
        float *x_ref = (float *)malloc((size_t)P * dim * sizeof(float));
        float *x_got = (float *)malloc((size_t)P * dim * sizeof(float));
        uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
        uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
        for (uint32_t i = 0; i < P * dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.25f);
        memcpy(x_got, x_ref, (size_t)P * dim * sizeof(float));

        erhai_llm_step_cfg_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.dim = dim; cfg.hidden_dim = hidden;
        cfg.n_heads = n_heads; cfg.n_kv_heads = n_kv; cfg.head_dim = hd;
        cfg.max_seq_len = max_seq; cfg.n_layers = n_layers; cfg.layer_count = n_layers;
        cfg.n_tokens = P; cfg.weight_quant = qt;
        cfg.weight_layout = ERHAI_LAYOUT_PLANAR; cfg.phase_mask = ERHAI_LLM_PHASE_ALL;
        cfg.shared_layer_weights = 1u; cfg.n_threads = 6u; cfg.use_vtcm = 1u; cfg.rms_eps = 1e-5f;
        cfg.off_wq = 0u; cfg.off_wk = (uint32_t)sz_wq;
        cfg.off_wv = (uint32_t)(sz_wq + sz_wk); cfg.off_wo = (uint32_t)(sz_wq + 2u * sz_wk);
        cfg.off_wgate = 0u; cfg.off_wup = (uint32_t)sz_wg; cfg.off_wdown = (uint32_t)(2u * sz_wg);

        assert(erhai_llm_ref_transformer_step(&cfg, attn_p, ffn_p, norms, x_ref, kv_ref) == 0);
        erhai_llm_step_stats_t st;
        erhai_remote_arg_t sargs[7] = {
            {.buf = {&cfg, sizeof(cfg)}},
            {.buf = {attn_p, (uint32_t)(2u * sz_wq + 2u * sz_wk)}},
            {.buf = {ffn_p, (uint32_t)(2u * sz_wg + sz_wd)}},
            {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
            {.buf = {x_got, (uint32_t)((size_t)P * dim * sizeof(float))}},
            {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
            {.buf = {&st, sizeof(st)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), sargs) == 0);
        erhai_llm_accuracy_t acc = erhai_llm_compare_f32(x_ref, x_got, P * dim);
        assert(acc.nonfinite_count == 0u && acc.cosine_sim >= 0.999);

        free(attn_p); free(ffn_p); free(norms);
        free(x_ref); free(x_got); free(kv_ref); free(kv_got);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
}

static void test_pr10_qwen2_qkv_bias_neox_and_k256_v128(void) {
    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    /* 1. K % 256 == 0 V128_4ROW GEMV tests (K = 256, 1536, 2560) for Q4_0, Q4_128, Q8_0 */
    const uint32_t ks[3] = { 256u, 1536u, 2560u };
    const uint32_t qts[3] = { ERHAI_QUANT_Q4_0, ERHAI_QUANT_Q4_128, ERHAI_QUANT_Q8_0 };
    const uint32_t N = 64u;
    uint32_t seed = 0x10A0BEEFu;
    for (int ki = 0; ki < 3; ++ki) {
        uint32_t K = ks[ki];
        float *x = (float *)malloc(K * sizeof(float));
        float *y_ref = (float *)malloc(N * sizeof(float));
        float *y_got = (float *)malloc(N * sizeof(float));
        for (uint32_t i = 0; i < K; ++i) x[i] = erhai_llm_rand_f32(&seed, 1.0f);

        for (int qi = 0; qi < 3; ++qi) {
            uint32_t qt = qts[qi];
            assert(erhai_llm_can_v128_4row_quant(N, K, qt) == 1);
            size_t p_sz = (size_t)N * erhai_llm_row_bytes(K, qt);
            size_t v_sz = erhai_llm_matrix_bytes(N, K, qt, ERHAI_LAYOUT_V128_4ROW);
            uint8_t *wp = (uint8_t *)malloc(p_sz);
            uint8_t *wv = (uint8_t *)malloc(v_sz);
            if (qt == ERHAI_QUANT_Q4_0) {
                erhai_llm_fill_q4_0_matrix(wp, N, K, &seed, 0.05f);
                erhai_llm_ref_gemv_q4_0(wp, x, y_ref, N, K);
                erhai_llm_repack_q4_0_planar_to_v128(wp, wv, N, K);
            } else if (qt == ERHAI_QUANT_Q4_128) {
                erhai_llm_fill_q4_128_matrix(wp, N, K, &seed, 0.05f);
                erhai_llm_ref_gemv_q4_128(wp, x, y_ref, N, K);
                erhai_llm_repack_q4_128_planar_to_v128(wp, wv, N, K);
            } else {
                erhai_llm_fill_q8_0_matrix(wp, N, K, &seed, 0.002f);
                erhai_llm_ref_gemv_q8_0(wp, x, y_ref, N, K);
                erhai_llm_repack_q8_0_planar_to_v128(wp, wv, N, K);
            }

            erhai_llm_gemv_cfg_t gcfg;
            memset(&gcfg, 0, sizeof(gcfg));
            gcfg.K = K; gcfg.N = N; gcfg.quant_type = qt;
            gcfg.n_threads = 6u; gcfg.use_vtcm = 1u; gcfg.iters_inside_dsp = 1u;
            gcfg.weight_layout = ERHAI_LAYOUT_V128_4ROW;
            erhai_llm_gemv_stats_t gst;
            erhai_remote_arg_t gargs[5] = {
                {.buf = {&gcfg, sizeof(gcfg)}},
                {.buf = {wv, (uint32_t)v_sz}},
                {.buf = {x, (uint32_t)(K * sizeof(float))}},
                {.buf = {y_got, (uint32_t)(N * sizeof(float))}},
                {.buf = {&gst, sizeof(gst)}}
            };
            assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_GEMV_BENCH, 3, 2), gargs) == 0);
            erhai_llm_accuracy_t acc = erhai_llm_compare_f32(y_ref, y_got, N);
            assert(acc.nonfinite_count == 0u && acc.cosine_sim >= 0.9999);

            /* Also verify direct GGML Q4_0 -> V128_4ROW repacker matches planar->v128 bit-for-bit */
            if (qt == ERHAI_QUANT_Q4_0) {
                uint32_t nb = K >> 5;
                uint8_t *w_ggml = (uint8_t *)malloc((size_t)N * nb * 18u);
                uint8_t *wv2 = (uint8_t *)malloc(v_sz);
                size_t qs_b = (size_t)nb * 16u;
                size_t pr_b = qs_b + (size_t)nb * 2u;
                for (uint32_t r = 0; r < N; ++r) {
                    const uint8_t *pr = wp + (size_t)r * pr_b;
                    const uint16_t *pd = (const uint16_t *)(pr + qs_b);
                    for (uint32_t b = 0; b < nb; ++b) {
                        uint8_t *blk = w_ggml + ((size_t)r * nb + b) * 18u;
                        blk[0] = (uint8_t)(pd[b] & 0xFFu);
                        blk[1] = (uint8_t)(pd[b] >> 8);
                        memcpy(blk + 2u, pr + (size_t)b * 16u, 16u);
                    }
                }
                erhai_llm_repack_ggml_q4_0_to_v128(w_ggml, wv2, N, K);
                assert(memcmp(wv, wv2, v_sz) == 0);
                free(w_ggml); free(wv2);
            }
            free(wp); free(wv);
        }
        free(x); free(y_ref); free(y_got);
    }

    /* 2. Native Qwen2-1.5B dims (dim=1536, kv_dim=256, hidden=8960, hd=128) with QKV-bias + NeoX RoPE
     *    2 distinct layers, compact ffn_down_w, HMX Prefill (P=8) + Decode (D=2) */
    const uint32_t dim = 1536u, hidden = 8960u, n_layers = 2u;
    const uint32_t n_heads = 12u, n_kv = 2u, hd = 128u, kv_dim = 256u;
    const uint32_t P = 8u, max_seq = 32u;

    size_t row_dim_p = erhai_llm_row_bytes(dim, ERHAI_QUANT_Q4_0);
    size_t row_hid_p = erhai_llm_row_bytes(hidden, ERHAI_QUANT_Q4_0);
    size_t sz_wq_p = dim * row_dim_p, sz_wk_p = kv_dim * row_dim_p;
    size_t sz_wv_p = kv_dim * row_dim_p, sz_wo_p = dim * row_dim_p;
    size_t sz_wg_p = hidden * row_dim_p, sz_wu_p = hidden * row_dim_p, sz_wd_p = dim * row_hid_p;
    size_t attn_p_stride = sz_wq_p + sz_wk_p + sz_wv_p + sz_wo_p;
    size_t ffn_p_stride  = sz_wg_p + sz_wu_p + sz_wd_p;

    size_t sz_wq_v = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wk_v = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wv_v = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wo_v = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wg_v = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wu_v = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wd_v = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t attn_v_stride = sz_wq_v + sz_wk_v + sz_wv_v + sz_wo_v;
    size_t ffn_up_v_stride = sz_wg_v + sz_wu_v;

    uint8_t *attn_p = (uint8_t *)malloc(n_layers * attn_p_stride);
    uint8_t *ffn_p  = (uint8_t *)malloc(n_layers * ffn_p_stride);
    uint8_t *attn_v = (uint8_t *)malloc(n_layers * attn_v_stride);
    uint8_t *ffn_up_v = (uint8_t *)malloc(n_layers * ffn_up_v_stride);
    uint8_t *ffn_dn_v = (uint8_t *)malloc(n_layers * sz_wd_v);

    for (uint32_t l = 0; l < n_layers; ++l) {
        uint8_t *ap = attn_p + l * attn_p_stride;
        uint8_t *fp = ffn_p + l * ffn_p_stride;
        erhai_llm_fill_q4_0_matrix(ap, 2u * dim + 2u * kv_dim, dim, &seed, 0.008f);
        erhai_llm_fill_q4_0_matrix(fp, 2u * hidden, dim, &seed, 0.008f);
        erhai_llm_fill_q4_0_matrix(fp + sz_wg_p + sz_wu_p, dim, hidden, &seed, 0.008f);

        uint8_t *av = attn_v + l * attn_v_stride;
        erhai_llm_repack_q4_0_planar_to_v128(ap, av, dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ap + sz_wq_p, av + sz_wq_v, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ap + sz_wq_p + sz_wk_p, av + sz_wq_v + sz_wk_v, kv_dim, dim);
        erhai_llm_repack_q4_0_planar_to_v128(ap + sz_wq_p + sz_wk_p + sz_wv_p, av + sz_wq_v + sz_wk_v + sz_wv_v, dim, dim);

        uint8_t *fv = ffn_up_v + l * ffn_up_v_stride;
        erhai_llm_repack_q4_0_planar_to_v128(fp, fv, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(fp + sz_wg_p, fv + sz_wg_v, hidden, dim);
        erhai_llm_repack_q4_0_planar_to_v128(fp + sz_wg_p + sz_wu_p, ffn_dn_v + l * sz_wd_v, dim, hidden);
    }

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u)
                     + (size_t)n_layers * (dim + 2u * kv_dim);
    float *norms = (float *)malloc(norms_cnt * sizeof(float));
    for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) norms[i] = 0.9f + 0.2f * (float)(i & 15u) / 15.0f;
    float *rcos = norms + 2u * n_layers * dim;
    float *rsin = rcos + max_seq * (hd / 2u);
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, 1000000.0f);
    float *bias_ptr = rsin + max_seq * (hd / 2u);
    for (uint32_t i = 0; i < n_layers * (dim + 2u * kv_dim); ++i) {
        bias_ptr[i] = erhai_llm_rand_f32(&seed, 0.35f);
    }

    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    float *x_ref = (float *)malloc((size_t)P * dim * sizeof(float));
    float *x_got = (float *)malloc((size_t)P * dim * sizeof(float));
    for (uint32_t i = 0; i < P * dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.3f);
    memcpy(x_got, x_ref, (size_t)P * dim * sizeof(float));

    erhai_llm_step_cfg_t cfg_ref;
    memset(&cfg_ref, 0, sizeof(cfg_ref));
    cfg_ref.dim = dim; cfg_ref.hidden_dim = hidden;
    cfg_ref.n_heads = n_heads; cfg_ref.n_kv_heads = n_kv; cfg_ref.head_dim = hd;
    cfg_ref.max_seq_len = max_seq; cfg_ref.n_layers = n_layers; cfg_ref.layer_count = n_layers;
    cfg_ref.seq_pos = 0u; cfg_ref.n_tokens = P;
    cfg_ref.weight_quant = ERHAI_QUANT_Q4_0; cfg_ref.weight_layout = ERHAI_LAYOUT_PLANAR;
    cfg_ref.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_QKV_BIAS | ERHAI_LLM_PHASE_ROPE_NEOX;
    cfg_ref.shared_layer_weights = 0u; cfg_ref.n_threads = 6u; cfg_ref.use_vtcm = 1u;
    cfg_ref.rms_eps = 1e-6f;
    cfg_ref.off_wq = 0u; cfg_ref.off_wk = (uint32_t)sz_wq_p;
    cfg_ref.off_wv = (uint32_t)(sz_wq_p + sz_wk_p); cfg_ref.off_wo = (uint32_t)(sz_wq_p + sz_wk_p + sz_wv_p);
    cfg_ref.attn_layer_stride = (uint32_t)attn_p_stride;
    cfg_ref.off_wgate = 0u; cfg_ref.off_wup = (uint32_t)sz_wg_p; cfg_ref.off_wdown = (uint32_t)(sz_wg_p + sz_wu_p);
    cfg_ref.ffn_layer_stride = (uint32_t)ffn_p_stride;

    erhai_llm_step_cfg_t cfg_v = cfg_ref;
    cfg_v.weight_layout = ERHAI_LAYOUT_V128_4ROW;
    cfg_v.off_wk = (uint32_t)sz_wq_v;
    cfg_v.off_wv = (uint32_t)(sz_wq_v + sz_wk_v);
    cfg_v.off_wo = (uint32_t)(sz_wq_v + sz_wk_v + sz_wv_v);
    cfg_v.attn_layer_stride = (uint32_t)attn_v_stride;
    cfg_v.off_wup = (uint32_t)sz_wg_v;
    cfg_v.off_wdown = 0u;
    cfg_v.ffn_layer_stride = (uint32_t)ffn_up_v_stride;

    /* Prefill P=8 (HMX + V128_4ROW + QKV-bias + NeoX RoPE) */
    assert(erhai_llm_ref_transformer_step(&cfg_ref, attn_p, ffn_p, norms, x_ref, kv_ref) == 0);
    erhai_llm_step_stats_t st;
    erhai_remote_arg_t sargs[8] = {
        {.buf = {&cfg_v, sizeof(cfg_v)}},
        {.buf = {attn_v, (uint32_t)(n_layers * attn_v_stride)}},
        {.buf = {ffn_up_v, (uint32_t)(n_layers * ffn_up_v_stride)}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {ffn_dn_v, (uint32_t)(n_layers * sz_wd_v)}},
        {.buf = {x_got, (uint32_t)(P * dim * sizeof(float))}},
        {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 5, 3), sargs) == 0);
    erhai_llm_accuracy_t acc_pre = erhai_llm_compare_f32(x_ref, x_got, P * dim);
    assert(acc_pre.nonfinite_count == 0u && acc_pre.cosine_sim >= 0.9999);

    /* Follow-up 2-step autoregressive Decode (V128_4ROW + QKV-bias + NeoX RoPE) */
    for (uint32_t i = 0; i < dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.3f);
    memcpy(x_got, x_ref, dim * sizeof(float));
    cfg_ref.n_tokens = 1u;
    for (uint32_t d = 0u; d < 2u; ++d) {
        cfg_ref.seq_pos = P + d;
        assert(erhai_llm_ref_transformer_step(&cfg_ref, attn_p, ffn_p, norms, x_ref, kv_ref) == 0);
    }
    cfg_v.seq_pos = P;
    cfg_v.n_tokens = 1u;
    cfg_v.decode_steps = 2u;
    sargs[5].buf.nLen = dim * sizeof(float);
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 5, 3), sargs) == 0);
    erhai_llm_accuracy_t acc_dec = erhai_llm_compare_f32(x_ref, x_got, dim);
    assert(acc_dec.nonfinite_count == 0u && acc_dec.cosine_sim >= 0.9999);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(attn_p); free(ffn_p); free(attn_v); free(ffn_up_v); free(ffn_dn_v);
    free(norms); free(kv_ref); free(kv_got); free(x_ref); free(x_got);
}

static void test_power_ctrl_off_when_closed_is_noop(void) {
    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);
    assert(h != 0);
    assert(g_llm_ctx.initialized == 1);

    /* Close context (simulating VTCM handoff to ML skel). */
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    assert(g_llm_ctx.initialized == 0);

    /* POWER_CTRL(enable_boost=0) on a closed context MUST be a no-op and MUST NOT
     * re-open VTCM/HMX/UserDMA (regression guard for CoreML 0 / DSP deadlock). */
    erhai_llm_power_in_t pin_off = {0u, 0u, {0, 0}};
    erhai_llm_power_out_t pout;
    memset(&pout, 0xAA, sizeof(pout));
    erhai_remote_arg_t pargs[2] = {
        {.buf = {&pin_off, sizeof(pin_off)}},
        {.buf = {&pout, sizeof(pout)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_POWER_CTRL, 1, 1), pargs) == 0);
    assert(pout.abi_version == ERHAI_LLM_ABI_VERSION);
    assert(pout.boost_active == 0u);
    assert(g_llm_ctx.initialized == 0);
    assert(g_llm_ctx.udma_probed == 0);

    /* Subsequent POWER_CTRL(enable_boost=1) must cleanly re-open and boost. */
    erhai_llm_power_in_t pin_on = {1u, 0u, {0, 0}};
    pargs[0].buf.pv = &pin_on;
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_POWER_CTRL, 1, 1), pargs) == 0);
    assert(pout.abi_version == ERHAI_LLM_ABI_VERSION);
    assert(pout.boost_active == 1u);
    assert(g_llm_ctx.initialized == 1);

    /* POWER_CTRL(enable_boost=0) while initialized drops boost without crashing. */
    pargs[0].buf.pv = &pin_off;
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_POWER_CTRL, 1, 1), pargs) == 0);
    assert(pout.boost_active == 0u);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    assert(g_llm_ctx.initialized == 0);
}

static void test_cdsp_lm_head_argmax(void) {
    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    const uint32_t dim = 1536u;       /* Qwen2.5-1.5B dim (1024 + 2*256 tail) */
    const uint32_t vocab = 131u;      /* Non-multiple of 4 to verify padding mask */
    const uint32_t vocab_pad = 132u;
    const uint32_t winner = 97u;
    uint32_t rng = 0x51A7C0DEu;

    float *w_f32 = (float *)malloc((size_t)vocab_pad * dim * sizeof(float));
    float *x_f32 = (float *)malloc((size_t)dim * sizeof(float));
    float *norm_w = (float *)malloc((size_t)dim * sizeof(float));
    float *x_norm = (float *)malloc((size_t)dim * sizeof(float));
    assert(w_f32 && x_f32 && norm_w && x_norm);

    for (uint32_t k = 0u; k < dim; ++k) {
        rng = rng * 1664525u + 1013904223u;
        x_f32[k] = ((float)(int32_t)(rng >> 16) / 32768.0f) * 0.8f;
        rng = rng * 1664525u + 1013904223u;
        norm_w[k] = 0.7f + 0.6f * ((float)(rng >> 16) / 65536.0f);
    }
    erhai_skel_rmsnorm(x_f32, norm_w, x_norm, dim, 1.0f / (float)dim, 1e-6f);

    for (uint32_t r = 0u; r < vocab; ++r) {
        for (uint32_t k = 0u; k < dim; ++k) {
            rng = rng * 1664525u + 1013904223u;
            w_f32[(size_t)r * dim + k] = ((float)(int32_t)(rng >> 16) / 32768.0f) * 0.08f;
        }
    }
    /* Plant a clear winner at row 97 and a huge trap at padded row 131 (must be ignored!) */
    for (uint32_t k = 0u; k < dim; ++k) {
        w_f32[(size_t)winner * dim + k] = (x_norm[k] >= 0.0f) ? 0.35f : -0.35f;
        w_f32[(size_t)(vocab_pad - 1u) * dim + k] = (x_norm[k] >= 0.0f) ? 1.5f : -1.5f;
    }

    /* Reference FP32 argmax */
    uint32_t ref_id = 0u;
    float ref_val = -1e30f;
    for (uint32_t r = 0u; r < vocab; ++r) {
        float s = 0.0f;
        for (uint32_t k = 0u; k < dim; ++k) s += w_f32[(size_t)r * dim + k] * x_norm[k];
        if (s > ref_val) { ref_val = s; ref_id = r; }
    }
    assert(ref_id == winner);

    /* Test standalone ERHAI_LLM_METHOD_LM_HEAD_ARGMAX for both Q4_0 and Q8_0 in V128_4ROW */
    const uint32_t quants[2] = { ERHAI_QUANT_Q4_0, ERHAI_QUANT_Q8_0 };
    for (int qi = 0; qi < 2; ++qi) {
        uint32_t qt = quants[qi];
        size_t p_sz = erhai_llm_matrix_bytes(vocab_pad, dim, qt, ERHAI_LAYOUT_PLANAR);
        size_t v_sz = erhai_llm_matrix_bytes(vocab_pad, dim, qt, ERHAI_LAYOUT_V128_4ROW);
        uint8_t *wg = (uint8_t *)malloc(p_sz);
        uint8_t *wp = (uint8_t *)malloc(p_sz);
        uint8_t *wv = (uint8_t *)malloc(v_sz);
        assert(wg && wp && wv);
        if (qt == ERHAI_QUANT_Q4_0) {
            erhai_llm_quantize_q4_0(w_f32, (erhai_block_q4_0_t *)wg, vocab_pad * dim);
            erhai_llm_repack_q4_0_ggml_to_planar(wg, wp, vocab_pad, dim);
            erhai_llm_repack_q4_0_planar_to_v128(wp, wv, vocab_pad, dim);
        } else {
            erhai_llm_quantize_q8_0(w_f32, (erhai_block_q8_0_t *)wg, vocab_pad * dim);
            erhai_llm_repack_q8_0_ggml_to_planar(wg, wp, vocab_pad, dim);
            erhai_llm_repack_q8_0_planar_to_v128(wp, wv, vocab_pad, dim);
        }
        free(wg);

        erhai_llm_lm_head_cfg_t lcfg;
        memset(&lcfg, 0, sizeof(lcfg));
        lcfg.dim = dim;
        lcfg.vocab_size = vocab;
        lcfg.vocab_padded = vocab_pad;
        lcfg.quant_type = qt;
        lcfg.weight_layout = ERHAI_LAYOUT_V128_4ROW;
        lcfg.n_threads = 6u;
        lcfg.use_vtcm = 1u;
        lcfg.apply_rmsnorm = 1u;
        lcfg.rms_eps = 1e-6f;

        erhai_llm_lm_head_out_t lout;
        memset(&lout, 0, sizeof(lout));
        erhai_remote_arg_t largs[5] = {
            {.buf = {&lcfg, sizeof(lcfg)}},
            {.buf = {wv, v_sz}},
            {.buf = {x_f32, dim * sizeof(float)}},
            {.buf = {norm_w, dim * sizeof(float)}},
            {.buf = {&lout, sizeof(lout)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_LM_HEAD_ARGMAX, 4, 1), largs) == 0);
        assert(lout.status == 0);
        assert(lout.token_id == ref_id);
        assert(fabsf(lout.max_logit - ref_val) / (fabsf(ref_val) + 1e-5f) < (qt == ERHAI_QUANT_Q8_0 ? 0.02f : 0.08f));

        /* Also verify fused TRANSFORMER_STEP + ERHAI_LLM_PHASE_LM_HEAD (prefill=4 & decode=1) */
        const uint32_t hidden = 256u, n_heads = 12u, n_kv = 2u, hd = 128u, kv_dim = n_kv * hd, max_seq = 16u;
        size_t sz_wq = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        size_t sz_wk = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        size_t sz_wg = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        size_t sz_wd = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
        uint8_t *attn_v = (uint8_t *)calloc(1, sz_wq + sz_wk + sz_wk + sz_wq);
        uint8_t *ffn_v  = (uint8_t *)calloc(1, sz_wg + sz_wg);
        uint8_t *ffn_dn = (uint8_t *)calloc(1, sz_wd);
        size_t out_norm_off = 2u * dim + 2u * max_seq * (hd / 2u);
        float *norms = (float *)calloc(out_norm_off + dim, sizeof(float));
        for (uint32_t k = 0u; k < 2u * dim; ++k) norms[k] = 1.0f;
        erhai_llm_precompute_rope(norms + 2u * dim, norms + 2u * dim + max_seq * (hd / 2u), max_seq, hd, 1000000.0f);
        memcpy(norms + out_norm_off, norm_w, dim * sizeof(float));

        /* With zero layer weights, output hidden == input hidden, so fused lm_head argmax == ref_id! */
        float *h_buf = (float *)calloc(4u * dim, sizeof(float));
        memcpy(h_buf + 3u * dim, x_f32, dim * sizeof(float));
        uint16_t *kv = (uint16_t *)calloc(2u * max_seq * kv_dim, sizeof(uint16_t));
        erhai_llm_step_cfg_t scfg;
        memset(&scfg, 0, sizeof(scfg));
        scfg.dim = dim; scfg.hidden_dim = hidden;
        scfg.n_heads = n_heads; scfg.n_kv_heads = n_kv; scfg.head_dim = hd;
        scfg.max_seq_len = max_seq; scfg.n_layers = 1u; scfg.layer_count = 1u;
        scfg.seq_pos = 0u; scfg.n_tokens = 4u; scfg.decode_steps = 1u;
        scfg.weight_quant = ERHAI_QUANT_Q4_0; scfg.weight_layout = ERHAI_LAYOUT_V128_4ROW;
        scfg.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_ROPE_NEOX | ERHAI_LLM_PHASE_LM_HEAD;
        scfg.n_threads = 6u; scfg.use_vtcm = 1u; scfg.rms_eps = 1e-6f;
        scfg.off_wk = (uint32_t)sz_wq; scfg.off_wv = (uint32_t)(sz_wq + sz_wk); scfg.off_wo = (uint32_t)(sz_wq + 2u * sz_wk);
        scfg.off_wup = (uint32_t)sz_wg;
        scfg.lm_vocab_size = vocab; scfg.lm_vocab_padded = vocab_pad;
        scfg.lm_weight_quant = qt; scfg.lm_weight_layout = ERHAI_LAYOUT_V128_4ROW;
        scfg.lm_out_norm_off = (uint32_t)out_norm_off;

        erhai_llm_step_stats_t sst;
        memset(&sst, 0, sizeof(sst));
        erhai_remote_arg_t sargs[9] = {
            {.buf = {&scfg, sizeof(scfg)}},
            {.buf = {attn_v, sz_wq + sz_wk + sz_wk + sz_wq}},
            {.buf = {ffn_v, sz_wg + sz_wg}},
            {.buf = {norms, (out_norm_off + dim) * sizeof(float)}},
            {.buf = {ffn_dn, sz_wd}},
            {.buf = {wv, v_sz}},
            {.buf = {h_buf, 4u * dim * sizeof(float)}},
            {.buf = {kv, 2u * max_seq * kv_dim * sizeof(uint16_t)}},
            {.buf = {&sst, sizeof(sst)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 6, 3), sargs) == 0);
        assert(sst.status == 0 && sst.argmax_token_id == ref_id);

        /* Decode 1 token */
        memcpy(h_buf, x_f32, dim * sizeof(float));
        scfg.seq_pos = 4u; scfg.n_tokens = 1u;
        sargs[6].buf.nLen = dim * sizeof(float);
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 6, 3), sargs) == 0);
        assert(sst.status == 0 && sst.argmax_token_id == ref_id);

        free(attn_v); free(ffn_v); free(ffn_dn); free(norms); free(h_buf); free(kv);
        free(wp); free(wv);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(w_f32); free(x_f32); free(norm_w); free(x_norm);
}

static void test_autonomous_decode_fused_qkv_ffn_and_p512_attn(void) {
    const uint32_t dim = 256u, hidden = 512u, n_heads = 4u, n_kv = 2u, hd = 64u;
    const uint32_t kv_dim = n_kv * hd;
    const uint32_t max_seq = 544u, n_layers = 2u, n_prefill = 512u;
    const uint32_t vocab = 61u, vocab_pad = 64u;
    uint32_t seed = 0x5120A070u;

    uint64_t h = 0;
    erhai_remote_arg_t oargs[1] = { {.buf = {&h, sizeof(h)}} };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oargs) == 0);

    size_t sz_wq_p = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
    size_t sz_wk_p = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
    size_t sz_wg_p = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
    size_t sz_wd_p = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);

    size_t sz_wq_v = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wk_v = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wg_v = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    size_t sz_wd_v = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);

    size_t attn_p_sz = 2u * sz_wq_p + 2u * sz_wk_p;
    size_t ffn_p_sz  = 2u * sz_wg_p + sz_wd_p;
    size_t attn_v_sz = 2u * sz_wq_v + 2u * sz_wk_v;
    size_t ffn_v_sz  = 2u * sz_wg_v + sz_wd_v;

    uint8_t *attn_p = (uint8_t *)malloc(attn_p_sz);
    uint8_t *ffn_p  = (uint8_t *)malloc(ffn_p_sz);
    uint8_t *attn_v = (uint8_t *)malloc(attn_v_sz);
    uint8_t *ffn_v  = (uint8_t *)malloc(ffn_v_sz);

    erhai_llm_fill_q4_0_matrix(attn_p, dim + 2u * kv_dim + dim, dim, &seed, 0.004f);
    erhai_llm_fill_q4_0_matrix(ffn_p, 2u * hidden, dim, &seed, 0.004f);
    erhai_llm_fill_q4_0_matrix(ffn_p + 2u * sz_wg_p, dim, hidden, &seed, 0.004f);

    erhai_llm_repack_q4_0_planar_to_v128(attn_p, attn_v, dim, dim);
    erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p, attn_v + sz_wq_v, kv_dim, dim);
    erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p + sz_wk_p, attn_v + sz_wq_v + sz_wk_v, kv_dim, dim);
    erhai_llm_repack_q4_0_planar_to_v128(attn_p + sz_wq_p + 2u * sz_wk_p, attn_v + sz_wq_v + 2u * sz_wk_v, dim, dim);
    erhai_llm_repack_q4_0_planar_to_v128(ffn_p, ffn_v, hidden, dim);
    erhai_llm_repack_q4_0_planar_to_v128(ffn_p + sz_wg_p, ffn_v + sz_wg_v, hidden, dim);
    erhai_llm_repack_q4_0_planar_to_v128(ffn_p + 2u * sz_wg_p, ffn_v + 2u * sz_wg_v, dim, hidden);

    size_t out_norm_off = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u)
                        + (size_t)n_layers * (dim + 2u * kv_dim);
    size_t norms_cnt = out_norm_off + dim;
    float *norms = (float *)malloc(norms_cnt * sizeof(float));
    for (uint32_t i = 0u; i < 2u * n_layers * dim; ++i) norms[i] = 0.9f + 0.2f * (float)(i & 15u) / 15.0f;
    float *rcos = norms + (size_t)2u * n_layers * dim;
    float *rsin = rcos + (size_t)max_seq * (hd / 2u);
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, 1000000.0f);
    float *qkv_b = rsin + (size_t)max_seq * (hd / 2u);
    for (uint32_t i = 0u; i < n_layers * (dim + 2u * kv_dim); ++i) qkv_b[i] = erhai_llm_rand_f32(&seed, 0.05f);
    for (uint32_t i = 0u; i < dim; ++i) norms[out_norm_off + i] = 1.0f;

    /* 1. P=512 batched causal prefill (batched prefill attn + multi-matrix HMX + parallel NonGEMM) */
    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    uint16_t *kv_ref = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    uint16_t *kv_got = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    float *x_ref = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    float *x_got = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    for (uint32_t i = 0u; i < n_prefill * dim; ++i) x_ref[i] = erhai_llm_rand_f32(&seed, 0.25f);
    memcpy(x_got, x_ref, (size_t)n_prefill * dim * sizeof(float));

    erhai_llm_step_cfg_t cfg_v, cfg_p;
    memset(&cfg_v, 0, sizeof(cfg_v));
    cfg_v.dim = dim; cfg_v.hidden_dim = hidden;
    cfg_v.n_heads = n_heads; cfg_v.n_kv_heads = n_kv; cfg_v.head_dim = hd;
    cfg_v.max_seq_len = max_seq; cfg_v.n_layers = n_layers; cfg_v.layer_count = n_layers;
    cfg_v.n_tokens = n_prefill; cfg_v.weight_quant = ERHAI_QUANT_Q4_0;
    cfg_v.weight_layout = ERHAI_LAYOUT_V128_4ROW;
    cfg_v.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_ROPE_NEOX | ERHAI_LLM_PHASE_QKV_BIAS;
    cfg_v.shared_layer_weights = 1u; cfg_v.n_threads = 6u; cfg_v.use_vtcm = 1u; cfg_v.rms_eps = 1e-6f;
    cfg_v.off_wq = 0u; cfg_v.off_wk = (uint32_t)sz_wq_v;
    cfg_v.off_wv = (uint32_t)(sz_wq_v + sz_wk_v); cfg_v.off_wo = (uint32_t)(sz_wq_v + 2u * sz_wk_v);
    cfg_v.off_wgate = 0u; cfg_v.off_wup = (uint32_t)sz_wg_v; cfg_v.off_wdown = (uint32_t)(2u * sz_wg_v);
    cfg_v.decode_steps = 1u;

    cfg_p = cfg_v;
    cfg_p.weight_layout = ERHAI_LAYOUT_PLANAR;
    cfg_p.off_wk = (uint32_t)sz_wq_p; cfg_p.off_wv = (uint32_t)(sz_wq_p + sz_wk_p);
    cfg_p.off_wo = (uint32_t)(sz_wq_p + 2u * sz_wk_p);
    cfg_p.off_wup = (uint32_t)sz_wg_p; cfg_p.off_wdown = (uint32_t)(2u * sz_wg_p);

    assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, x_ref, kv_ref) == 0);

    erhai_llm_step_stats_t st;
    erhai_remote_arg_t pre_args[7] = {
        {.buf = {&cfg_v, sizeof(cfg_v)}},
        {.buf = {attn_v, (uint32_t)attn_v_sz}},
        {.buf = {ffn_v, (uint32_t)ffn_v_sz}},
        {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
        {.buf = {x_got, (uint32_t)((size_t)n_prefill * dim * sizeof(float))}},
        {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
        {.buf = {&st, sizeof(st)}}
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), pre_args) == 0);
    assert(st.tokens_executed == n_prefill);
    erhai_llm_accuracy_t acc_p512 = erhai_llm_compare_f32(x_ref, x_got, n_prefill * dim);
    assert(acc_p512.nonfinite_count == 0u && acc_p512.cosine_sim > 0.9999);

    /* 2. Fused QKV + Fused Gate+Up+SwiGLU+Quant decode accuracy (4 steps) */
    float *dx_ref = (float *)malloc(dim * sizeof(float));
    float *dx_got = (float *)malloc(dim * sizeof(float));
    for (uint32_t i = 0u; i < dim; ++i) dx_ref[i] = erhai_llm_rand_f32(&seed, 0.25f);
    memcpy(dx_got, dx_ref, dim * sizeof(float));
    uint16_t *kv_ref_snap = (uint16_t *)malloc(kv_cnt * sizeof(uint16_t));
    uint16_t *kv_got_snap = (uint16_t *)malloc(kv_cnt * sizeof(uint16_t));
    memcpy(kv_ref_snap, kv_ref, kv_cnt * sizeof(uint16_t));
    memcpy(kv_got_snap, kv_got, kv_cnt * sizeof(uint16_t));

    for (uint32_t d = 0u; d < 4u; ++d) {
        cfg_p.seq_pos = n_prefill + d;
        cfg_p.n_tokens = 1u;
        assert(erhai_llm_ref_transformer_step(&cfg_p, attn_p, ffn_p, norms, dx_ref, kv_ref) == 0);
    }
    cfg_v.seq_pos = n_prefill;
    cfg_v.n_tokens = 1u;
    cfg_v.decode_steps = 4u;
    pre_args[4].buf.pv = dx_got;
    pre_args[4].buf.nLen = dim * sizeof(float);
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), pre_args) == 0);
    assert(st.tokens_executed == 4u);
    erhai_llm_accuracy_t acc_dec = erhai_llm_compare_f32(dx_ref, dx_got, dim);
    assert(acc_dec.nonfinite_count == 0u && acc_dec.cosine_sim > 0.9999);

    /* 3. Autonomous Multi-Token Decode (Q4_0 + F32 emb_table + EOS early-stop) */
    size_t lm_p_sz = erhai_llm_matrix_bytes(vocab_pad, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_PLANAR);
    size_t lm_v_sz = erhai_llm_matrix_bytes(vocab_pad, dim, ERHAI_QUANT_Q4_0, ERHAI_LAYOUT_V128_4ROW);
    uint8_t *lm_p = (uint8_t *)malloc(lm_p_sz);
    uint8_t *lm_v = (uint8_t *)malloc(lm_v_sz);
    erhai_llm_fill_q4_0_matrix(lm_p, vocab_pad, dim, &seed, 0.05f);
    erhai_llm_repack_q4_0_planar_to_v128(lm_p, lm_v, vocab_pad, dim);

    size_t emb_f32_sz = (size_t)vocab * dim * sizeof(float);
    float *emb_f32 = (float *)malloc(emb_f32_sz);
    for (uint32_t i = 0u; i < vocab * dim; ++i) emb_f32[i] = erhai_llm_rand_f32(&seed, 0.4f);

    uint32_t nb_dim = dim >> 5;
    size_t emb_q4_sz = (size_t)vocab * nb_dim * sizeof(erhai_block_q4_0_t);
    erhai_block_q4_0_t *emb_q4 = (erhai_block_q4_0_t *)malloc(emb_q4_sz);
    for (uint32_t v = 0u; v < vocab; ++v) {
        for (uint32_t b = 0u; b < nb_dim; ++b) {
            const float *src = emb_f32 + (size_t)v * dim + ((size_t)b << 5);
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                float a = fabsf(src[i]);
                if (a > amax) amax = a;
            }
            float d = amax / 7.0f;
            float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
            emb_q4[(size_t)v * nb_dim + b].d = erhai_fp32_to_fp16(d);
            for (uint32_t i = 0u; i < 16u; ++i) {
                int q0 = (int)lrintf(src[i] * inv_d) + 8;
                int q1 = (int)lrintf(src[i + 16u] * inv_d) + 8;
                if (q0 < 0) q0 = 0;
                if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0;
                if (q1 > 15) q1 = 15;
                emb_q4[(size_t)v * nb_dim + b].qs[i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    }

    const uint32_t emb_modes[2] = { ERHAI_QUANT_F32, ERHAI_QUANT_Q4_0 };
    for (int em = 0; em < 2; ++em) {
        uint32_t eq = emb_modes[em];
        const uint8_t *ebuf = (eq == ERHAI_QUANT_F32) ? (const uint8_t *)emb_f32 : (const uint8_t *)emb_q4;
        size_t esz = (eq == ERHAI_QUANT_F32) ? emb_f32_sz : emb_q4_sz;

        /* Compute reference 6-token autonomous chain via single-step skeleton calls */
        uint32_t ref_toks[6];
        memcpy(kv_got, kv_got_snap, kv_cnt * sizeof(uint16_t));
        uint32_t cur_tok = 7u;
        for (uint32_t s = 0u; s < 6u; ++s) {
            assert(erhai_skel_dequant_embed_row(ebuf, esz, eq, cur_tok, dim, dx_got) == 0);
            cfg_v.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_ROPE_NEOX
                             | ERHAI_LLM_PHASE_QKV_BIAS | ERHAI_LLM_PHASE_LM_HEAD;
            cfg_v.seq_pos = n_prefill + s;
            cfg_v.n_tokens = 1u;
            cfg_v.decode_steps = 1u;
            cfg_v.lm_vocab_size = vocab;
            cfg_v.lm_vocab_padded = vocab_pad;
            cfg_v.lm_weight_quant = ERHAI_QUANT_Q4_0;
            cfg_v.lm_weight_layout = ERHAI_LAYOUT_V128_4ROW;
            cfg_v.lm_out_norm_off = (uint32_t)out_norm_off;
            erhai_remote_arg_t s1[9] = {
                {.buf = {&cfg_v, sizeof(cfg_v)}},
                {.buf = {attn_v, (uint32_t)attn_v_sz}},
                {.buf = {ffn_v, (uint32_t)ffn_v_sz}},
                {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
                {.buf = {NULL, 0u}},
                {.buf = {lm_v, (uint32_t)lm_v_sz}},
                {.buf = {dx_got, dim * sizeof(float)}},
                {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
                {.buf = {&st, sizeof(st)}}
            };
            assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 6, 3), s1) == 0);
            ref_toks[s] = st.argmax_token_id;
            cur_tok = ref_toks[s];
        }

        /* Now run all 6 steps in ONE AUTONOMOUS_DECODE invoke */
        memcpy(kv_got, kv_got_snap, kv_cnt * sizeof(uint16_t));
        assert(erhai_skel_dequant_embed_row(ebuf, esz, eq, 7u, dim, dx_got) == 0);
        uint32_t got_toks[6] = {0};
        cfg_v.phase_mask = ERHAI_LLM_PHASE_ALL | ERHAI_LLM_PHASE_ROPE_NEOX
                         | ERHAI_LLM_PHASE_QKV_BIAS | ERHAI_LLM_PHASE_LM_HEAD
                         | ERHAI_LLM_PHASE_AUTONOMOUS_DECODE;
        cfg_v.seq_pos = n_prefill;
        cfg_v.n_tokens = 1u;
        cfg_v.decode_steps = 6u;
        cfg_v.emb_quant_type = eq;
        cfg_v.n_eos_tokens = 0u;
        erhai_remote_arg_t sa[11] = {
            {.buf = {&cfg_v, sizeof(cfg_v)}},
            {.buf = {attn_v, (uint32_t)attn_v_sz}},
            {.buf = {ffn_v, (uint32_t)ffn_v_sz}},
            {.buf = {norms, (uint32_t)(norms_cnt * sizeof(float))}},
            {.buf = {NULL, 0u}},
            {.buf = {lm_v, (uint32_t)lm_v_sz}},
            {.buf = {(void *)ebuf, (uint32_t)esz}},
            {.buf = {dx_got, dim * sizeof(float)}},
            {.buf = {kv_got, (uint32_t)(kv_cnt * sizeof(uint16_t))}},
            {.buf = {&st, sizeof(st)}},
            {.buf = {got_toks, sizeof(got_toks)}}
        };
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 7, 4), sa) == 0);
        assert(st.tokens_executed == 6u);
        for (uint32_t s = 0u; s < 6u; ++s) {
            assert(got_toks[s] == ref_toks[s]);
        }

        /* Test EOS early-stop at step 2 */
        memcpy(kv_got, kv_got_snap, kv_cnt * sizeof(uint16_t));
        assert(erhai_skel_dequant_embed_row(ebuf, esz, eq, 7u, dim, dx_got) == 0);
        memset(got_toks, 0, sizeof(got_toks));
        cfg_v.n_eos_tokens = 1u;
        cfg_v.eos_tokens[0] = ref_toks[2];
        assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 7, 4), sa) == 0);
        assert(st.tokens_executed == 3u);
        assert(got_toks[0] == ref_toks[0] && got_toks[1] == ref_toks[1] && got_toks[2] == ref_toks[2]);
    }

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
    free(attn_p); free(ffn_p); free(attn_v); free(ffn_v);
    free(norms); free(kv_ref); free(kv_got); free(kv_ref_snap); free(kv_got_snap);
    free(x_ref); free(x_got); free(dx_ref); free(dx_got);
    free(lm_p); free(lm_v); free(emb_f32); free(emb_q4);
}

static void test_review_bounds_and_quant_hardening(void) {
    assert(erhai_llm_row_bytes(1536u, ERHAI_QUANT_F16) == 1536u * sizeof(uint16_t));
    assert(erhai_llm_row_bytes(1536u, ERHAI_QUANT_F32) == 1536u * sizeof(float));

    uint64_t h = 0u;
    erhai_remote_arg_t oa[1] = { { { &h, sizeof(h) } } };
    assert(erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), oa) == 0);

    /* Short cfg / stats RPC buffers must be rejected cleanly */
    uint8_t tiny[4] = {0};
    erhai_llm_step_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = 64u; cfg.hidden_dim = 64u; cfg.n_heads = 2u; cfg.n_kv_heads = 2u;
    cfg.head_dim = 32u; cfg.max_seq_len = 16u; cfg.n_layers = 1u;
    cfg.seq_pos = 10u; cfg.n_tokens = 10u; /* seq_pos + n_tokens > max_seq_len */
    erhai_llm_step_stats_t st;
    memset(&st, 0, sizeof(st));
    float dummy_f[64] = {0};
    uint16_t dummy_kv[64] = {0};
    uint8_t dummy_w[64] = {0};
    erhai_remote_arg_t bad_short[7] = {
        { { tiny, sizeof(tiny) } }, { { dummy_w, sizeof(dummy_w) } },
        { { dummy_w, sizeof(dummy_w) } }, { { dummy_f, sizeof(dummy_f) } },
        { { dummy_f, sizeof(dummy_f) } }, { { dummy_kv, sizeof(dummy_kv) } },
        { { &st, sizeof(st) } }
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), bad_short) == -2);

    erhai_remote_arg_t bad_seq[7] = {
        { { &cfg, sizeof(cfg) } }, { { dummy_w, sizeof(dummy_w) } },
        { { dummy_w, sizeof(dummy_w) } }, { { dummy_f, sizeof(dummy_f) } },
        { { dummy_f, sizeof(dummy_f) } }, { { dummy_kv, sizeof(dummy_kv) } },
        { { &st, sizeof(st) } }
    };
    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_TRANSFORMER_STEP, 4, 3), bad_seq) == -1);

    /* Direct embed helper: unknown quant & out-of-bounds token must fail cleanly */
    uint8_t emb_small[64 * sizeof(uint16_t)] = {0};
    float dst_f[64] = {0};
    assert(erhai_skel_dequant_embed_row(emb_small, sizeof(emb_small), ERHAI_QUANT_F16, 0u, 64u, dst_f) == 0);
    assert(erhai_skel_dequant_embed_row(emb_small, sizeof(emb_small), ERHAI_QUANT_F16, 1u, 64u, dst_f) == -22);
    assert(erhai_skel_dequant_embed_row(emb_small, sizeof(emb_small), 99u, 0u, 64u, dst_f) == -22);

    assert(erhai_llm_skel_handle_invoke(h, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL) == 0);
}

int main(void) {
    test_fp16_and_math();
    test_gemv_q4_q8_i8();
    test_large_k4096_q4_q8_and_fp16_edges();
    test_v128_4row_gemv();
    test_transformer_fused_prefill_and_decode(ERHAI_QUANT_Q4_0);
    test_transformer_fused_prefill_and_decode(ERHAI_QUANT_Q8_0);
    test_v128_4row_batched_prefill(ERHAI_QUANT_Q4_0);
    test_v128_4row_batched_prefill(ERHAI_QUANT_Q8_0);
    test_q4_128_superblock_and_k1024();
    test_hmx_bench_and_32tok_prefill_and_multistep_decode(ERHAI_QUANT_Q4_0);
    test_hmx_bench_and_32tok_prefill_and_multistep_decode(ERHAI_QUANT_Q4_128);
    test_hmx_bench_and_32tok_prefill_and_multistep_decode(ERHAI_QUANT_Q8_0);
    test_hmx_bench_and_32tok_prefill_and_multistep_decode(ERHAI_QUANT_LUT2);
    test_hmx_bench_and_32tok_prefill_and_multistep_decode(ERHAI_QUANT_LUT4);
    test_n6_4_lut2_lut4_gemv_and_prefill();
    test_n6_4_lora_hot_switch_and_bounds();
    test_n6_4_paged_kv_2k_4k_and_bounds();
    test_compare_nonfinite_rejection();
    test_gguf_v3_parser();
    test_ggml_to_planar_repack();
    test_pr07_hmx_prefill_128_tails_planar_and_tok1();
    test_pr10_qwen2_qkv_bias_neox_and_k256_v128();
    test_power_ctrl_off_when_closed_is_noop();
    test_cdsp_lm_head_argmax();
    test_autonomous_decode_fused_qkv_ffn_and_p512_attn();
    test_review_bounds_and_quant_hardening();
    printf("erhai_llm_host: ALL PASS\n");
    return 0;
}
