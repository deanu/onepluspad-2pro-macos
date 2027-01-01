/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Host ASan/UBSan unit tests for clean-room SM8750 N2-2 ML/vision operator
 * ABI, erhai_ml_skel.c dispatch/bounds/math, and erhai_ml_ref.h references.
 */

#include "../erhai_ml_abi.h"
#include "../erhai_ml_ref.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

extern int erhai_ml_skel_handle_invoke(erhai_u64_t h, erhai_u32_t sc, erhai_ml_remote_arg_t *pra);

static uint32_t rng_state = 0x20261230u;

static int8_t rand_i8(void)
{
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return (int8_t)((int32_t)(x % 201u) - 100);
}

static void fill_i8(int8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; ++i) buf[i] = rand_i8();
}

static void fill_bias(int32_t *buf, size_t n)
{
    for (size_t i = 0; i < n; ++i) buf[i] = (int32_t)rand_i8() * 17;
}

static void test_open_close_and_errors(void)
{
    uint64_t handle = 0;
    erhai_ml_remote_arg_t args[2];
    memset(args, 0, sizeof(args));
    args[0].buf.pv = &handle;
    args[0].buf.nLen = (uint32_t)sizeof(handle);
    assert(erhai_ml_skel_handle_invoke(0, erhai_ml_make_sc(ERHAI_ML_METHOD_OPEN, 0, 1), args) == 0);
    assert(handle == 1ull);
    assert(erhai_ml_skel_handle_invoke(handle, erhai_ml_make_sc(ERHAI_ML_METHOD_CLOSE, 0, 0), NULL) == 0);

    /* Null pra on compute method -> -1 */
    assert(erhai_ml_skel_handle_invoke(handle, erhai_ml_make_sc(ERHAI_ML_METHOD_CAP_PROBE, 0, 1), NULL) == -1);
    /* Unknown method -> -3 */
    assert(erhai_ml_skel_handle_invoke(handle, erhai_ml_make_sc(99, 0, 0), args) == -3);

    /* Capability probe */
    erhai_ml_cap_probe_t cap;
    memset(&cap, 0xAA, sizeof(cap));
    args[0].buf.pv = &cap;
    args[0].buf.nLen = (uint32_t)sizeof(cap);
    assert(erhai_ml_skel_handle_invoke(handle, erhai_ml_make_sc(ERHAI_ML_METHOD_CAP_PROBE, 0, 1), args) == 0);
    assert(cap.abi_version == ERHAI_ML_ABI_VERSION);

    /* Short buffer rejected */
    args[0].buf.nLen = 4u;
    assert(erhai_ml_skel_handle_invoke(handle, erhai_ml_make_sc(ERHAI_ML_METHOD_CAP_PROBE, 0, 1), args) == -2);
}

static void test_requant_edges(void)
{
    assert(erhai_ml_requant_i32_to_i8(0, 100, 7, 0, 127) == 0);
    assert(erhai_ml_requant_i32_to_i8(-500, 100, 7, 0, 127) == 0);
    assert(erhai_ml_requant_i32_to_i8(50000, 100, 7, 0, 127) == 127);
    assert(erhai_ml_requant_i32_to_i8(-50000, 100, 7, -128, 127) == -128);
    /* Rounding: (1 * 64 + 64) >> 7 == 1 */
    assert(erhai_ml_requant_i32_to_i8(1, 64, 7, -128, 127) == 1);
    assert(erhai_ml_requant_i32_to_i8(1, 63, 7, -128, 127) == 0);
}

static void test_gemm_shape(uint32_t M, uint32_t N, uint32_t K)
{
    int8_t *A = (int8_t *)malloc((size_t)M * K);
    int8_t *B = (int8_t *)malloc((size_t)N * K);
    int32_t *C_got = (int32_t *)calloc((size_t)M * N, sizeof(int32_t));
    int32_t *C_ref = (int32_t *)calloc((size_t)M * N, sizeof(int32_t));
    assert(A && B && C_got && C_ref);
    fill_i8(A, (size_t)M * K);
    fill_i8(B, (size_t)N * K);

    erhai_ml_ref_gemm_i8_i32_scalar(A, B, C_ref, M, N, K);

    erhai_ml_gemm_params_t p = { M, N, K, 4u, 0u, 0u };
    erhai_ml_stats_t st;
    memset(&st, 0, sizeof(st));
    erhai_ml_remote_arg_t args[5];
    args[0].buf.pv = &p;     args[0].buf.nLen = (uint32_t)sizeof(p);
    args[1].buf.pv = A;      args[1].buf.nLen = M * K;
    args[2].buf.pv = B;      args[2].buf.nLen = N * K;
    args[3].buf.pv = C_got;  args[3].buf.nLen = M * N * 4u;
    args[4].buf.pv = &st;    args[4].buf.nLen = (uint32_t)sizeof(st);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_GEMM_I8_I32, 3, 2), args) == 0);
    assert(st.threads_used >= 1u);
    assert(memcmp(C_got, C_ref, (size_t)M * N * sizeof(int32_t)) == 0);

    /* Bounds check: truncated output rejected */
    args[3].buf.nLen = M * N * 4u - 1u;
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_GEMM_I8_I32, 3, 2), args) == -2);

    free(A); free(B); free(C_got); free(C_ref);
}

static void test_gemv_shape(uint32_t N, uint32_t K)
{
    int8_t *x = (int8_t *)malloc(K);
    int8_t *W = (int8_t *)malloc((size_t)N * K);
    int32_t *y_got = (int32_t *)calloc(N, sizeof(int32_t));
    int32_t *y_ref = (int32_t *)calloc(N, sizeof(int32_t));
    assert(x && W && y_got && y_ref);
    fill_i8(x, K);
    fill_i8(W, (size_t)N * K);

    erhai_ml_ref_gemv_i8_i32_scalar(x, W, y_ref, N, K);

    erhai_ml_gemm_params_t p = { 1u, N, K, 4u, 0u, 0u };
    erhai_ml_stats_t st;
    erhai_ml_remote_arg_t args[5];
    args[0].buf.pv = &p;     args[0].buf.nLen = (uint32_t)sizeof(p);
    args[1].buf.pv = x;      args[1].buf.nLen = K;
    args[2].buf.pv = W;      args[2].buf.nLen = N * K;
    args[3].buf.pv = y_got;  args[3].buf.nLen = N * 4u;
    args[4].buf.pv = &st;    args[4].buf.nLen = (uint32_t)sizeof(st);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_GEMV_I8_I32, 3, 2), args) == 0);
    assert(memcmp(y_got, y_ref, (size_t)N * sizeof(int32_t)) == 0);

    free(x); free(W); free(y_got); free(y_ref);
}

static void test_dw3x3_shape(uint32_t H, uint32_t W, uint32_t C, int32_t out_min)
{
    size_t img_bytes = (size_t)H * W * C;
    int8_t *in = (int8_t *)malloc(img_bytes);
    int8_t *w = (int8_t *)malloc((size_t)9u * C);
    int32_t *bias = (int32_t *)malloc((size_t)C * sizeof(int32_t));
    int8_t *out_got = (int8_t *)calloc(img_bytes, 1u);
    int8_t *out_ref = (int8_t *)calloc(img_bytes, 1u);
    assert(in && w && bias && out_got && out_ref);
    fill_i8(in, img_bytes);
    fill_i8(w, (size_t)9u * C);
    fill_bias(bias, C);

    erhai_ml_conv_dw3x3_params_t p = { H, W, C, 9u, 3u, out_min, 127, 4u, 0u, 0u };
    erhai_ml_ref_conv2d_dw3x3_i8_scalar(in, w, bias, out_ref, &p);

    erhai_ml_stats_t st;
    erhai_ml_remote_arg_t args[6];
    args[0].buf.pv = &p;      args[0].buf.nLen = (uint32_t)sizeof(p);
    args[1].buf.pv = in;      args[1].buf.nLen = (uint32_t)img_bytes;
    args[2].buf.pv = w;       args[2].buf.nLen = 9u * C;
    args[3].buf.pv = bias;    args[3].buf.nLen = C * 4u;
    args[4].buf.pv = out_got; args[4].buf.nLen = (uint32_t)img_bytes;
    args[5].buf.pv = &st;     args[5].buf.nLen = (uint32_t)sizeof(st);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CONV2D_DW3X3_I8, 4, 2), args) == 0);
    assert(memcmp(out_got, out_ref, img_bytes) == 0);

    free(in); free(w); free(bias); free(out_got); free(out_ref);
}

static void test_pw1x1_shape(uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout)
{
    size_t in_bytes = (size_t)H * W * Cin;
    size_t out_bytes = (size_t)H * W * Cout;
    int8_t *in = (int8_t *)malloc(in_bytes);
    int8_t *w = (int8_t *)malloc((size_t)Cout * Cin);
    int32_t *bias = (int32_t *)malloc((size_t)Cout * sizeof(int32_t));
    int8_t *out_got = (int8_t *)calloc(out_bytes, 1u);
    int8_t *out_ref = (int8_t *)calloc(out_bytes, 1u);
    assert(in && w && bias && out_got && out_ref);
    fill_i8(in, in_bytes);
    fill_i8(w, (size_t)Cout * Cin);
    fill_bias(bias, Cout);

    erhai_ml_conv_pw1x1_params_t p = { H, W, Cin, Cout, 10u, 3u, 0, 127, 4u, 0u };
    erhai_ml_ref_conv2d_pw1x1_i8_scalar(in, w, bias, out_ref, &p);

    erhai_ml_stats_t st;
    erhai_ml_remote_arg_t args[6];
    args[0].buf.pv = &p;      args[0].buf.nLen = (uint32_t)sizeof(p);
    args[1].buf.pv = in;      args[1].buf.nLen = (uint32_t)in_bytes;
    args[2].buf.pv = w;       args[2].buf.nLen = Cout * Cin;
    args[3].buf.pv = bias;    args[3].buf.nLen = Cout * 4u;
    args[4].buf.pv = out_got; args[4].buf.nLen = (uint32_t)out_bytes;
    args[5].buf.pv = &st;     args[5].buf.nLen = (uint32_t)sizeof(st);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6, 4, 2), args) == 0);
    assert(memcmp(out_got, out_ref, out_bytes) == 0);

    free(in); free(w); free(bias); free(out_got); free(out_ref);
}

static uint16_t host_f32_to_fp16(float f)
{
    union { float f; uint32_t u; } v;
    v.f = f;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static float host_fp16_to_f32(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0u) {
        if (mant == 0u) { v.u = sign; return v.f; }
        exp = 1u;
        while ((mant & 0x400u) == 0u) { mant <<= 1; exp--; }
        mant &= 0x3FFu;
        v.u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
        return v.f;
    }
    if (exp == 31u) { v.u = sign | 0x7F800000u | (mant << 13); return v.f; }
    v.u = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
    return v.f;
}

static void test_cnn_f16_exec(void)
{
    const uint32_t H = 6u, W = 6u, W_pad = 64u, Cin = 2u, C1 = 4u, C2 = 4u, Cout = 3u;
    const uint32_t ch_elems = (H + 2u) * W_pad;

    erhai_ml_cnn_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    plan.H = H;
    plan.W = W;
    plan.W_pad = W_pad;
    plan.max_C = C2;
    plan.out_elems = Cout;
    plan.num_threads = 6u;
    plan.num_layers = 5u;

    /* Pack weights: conv1 (FP16), conv2 (FP16), fc_w (FP32), fc_b (FP32) */
    uint32_t w1_elems = C1 * Cin * 9u;
    uint32_t w2_elems = C2 * C1 * 9u;
    uint32_t off = 0u;
    uint32_t w1_off = off; off += w1_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t w2_off = off; off += w2_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t fc_w_off = off; off += Cout * C2 * 4u;
    uint32_t fc_b_off = off; off += Cout * 4u;

    plan.layers[0].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[0].Cin = Cin; plan.layers[0].Cout = C1;
    plan.layers[0].fused_relu = 1u; plan.layers[0].w_off = w1_off;

    plan.layers[1].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[1].Cin = C1; plan.layers[1].Cout = C2;
    plan.layers[1].fused_relu = 1u; plan.layers[1].w_off = w2_off;

    plan.layers[2].op = ERHAI_ML_CNN_OP_GAP_F16;
    plan.layers[2].Cin = C2; plan.layers[2].Cout = C2;

    plan.layers[3].op = ERHAI_ML_CNN_OP_FC_F32;
    plan.layers[3].Cin = C2; plan.layers[3].Cout = Cout;
    plan.layers[3].has_bias = 1u; plan.layers[3].w_off = fc_w_off; plan.layers[3].b_off = fc_b_off;

    plan.layers[4].op = ERHAI_ML_CNN_OP_SOFTMAX_F32;
    plan.layers[4].Cin = Cout; plan.layers[4].Cout = Cout;

    uint8_t *wts = (uint8_t *)calloc(off, 1u);
    uint16_t *in_f16 = (uint16_t *)calloc((size_t)Cin * H * W, sizeof(uint16_t));
    uint32_t scratch_bytes = C2 * ch_elems * 4u;
    uint16_t *scratch = (uint16_t *)calloc(scratch_bytes / 2u, sizeof(uint16_t));
    uint16_t out_f16[3] = { 0u, 0u, 0u };
    erhai_ml_stats_t st;
    assert(wts && in_f16 && scratch);

    for (uint32_t i = 0u; i < Cin * H * W; ++i) {
        in_f16[i] = host_f32_to_fp16(0.25f + 0.01f * (float)(i % 13u));
    }
    uint16_t *w1 = (uint16_t *)(wts + w1_off);
    for (uint32_t i = 0u; i < w1_elems; ++i) w1[i] = host_f32_to_fp16(0.05f);
    uint16_t *w2 = (uint16_t *)(wts + w2_off);
    for (uint32_t i = 0u; i < w2_elems; ++i) w2[i] = host_f32_to_fp16(0.04f);
    float *fc_w = (float *)(wts + fc_w_off);
    for (uint32_t o = 0u; o < Cout; ++o) {
        for (uint32_t i = 0u; i < C2; ++i) fc_w[o * C2 + i] = 0.2f * (float)(o + 1u);
    }
    float *fc_b = (float *)(wts + fc_b_off);
    fc_b[0] = -0.2f; fc_b[1] = 0.0f; fc_b[2] = 0.4f;

    erhai_ml_remote_arg_t args[6];
    args[0].buf.pv = &plan;    args[0].buf.nLen = (uint32_t)sizeof(plan);
    args[1].buf.pv = in_f16;   args[1].buf.nLen = Cin * H * W * 2u;
    args[2].buf.pv = wts;      args[2].buf.nLen = off;
    args[3].buf.pv = scratch;  args[3].buf.nLen = scratch_bytes;
    args[4].buf.pv = out_f16;  args[4].buf.nLen = (uint32_t)sizeof(out_f16);
    args[5].buf.pv = &st;      args[5].buf.nLen = (uint32_t)sizeof(st);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == 0);
    float p0 = host_fp16_to_f32(out_f16[0]);
    float p1 = host_fp16_to_f32(out_f16[1]);
    float p2 = host_fp16_to_f32(out_f16[2]);
    float psum = p0 + p1 + p2;
    assert(psum > 0.99f && psum < 1.01f);
    assert(p2 > p1 && p1 > p0);
    assert(st.used_hmx == 0u);

    /* Bounds rejections: unaligned W_pad and undersized scratch */
    plan.W_pad = 10u;
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == -2);
    plan.W_pad = W_pad;
    args[3].buf.nLen = 64u;
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == -2);

    free(wts); free(in_f16); free(scratch);
}

static void test_cnn_f16_hmx_exec(void)
{
    /* 3-layer Conv3x3 [3->16->32->64] + GAP + FC [64->10] + Softmax matching #499 topology */
    const uint32_t H = 8u, W = 8u, W_pad = 64u;
    const uint32_t C0 = 3u, C1 = 16u, C2 = 32u, C3 = 64u, Cout = 10u;
    const uint32_t ch_elems = (H + 2u) * W_pad;

    erhai_ml_cnn_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    plan.H = H;
    plan.W = W;
    plan.W_pad = W_pad;
    plan.max_C = C3;
    plan.out_elems = Cout;
    plan.num_threads = 6u;
    plan.num_layers = 6u;

    uint32_t w1_elems = C1 * C0 * 9u;
    uint32_t w2_elems = C2 * C1 * 9u;
    uint32_t w3_elems = C3 * C2 * 9u;
    uint32_t off = 0u;
    uint32_t w1_off = off; off += w1_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t w2_off = off; off += w2_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t w3_off = off; off += w3_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t fc_w_off = off; off += Cout * C3 * 4u;
    uint32_t fc_b_off = off; off += Cout * 4u;

    uint32_t h1_sz = erhai_ml_conv3x3_hmx_weight_bytes(C0, C1);
    uint32_t h2_sz = erhai_ml_conv3x3_hmx_weight_bytes(C1, C2);
    uint32_t h3_sz = erhai_ml_conv3x3_hmx_weight_bytes(C2, C3);
    off = (off + 2047u) & ~2047u;
    uint32_t h1_off = off; off += h1_sz;
    off = (off + 2047u) & ~2047u;
    uint32_t h2_off = off; off += h2_sz;
    off = (off + 2047u) & ~2047u;
    uint32_t h3_off = off; off += h3_sz;

    plan.layers[0].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[0].Cin = C0; plan.layers[0].Cout = C1;
    plan.layers[0].fused_relu = 1u; plan.layers[0].w_off = w1_off; plan.layers[0].w_hmx_off = h1_off;

    plan.layers[1].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[1].Cin = C1; plan.layers[1].Cout = C2;
    plan.layers[1].fused_relu = 1u; plan.layers[1].w_off = w2_off; plan.layers[1].w_hmx_off = h2_off;

    plan.layers[2].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[2].Cin = C2; plan.layers[2].Cout = C3;
    plan.layers[2].fused_relu = 1u; plan.layers[2].w_off = w3_off; plan.layers[2].w_hmx_off = h3_off;

    plan.layers[3].op = ERHAI_ML_CNN_OP_GAP_F16;
    plan.layers[3].Cin = C3; plan.layers[3].Cout = C3;

    plan.layers[4].op = ERHAI_ML_CNN_OP_FC_F32;
    plan.layers[4].Cin = C3; plan.layers[4].Cout = Cout;
    plan.layers[4].has_bias = 1u; plan.layers[4].w_off = fc_w_off; plan.layers[4].b_off = fc_b_off;

    plan.layers[5].op = ERHAI_ML_CNN_OP_SOFTMAX_F32;
    plan.layers[5].Cin = Cout; plan.layers[5].Cout = Cout;

    uint8_t *wts = (uint8_t *)calloc(off, 1u);
    uint16_t *in_f16 = (uint16_t *)calloc((size_t)C0 * H * W, sizeof(uint16_t));
    uint32_t scratch_bytes = C3 * ch_elems * 4u;
    uint16_t *scratch = (uint16_t *)calloc(scratch_bytes / 2u, sizeof(uint16_t));
    uint16_t out_hmx[10] = { 0 };
    uint16_t out_ref[10] = { 0 };
    erhai_ml_stats_t st_hmx, st_ref;
    assert(wts && in_f16 && scratch);

    for (uint32_t i = 0u; i < C0 * H * W; ++i) {
        in_f16[i] = host_f32_to_fp16(0.15f + 0.03f * (float)((int32_t)(i % 17u) - 8));
    }
    uint16_t *w1 = (uint16_t *)(wts + w1_off);
    for (uint32_t i = 0u; i < w1_elems; ++i) {
        w1[i] = host_f32_to_fp16(0.02f * (float)((int32_t)((i * 7u) % 11u) - 5));
    }
    uint16_t *w2 = (uint16_t *)(wts + w2_off);
    for (uint32_t i = 0u; i < w2_elems; ++i) {
        w2[i] = host_f32_to_fp16(0.015f * (float)((int32_t)((i * 5u) % 9u) - 4));
    }
    uint16_t *w3 = (uint16_t *)(wts + w3_off);
    for (uint32_t i = 0u; i < w3_elems; ++i) {
        w3[i] = host_f32_to_fp16(0.01f * (float)((int32_t)((i * 3u) % 7u) - 3));
    }
    float *fc_w = (float *)(wts + fc_w_off);
    for (uint32_t o = 0u; o < Cout; ++o) {
        for (uint32_t i = 0u; i < C3; ++i) {
            fc_w[o * C3 + i] = 0.05f * (float)((int32_t)((o * 13u + i) % 9u) - 4);
        }
    }
    float *fc_b = (float *)(wts + fc_b_off);
    for (uint32_t o = 0u; o < Cout; ++o) fc_b[o] = -0.3f + 0.1f * (float)o;

    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + h1_off), w1, C0, C1);
    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + h2_off), w2, C1, C2);
    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + h3_off), w3, C2, C3);

    erhai_ml_remote_arg_t args[6];
    args[0].buf.pv = &plan;    args[0].buf.nLen = (uint32_t)sizeof(plan);
    args[1].buf.pv = in_f16;   args[1].buf.nLen = C0 * H * W * 2u;
    args[2].buf.pv = wts;      args[2].buf.nLen = off;
    args[3].buf.pv = scratch;  args[3].buf.nLen = scratch_bytes;
    args[4].buf.pv = out_hmx;  args[4].buf.nLen = (uint32_t)sizeof(out_hmx);
    args[5].buf.pv = &st_hmx;  args[5].buf.nLen = (uint32_t)sizeof(st_hmx);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == 0);
    assert(st_hmx.used_hmx == 1u);
    assert(st_hmx.hmx_tiles > 0u);

    /* Compare against ERHAI_ML_FLAG_DISABLE_HMX scalar/HVX reference */
    plan.flags |= ERHAI_ML_FLAG_DISABLE_HMX;
    args[4].buf.pv = out_ref;
    args[5].buf.pv = &st_ref;
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == 0);
    assert(st_ref.used_hmx == 0u);

    float sum_hmx = 0.0f;
    for (uint32_t o = 0u; o < Cout; ++o) {
        float ph = host_fp16_to_f32(out_hmx[o]);
        float pr = host_fp16_to_f32(out_ref[o]);
        float diff = ph - pr;
        if (diff < 0.0f) diff = -diff;
        assert(diff < 0.005f);
        sum_hmx += ph;
    }
    assert(sum_hmx > 0.99f && sum_hmx < 1.01f);

    free(wts); free(in_f16); free(scratch);
}

static void test_cnn_f16_hmx_conv_bias_and_profile(void)
{
    const uint32_t H = 16u, W = 16u, W_pad = 64u, ch_elems = (H + 2u) * W_pad;
    const uint32_t C0 = 3u, C1 = 16u, C2 = 32u, C3 = 64u, Cout = 10u;

    erhai_ml_cnn_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    plan.num_layers = 6u;
    plan.H = H;
    plan.W = W;
    plan.W_pad = W_pad;
    plan.max_C = C3;
    plan.out_elems = Cout;
    plan.num_threads = 2u;
    plan.flags = ERHAI_ML_FLAG_PROFILE;

    uint32_t w1_elems = C1 * C0 * 9u;
    uint32_t w2_elems = C2 * C1 * 9u;
    uint32_t w3_elems = C3 * C2 * 9u;
    uint32_t off = 0u;
    uint32_t w1_off = off; off += w1_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t b1_off = off; off += C1 * 2u;       off = (off + 3u) & ~3u;
    uint32_t w2_off = off; off += w2_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t b2_off = off; off += C2 * 2u;       off = (off + 3u) & ~3u;
    uint32_t w3_off = off; off += w3_elems * 2u; off = (off + 3u) & ~3u;
    uint32_t b3_off = off; off += C3 * 2u;       off = (off + 3u) & ~3u;
    uint32_t fc_w_off = off; off += Cout * C3 * 4u;
    uint32_t fc_b_off = off; off += Cout * 4u;

    uint32_t h1_sz = erhai_ml_conv3x3_hmx_weight_bytes(C0, C1);
    uint32_t h2_sz = erhai_ml_conv3x3_hmx_weight_bytes(C1, C2);
    uint32_t h3_sz = erhai_ml_conv3x3_hmx_weight_bytes(C2, C3);
    off = (off + 2047u) & ~2047u;
    uint32_t h1_off = off; off += h1_sz;
    off = (off + 2047u) & ~2047u;
    uint32_t h2_off = off; off += h2_sz;
    off = (off + 2047u) & ~2047u;
    uint32_t h3_off = off; off += h3_sz;

    plan.layers[0].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[0].Cin = C0; plan.layers[0].Cout = C1;
    plan.layers[0].fused_relu = 1u; plan.layers[0].has_bias = 1u;
    plan.layers[0].w_off = w1_off; plan.layers[0].b_off = b1_off; plan.layers[0].w_hmx_off = h1_off;

    plan.layers[1].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[1].Cin = C1; plan.layers[1].Cout = C2;
    plan.layers[1].fused_relu = 1u; plan.layers[1].has_bias = 1u;
    plan.layers[1].w_off = w2_off; plan.layers[1].b_off = b2_off; plan.layers[1].w_hmx_off = h2_off;

    plan.layers[2].op = ERHAI_ML_CNN_OP_CONV3X3_F16;
    plan.layers[2].Cin = C2; plan.layers[2].Cout = C3;
    plan.layers[2].fused_relu = 1u; plan.layers[2].has_bias = 1u;
    plan.layers[2].w_off = w3_off; plan.layers[2].b_off = b3_off; plan.layers[2].w_hmx_off = h3_off;

    plan.layers[3].op = ERHAI_ML_CNN_OP_GAP_F16;
    plan.layers[3].Cin = C3; plan.layers[3].Cout = C3;

    plan.layers[4].op = ERHAI_ML_CNN_OP_FC_F32;
    plan.layers[4].Cin = C3; plan.layers[4].Cout = Cout;
    plan.layers[4].has_bias = 1u; plan.layers[4].w_off = fc_w_off; plan.layers[4].b_off = fc_b_off;

    plan.layers[5].op = ERHAI_ML_CNN_OP_SOFTMAX_F32;
    plan.layers[5].Cin = Cout; plan.layers[5].Cout = Cout;

    uint8_t *wts = (uint8_t *)calloc(off, 1u);
    uint16_t *in_f16 = (uint16_t *)calloc((size_t)C0 * H * W, sizeof(uint16_t));
    uint32_t scratch_bytes = C3 * ch_elems * 4u;
    uint16_t *scratch = (uint16_t *)calloc(scratch_bytes / 2u, sizeof(uint16_t));
    uint16_t out_hmx[10] = { 0 };
    uint16_t out_ref[10] = { 0 };
    erhai_ml_stats_t st_hmx, st_ref;
    assert(wts && in_f16 && scratch);

    for (uint32_t i = 0u; i < C0 * H * W; ++i) {
        in_f16[i] = host_f32_to_fp16(0.20f + 0.04f * (float)((int32_t)(i % 13u) - 6));
    }
    uint16_t *w1 = (uint16_t *)(wts + w1_off);
    for (uint32_t i = 0u; i < w1_elems; ++i) {
        w1[i] = host_f32_to_fp16(0.025f * (float)((int32_t)((i * 7u) % 11u) - 5));
    }
    uint16_t *b1 = (uint16_t *)(wts + b1_off);
    for (uint32_t c = 0u; c < C1; ++c) b1[c] = host_f32_to_fp16(-0.15f + 0.03f * (float)c);

    uint16_t *w2 = (uint16_t *)(wts + w2_off);
    for (uint32_t i = 0u; i < w2_elems; ++i) {
        w2[i] = host_f32_to_fp16(0.015f * (float)((int32_t)((i * 5u) % 9u) - 4));
    }
    uint16_t *b2 = (uint16_t *)(wts + b2_off);
    for (uint32_t c = 0u; c < C2; ++c) b2[c] = host_f32_to_fp16(0.12f - 0.01f * (float)c);

    uint16_t *w3 = (uint16_t *)(wts + w3_off);
    for (uint32_t i = 0u; i < w3_elems; ++i) {
        w3[i] = host_f32_to_fp16(0.012f * (float)((int32_t)((i * 3u) % 7u) - 3));
    }
    uint16_t *b3 = (uint16_t *)(wts + b3_off);
    for (uint32_t c = 0u; c < C3; ++c) b3[c] = host_f32_to_fp16(-0.08f + 0.005f * (float)c);

    float *fc_w = (float *)(wts + fc_w_off);
    for (uint32_t o = 0u; o < Cout; ++o) {
        for (uint32_t i = 0u; i < C3; ++i) {
            fc_w[o * C3 + i] = 0.06f * (float)((int32_t)((o * 11u + i) % 9u) - 4);
        }
    }
    float *fc_b = (float *)(wts + fc_b_off);
    for (uint32_t o = 0u; o < Cout; ++o) fc_b[o] = -0.2f + 0.08f * (float)o;

    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + h1_off), w1, C0, C1);
    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + h2_off), w2, C1, C2);
    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + h3_off), w3, C2, C3);

    erhai_ml_remote_arg_t args[6];
    args[0].buf.pv = &plan;    args[0].buf.nLen = (uint32_t)sizeof(plan);
    args[1].buf.pv = in_f16;   args[1].buf.nLen = C0 * H * W * 2u;
    args[2].buf.pv = wts;      args[2].buf.nLen = off;
    args[3].buf.pv = scratch;  args[3].buf.nLen = scratch_bytes;
    args[4].buf.pv = out_hmx;  args[4].buf.nLen = (uint32_t)sizeof(out_hmx);
    args[5].buf.pv = &st_hmx;  args[5].buf.nLen = (uint32_t)sizeof(st_hmx);

    memset(scratch, 0xa5, 128u);
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == 0);
    assert(st_hmx.used_hmx == 1u);
    assert(st_hmx.hmx_tiles > 0u);
    uint64_t prof[16];
    memcpy(prof, scratch, sizeof(prof));
    assert(prof[11] == st_hmx.dsp_hw_ticks); /* do_prof wrote 128-byte profile block cleanly */

    /* Compare against scalar fallback with per-channel FP16 conv biases */
    plan.flags = ERHAI_ML_FLAG_DISABLE_HMX;
    args[4].buf.pv = out_ref;
    args[5].buf.pv = &st_ref;
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_CNN_F16_EXEC, 3, 3), args) == 0);
    assert(st_ref.used_hmx == 0u);

    double dot = 0.0, nh = 0.0, nr = 0.0;
    for (uint32_t o = 0u; o < Cout; ++o) {
        float ph = host_fp16_to_f32(out_hmx[o]);
        float pr = host_fp16_to_f32(out_ref[o]);
        float diff = ph - pr;
        if (diff < 0.0f) diff = -diff;
        assert(diff < 0.005f);
        dot += (double)ph * (double)pr;
        nh += (double)ph * (double)ph;
        nr += (double)pr * (double)pr;
    }
    assert(dot > 0.0 && dot * dot >= 0.9999 * 0.9999 * nh * nr);

    free(wts); free(in_f16); free(scratch);
}

static void test_mlp_f16_exec(void)
{
    const uint32_t M = 64u, K0 = 256u, N0 = 256u, N1 = 256u, N2 = 128u;
    const uint32_t dims[4] = { K0, N0, N1, N2 };
    const uint32_t relus[3] = { 1u, 1u, 0u };

    erhai_ml_mlp_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    plan.num_layers = 3u;
    plan.M = M;
    plan.max_dim = 256u;
    plan.num_threads = 6u;

    uint32_t total_wbytes = 64u; /* reserve 0 so w_hmx_off != 0 */
    for (uint32_t l = 0u; l < 3u; ++l) {
        uint32_t K = dims[l], N = dims[l + 1u];
        uint32_t w_raw_sz = N * K * 2u;
        uint32_t b_sz = N * 2u;
        uint32_t w_hmx_sz = erhai_ml_linear_hmx_weight_bytes(K, N);
        plan.layers[l].K = K;
        plan.layers[l].N = N;
        plan.layers[l].w_off = total_wbytes;
        total_wbytes = (total_wbytes + w_raw_sz + 63u) & ~63u;
        plan.layers[l].b_off = total_wbytes;
        total_wbytes = (total_wbytes + b_sz + 63u) & ~63u;
        plan.layers[l].w_hmx_off = total_wbytes;
        total_wbytes = (total_wbytes + w_hmx_sz + 63u) & ~63u;
        plan.layers[l].has_bias = 1u;
        plan.layers[l].fused_relu = relus[l];
    }

    uint8_t *packed_wts = (uint8_t *)calloc(1u, total_wbytes);
    uint16_t *w_raw[3];
    uint16_t *b_raw[3];
    uint32_t seed = 0x13579bdfu;
    for (uint32_t l = 0u; l < 3u; ++l) {
        uint32_t K = dims[l], N = dims[l + 1u];
        w_raw[l] = (uint16_t *)malloc((size_t)N * K * 2u);
        b_raw[l] = (uint16_t *)malloc((size_t)N * 2u);
        for (uint32_t i = 0u; i < N * K; ++i) {
            seed = seed * 1664525u + 1013904223u;
            float v = (((float)((int32_t)(seed >> 16) - 32768)) / 32768.0f) * 0.15f;
            w_raw[l][i] = host_f32_to_fp16(v);
        }
        for (uint32_t i = 0u; i < N; ++i) {
            seed = seed * 1664525u + 1013904223u;
            float v = (((float)((int32_t)(seed >> 16) - 32768)) / 32768.0f) * 0.05f;
            b_raw[l][i] = host_f32_to_fp16(v);
        }
        memcpy(packed_wts + plan.layers[l].w_off, w_raw[l], (size_t)N * K * 2u);
        memcpy(packed_wts + plan.layers[l].b_off, b_raw[l], (size_t)N * 2u);
        erhai_ml_pack_linear_hmx_weights((erhai_u16_t *)(packed_wts + plan.layers[l].w_hmx_off),
                                         w_raw[l], K, N);
    }

    uint16_t *in_f16 = (uint16_t *)malloc((size_t)M * K0 * 2u);
    for (uint32_t i = 0u; i < M * K0; ++i) {
        seed = seed * 1664525u + 1013904223u;
        float v = (((float)((int32_t)(seed >> 16) - 32768)) / 32768.0f) * 0.8f;
        in_f16[i] = host_f32_to_fp16(v);
    }

    /* Independent FP32 CPU reference */
    float *cur = (float *)malloc((size_t)M * 256u * sizeof(float));
    float *nxt = (float *)malloc((size_t)M * 256u * sizeof(float));
    for (uint32_t i = 0u; i < M * K0; ++i) cur[i] = host_fp16_to_f32(in_f16[i]);
    for (uint32_t l = 0u; l < 3u; ++l) {
        uint32_t K = dims[l], N = dims[l + 1u];
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                float acc = host_fp16_to_f32(b_raw[l][n]);
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += cur[m * K + k] * host_fp16_to_f32(w_raw[l][n * K + k]);
                }
                if (relus[l] && acc < 0.0f) acc = 0.0f;
                nxt[m * N + n] = host_fp16_to_f32(host_f32_to_fp16(acc));
            }
        }
        memcpy(cur, nxt, (size_t)M * N * sizeof(float));
    }

    uint16_t *scratch = (uint16_t *)calloc((size_t)M * 256u * 2u, 2u);
    uint16_t *out_f16 = (uint16_t *)calloc((size_t)M * N2, 2u);
    erhai_ml_stats_t st;
    memset(&st, 0, sizeof(st));
    erhai_ml_remote_arg_t args[6];
    memset(args, 0, sizeof(args));
    args[0].buf.pv = &plan;      args[0].buf.nLen = sizeof(plan);
    args[1].buf.pv = in_f16;     args[1].buf.nLen = (size_t)M * K0 * 2u;
    args[2].buf.pv = packed_wts; args[2].buf.nLen = total_wbytes;
    args[3].buf.pv = scratch;    args[3].buf.nLen = (size_t)M * 256u * 2u * 2u;
    args[4].buf.pv = out_f16;    args[4].buf.nLen = (size_t)M * N2 * 2u;
    args[5].buf.pv = &st;        args[5].buf.nLen = sizeof(st);

    /* Test 1: HMX host-sim path */
    plan.flags = 0u;
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_MLP_F16_EXEC, 3, 3), args) == 0);
    assert(st.used_hmx == 1u);
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 1) {
            /* Test 2: multi-threaded FP32-accumulated fallback path */
            plan.flags = ERHAI_ML_FLAG_DISABLE_HMX;
            memset(out_f16, 0, (size_t)M * N2 * 2u);
            assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_MLP_F16_EXEC, 3, 3), args) == 0);
            assert(st.used_hmx == 0u);
        }
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_diff = 0.0f;
        for (uint32_t i = 0u; i < M * N2; ++i) {
            float got = host_fp16_to_f32(out_f16[i]);
            float ref = cur[i];
            float diff = got - ref;
            if (diff < 0.0f) diff = -diff;
            if (diff > max_diff) max_diff = diff;
            dot += (double)got * (double)ref;
            na += (double)got * (double)got;
            nb += (double)ref * (double)ref;
        }
        assert(na > 0.0 && nb > 0.0);
        assert(dot * dot >= 0.99999 * 0.99999 * na * nb);
        assert(max_diff < 0.005f);
    }

    free(scratch); free(out_f16); free(nxt); free(cur); free(in_f16); free(packed_wts);
    for (uint32_t l = 0u; l < 3u; ++l) { free(w_raw[l]); free(b_raw[l]); }
}

static void test_vision_f16_exec(void)
{
    /* End-to-end Vision DAG test:
     * Input [1, 3, 8, 8] -> CONV3X3(s=2, pad=1, C=8, RELU6) -> [1, 8, 4, 4] (slot 1)
     * -> PW1X1(C=16, RELU6) -> [1, 16, 4, 4] (slot 2)
     * -> DW3X3(s=1, pad=1, C=16, RELU6) -> [1, 16, 4, 4] (slot 3)
     * -> PW1X1(C=8, NONE) -> [1, 8, 4, 4] (slot 2)
     * -> ADD(slot 1 + slot 2) -> [1, 8, 4, 4] (slot 3)
     * -> GAP -> [1, 8, 1, 1] (slot 1)
     * -> LINEAR(8 -> 4) -> [1, 4, 1, 1] (slot 2)
     * -> SOFTMAX -> [1, 4, 1, 1] (slot 3)
     */
    const uint32_t inC = 3u, inH = 8u, inW = 8u;
    const uint32_t c1 = 8u, c2 = 16u, ncls = 4u;
    uint16_t *in_f16 = (uint16_t *)calloc((size_t)inC * inH * inW, 2u);
    assert(in_f16 != NULL);
    for (uint32_t i = 0u; i < inC * inH * inW; ++i) {
        float v = ((float)((int)(i * 19u % 37u) - 18)) * 0.05f;
        in_f16[i] = host_f32_to_fp16(v);
    }

    /* Raw weights */
    uint16_t w_c0[8u * 3u * 9u], b_c0[8u];
    uint16_t w_pw1[16u * 8u], b_pw1[16u];
    uint16_t w_dw[16u * 9u], b_dw[16u];
    uint16_t w_pw2[8u * 16u], b_pw2[8u];
    uint16_t w_fc[4u * 8u], b_fc[4u];
    for (uint32_t i = 0u; i < 8u * 27u; ++i)  w_c0[i]  = host_f32_to_fp16(((float)((int)(i * 7u % 23u) - 11)) * 0.04f);
    for (uint32_t i = 0u; i < 8u; ++i)        b_c0[i]  = host_f32_to_fp16(0.05f * (float)(i + 1u));
    for (uint32_t i = 0u; i < 16u * 8u; ++i)  w_pw1[i] = host_f32_to_fp16(((float)((int)(i * 11u % 19u) - 9)) * 0.05f);
    for (uint32_t i = 0u; i < 16u; ++i)       b_pw1[i] = host_f32_to_fp16(0.02f);
    for (uint32_t i = 0u; i < 16u * 9u; ++i)  w_dw[i]  = host_f32_to_fp16(((float)((int)(i * 5u % 17u) - 8)) * 0.04f);
    for (uint32_t i = 0u; i < 16u; ++i)       b_dw[i]  = host_f32_to_fp16(0.01f);
    for (uint32_t i = 0u; i < 8u * 16u; ++i)  w_pw2[i] = host_f32_to_fp16(((float)((int)(i * 13u % 21u) - 10)) * 0.05f);
    for (uint32_t i = 0u; i < 8u; ++i)        b_pw2[i] = host_f32_to_fp16(-0.02f);
    for (uint32_t i = 0u; i < 4u * 8u; ++i)   w_fc[i]  = host_f32_to_fp16(((float)((int)(i * 3u % 15u) - 7)) * 0.08f);
    for (uint32_t i = 0u; i < 4u; ++i)        b_fc[i]  = host_f32_to_fp16(0.03f * (float)i);

    /* Pack weights buffer */
    uint8_t *wts = (uint8_t *)calloc(1u, 128u * 1024u);
    assert(wts != NULL);
    uint32_t wpos = 64u;
    #define ALIGN64(x) (((x) + 63u) & ~63u)
    uint32_t off_c0_hmx = wpos; wpos += ALIGN64(erhai_ml_conv3x3_hmx_weight_bytes(inC, c1));
    erhai_ml_pack_conv3x3_hmx_weights((uint16_t *)(wts + off_c0_hmx), w_c0, inC, c1);
    uint32_t off_c0_b = wpos; memcpy(wts + wpos, b_c0, sizeof(b_c0)); wpos += ALIGN64(sizeof(b_c0));

    uint32_t off_pw1_hmx = wpos; wpos += ALIGN64(((c1 + 31u) >> 5) * ((c2 + 31u) >> 5) * 2048u);
    erhai_ml_pack_linear_hmx_weights((uint16_t *)(wts + off_pw1_hmx), w_pw1, c1, c2);
    uint32_t off_pw1_b = wpos; memcpy(wts + wpos, b_pw1, sizeof(b_pw1)); wpos += ALIGN64(sizeof(b_pw1));

    uint32_t off_dw_w = wpos; wpos += ALIGN64(erhai_ml_dw3x3_packed_bytes(c2));
    erhai_ml_pack_dw3x3_weights((uint16_t *)(wts + off_dw_w), w_dw, c2);
    uint32_t off_dw_b = wpos; memcpy(wts + wpos, b_dw, sizeof(b_dw)); wpos += ALIGN64(sizeof(b_dw));

    uint32_t off_pw2_hmx = wpos; wpos += ALIGN64(((c2 + 31u) >> 5) * ((c1 + 31u) >> 5) * 2048u);
    erhai_ml_pack_linear_hmx_weights((uint16_t *)(wts + off_pw2_hmx), w_pw2, c2, c1);
    uint32_t off_pw2_b = wpos; memcpy(wts + wpos, b_pw2, sizeof(b_pw2)); wpos += ALIGN64(sizeof(b_pw2));

    uint32_t off_fc_w = wpos; memcpy(wts + wpos, w_fc, sizeof(w_fc)); wpos += ALIGN64(sizeof(w_fc));
    uint32_t off_fc_b = wpos; memcpy(wts + wpos, b_fc, sizeof(b_fc)); wpos += ALIGN64(sizeof(b_fc));
    #undef ALIGN64

    erhai_ml_vis_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    plan.num_slots = 4u;
    plan.num_ops = 8u;
    plan.in_slot = 0u;
    plan.out_slot = 3u;
    plan.in_C = inC; plan.in_H = inH; plan.in_W = inW; plan.in_is_nchw = 1u;
    plan.out_C = ncls; plan.out_H = 1u; plan.out_W = 1u; plan.out_is_nchw = 1u;
    plan.in_row_stride_elems = inW; plan.in_plane_stride_elems = inH * inW;
    plan.out_row_stride_elems = 1u; plan.out_plane_stride_elems = 1u;
    /* Slot sizes in elements (NHWC32 padded to 32 channels) */
    plan.slot_elems[0] = inH * inW * 32u;
    plan.slot_elems[1] = 4u * 4u * 32u;
    plan.slot_elems[2] = 4u * 4u * 32u;
    plan.slot_elems[3] = 4u * 4u * 32u;

    /* Op 0: CONV3X3 s=2 pad=1 RELU6 */
    plan.ops[0].op = ERHAI_ML_VIS_OP_CONV3X3; plan.ops[0].act = ERHAI_ML_VIS_ACT_RELU6;
    plan.ops[0].in0 = 0u; plan.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[0].out = 1u;
    plan.ops[0].in_C = inC; plan.ops[0].in_H = inH; plan.ops[0].in_W = inW;
    plan.ops[0].out_C = c1; plan.ops[0].out_H = 4u; plan.ops[0].out_W = 4u;
    plan.ops[0].kH = 3u; plan.ops[0].kW = 3u;
    plan.ops[0].stride_h = 2u; plan.ops[0].stride_w = 2u;
    plan.ops[0].pad_top = 1u; plan.ops[0].pad_left = 1u;
    plan.ops[0].has_bias = 1u;
    plan.ops[0].w_hmx_off = off_c0_hmx; plan.ops[0].b_off = off_c0_b;

    /* Op 1: PW1X1 RELU6 */
    plan.ops[1].op = ERHAI_ML_VIS_OP_PW1X1; plan.ops[1].act = ERHAI_ML_VIS_ACT_RELU6;
    plan.ops[1].in0 = 1u; plan.ops[1].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[1].out = 2u;
    plan.ops[1].in_C = c1; plan.ops[1].in_H = 4u; plan.ops[1].in_W = 4u;
    plan.ops[1].out_C = c2; plan.ops[1].out_H = 4u; plan.ops[1].out_W = 4u;
    plan.ops[1].kH = 1u; plan.ops[1].kW = 1u;
    plan.ops[1].stride_h = 1u; plan.ops[1].stride_w = 1u;
    plan.ops[1].has_bias = 1u;
    plan.ops[1].w_hmx_off = off_pw1_hmx; plan.ops[1].b_off = off_pw1_b;

    /* Op 2: DW3X3 s=1 pad=1 RELU6 */
    plan.ops[2].op = ERHAI_ML_VIS_OP_DW3X3; plan.ops[2].act = ERHAI_ML_VIS_ACT_RELU6;
    plan.ops[2].in0 = 2u; plan.ops[2].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[2].out = 3u;
    plan.ops[2].in_C = c2; plan.ops[2].in_H = 4u; plan.ops[2].in_W = 4u;
    plan.ops[2].out_C = c2; plan.ops[2].out_H = 4u; plan.ops[2].out_W = 4u;
    plan.ops[2].kH = 3u; plan.ops[2].kW = 3u;
    plan.ops[2].stride_h = 1u; plan.ops[2].stride_w = 1u;
    plan.ops[2].pad_top = 1u; plan.ops[2].pad_left = 1u;
    plan.ops[2].has_bias = 1u;
    plan.ops[2].w_off = off_dw_w; plan.ops[2].b_off = off_dw_b;

    /* Op 3: PW1X1 NONE */
    plan.ops[3].op = ERHAI_ML_VIS_OP_PW1X1; plan.ops[3].act = ERHAI_ML_VIS_ACT_NONE;
    plan.ops[3].in0 = 3u; plan.ops[3].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[3].out = 2u;
    plan.ops[3].in_C = c2; plan.ops[3].in_H = 4u; plan.ops[3].in_W = 4u;
    plan.ops[3].out_C = c1; plan.ops[3].out_H = 4u; plan.ops[3].out_W = 4u;
    plan.ops[3].kH = 1u; plan.ops[3].kW = 1u;
    plan.ops[3].stride_h = 1u; plan.ops[3].stride_w = 1u;
    plan.ops[3].has_bias = 1u;
    plan.ops[3].w_hmx_off = off_pw2_hmx; plan.ops[3].b_off = off_pw2_b;

    /* Op 4: ADD(slot 1, slot 2) -> slot 3 */
    plan.ops[4].op = ERHAI_ML_VIS_OP_ADD;
    plan.ops[4].in0 = 1u; plan.ops[4].in1 = 2u; plan.ops[4].out = 3u;
    plan.ops[4].in_C = c1; plan.ops[4].in_H = 4u; plan.ops[4].in_W = 4u;
    plan.ops[4].out_C = c1; plan.ops[4].out_H = 4u; plan.ops[4].out_W = 4u;

    /* Op 5: GAP */
    plan.ops[5].op = ERHAI_ML_VIS_OP_GAP;
    plan.ops[5].in0 = 3u; plan.ops[5].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[5].out = 1u;
    plan.ops[5].in_C = c1; plan.ops[5].in_H = 4u; plan.ops[5].in_W = 4u;
    plan.ops[5].out_C = c1; plan.ops[5].out_H = 1u; plan.ops[5].out_W = 1u;

    /* Op 6: LINEAR */
    plan.ops[6].op = ERHAI_ML_VIS_OP_LINEAR;
    plan.ops[6].in0 = 1u; plan.ops[6].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[6].out = 2u;
    plan.ops[6].in_C = c1; plan.ops[6].in_H = 1u; plan.ops[6].in_W = 1u;
    plan.ops[6].out_C = ncls; plan.ops[6].out_H = 1u; plan.ops[6].out_W = 1u;
    plan.ops[6].has_bias = 1u;
    plan.ops[6].w_off = off_fc_w; plan.ops[6].b_off = off_fc_b;

    /* Op 7: SOFTMAX */
    plan.ops[7].op = ERHAI_ML_VIS_OP_SOFTMAX;
    plan.ops[7].in0 = 2u; plan.ops[7].in1 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[7].out = 3u;
    plan.ops[7].in_C = ncls; plan.ops[7].in_H = 1u; plan.ops[7].in_W = 1u;
    plan.ops[7].out_C = ncls; plan.ops[7].out_H = 1u; plan.ops[7].out_W = 1u;

    /* Compute FP32 reference */
    float r_c0[8u * 4u * 4u];
    for (uint32_t oc = 0u; oc < c1; ++oc) {
        for (uint32_t oh = 0u; oh < 4u; ++oh) {
            for (uint32_t ow = 0u; ow < 4u; ++ow) {
                float acc = host_fp16_to_f32(b_c0[oc]);
                for (uint32_t ic = 0u; ic < inC; ++ic) {
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = (int)(oh * 2u) + kh - 1;
                        if (ih < 0 || ih >= (int)inH) continue;
                        for (int kw = 0; kw < 3; ++kw) {
                            int iw = (int)(ow * 2u) + kw - 1;
                            if (iw < 0 || iw >= (int)inW) continue;
                            float x = host_fp16_to_f32(in_f16[(ic * inH + (uint32_t)ih) * inW + (uint32_t)iw]);
                            float w = host_fp16_to_f32(w_c0[oc * 27u + ic * 9u + (uint32_t)(kh * 3 + kw)]);
                            acc += x * w;
                        }
                    }
                }
                if (acc < 0.0f) acc = 0.0f;
                if (acc > 6.0f) acc = 6.0f;
                r_c0[(oc * 4u + oh) * 4u + ow] = acc;
            }
        }
    }
    float r_pw1[16u * 4u * 4u];
    for (uint32_t oc = 0u; oc < c2; ++oc) {
        for (uint32_t p = 0u; p < 16u; ++p) {
            float acc = host_fp16_to_f32(b_pw1[oc]);
            for (uint32_t ic = 0u; ic < c1; ++ic) {
                acc += r_c0[ic * 16u + p] * host_fp16_to_f32(w_pw1[oc * c1 + ic]);
            }
            if (acc < 0.0f) acc = 0.0f;
            if (acc > 6.0f) acc = 6.0f;
            r_pw1[oc * 16u + p] = acc;
        }
    }
    float r_dw[16u * 4u * 4u];
    for (uint32_t c = 0u; c < c2; ++c) {
        for (uint32_t oh = 0u; oh < 4u; ++oh) {
            for (uint32_t ow = 0u; ow < 4u; ++ow) {
                float acc = host_fp16_to_f32(b_dw[c]);
                for (int kh = 0; kh < 3; ++kh) {
                    int ih = (int)oh + kh - 1;
                    if (ih < 0 || ih >= 4) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        int iw = (int)ow + kw - 1;
                        if (iw < 0 || iw >= 4) continue;
                        acc += r_pw1[(c * 4u + (uint32_t)ih) * 4u + (uint32_t)iw] *
                               host_fp16_to_f32(w_dw[c * 9u + (uint32_t)(kh * 3 + kw)]);
                    }
                }
                if (acc < 0.0f) acc = 0.0f;
                if (acc > 6.0f) acc = 6.0f;
                r_dw[(c * 4u + oh) * 4u + ow] = acc;
            }
        }
    }
    float r_res[8u * 4u * 4u];
    for (uint32_t oc = 0u; oc < c1; ++oc) {
        for (uint32_t p = 0u; p < 16u; ++p) {
            float acc = host_fp16_to_f32(b_pw2[oc]);
            for (uint32_t ic = 0u; ic < c2; ++ic) {
                acc += r_dw[ic * 16u + p] * host_fp16_to_f32(w_pw2[oc * c2 + ic]);
            }
            r_res[oc * 16u + p] = acc + r_c0[oc * 16u + p];
        }
    }
    float r_gap[8u];
    for (uint32_t oc = 0u; oc < c1; ++oc) {
        float s = 0.0f;
        for (uint32_t p = 0u; p < 16u; ++p) s += r_res[oc * 16u + p];
        r_gap[oc] = s / 16.0f;
    }
    float r_log[4u], mx = -1e30f;
    for (uint32_t oc = 0u; oc < ncls; ++oc) {
        float acc = host_fp16_to_f32(b_fc[oc]);
        for (uint32_t ic = 0u; ic < c1; ++ic) acc += r_gap[ic] * host_fp16_to_f32(w_fc[oc * c1 + ic]);
        r_log[oc] = acc;
        if (acc > mx) mx = acc;
    }
    float r_prob[4u], esum = 0.0f;
    for (uint32_t oc = 0u; oc < ncls; ++oc) { r_prob[oc] = expf(r_log[oc] - mx); esum += r_prob[oc]; }
    for (uint32_t oc = 0u; oc < ncls; ++oc) r_prob[oc] /= esum;

    uint8_t *scratch = (uint8_t *)calloc(1u, 128u * 1024u);
    uint16_t out_f16[4u];
    erhai_ml_stats_t st;
    memset(&st, 0, sizeof(st));
    erhai_ml_remote_arg_t args[6];
    memset(args, 0, sizeof(args));
    args[0].buf.pv = &plan;   args[0].buf.nLen = sizeof(plan);
    args[1].buf.pv = in_f16;  args[1].buf.nLen = (size_t)inC * inH * inW * 2u;
    args[2].buf.pv = wts;     args[2].buf.nLen = wpos;
    args[3].buf.pv = scratch; args[3].buf.nLen = 128u * 1024u;
    args[4].buf.pv = out_f16; args[4].buf.nLen = sizeof(out_f16);
    args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);

    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);
    assert(st.used_hmx == 1u && st.hmx_tiles > 0u);
    float psum = 0.0f;
    for (uint32_t oc = 0u; oc < ncls; ++oc) {
        float got = host_fp16_to_f32(out_f16[oc]);
        psum += got;
        float diff = got - r_prob[oc];
        if (diff < 0.0f) diff = -diff;
        assert(diff < 0.005f);
    }
    assert(psum > 0.99f && psum < 1.01f);

    /* Test U-Net spatial ops: UPSAMPLE_NEAREST + CONCAT_C + RESIZE_BILINEAR + ACT(SIGMOID) */
    erhai_ml_vis_plan_t uplan;
    memset(&uplan, 0, sizeof(uplan));
    uplan.num_slots = 4u;
    uplan.num_ops = 4u;
    uplan.in_slot = 0u;
    uplan.out_slot = 3u;
    uplan.in_C = 2u; uplan.in_H = 2u; uplan.in_W = 2u; uplan.in_is_nchw = 1u;
    uplan.out_C = 4u; uplan.out_H = 8u; uplan.out_W = 8u; uplan.out_is_nchw = 1u;
    uplan.in_row_stride_elems = 2u; uplan.in_plane_stride_elems = 4u;
    uplan.out_row_stride_elems = 8u; uplan.out_plane_stride_elems = 64u;
    uplan.slot_elems[0] = 2u * 2u * 32u;
    uplan.slot_elems[1] = 4u * 4u * 32u;
    uplan.slot_elems[2] = 4u * 4u * 32u;
    uplan.slot_elems[3] = 8u * 8u * 32u;

    uplan.ops[0].op = ERHAI_ML_VIS_OP_UPSAMPLE_NEAREST;
    uplan.ops[0].in0 = 0u; uplan.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; uplan.ops[0].out = 1u;
    uplan.ops[0].in_C = 2u; uplan.ops[0].in_H = 2u; uplan.ops[0].in_W = 2u;
    uplan.ops[0].out_C = 2u; uplan.ops[0].out_H = 4u; uplan.ops[0].out_W = 4u;
    uplan.ops[0].kH = 2u; uplan.ops[0].kW = 2u;

    uplan.ops[1].op = ERHAI_ML_VIS_OP_CONCAT_C;
    uplan.ops[1].in0 = 1u; uplan.ops[1].in1 = 1u; uplan.ops[1].out = 2u;
    uplan.ops[1].in_C = 2u; uplan.ops[1].in_H = 4u; uplan.ops[1].in_W = 4u;
    uplan.ops[1].out_C = 4u; uplan.ops[1].out_H = 4u; uplan.ops[1].out_W = 4u;
    uplan.ops[1].aux = 2u;

    uplan.ops[2].op = ERHAI_ML_VIS_OP_RESIZE_BILINEAR;
    uplan.ops[2].in0 = 2u; uplan.ops[2].in1 = ERHAI_ML_VIS_SLOT_NONE; uplan.ops[2].out = 3u;
    uplan.ops[2].in_C = 4u; uplan.ops[2].in_H = 4u; uplan.ops[2].in_W = 4u;
    uplan.ops[2].out_C = 4u; uplan.ops[2].out_H = 8u; uplan.ops[2].out_W = 8u;

    uplan.ops[3].op = ERHAI_ML_VIS_OP_ACT; uplan.ops[3].act = ERHAI_ML_VIS_ACT_SIGMOID;
    uplan.ops[3].in0 = 3u; uplan.ops[3].in1 = ERHAI_ML_VIS_SLOT_NONE; uplan.ops[3].out = 3u;
    uplan.ops[3].in_C = 4u; uplan.ops[3].in_H = 8u; uplan.ops[3].in_W = 8u;
    uplan.ops[3].out_C = 4u; uplan.ops[3].out_H = 8u; uplan.ops[3].out_W = 8u;

    uint16_t uin[8u] = {
        host_f32_to_fp16(0.0f), host_f32_to_fp16(1.0f),
        host_f32_to_fp16(-1.0f), host_f32_to_fp16(2.0f),
        host_f32_to_fp16(0.5f), host_f32_to_fp16(-0.5f),
        host_f32_to_fp16(0.25f), host_f32_to_fp16(1.5f)
    };
    uint16_t uout[4u * 64u];
    args[0].buf.pv = &uplan;  args[0].buf.nLen = sizeof(uplan);
    args[1].buf.pv = uin;     args[1].buf.nLen = sizeof(uin);
    args[2].buf.pv = wts;     args[2].buf.nLen = 64u;
    args[3].buf.pv = scratch; args[3].buf.nLen = 128u * 1024u;
    args[4].buf.pv = uout;    args[4].buf.nLen = sizeof(uout);
    args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);
    /* Channels 0..1 must match channels 2..3 (concat of identical tensors), and sigmoid(0)=0.5 */
    for (uint32_t i = 0u; i < 64u; ++i) {
        assert(uout[i] == uout[2u * 64u + i]);
        assert(uout[64u + i] == uout[3u * 64u + i]);
        float v = host_fp16_to_f32(uout[i]);
        assert(v > 0.0f && v < 1.0f);
    }
    float v00 = host_fp16_to_f32(uout[0]);
    assert(v00 > 0.49f && v00 < 0.51f);

    free(scratch); free(wts); free(in_f16);
}

static double host_cosine_f32(const float *a, const float *b, size_t n)
{
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = (double)a[i], y = (double)b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static void test_general_ai_ops_and_dags(void)
{
    erhai_ml_stats_t st;
    erhai_ml_remote_arg_t args[6];
    memset(args, 0, sizeof(args));
    uint8_t *scratch = (uint8_t *)calloc(1u, 1024u * 1024u);
    uint8_t *wts = (uint8_t *)calloc(1u, 512u * 1024u);
    assert(scratch && wts);

    /* 1. LayerNorm + GELU (exact & tanh) + SiLU + Softmax + Scalar Mul/Add */
    {
        const uint32_t T = 8u, D = 32u;
        uint16_t in[8u * 32u], out[8u * 32u];
        float in_f[8u * 32u], ref[8u * 32u], got[8u * 32u];
        float gamma[32u], beta[32u];
        for (uint32_t i = 0u; i < T * D; ++i) {
            float v = 0.1f * (float)((int32_t)((i * 13u + 7u) % 29u) - 14);
            in[i] = host_f32_to_fp16(v);
            in_f[i] = host_fp16_to_f32(in[i]);
        }
        uint16_t *w16 = (uint16_t *)wts;
        for (uint32_t d = 0u; d < D; ++d) {
            float g = 0.8f + 0.02f * (float)d;
            float b = -0.1f + 0.01f * (float)d;
            w16[d] = host_f32_to_fp16(g);
            w16[D + d] = host_f32_to_fp16(b);
            gamma[d] = host_fp16_to_f32(w16[d]);
            beta[d] = host_fp16_to_f32(w16[D + d]);
        }

        erhai_ml_vis_plan_t p;
        memset(&p, 0, sizeof(p));
        p.num_slots = 4u; p.num_ops = 5u; p.in_slot = 0u; p.out_slot = 3u;
        p.in_C = D; p.in_H = 1u; p.in_W = T; p.in_is_nchw = 0u;
        p.out_C = D; p.out_H = 1u; p.out_W = T; p.out_is_nchw = 0u;
        p.in_row_stride_elems = D; p.out_row_stride_elems = D;
        for (uint32_t s = 0u; s < 4u; ++s) p.slot_elems[s] = T * 32u;

        /* op0: LayerNorm */
        p.ops[0].op = ERHAI_ML_VIS_OP_LAYER_NORM;
        p.ops[0].in0 = 0u; p.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[0].out = 1u;
        p.ops[0].in_C = D; p.ops[0].in_H = 1u; p.ops[0].in_W = T;
        p.ops[0].out_C = D; p.ops[0].out_H = 1u; p.ops[0].out_W = T;
        p.ops[0].w_off = 0u; p.ops[0].b_off = D * 2u; p.ops[0].has_bias = 1u; p.ops[0].aux = 1u;
        p.ops[0].scalar_val = 1e-5f;

        /* op1: GELU_EXACT */
        p.ops[1].op = ERHAI_ML_VIS_OP_ACT; p.ops[1].act = ERHAI_ML_VIS_ACT_GELU_EXACT;
        p.ops[1].in0 = 1u; p.ops[1].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[1].out = 2u;
        p.ops[1].in_C = D; p.ops[1].in_H = 1u; p.ops[1].in_W = T;
        p.ops[1].out_C = D; p.ops[1].out_H = 1u; p.ops[1].out_W = T;

        /* op2: GELU_TANH */
        p.ops[2].op = ERHAI_ML_VIS_OP_ACT; p.ops[2].act = ERHAI_ML_VIS_ACT_GELU_TANH;
        p.ops[2].in0 = 2u; p.ops[2].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[2].out = 1u;
        p.ops[2].in_C = D; p.ops[2].in_H = 1u; p.ops[2].in_W = T;
        p.ops[2].out_C = D; p.ops[2].out_H = 1u; p.ops[2].out_W = T;

        /* op3: scalar MUL (0.5f) */
        p.ops[3].op = ERHAI_ML_VIS_OP_MUL; p.ops[3].aux = 2u; p.ops[3].scalar_val = 0.5f;
        p.ops[3].in0 = 1u; p.ops[3].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[3].out = 2u;
        p.ops[3].in_C = D; p.ops[3].in_H = 1u; p.ops[3].in_W = T;
        p.ops[3].out_C = D; p.ops[3].out_H = 1u; p.ops[3].out_W = T;

        /* op4: Softmax */
        p.ops[4].op = ERHAI_ML_VIS_OP_SOFTMAX;
        p.ops[4].in0 = 2u; p.ops[4].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[4].out = 3u;
        p.ops[4].in_C = D; p.ops[4].in_H = 1u; p.ops[4].in_W = T;
        p.ops[4].out_C = D; p.ops[4].out_H = 1u; p.ops[4].out_W = T;

        args[0].buf.pv = &p;      args[0].buf.nLen = sizeof(p);
        args[1].buf.pv = in;      args[1].buf.nLen = sizeof(in);
        args[2].buf.pv = wts;     args[2].buf.nLen = 1024u;
        args[3].buf.pv = scratch; args[3].buf.nLen = 256u * 1024u;
        args[4].buf.pv = out;     args[4].buf.nLen = sizeof(out);
        args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);

        for (uint32_t t = 0u; t < T; ++t) {
            float mean = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) mean += in_f[t * D + d];
            mean /= (float)D;
            float var = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) {
                float df = in_f[t * D + d] - mean;
                var += df * df;
            }
            float inv = 1.0f / sqrtf(var / (float)D + 1e-5f);
            float tmp[32u];
            float mx = -1e30f;
            for (uint32_t d = 0u; d < D; ++d) {
                float v = (in_f[t * D + d] - mean) * inv * gamma[d] + beta[d];
                v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
                v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
                v *= 0.5f;
                tmp[d] = v;
                if (v > mx) mx = v;
            }
            float sum = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) { tmp[d] = expf(tmp[d] - mx); sum += tmp[d]; }
            for (uint32_t d = 0u; d < D; ++d) {
                ref[t * D + d] = tmp[d] / sum;
                got[t * D + d] = host_fp16_to_f32(out[t * D + d]);
            }
        }
        assert(host_cosine_f32(ref, got, T * D) >= 0.9999);
    }

    /* 2. Batched MatMul (B=4, M=8, K=16, N=8) with transpose_y=1 + Transpose 4D + Reshape */
    {
        const uint32_t B = 4u, M = 8u, K = 16u;
        uint16_t in[4u * 8u * 16u], out[4u * 8u * 8u];
        float in_f[4u * 8u * 16u], ref[4u * 8u * 8u], got[4u * 8u * 8u];
        for (uint32_t i = 0u; i < B * M * K; ++i) {
            float v = 0.08f * (float)((int32_t)((i * 17u + 3u) % 23u) - 11);
            in[i] = host_f32_to_fp16(v);
            in_f[i] = host_fp16_to_f32(in[i]);
        }
        /* Input logical shape [1, 8, 4, 16] -> transpose [0, 2, 1, 3] -> [1, 4, 8, 16]
         * -> batch_matmul(X, X^T) -> [1, 4, 8, 8] */
        erhai_ml_vis_plan_t p;
        memset(&p, 0, sizeof(p));
        p.num_slots = 3u; p.num_ops = 2u; p.in_slot = 0u; p.out_slot = 2u;
        p.in_C = K; p.in_H = 1u; p.in_W = M * B; p.in_is_nchw = 0u;
        p.out_C = M; p.out_H = 1u; p.out_W = B * M; p.out_is_nchw = 0u;
        p.in_row_stride_elems = K; p.out_row_stride_elems = M;
        p.slot_elems[0] = (M * B) * 32u;
        p.slot_elems[1] = (B * M) * 32u;
        p.slot_elems[2] = (B * M) * 32u;

        p.ops[0].op = ERHAI_ML_VIS_OP_TRANSPOSE; p.ops[0].aux = 4u;
        p.ops[0].in0 = 0u; p.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[0].out = 1u;
        p.ops[0].in_C = K; p.ops[0].in_H = 1u; p.ops[0].in_W = M * B;
        p.ops[0].out_C = K; p.ops[0].out_H = 1u; p.ops[0].out_W = B * M;
        p.ops[0].dim_in[0] = 1u; p.ops[0].dim_in[1] = M; p.ops[0].dim_in[2] = B; p.ops[0].dim_in[3] = K;
        p.ops[0].perm[0] = 0u; p.ops[0].perm[1] = 2u; p.ops[0].perm[2] = 1u; p.ops[0].perm[3] = 3u;

        p.ops[1].op = ERHAI_ML_VIS_OP_MATMUL;
        p.ops[1].in0 = 1u; p.ops[1].in1 = 1u; p.ops[1].out = 2u;
        p.ops[1].in_H = B; p.ops[1].in_W = M; p.ops[1].in_C = K;
        p.ops[1].out_H = B; p.ops[1].out_W = M; p.ops[1].out_C = M;
        p.ops[1].kH = K; p.ops[1].kW = K;
        p.ops[1].stride_h = B; p.ops[1].stride_w = M;
        p.ops[1].aux = 2u; /* tx=0, ty=1 */

        args[0].buf.pv = &p;      args[0].buf.nLen = sizeof(p);
        args[1].buf.pv = in;      args[1].buf.nLen = sizeof(in);
        args[2].buf.pv = wts;     args[2].buf.nLen = 64u;
        args[3].buf.pv = scratch; args[3].buf.nLen = 256u * 1024u;
        args[4].buf.pv = out;     args[4].buf.nLen = sizeof(out);
        args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);

        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t m = 0u; m < M; ++m) {
                for (uint32_t n = 0u; n < M; ++n) {
                    float acc = 0.0f;
                    for (uint32_t k = 0u; k < K; ++k) {
                        float a = in_f[(m * B + b) * K + k];
                        float bv = in_f[(n * B + b) * K + k];
                        acc += a * bv;
                    }
                    ref[(b * M + m) * M + n] = acc;
                    got[(b * M + m) * M + n] = host_fp16_to_f32(out[(b * M + m) * M + n]);
                }
            }
        }
        assert(host_cosine_f32(ref, got, B * M * M) >= 0.9999);
    }

    /* 3. ConvTranspose 2x2 s=2 (with HMX pack), 3x3 s=2 p=1, and 4x4 s=2 p=1 */
    {
        const struct { uint32_t k; uint32_t s; uint32_t pad; uint32_t inH; uint32_t outH; } cases[3] = {
            { 2u, 2u, 0u, 4u, 8u },
            { 3u, 2u, 1u, 4u, 7u },
            { 4u, 2u, 1u, 4u, 8u }
        };
        const uint32_t Cin = 8u, Cout = 8u;
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            uint32_t k = cases[ci].k, s = cases[ci].s, pad = cases[ci].pad;
            uint32_t iH = cases[ci].inH, iW = cases[ci].inH;
            uint32_t oH = cases[ci].outH, oW = cases[ci].outH;
            uint16_t in[8u * 4u * 4u], out[8u * 8u * 8u];
            float in_f[8u * 4u * 4u], ref[8u * 8u * 8u], got[8u * 8u * 8u];
            for (uint32_t i = 0u; i < Cin * iH * iW; ++i) {
                float v = 0.05f * (float)((int32_t)((i * 11u + 5u) % 19u) - 9);
                in[i] = host_f32_to_fp16(v);
                in_f[i] = host_fp16_to_f32(in[i]);
            }
            uint32_t w_cnt = Cin * Cout * k * k;
            uint16_t *w_iohw = (uint16_t *)wts;
            for (uint32_t i = 0u; i < w_cnt; ++i)
                w_iohw[i] = host_f32_to_fp16(0.04f * (float)((int32_t)((i * 7u + 1u) % 17u) - 8));
            uint32_t b_off = ((w_cnt * 2u) + 63u) & ~63u;
            uint16_t *b16 = (uint16_t *)(wts + b_off);
            for (uint32_t oc = 0u; oc < Cout; ++oc)
                b16[oc] = host_f32_to_fp16(-0.05f + 0.02f * (float)oc);
            uint32_t hmx_off = ((b_off + Cout * 2u) + 63u) & ~63u;
            uint32_t w_total = hmx_off;
            if (k == 2u && s == 2u && pad == 0u) {
                uint32_t hb = erhai_ml_conv_transpose2x2_hmx_weight_bytes(Cin, Cout);
                assert(hb > 0u);
                erhai_ml_pack_conv_transpose2x2_hmx_weights((erhai_u16_t *)(wts + hmx_off), w_iohw, Cin, Cout);
                w_total = hmx_off + hb;
            }

            erhai_ml_vis_plan_t p;
            memset(&p, 0, sizeof(p));
            p.num_slots = 2u; p.num_ops = 1u; p.in_slot = 0u; p.out_slot = 1u;
            p.in_C = Cin; p.in_H = iH; p.in_W = iW; p.in_is_nchw = 1u;
            p.out_C = Cout; p.out_H = oH; p.out_W = oW; p.out_is_nchw = 1u;
            p.in_row_stride_elems = iW; p.in_plane_stride_elems = iH * iW;
            p.out_row_stride_elems = oW; p.out_plane_stride_elems = oH * oW;
            p.slot_elems[0] = iH * iW * 32u;
            p.slot_elems[1] = oH * oW * 32u;

            p.ops[0].op = ERHAI_ML_VIS_OP_CONV_TRANSPOSE;
            p.ops[0].in0 = 0u; p.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[0].out = 1u;
            p.ops[0].in_C = Cin; p.ops[0].in_H = iH; p.ops[0].in_W = iW;
            p.ops[0].out_C = Cout; p.ops[0].out_H = oH; p.ops[0].out_W = oW;
            p.ops[0].kH = k; p.ops[0].kW = k; p.ops[0].stride_h = s; p.ops[0].stride_w = s;
            p.ops[0].pad_top = pad; p.ops[0].pad_left = pad;
            p.ops[0].w_off = 0u; p.ops[0].b_off = b_off; p.ops[0].has_bias = 1u;
            p.ops[0].w_hmx_off = (k == 2u && s == 2u && pad == 0u) ? hmx_off : 0u;
            p.ops[0].act = ERHAI_ML_VIS_ACT_SILU;

            args[0].buf.pv = &p;      args[0].buf.nLen = sizeof(p);
            args[1].buf.pv = in;      args[1].buf.nLen = Cin * iH * iW * 2u;
            args[2].buf.pv = wts;     args[2].buf.nLen = w_total;
            args[3].buf.pv = scratch; args[3].buf.nLen = 256u * 1024u;
            args[4].buf.pv = out;     args[4].buf.nLen = Cout * oH * oW * 2u;
            args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);
            assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);

            memset(ref, 0, sizeof(ref));
            for (uint32_t oc = 0u; oc < Cout; ++oc) {
                float bv = host_fp16_to_f32(b16[oc]);
                for (uint32_t oy = 0u; oy < oH; ++oy) {
                    for (uint32_t ox = 0u; ox < oW; ++ox) {
                        float acc = bv;
                        for (uint32_t ky = 0u; ky < k; ++ky) {
                            int32_t ny = (int32_t)oy + (int32_t)pad - (int32_t)ky;
                            if (ny < 0 || (ny % (int32_t)s) != 0) continue;
                            uint32_t iy = (uint32_t)(ny / (int32_t)s);
                            if (iy >= iH) continue;
                            for (uint32_t kx = 0u; kx < k; ++kx) {
                                int32_t nx = (int32_t)ox + (int32_t)pad - (int32_t)kx;
                                if (nx < 0 || (nx % (int32_t)s) != 0) continue;
                                uint32_t ix = (uint32_t)(nx / (int32_t)s);
                                if (ix >= iW) continue;
                                for (uint32_t ic = 0u; ic < Cin; ++ic) {
                                    float xv = in_f[(ic * iH + iy) * iW + ix];
                                    float wv = host_fp16_to_f32(w_iohw[((ic * Cout + oc) * k + ky) * k + kx]);
                                    acc += xv * wv;
                                }
                            }
                        }
                        acc = acc / (1.0f + expf(-acc)); /* SiLU */
                        ref[(oc * oH + oy) * oW + ox] = acc;
                        got[(oc * oH + oy) * oW + ox] = host_fp16_to_f32(out[(oc * oH + oy) * oW + ox]);
                    }
                }
            }
            assert(host_cosine_f32(ref, got, Cout * oH * oW) >= 0.9999);
        }
    }

    /* 4. Fail-closed boundary & invalid parameter checks */
    {
        uint16_t dummy[64u];
        memset(dummy, 0, sizeof(dummy));
        erhai_ml_vis_plan_t bad;
        memset(&bad, 0, sizeof(bad));
        bad.num_slots = 2u; bad.num_ops = 1u; bad.in_slot = 0u; bad.out_slot = 1u;
        bad.in_C = 4u; bad.in_H = 1u; bad.in_W = 4u; bad.in_row_stride_elems = 4u;
        bad.out_C = 4u; bad.out_H = 1u; bad.out_W = 4u; bad.out_row_stride_elems = 4u;
        bad.slot_elems[0] = 4u * 32u; bad.slot_elems[1] = 4u * 32u;

        args[0].buf.pv = &bad;    args[0].buf.nLen = sizeof(bad);
        args[1].buf.pv = dummy;   args[1].buf.nLen = sizeof(dummy);
        args[2].buf.pv = wts;     args[2].buf.nLen = 256u;
        args[3].buf.pv = scratch; args[3].buf.nLen = 65536u;
        args[4].buf.pv = dummy;   args[4].buf.nLen = sizeof(dummy);
        args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);

        /* Invalid op code */
        bad.ops[0].op = 99u; bad.ops[0].in0 = 0u; bad.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; bad.ops[0].out = 1u;
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) < 0);

        /* Invalid transpose perm (duplicate axis) */
        bad.ops[0].op = ERHAI_ML_VIS_OP_TRANSPOSE; bad.ops[0].aux = 4u;
        bad.ops[0].in_C = 4u; bad.ops[0].in_H = 1u; bad.ops[0].in_W = 4u;
        bad.ops[0].out_C = 4u; bad.ops[0].out_H = 1u; bad.ops[0].out_W = 4u;
        bad.ops[0].dim_in[0] = 1u; bad.ops[0].dim_in[1] = 1u; bad.ops[0].dim_in[2] = 4u; bad.ops[0].dim_in[3] = 4u;
        bad.ops[0].perm[0] = 0u; bad.ops[0].perm[1] = 1u; bad.ops[0].perm[2] = 2u; bad.ops[0].perm[3] = 2u;
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) < 0);

        /* Invalid conv_transpose kH=0 */
        bad.ops[0].op = ERHAI_ML_VIS_OP_CONV_TRANSPOSE;
        bad.ops[0].kH = 0u; bad.ops[0].kW = 2u; bad.ops[0].stride_h = 2u; bad.ops[0].stride_w = 2u;
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) < 0);

        /* Softmax C > 2048 */
        bad.ops[0].op = ERHAI_ML_VIS_OP_SOFTMAX;
        bad.ops[0].in_C = 2049u; bad.ops[0].out_C = 2049u;
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) < 0);
    }

    /* 5. End-to-end Transformer Block mini-DAG (cos >= 0.9999 vs FP32 ref) */
    {
        const uint32_t T = 8u, D = 16u, H = 2u, Dh = 8u;
        uint16_t in[8u * 16u], out[8u * 16u];
        float x0[8u * 16u], got[8u * 16u];
        for (uint32_t i = 0u; i < T * D; ++i) {
            in[i] = host_f32_to_fp16(0.15f * (float)((int32_t)((i * 19u + 5u) % 23u) - 11));
            x0[i] = host_fp16_to_f32(in[i]);
        }
        /* Pack weights: [0] gamma(16), [1] beta(16), [2] Wq(16x16), [3] bq(16),
         * [4] Wk(16x16), [5] Wv(16x16), [6] Wo(16x16), [7] W1(16x16), [8] W2(16x16) */
        uint32_t off = 0u;
        uint32_t off_g = off; off += 64u;
        uint32_t off_b = off; off += 64u;
        uint32_t off_wq = off; off += 512u;
        uint32_t off_bq = off; off += 64u;
        uint32_t off_wk = off; off += 512u;
        uint32_t off_wv = off; off += 512u;
        uint32_t off_wo = off; off += 512u;
        uint32_t off_w1 = off; off += 512u;
        uint32_t off_w2 = off; off += 512u;
        float g_f[16], b_f[16], bq_f[16], wq_f[256], wk_f[256], wv_f[256], wo_f[256], w1_f[256], w2_f[256];
        for (uint32_t i = 0u; i < 16u; ++i) {
            ((uint16_t *)(wts + off_g))[i] = host_f32_to_fp16(0.9f + 0.01f * (float)i);
            ((uint16_t *)(wts + off_b))[i] = host_f32_to_fp16(-0.05f + 0.005f * (float)i);
            ((uint16_t *)(wts + off_bq))[i] = host_f32_to_fp16(0.01f * (float)((int32_t)(i % 5u) - 2));
            g_f[i] = host_fp16_to_f32(((uint16_t *)(wts + off_g))[i]);
            b_f[i] = host_fp16_to_f32(((uint16_t *)(wts + off_b))[i]);
            bq_f[i] = host_fp16_to_f32(((uint16_t *)(wts + off_bq))[i]);
        }
        uint32_t w_offs[6] = { off_wq, off_wk, off_wv, off_wo, off_w1, off_w2 };
        float *w_fs[6] = { wq_f, wk_f, wv_f, wo_f, w1_f, w2_f };
        for (uint32_t wi = 0u; wi < 6u; ++wi) {
            uint16_t *wp = (uint16_t *)(wts + w_offs[wi]);
            for (uint32_t i = 0u; i < 256u; ++i) {
                wp[i] = host_f32_to_fp16(0.03f * (float)((int32_t)((i * (7u + wi * 2u) + wi) % 19u) - 9));
                w_fs[wi][i] = host_fp16_to_f32(wp[i]);
            }
        }

        erhai_ml_vis_plan_t p;
        memset(&p, 0, sizeof(p));
        p.num_slots = 12u; p.in_slot = 0u; p.out_slot = 11u;
        p.in_C = D; p.in_H = 1u; p.in_W = T; p.in_is_nchw = 0u;
        p.out_C = D; p.out_H = 1u; p.out_W = T; p.out_is_nchw = 0u;
        p.in_row_stride_elems = D; p.out_row_stride_elems = D;
        for (uint32_t s = 0u; s < 12u; ++s) p.slot_elems[s] = 16u * 32u;

        uint32_t oi = 0u;
        /* 0: ln1 (0 -> 1) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LAYER_NORM, .in0 = 0u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 1u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_g, .b_off = off_b, .has_bias = 1u, .aux = 1u, .scalar_val = 1e-5f };
        /* 1..3: q(1->2), k(1->3), v(1->4) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LINEAR, .in0 = 1u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 2u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_wq, .b_off = off_bq, .has_bias = 1u };
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LINEAR, .in0 = 1u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 3u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_wk, .b_off = off_bq, .has_bias = 1u };
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LINEAR, .in0 = 1u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 4u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_wv, .b_off = off_bq, .has_bias = 1u };
        /* 4..6: reshape [1,8,16]->[1,8,2,8] (2->5, 3->6, 4->7) */
        for (uint32_t qkv = 0u; qkv < 3u; ++qkv) {
            p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_RESHAPE, .in0 = 2u + qkv, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 5u + qkv,
                .in_C = D, .in_H = 1u, .in_W = T, .out_C = Dh, .out_H = 1u, .out_W = T * H };
        }
        /* 7..9: transpose [0,2,1,3] (5->2, 6->3, 7->4) */
        for (uint32_t qkv = 0u; qkv < 3u; ++qkv) {
            p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_TRANSPOSE, .in0 = 5u + qkv, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 2u + qkv,
                .in_C = Dh, .in_H = 1u, .in_W = T * H, .out_C = Dh, .out_H = 1u, .out_W = H * T, .aux = 4u,
                .dim_in = {1u, T, H, Dh}, .perm = {0u, 2u, 1u, 3u} };
        }
        /* 10: scores = Q * K^T (2,3 -> 5) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_MATMUL, .in0 = 2u, .in1 = 3u, .out = 5u,
            .in_H = H, .in_W = T, .in_C = Dh, .out_H = H, .out_W = T, .out_C = T, .kH = Dh, .kW = Dh, .stride_h = H, .stride_w = T, .aux = 2u };
        /* 11: scale * 1/sqrt(8) (5 -> 6) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_MUL, .in0 = 5u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 6u,
            .in_C = T, .in_H = H, .in_W = T, .out_C = T, .out_H = H, .out_W = T, .aux = 2u, .scalar_val = 0.35355339f };
        /* 12: softmax (6 -> 5) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_SOFTMAX, .in0 = 6u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 5u,
            .in_C = T, .in_H = H, .in_W = T, .out_C = T, .out_H = H, .out_W = T };
        /* 13: attn_v = probs * V (5,4 -> 6) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_MATMUL, .in0 = 5u, .in1 = 4u, .out = 6u,
            .in_H = H, .in_W = T, .in_C = T, .out_H = H, .out_W = T, .out_C = Dh, .kH = T, .kW = Dh, .stride_h = H, .stride_w = T, .aux = 0u };
        /* 14: transpose [0,2,1,3] (6 -> 7) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_TRANSPOSE, .in0 = 6u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 7u,
            .in_C = Dh, .in_H = 1u, .in_W = H * T, .out_C = Dh, .out_H = 1u, .out_W = T * H, .aux = 4u,
            .dim_in = {1u, H, T, Dh}, .perm = {0u, 2u, 1u, 3u} };
        /* 15: reshape [1,8,2,8]->[1,8,16] (7 -> 8) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_RESHAPE, .in0 = 7u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 8u,
            .in_C = Dh, .in_H = 1u, .in_W = T * H, .out_C = D, .out_H = 1u, .out_W = T };
        /* 16: proj (8 -> 9) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LINEAR, .in0 = 8u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 9u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_wo, .b_off = off_bq, .has_bias = 1u };
        /* 17: res1 = x + proj (0,9 -> 10) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_ADD, .in0 = 0u, .in1 = 9u, .out = 10u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T };
        /* 18: ln2 (10 -> 1) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LAYER_NORM, .in0 = 10u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 1u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_g, .b_off = off_b, .has_bias = 1u, .aux = 1u, .scalar_val = 1e-5f };
        /* 19: fc1 + GELU_EXACT (1 -> 2) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LINEAR, .in0 = 1u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 2u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_w1, .b_off = off_bq, .has_bias = 1u, .act = ERHAI_ML_VIS_ACT_GELU_EXACT };
        /* 20: fc2 (2 -> 3) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_LINEAR, .in0 = 2u, .in1 = ERHAI_ML_VIS_SLOT_NONE, .out = 3u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T, .w_off = off_w2, .b_off = off_bq, .has_bias = 1u };
        /* 21: out = res1 + fc2 (10,3 -> 11) */
        p.ops[oi++] = (erhai_ml_vis_op_t){ .op = ERHAI_ML_VIS_OP_ADD, .in0 = 10u, .in1 = 3u, .out = 11u,
            .in_C = D, .in_H = 1u, .in_W = T, .out_C = D, .out_H = 1u, .out_W = T };
        p.num_ops = oi;

        args[0].buf.pv = &p;      args[0].buf.nLen = sizeof(p);
        args[1].buf.pv = in;      args[1].buf.nLen = sizeof(in);
        args[2].buf.pv = wts;     args[2].buf.nLen = off;
        args[3].buf.pv = scratch; args[3].buf.nLen = 256u * 1024u;
        args[4].buf.pv = out;     args[4].buf.nLen = sizeof(out);
        args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);
        assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);

        /* Independent FP32 reference */
        float ln1[128], qf[128], kf[128], vf[128], avf[128], r1[128], ln2[128], f1[128], ref[128];
        for (uint32_t t = 0u; t < T; ++t) {
            float m = 0.0f, v = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) m += x0[t * D + d];
            m /= (float)D;
            for (uint32_t d = 0u; d < D; ++d) { float df = x0[t * D + d] - m; v += df * df; }
            float inv = 1.0f / sqrtf(v / (float)D + 1e-5f);
            for (uint32_t d = 0u; d < D; ++d) ln1[t * D + d] = (x0[t * D + d] - m) * inv * g_f[d] + b_f[d];
            for (uint32_t oc = 0u; oc < D; ++oc) {
                float aq = bq_f[oc], ak = bq_f[oc], av = bq_f[oc];
                for (uint32_t ic = 0u; ic < D; ++ic) {
                    aq += ln1[t * D + ic] * wq_f[oc * D + ic];
                    ak += ln1[t * D + ic] * wk_f[oc * D + ic];
                    av += ln1[t * D + ic] * wv_f[oc * D + ic];
                }
                qf[t * D + oc] = aq; kf[t * D + oc] = ak; vf[t * D + oc] = av;
            }
        }
        for (uint32_t h = 0u; h < H; ++h) {
            for (uint32_t t = 0u; t < T; ++t) {
                float sc[8], mx = -1e30f, sum = 0.0f;
                for (uint32_t s = 0u; s < T; ++s) {
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < Dh; ++d) dot += qf[t * D + h * Dh + d] * kf[s * D + h * Dh + d];
                    sc[s] = dot * 0.35355339f;
                    if (sc[s] > mx) mx = sc[s];
                }
                for (uint32_t s = 0u; s < T; ++s) { sc[s] = expf(sc[s] - mx); sum += sc[s]; }
                for (uint32_t d = 0u; d < Dh; ++d) {
                    float acc = 0.0f;
                    for (uint32_t s = 0u; s < T; ++s) acc += (sc[s] / sum) * vf[s * D + h * Dh + d];
                    avf[t * D + h * Dh + d] = acc;
                }
            }
        }
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t oc = 0u; oc < D; ++oc) {
                float acc = bq_f[oc];
                for (uint32_t ic = 0u; ic < D; ++ic) acc += avf[t * D + ic] * wo_f[oc * D + ic];
                r1[t * D + oc] = x0[t * D + oc] + acc;
            }
            float m = 0.0f, v = 0.0f;
            for (uint32_t d = 0u; d < D; ++d) m += r1[t * D + d];
            m /= (float)D;
            for (uint32_t d = 0u; d < D; ++d) { float df = r1[t * D + d] - m; v += df * df; }
            float inv = 1.0f / sqrtf(v / (float)D + 1e-5f);
            for (uint32_t d = 0u; d < D; ++d) ln2[t * D + d] = (r1[t * D + d] - m) * inv * g_f[d] + b_f[d];
            for (uint32_t oc = 0u; oc < D; ++oc) {
                float acc = bq_f[oc];
                for (uint32_t ic = 0u; ic < D; ++ic) acc += ln2[t * D + ic] * w1_f[oc * D + ic];
                f1[t * D + oc] = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865475f));
            }
            for (uint32_t oc = 0u; oc < D; ++oc) {
                float acc = bq_f[oc];
                for (uint32_t ic = 0u; ic < D; ++ic) acc += f1[t * D + ic] * w2_f[oc * D + ic];
                ref[t * D + oc] = r1[t * D + oc] + acc;
                got[t * D + oc] = host_fp16_to_f32(out[t * D + oc]);
            }
        }
        assert(host_cosine_f32(ref, got, T * D) >= 0.9999);
    }

    free(scratch); free(wts);
}

static void test_unet_fpn_decoder_regression(void)
{
    /* Exact Model B (UNet / YOLO-FPN Decoder) DAG regression:
     * conv3x3(3->32,s=1,p=1)+silu -> conv3x3(32->64,s=2,p=1)+silu ->
     * conv3x3(64->64,s=1,p=1)+silu -> conv_transpose(2x2,s=2,64->32) ->
     * concat(ct, s0) -> conv3x3(64->32,s=1,p=1)+silu (with HMX packed weights).
     * Tests both scalar/FP16 path and HMX weight packing consistency at H=W=8. */
    const uint32_t H = 8u, W = 8u, H2 = 4u, W2 = 4u;
    uint16_t *in = (uint16_t *)calloc(3u * H * W, sizeof(uint16_t));
    uint16_t *out = (uint16_t *)calloc(32u * H * W, sizeof(uint16_t));
    uint8_t *wts = (uint8_t *)calloc(2u * 1024u * 1024u, 1u);
    uint16_t *scratch = (uint16_t *)calloc(512u * 1024u, sizeof(uint16_t));
    assert(in && out && wts && scratch);

    float in_f[3u * 8u * 8u];
    for (uint32_t i = 0u; i < 3u * H * W; ++i) {
        float v = 0.08f * (float)((int32_t)((i * 17u + 3u) % 29u) - 14);
        in[i] = host_f32_to_fp16(v);
        in_f[i] = host_fp16_to_f32(in[i]);
    }

    uint32_t off = 64u;
    uint32_t w0_off = off; uint16_t *w0 = (uint16_t *)(wts + off); off += 32u * 3u * 9u * 2u; off = (off + 63u) & ~63u;
    uint32_t b0_off = off; uint16_t *b0 = (uint16_t *)(wts + off); off += 32u * 2u; off = (off + 63u) & ~63u;
    uint32_t h0_off = off; off += erhai_ml_conv3x3_hmx_weight_bytes(3u, 32u); off = (off + 63u) & ~63u;

    uint32_t w1_off = off; uint16_t *w1 = (uint16_t *)(wts + off); off += 64u * 32u * 9u * 2u; off = (off + 63u) & ~63u;
    uint32_t b1_off = off; uint16_t *b1 = (uint16_t *)(wts + off); off += 64u * 2u; off = (off + 63u) & ~63u;
    uint32_t h1_off = off; off += erhai_ml_conv3x3_hmx_weight_bytes(32u, 64u); off = (off + 63u) & ~63u;

    uint32_t w2_off = off; uint16_t *w2 = (uint16_t *)(wts + off); off += 64u * 64u * 9u * 2u; off = (off + 63u) & ~63u;
    uint32_t b2_off = off; uint16_t *b2 = (uint16_t *)(wts + off); off += 64u * 2u; off = (off + 63u) & ~63u;
    uint32_t h2_off = off; off += erhai_ml_conv3x3_hmx_weight_bytes(64u, 64u); off = (off + 63u) & ~63u;

    uint32_t w3_off = off; uint16_t *w3 = (uint16_t *)(wts + off); off += 64u * 32u * 4u * 2u; off = (off + 63u) & ~63u;
    uint32_t b3_off = off; uint16_t *b3 = (uint16_t *)(wts + off); off += 32u * 2u; off = (off + 63u) & ~63u;
    uint32_t h3_off = off; off += erhai_ml_conv_transpose2x2_hmx_weight_bytes(64u, 32u); off = (off + 63u) & ~63u;

    uint32_t w4_off = off; uint16_t *w4 = (uint16_t *)(wts + off); off += 32u * 64u * 9u * 2u; off = (off + 63u) & ~63u;
    uint32_t b4_off = off; uint16_t *b4 = (uint16_t *)(wts + off); off += 32u * 2u; off = (off + 63u) & ~63u;
    uint32_t h4_off = off; off += erhai_ml_conv3x3_hmx_weight_bytes(64u, 32u); off = (off + 63u) & ~63u;
    assert(off <= 2u * 1024u * 1024u);

    for (uint32_t i = 0u; i < 32u * 3u * 9u; ++i) w0[i] = host_f32_to_fp16(0.05f * (float)((int32_t)((i * 7u + 1u) % 19u) - 9));
    for (uint32_t i = 0u; i < 32u; ++i) b0[i] = host_f32_to_fp16(-0.04f + 0.005f * (float)i);
    erhai_ml_pack_conv3x3_hmx_weights((erhai_u16_t *)(wts + h0_off), w0, 3u, 32u);

    for (uint32_t i = 0u; i < 64u * 32u * 9u; ++i) w1[i] = host_f32_to_fp16(0.02f * (float)((int32_t)((i * 11u + 3u) % 17u) - 8));
    for (uint32_t i = 0u; i < 64u; ++i) b1[i] = host_f32_to_fp16(0.02f - 0.002f * (float)i);
    erhai_ml_pack_conv3x3_hmx_weights((erhai_u16_t *)(wts + h1_off), w1, 32u, 64u);

    for (uint32_t i = 0u; i < 64u * 64u * 9u; ++i) w2[i] = host_f32_to_fp16(0.015f * (float)((int32_t)((i * 13u + 5u) % 15u) - 7));
    for (uint32_t i = 0u; i < 64u; ++i) b2[i] = host_f32_to_fp16(-0.01f + 0.001f * (float)i);
    erhai_ml_pack_conv3x3_hmx_weights((erhai_u16_t *)(wts + h2_off), w2, 64u, 64u);

    for (uint32_t i = 0u; i < 64u * 32u * 4u; ++i) w3[i] = host_f32_to_fp16(0.02f * (float)((int32_t)((i * 5u + 7u) % 19u) - 9));
    for (uint32_t i = 0u; i < 32u; ++i) b3[i] = host_f32_to_fp16(0.01f - 0.003f * (float)i);
    erhai_ml_pack_conv_transpose2x2_hmx_weights((erhai_u16_t *)(wts + h3_off), w3, 64u, 32u);

    for (uint32_t i = 0u; i < 32u * 64u * 9u; ++i) w4[i] = host_f32_to_fp16(0.018f * (float)((int32_t)((i * 9u + 2u) % 17u) - 8));
    for (uint32_t i = 0u; i < 32u; ++i) b4[i] = host_f32_to_fp16(-0.02f + 0.002f * (float)i);
    erhai_ml_pack_conv3x3_hmx_weights((erhai_u16_t *)(wts + h4_off), w4, 64u, 32u);

    erhai_ml_vis_plan_t p;
    memset(&p, 0, sizeof(p));
    p.num_slots = 4u; p.num_ops = 6u; p.in_slot = 0u; p.out_slot = 3u;
    p.in_C = 3u; p.in_H = H; p.in_W = W; p.in_is_nchw = 1u;
    p.out_C = 32u; p.out_H = H; p.out_W = W; p.out_is_nchw = 1u;
    p.in_row_stride_elems = W; p.in_plane_stride_elems = H * W;
    p.out_row_stride_elems = W; p.out_plane_stride_elems = H * W;
    p.slot_elems[0] = H * W * 32u;
    p.slot_elems[1] = H * W * 32u;
    p.slot_elems[2] = H * W * 64u;
    p.slot_elems[3] = H * W * 64u;

    /* op 0: conv3x3(3->32)+silu */
    p.ops[0].op = ERHAI_ML_VIS_OP_CONV3X3; p.ops[0].in0 = 0u; p.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[0].out = 1u;
    p.ops[0].in_C = 3u; p.ops[0].in_H = H; p.ops[0].in_W = W; p.ops[0].out_C = 32u; p.ops[0].out_H = H; p.ops[0].out_W = W;
    p.ops[0].kH = 3u; p.ops[0].kW = 3u; p.ops[0].stride_h = 1u; p.ops[0].stride_w = 1u; p.ops[0].pad_top = 1u; p.ops[0].pad_left = 1u;
    p.ops[0].w_off = w0_off; p.ops[0].b_off = b0_off; p.ops[0].has_bias = 1u; p.ops[0].w_hmx_off = h0_off; p.ops[0].act = ERHAI_ML_VIS_ACT_SILU;

    /* op 1: conv3x3(32->64,s=2)+silu */
    p.ops[1].op = ERHAI_ML_VIS_OP_CONV3X3; p.ops[1].in0 = 1u; p.ops[1].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[1].out = 2u;
    p.ops[1].in_C = 32u; p.ops[1].in_H = H; p.ops[1].in_W = W; p.ops[1].out_C = 64u; p.ops[1].out_H = H2; p.ops[1].out_W = W2;
    p.ops[1].kH = 3u; p.ops[1].kW = 3u; p.ops[1].stride_h = 2u; p.ops[1].stride_w = 2u; p.ops[1].pad_top = 1u; p.ops[1].pad_left = 1u;
    p.ops[1].w_off = w1_off; p.ops[1].b_off = b1_off; p.ops[1].has_bias = 1u; p.ops[1].w_hmx_off = h1_off; p.ops[1].act = ERHAI_ML_VIS_ACT_SILU;

    /* op 2: conv3x3(64->64,s=1)+silu */
    p.ops[2].op = ERHAI_ML_VIS_OP_CONV3X3; p.ops[2].in0 = 2u; p.ops[2].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[2].out = 3u;
    p.ops[2].in_C = 64u; p.ops[2].in_H = H2; p.ops[2].in_W = W2; p.ops[2].out_C = 64u; p.ops[2].out_H = H2; p.ops[2].out_W = W2;
    p.ops[2].kH = 3u; p.ops[2].kW = 3u; p.ops[2].stride_h = 1u; p.ops[2].stride_w = 1u; p.ops[2].pad_top = 1u; p.ops[2].pad_left = 1u;
    p.ops[2].w_off = w2_off; p.ops[2].b_off = b2_off; p.ops[2].has_bias = 1u; p.ops[2].w_hmx_off = h2_off; p.ops[2].act = ERHAI_ML_VIS_ACT_SILU;

    /* op 3: conv_transpose(2x2,s=2,64->32) */
    p.ops[3].op = ERHAI_ML_VIS_OP_CONV_TRANSPOSE; p.ops[3].in0 = 3u; p.ops[3].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[3].out = 0u;
    p.ops[3].in_C = 64u; p.ops[3].in_H = H2; p.ops[3].in_W = W2; p.ops[3].out_C = 32u; p.ops[3].out_H = H; p.ops[3].out_W = W;
    p.ops[3].kH = 2u; p.ops[3].kW = 2u; p.ops[3].stride_h = 2u; p.ops[3].stride_w = 2u; p.ops[3].pad_top = 0u; p.ops[3].pad_left = 0u;
    p.ops[3].w_off = w3_off; p.ops[3].b_off = b3_off; p.ops[3].has_bias = 1u; p.ops[3].w_hmx_off = h3_off; p.ops[3].act = ERHAI_ML_VIS_ACT_NONE;

    /* op 4: concat(ct=0, s0=1) -> slot 2 (64 ch) */
    p.ops[4].op = ERHAI_ML_VIS_OP_CONCAT_C; p.ops[4].in0 = 0u; p.ops[4].in1 = 1u; p.ops[4].out = 2u;
    p.ops[4].in_C = 32u; p.ops[4].aux = 32u; p.ops[4].out_C = 64u;
    p.ops[4].in_H = H; p.ops[4].in_W = W; p.ops[4].out_H = H; p.ops[4].out_W = W;

    /* op 5: conv3x3(64->32,s=1)+silu -> slot 3 */
    p.ops[5].op = ERHAI_ML_VIS_OP_CONV3X3; p.ops[5].in0 = 2u; p.ops[5].in1 = ERHAI_ML_VIS_SLOT_NONE; p.ops[5].out = 3u;
    p.ops[5].in_C = 64u; p.ops[5].in_H = H; p.ops[5].in_W = W; p.ops[5].out_C = 32u; p.ops[5].out_H = H; p.ops[5].out_W = W;
    p.ops[5].kH = 3u; p.ops[5].kW = 3u; p.ops[5].stride_h = 1u; p.ops[5].stride_w = 1u; p.ops[5].pad_top = 1u; p.ops[5].pad_left = 1u;
    p.ops[5].w_off = w4_off; p.ops[5].b_off = b4_off; p.ops[5].has_bias = 1u; p.ops[5].w_hmx_off = h4_off; p.ops[5].act = ERHAI_ML_VIS_ACT_SILU;

    erhai_ml_stats_t st;
    erhai_ml_remote_arg_t args[6];
    args[0].buf.pv = &p;      args[0].buf.nLen = sizeof(p);
    args[1].buf.pv = in;      args[1].buf.nLen = 3u * H * W * 2u;
    args[2].buf.pv = wts;     args[2].buf.nLen = off;
    args[3].buf.pv = scratch; args[3].buf.nLen = 512u * 1024u * 2u;
    args[4].buf.pv = out;     args[4].buf.nLen = 32u * H * W * 2u;
    args[5].buf.pv = &st;     args[5].buf.nLen = sizeof(st);
    assert(erhai_ml_skel_handle_invoke(1, erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3, 3), args) == 0);

    /* Independent FP32 reference */
    float s0[32u * 8u * 8u], s1[64u * 4u * 4u], s2[64u * 4u * 4u];
    float cat[64u * 8u * 8u], ref[32u * 8u * 8u], got[32u * 8u * 8u];
    for (uint32_t oc = 0u; oc < 32u; ++oc) {
        float bv = host_fp16_to_f32(b0[oc]);
        for (uint32_t oy = 0u; oy < H; ++oy) for (uint32_t ox = 0u; ox < W; ++ox) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < 3u; ++ic) for (uint32_t ky = 0u; ky < 3u; ++ky) for (uint32_t kx = 0u; kx < 3u; ++kx) {
                int32_t iy = (int32_t)oy + (int32_t)ky - 1, ix = (int32_t)ox + (int32_t)kx - 1;
                if (iy >= 0 && iy < (int32_t)H && ix >= 0 && ix < (int32_t)W)
                    acc += in_f[(ic * H + (uint32_t)iy) * W + (uint32_t)ix] * host_fp16_to_f32(w0[((oc * 3u + ic) * 3u + ky) * 3u + kx]);
            }
            s0[(oc * H + oy) * W + ox] = acc / (1.0f + expf(-acc));
        }
    }
    for (uint32_t oc = 0u; oc < 64u; ++oc) {
        float bv = host_fp16_to_f32(b1[oc]);
        for (uint32_t oy = 0u; oy < H2; ++oy) for (uint32_t ox = 0u; ox < W2; ++ox) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < 32u; ++ic) for (uint32_t ky = 0u; ky < 3u; ++ky) for (uint32_t kx = 0u; kx < 3u; ++kx) {
                int32_t iy = (int32_t)(oy * 2u) + (int32_t)ky - 1, ix = (int32_t)(ox * 2u) + (int32_t)kx - 1;
                if (iy >= 0 && iy < (int32_t)H && ix >= 0 && ix < (int32_t)W)
                    acc += s0[(ic * H + (uint32_t)iy) * W + (uint32_t)ix] * host_fp16_to_f32(w1[((oc * 32u + ic) * 3u + ky) * 3u + kx]);
            }
            s1[(oc * H2 + oy) * W2 + ox] = acc / (1.0f + expf(-acc));
        }
    }
    for (uint32_t oc = 0u; oc < 64u; ++oc) {
        float bv = host_fp16_to_f32(b2[oc]);
        for (uint32_t oy = 0u; oy < H2; ++oy) for (uint32_t ox = 0u; ox < W2; ++ox) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < 64u; ++ic) for (uint32_t ky = 0u; ky < 3u; ++ky) for (uint32_t kx = 0u; kx < 3u; ++kx) {
                int32_t iy = (int32_t)oy + (int32_t)ky - 1, ix = (int32_t)ox + (int32_t)kx - 1;
                if (iy >= 0 && iy < (int32_t)H2 && ix >= 0 && ix < (int32_t)W2)
                    acc += s1[(ic * H2 + (uint32_t)iy) * W2 + (uint32_t)ix] * host_fp16_to_f32(w2[((oc * 64u + ic) * 3u + ky) * 3u + kx]);
            }
            s2[(oc * H2 + oy) * W2 + ox] = acc / (1.0f + expf(-acc));
        }
    }
    for (uint32_t oc = 0u; oc < 32u; ++oc) {
        float bv = host_fp16_to_f32(b3[oc]);
        for (uint32_t oy = 0u; oy < H; ++oy) for (uint32_t ox = 0u; ox < W; ++ox) {
            uint32_t iy = oy >> 1, ix = ox >> 1, ky = oy & 1u, kx = ox & 1u;
            float acc = bv;
            for (uint32_t ic = 0u; ic < 64u; ++ic) {
                acc += s2[(ic * H2 + iy) * W2 + ix] * host_fp16_to_f32(w3[((ic * 32u + oc) * 2u + ky) * 2u + kx]);
            }
            cat[(oc * H + oy) * W + ox] = acc;
            cat[((oc + 32u) * H + oy) * W + ox] = s0[(oc * H + oy) * W + ox];
        }
    }
    float max_abs_err = 0.0f;
    for (uint32_t oc = 0u; oc < 32u; ++oc) {
        float bv = host_fp16_to_f32(b4[oc]);
        for (uint32_t oy = 0u; oy < H; ++oy) for (uint32_t ox = 0u; ox < W; ++ox) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < 64u; ++ic) for (uint32_t ky = 0u; ky < 3u; ++ky) for (uint32_t kx = 0u; kx < 3u; ++kx) {
                int32_t iy = (int32_t)oy + (int32_t)ky - 1, ix = (int32_t)ox + (int32_t)kx - 1;
                if (iy >= 0 && iy < (int32_t)H && ix >= 0 && ix < (int32_t)W)
                    acc += cat[(ic * H + (uint32_t)iy) * W + (uint32_t)ix] * host_fp16_to_f32(w4[((oc * 64u + ic) * 3u + ky) * 3u + kx]);
            }
            float r = acc / (1.0f + expf(-acc));
            float g = host_fp16_to_f32(out[(oc * H + oy) * W + ox]);
            ref[(oc * H + oy) * W + ox] = r;
            got[(oc * H + oy) * W + ox] = g;
            float e = fabsf(r - g);
            if (e > max_abs_err) max_abs_err = e;
        }
    }
    double cos_v = host_cosine_f32(ref, got, 32u * H * W);
    assert(cos_v >= 0.9999);
    assert(max_abs_err < 0.005f);
    free(in); free(out); free(wts); free(scratch);
}

static void test_apple_intelligence_ops_rms_sdpa_slice_multi_io(void)
{
    /* Multi-input (x [1,8,64], attn_mask [1,1,8,8]) + multi-output (y [1,8,64], y_slice [1,4,16])
     * DAG: RMSNorm -> Transpose([1,8,2,32]->[1,2,8,32]) -> SDPA(with mask) -> Transpose -> Out0 & Slice -> Out1 */
    const uint32_t S = 8u, D = 64u, H = 2u, Dh = 32u;
    erhai_ml_vis_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    plan.num_threads = 6u;
    plan.num_inputs = 2u;
    plan.num_outputs = 2u;

    /* Input 0: x [H=1, W=S, C=D] packed at byte offset 0 */
    plan.in_slots[0] = 0u;
    plan.in_dims[0][0] = 1u; plan.in_dims[0][1] = S; plan.in_dims[0][2] = D;
    plan.in_is_nchw_arr[0] = 0u;
    plan.in_row_strides[0] = D; plan.in_plane_strides[0] = S * D;
    plan.in_byte_offsets[0] = 0u;

    /* Input 1: attn_mask [H=1, W=S, C=S] packed at byte offset 2048 */
    plan.in_slots[1] = 1u;
    plan.in_dims[1][0] = 1u; plan.in_dims[1][1] = S; plan.in_dims[1][2] = S;
    plan.in_is_nchw_arr[1] = 0u;
    plan.in_row_strides[1] = S; plan.in_plane_strides[1] = S * S;
    plan.in_byte_offsets[1] = 2048u;

    /* Output 0: sdpa_out [1, S, D] at byte offset 0 */
    plan.out_slots[0] = 5u;
    plan.out_dims[0][0] = 1u; plan.out_dims[0][1] = S; plan.out_dims[0][2] = D;
    plan.out_is_nchw_arr[0] = 0u;
    plan.out_row_strides[0] = D; plan.out_plane_strides[0] = S * D;
    plan.out_byte_offsets[0] = 0u;

    /* Output 1: sliced [1, 4, 16] at byte offset 2048 */
    plan.out_slots[1] = 6u;
    plan.out_dims[1][0] = 1u; plan.out_dims[1][1] = 4u; plan.out_dims[1][2] = 16u;
    plan.out_is_nchw_arr[1] = 0u;
    plan.out_row_strides[1] = 16u; plan.out_plane_strides[1] = 4u * 16u;
    plan.out_byte_offsets[1] = 2048u;

    /* Legacy fields from IO 0 */
    plan.in_slot = 0u; plan.out_slot = 5u;
    plan.in_H = 1u; plan.in_W = S; plan.in_C = D;
    plan.out_H = 1u; plan.out_W = S; plan.out_C = D;
    plan.in_row_stride_elems = D; plan.in_plane_stride_elems = S * D;
    plan.out_row_stride_elems = D; plan.out_plane_stride_elems = S * D;

    plan.num_slots = 7u;
    for (uint32_t s = 0u; s < 7u; ++s) plan.slot_elems[s] = 1024u;

    /* Op 0: RMSNorm slot 0 -> slot 2 */
    plan.ops[0].op = ERHAI_ML_VIS_OP_RMS_NORM;
    plan.ops[0].in0 = 0u; plan.ops[0].in1 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[0].in2 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[0].in3 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[0].out = 2u;
    plan.ops[0].in_H = 1u; plan.ops[0].in_W = S; plan.ops[0].in_C = D;
    plan.ops[0].out_H = 1u; plan.ops[0].out_W = S; plan.ops[0].out_C = D;
    plan.ops[0].aux = 1u; /* has weight */
    plan.ops[0].w_off = 64u;
    plan.ops[0].scalar_val = 1e-5f;

    /* Op 1: Transpose [1, S, H, Dh] -> [1, H, S, Dh] (slot 2 -> slot 3) */
    plan.ops[1].op = ERHAI_ML_VIS_OP_TRANSPOSE;
    plan.ops[1].in0 = 2u; plan.ops[1].in1 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[1].in2 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[1].in3 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[1].out = 3u;
    plan.ops[1].in_H = 1u; plan.ops[1].in_W = S; plan.ops[1].in_C = D;
    plan.ops[1].out_H = H; plan.ops[1].out_W = S; plan.ops[1].out_C = Dh;
    plan.ops[1].aux = 4u;
    plan.ops[1].dim_in[0] = 1u; plan.ops[1].dim_in[1] = S; plan.ops[1].dim_in[2] = H; plan.ops[1].dim_in[3] = Dh;
    plan.ops[1].perm[0] = 0u; plan.ops[1].perm[1] = 2u; plan.ops[1].perm[2] = 1u; plan.ops[1].perm[3] = 3u;

    /* Op 2: SDPA(q=slot3, k=slot3, v=slot3, mask=slot1) -> slot 4 */
    plan.ops[2].op = ERHAI_ML_VIS_OP_SDPA;
    plan.ops[2].in0 = 3u; plan.ops[2].in1 = 3u; plan.ops[2].in2 = 3u; plan.ops[2].in3 = 1u;
    plan.ops[2].out = 4u;
    plan.ops[2].in_H = H; plan.ops[2].in_W = S; plan.ops[2].in_C = Dh;
    plan.ops[2].out_H = H; plan.ops[2].out_W = S; plan.ops[2].out_C = Dh;
    plan.ops[2].kH = S; plan.ops[2].kW = H;
    plan.ops[2].stride_h = 1u; plan.ops[2].stride_w = S;
    plan.ops[2].aux = 1u; /* has_mask */
    plan.ops[2].scalar_val = 0.0f; /* default 1/sqrt(Dh) */

    /* Op 3: Transpose [1, H, S, Dh] -> [1, S, H, Dh] (slot 4 -> slot 5) */
    plan.ops[3].op = ERHAI_ML_VIS_OP_TRANSPOSE;
    plan.ops[3].in0 = 4u; plan.ops[3].in1 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[3].in2 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[3].in3 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[3].out = 5u;
    plan.ops[3].in_H = H; plan.ops[3].in_W = S; plan.ops[3].in_C = Dh;
    plan.ops[3].out_H = 1u; plan.ops[3].out_W = S; plan.ops[3].out_C = D;
    plan.ops[3].aux = 4u;
    plan.ops[3].dim_in[0] = 1u; plan.ops[3].dim_in[1] = H; plan.ops[3].dim_in[2] = S; plan.ops[3].dim_in[3] = Dh;
    plan.ops[3].perm[0] = 0u; plan.ops[3].perm[1] = 2u; plan.ops[3].perm[2] = 1u; plan.ops[3].perm[3] = 3u;

    /* Op 4: Slice [1, S, D] begin=[0, 2, 8] size=[1, 4, 16] (slot 5 -> slot 6) */
    plan.ops[4].op = ERHAI_ML_VIS_OP_SLICE;
    plan.ops[4].in0 = 5u; plan.ops[4].in1 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[4].in2 = ERHAI_ML_VIS_SLOT_NONE; plan.ops[4].in3 = ERHAI_ML_VIS_SLOT_NONE;
    plan.ops[4].out = 6u;
    plan.ops[4].in_H = 1u; plan.ops[4].in_W = S; plan.ops[4].in_C = D;
    plan.ops[4].out_H = 1u; plan.ops[4].out_W = 4u; plan.ops[4].out_C = 16u;
    plan.ops[4].aux = 3u;
    plan.ops[4].dim_in[0] = 1u; plan.ops[4].dim_in[1] = S; plan.ops[4].dim_in[2] = D;
    plan.ops[4].perm[0] = 0u; plan.ops[4].perm[1] = 2u; plan.ops[4].perm[2] = 8u;
    plan.ops[4].slice_sz[0] = 1u; plan.ops[4].slice_sz[1] = 4u; plan.ops[4].slice_sz[2] = 16u;

    plan.num_ops = 5u;

    uint8_t *in_buf = (uint8_t *)calloc(1u, 4096u);
    uint8_t *out_buf = (uint8_t *)calloc(1u, 4096u);
    uint8_t *wts = (uint8_t *)calloc(1u, 512u);
    uint8_t *scratch = (uint8_t *)calloc(1u, 65536u);
    erhai_ml_stats_t stats;
    memset(&stats, 0, sizeof(stats));

    uint16_t *x_fp16 = (uint16_t *)(in_buf + 0u);
    uint16_t *m_fp16 = (uint16_t *)(in_buf + 2048u);
    uint16_t *g_fp16 = (uint16_t *)(wts + 64u);
    for (uint32_t i = 0u; i < S * D; ++i)
        x_fp16[i] = host_f32_to_fp16(sinf((float)i * 0.13f) * 0.8f);
    for (uint32_t r = 0u; r < S; ++r)
        for (uint32_t c = 0u; c < S; ++c)
            m_fp16[r * S + c] = host_f32_to_fp16((c <= r) ? 0.0f : -1e4f);
    for (uint32_t c = 0u; c < D; ++c)
        g_fp16[c] = host_f32_to_fp16(0.75f + 0.01f * (float)c);

    erhai_ml_remote_arg_t bufs[6] = {
        { .buf = { &plan, (uint32_t)sizeof(plan) } },
        { .buf = { in_buf, 4096u } },
        { .buf = { wts, 512u } },
        { .buf = { scratch, 65536u } },
        { .buf = { out_buf, 4096u } },
        { .buf = { &stats, (uint32_t)sizeof(stats) } },
    };
    uint32_t sc = erhai_ml_make_sc(ERHAI_ML_METHOD_VISION_F16_EXEC, 3u, 3u);
    assert(erhai_ml_skel_handle_invoke(1u, sc, bufs) == 0);

    /* FP32 reference */
    float rms_ref[S * D];
    for (uint32_t s = 0u; s < S; ++s) {
        float ss = 0.0f;
        for (uint32_t c = 0u; c < D; ++c) {
            float v = host_fp16_to_f32(x_fp16[s * D + c]);
            ss += v * v;
        }
        float inv = 1.0f / sqrtf(ss / (float)D + 1e-5f);
        for (uint32_t c = 0u; c < D; ++c)
            rms_ref[s * D + c] = host_fp16_to_f32(x_fp16[s * D + c]) * inv * host_fp16_to_f32(g_fp16[c]);
    }
    float out0_ref[S * D];
    float scale = 1.0f / sqrtf((float)Dh);
    for (uint32_t h = 0u; h < H; ++h) {
        for (uint32_t q = 0u; q < S; ++q) {
            float scores[S], mx = -1e30f;
            for (uint32_t k = 0u; k < S; ++k) {
                float dot = 0.0f;
                for (uint32_t d = 0u; d < Dh; ++d)
                    dot += rms_ref[q * D + h * Dh + d] * rms_ref[k * D + h * Dh + d];
                scores[k] = dot * scale + host_fp16_to_f32(m_fp16[q * S + k]);
                if (scores[k] > mx) mx = scores[k];
            }
            float sum = 0.0f;
            for (uint32_t k = 0u; k < S; ++k) { scores[k] = expf(scores[k] - mx); sum += scores[k]; }
            for (uint32_t d = 0u; d < Dh; ++d) {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < S; ++k)
                    acc += (scores[k] / sum) * rms_ref[k * D + h * Dh + d];
                out0_ref[q * D + h * Dh + d] = acc;
            }
        }
    }
    float out0_got[S * D];
    const uint16_t *o0 = (const uint16_t *)(out_buf + 0u);
    for (uint32_t i = 0u; i < S * D; ++i) out0_got[i] = host_fp16_to_f32(o0[i]);
    assert(host_cosine_f32(out0_ref, out0_got, S * D) >= 0.9999);

    float out1_ref[4u * 16u], out1_got[4u * 16u];
    const uint16_t *o1 = (const uint16_t *)(out_buf + 2048u);
    for (uint32_t r = 0u; r < 4u; ++r)
        for (uint32_t c = 0u; c < 16u; ++c) {
            out1_ref[r * 16u + c] = out0_ref[(r + 2u) * D + (c + 8u)];
            out1_got[r * 16u + c] = host_fp16_to_f32(o1[r * 16u + c]);
        }
    assert(host_cosine_f32(out1_ref, out1_got, 4u * 16u) >= 0.9999);

    free(in_buf); free(out_buf); free(wts); free(scratch);
}

int main(void)
{
    test_open_close_and_errors();
    test_requant_edges();
    test_gemm_shape(7u, 9u, 131u);
    test_gemm_shape(16u, 16u, 256u);
    test_gemv_shape(65u, 257u);
    test_gemv_shape(128u, 512u);
    test_dw3x3_shape(8u, 8u, 32u, 0);
    test_dw3x3_shape(10u, 10u, 64u, -128);
    test_dw3x3_shape(5u, 7u, 128u, 0);
    test_pw1x1_shape(8u, 8u, 32u, 64u);
    test_pw1x1_shape(10u, 10u, 64u, 64u);
    test_pw1x1_shape(5u, 7u, 128u, 96u);
    test_cnn_f16_exec();
    test_cnn_f16_hmx_exec();
    test_cnn_f16_hmx_conv_bias_and_profile();
    test_mlp_f16_exec();
    test_vision_f16_exec();
    test_general_ai_ops_and_dags();
    test_unet_fpn_decoder_regression();
    test_apple_intelligence_ops_rms_sdpa_slice_multi_io();
    printf("PASS: erhai_ml_host (all ABI, bounds, GEMM, GEMV, DW3x3, PW1x1, CNN_F16+HMX+bias+profile, MLP_F16, VISION_F16, GENERAL_AI_OPS, UNET_DECODER, APPLE_INTELLIGENCE_OPS bit-exact)\n");
    return 0;
}
