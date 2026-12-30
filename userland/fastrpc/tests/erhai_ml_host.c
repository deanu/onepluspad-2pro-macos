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
    printf("PASS: erhai_ml_host (all ABI, bounds, GEMM, GEMV, DW3x3, PW1x1 bit-exact)\n");
    return 0;
}
