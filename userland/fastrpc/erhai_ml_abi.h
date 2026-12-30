/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#pragma once
/*
 * Clean-room SM8750 Hexagon v79 + HVX 128B ML/vision operator ABI shared
 * between Hexagon freestanding skel (erhai_ml_skel.c), macOS arm64e host
 * benchmark (erhai-npu-bench.c), and host ASan/UBSan tests.
 */

#ifdef __hexagon__
typedef __UINT8_TYPE__   erhai_u8_t;
typedef __INT8_TYPE__    erhai_i8_t;
typedef __UINT16_TYPE__  erhai_u16_t;
typedef __INT16_TYPE__   erhai_i16_t;
typedef __UINT32_TYPE__  erhai_u32_t;
typedef __INT32_TYPE__   erhai_i32_t;
typedef __UINT64_TYPE__  erhai_u64_t;
typedef __INT64_TYPE__   erhai_i64_t;
typedef __UINTPTR_TYPE__ erhai_uptr_t;
#else
#include <stdint.h>
typedef uint8_t   erhai_u8_t;
typedef int8_t    erhai_i8_t;
typedef uint16_t  erhai_u16_t;
typedef int16_t   erhai_i16_t;
typedef uint32_t  erhai_u32_t;
typedef int32_t   erhai_i32_t;
typedef uint64_t  erhai_u64_t;
typedef int64_t   erhai_i64_t;
typedef uintptr_t erhai_uptr_t;
#endif

#define ERHAI_ML_ABI_VERSION 1u

#define ERHAI_ML_SKEL_URI "file:///liberhai_ml_skel.so?erhai_ml_skel_handle_invoke&_modver=1.0"

/* FastRPC method numbers (0/1 reserved for remote_handle64 open/close). */
enum {
    ERHAI_ML_METHOD_OPEN                 = 0u,
    ERHAI_ML_METHOD_CLOSE                = 1u,
    ERHAI_ML_METHOD_CAP_PROBE            = 2u, /* out[0]=erhai_ml_cap_probe_t */
    ERHAI_ML_METHOD_GEMM_I8_I32          = 3u, /* in: params, A[M,K], B_T[N,K]; out: C[M,N], stats */
    ERHAI_ML_METHOD_GEMV_I8_I32          = 4u, /* in: params, x[K], W[N,K]; out: y[N], stats */
    ERHAI_ML_METHOD_CONV2D_DW3X3_I8      = 5u, /* in: params, in[H,W,C], w[9,C], bias[C]; out: out[H,W,C], stats */
    ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6 = 6u, /* in: params, in[H,W,Cin], w[Cout,Cin], bias[Cout]; out: out[H,W,Cout], stats */
};

/* Execution control flags. */
#define ERHAI_ML_FLAG_DISABLE_HVX (1u << 0)

/* Max HVX worker threads supported per invoke (SM8750 CDSP has 4 HVX contexts). */
#define ERHAI_ML_MAX_THREADS 4u

typedef struct {
    void *pv;
    erhai_u32_t nLen;
} erhai_ml_remote_buf_t;

typedef union {
    erhai_ml_remote_buf_t buf;
    erhai_u32_t h;
} erhai_ml_remote_arg_t;

typedef struct {
    erhai_u32_t abi_version;
    erhai_u32_t hvx_lock_ok;
    erhai_u32_t qurt_thread_ok;
    erhai_u32_t vtcm_avail_bytes;
    erhai_u32_t vtcm_probe_rc;
    erhai_u32_t hw_ticks_ok;
    erhai_u64_t upcycle_delta;
    erhai_u64_t hw_ticks_delta;
} erhai_ml_cap_probe_t;

typedef struct {
    erhai_u32_t M;
    erhai_u32_t N;
    erhai_u32_t K;
    erhai_u32_t num_threads;
    erhai_u32_t flags;
    erhai_u32_t reserved;
} erhai_ml_gemm_params_t;

typedef struct {
    erhai_u32_t H;
    erhai_u32_t W;
    erhai_u32_t C;
    erhai_u32_t shift;
    erhai_i32_t mult;
    erhai_i32_t out_min;
    erhai_i32_t out_max;
    erhai_u32_t num_threads;
    erhai_u32_t flags;
    erhai_u32_t reserved;
} erhai_ml_conv_dw3x3_params_t;

typedef struct {
    erhai_u32_t H;
    erhai_u32_t W;
    erhai_u32_t Cin;
    erhai_u32_t Cout;
    erhai_u32_t shift;
    erhai_i32_t mult;
    erhai_i32_t out_min;
    erhai_i32_t out_max;
    erhai_u32_t num_threads;
    erhai_u32_t flags;
} erhai_ml_conv_pw1x1_params_t;

typedef struct {
    erhai_u64_t dsp_cycles;
    erhai_u64_t dsp_hw_ticks;
    erhai_u32_t used_hvx;
    erhai_u32_t threads_used;
    erhai_u32_t reserved0;
    erhai_u32_t reserved1;
} erhai_ml_stats_t;

static inline erhai_i8_t erhai_ml_requant_i32_to_i8(erhai_i32_t acc, erhai_i32_t mult,
                                                    erhai_u32_t shift,
                                                    erhai_i32_t out_min, erhai_i32_t out_max)
{
    erhai_i64_t prod = (erhai_i64_t)acc * (erhai_i64_t)mult;
    if (shift > 0u && shift < 63u) {
        erhai_i64_t round = (erhai_i64_t)1 << (shift - 1u);
        prod = (prod + round) >> shift;
    }
    if (prod < (erhai_i64_t)out_min) prod = (erhai_i64_t)out_min;
    if (prod > (erhai_i64_t)out_max) prod = (erhai_i64_t)out_max;
    return (erhai_i8_t)prod;
}

static inline erhai_u32_t erhai_ml_make_sc(erhai_u32_t method, erhai_u32_t inbufs, erhai_u32_t outbufs)
{
    return ((method & 0xffu) << 24) | ((inbufs & 0xffu) << 16) | ((outbufs & 0xffu) << 8);
}
