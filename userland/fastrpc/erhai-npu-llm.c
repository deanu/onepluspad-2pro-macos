/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * erhai-npu-llm: SM8750 Hexagon v79 + HVX 128B 1B-3B Quantized Transformer LLM
 * inference & CPU (ARM64 NEON) vs CDSP benchmark CLI (N2-3).
 */
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#include "cdsprpc.h"
#include "erhai_llm_abi.h"
#include "erhai_llm_ref.h"
#include "erhai_gguf.h"

#ifndef ERHAI_LLM_MOCK_BUILD
#define ERHAI_LLM_MOCK_BUILD 0
#endif

#if ERHAI_LLM_MOCK_BUILD
extern int erhai_llm_skel_handle_invoke(uint64_t handle, uint32_t sc, void *pra);
#endif

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static double peak_rss_mib(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) != 0) return 0.0;
#ifdef __APPLE__
    return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
    return (double)ru.ru_maxrss / 1024.0;
#endif
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : (da > db) ? 1 : 0;
}

static int erhai_acc_ok(erhai_llm_accuracy_t a, double min_cos) {
    return a.nonfinite_count == 0u &&
           isfinite(a.cosine_sim) && isfinite(a.rmse) && isfinite(a.max_abs_err) &&
           a.cosine_sim >= min_cos;
}

static double pct_sorted(const double *vals, int n, double p) {
    if (n <= 0) return 0.0;
    int idx = (int)((p / 100.0) * (double)(n - 1) + 0.5);
    if (idx < 0) idx = 0;
    if (idx >= n) idx = n - 1;
    return vals[idx];
}

static void *alloc_page_aligned(size_t bytes) {
    size_t aligned = (bytes + 4095u) & ~(size_t)4095u;
    if (aligned == 0) aligned = 4096u;
    void *p = NULL;
    if (posix_memalign(&p, 4096u, aligned) != 0) return NULL;
    memset(p, 0, aligned);
    return p;
}

static uint32_t make_sc(uint32_t method, uint32_t in_n, uint32_t out_n) {
    return (method << 24) | (in_n << 16) | (out_n << 8);
}

/* ---- Session wrapper (supports both live IOKit CDSP and --mock) ---- */
typedef struct {
    int mock;
    cdsprpc_session_t sess;
    cdsprpc_listener_t *listener;
    uint32_t skel_handle;
    uint64_t mock_handle;
    uint32_t shell_map_id;
    void    *shell_buf;
} llm_rpc_t;

typedef struct {
    void    *buf;
    size_t   len;
    uint32_t map_id;
    int      mapped;
} dma_buf_t;

static int dma_buf_alloc(llm_rpc_t *r, dma_buf_t *d, size_t len, uint32_t flags) {
    memset(d, 0, sizeof(*d));
    d->buf = alloc_page_aligned(len);
    if (!d->buf) return -1;
    d->len = len;
    if (!r->mock) {
        struct Sm8750FastRpcMemMapOut mo;
        int rc = cdsprpc_mem_map(&r->sess, (uint64_t)(uintptr_t)d->buf,
                                 (len + 4095u) & ~(size_t)4095u, flags, &mo);
        if (rc != 0) {
            fprintf(stderr, "cdsprpc_mem_map(%zu B) failed rc=%d\n", len, rc);
            free(d->buf);
            d->buf = NULL;
            return rc;
        }
        d->map_id = mo.mapId;
        d->mapped = 1;
    }
    return 0;
}

static void dma_buf_free(llm_rpc_t *r, dma_buf_t *d) {
    if (!d) return;
    if (d->mapped && !r->mock) {
        cdsprpc_mem_unmap(&r->sess, d->map_id);
    }
    free(d->buf);
    memset(d, 0, sizeof(*d));
}

static int llm_rpc_invoke(llm_rpc_t *r, uint32_t method,
                          dma_buf_t *ins, uint32_t in_n,
                          dma_buf_t *outs, uint32_t out_n) {
    uint32_t sc = make_sc(method, in_n, out_n);
#if ERHAI_LLM_MOCK_BUILD
    if (r->mock) {
        typedef struct { void *pv; uint32_t nLen; } rbuf_t;
        typedef union { rbuf_t buf; uint32_t h; } rarg_t;
        rarg_t args[SM8750_FASTRPC_MAX_ARGS];
        memset(args, 0, sizeof(args));
        for (uint32_t i = 0; i < in_n; ++i) {
            args[i].buf.pv = ins[i].buf;
            args[i].buf.nLen = (uint32_t)ins[i].len;
        }
        for (uint32_t i = 0; i < out_n; ++i) {
            args[in_n + i].buf.pv = outs[i].buf;
            args[in_n + i].buf.nLen = (uint32_t)outs[i].len;
        }
        return erhai_llm_skel_handle_invoke(r->mock_handle, sc, args);
    }
#endif
    struct Sm8750FastRpcInvokeIn inv;
    struct Sm8750FastRpcInvokeOut out;
    memset(&inv, 0, sizeof(inv));
    memset(&out, 0, sizeof(out));
    inv.handle = r->skel_handle;
    inv.sc = sc;
    inv.argCount = in_n + out_n;
    /* 15s upper bound for multi-layer prefill/decode; matches N1-6e smoke timeout */
    inv.timeoutMs = 15000u;
    for (uint32_t i = 0; i < in_n; ++i) {
        inv.args[i].mapId = ins[i].map_id;
        inv.args[i].offset = 0u;
        inv.args[i].length = (uint32_t)ins[i].len;
        inv.args[i].flags = SM8750_FASTRPC_MAP_READ;
    }
    for (uint32_t i = 0; i < out_n; ++i) {
        inv.args[in_n + i].mapId = outs[i].map_id;
        inv.args[in_n + i].offset = 0u;
        inv.args[in_n + i].length = (uint32_t)outs[i].len;
        inv.args[in_n + i].flags = SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE;
    }
    int rc = cdsprpc_invoke(&r->sess, &inv, &out);
    if (rc != 0) {
        fprintf(stderr, "cdsprpc_invoke(method=%u) failed rc=%d\n", method, rc);
        return rc;
    }
    if (out.dspRet != 0) {
        fprintf(stderr, "cdsprpc_invoke(method=%u) dspRet=0x%x\n", method, (unsigned)out.dspRet);
        return out.dspRet;
    }
    return 0;
}

static int llm_rpc_open(llm_rpc_t *r, int mock, const char *dir, const char *shell_path) {
    memset(r, 0, sizeof(*r));
    r->mock = mock;
#if ERHAI_LLM_MOCK_BUILD
    if (mock) {
        typedef struct { void *pv; uint32_t nLen; } rbuf_t;
        typedef union { rbuf_t buf; uint32_t h; } rarg_t;
        rarg_t a[1] = { {.buf = {&r->mock_handle, sizeof(r->mock_handle)}} };
        return erhai_llm_skel_handle_invoke(0, make_sc(ERHAI_LLM_METHOD_OPEN, 0, 1), a);
    }
#endif
#ifdef __APPLE__
    int rc = cdsprpc_open_iokit(&r->sess);
    if (rc != 0) {
        fprintf(stderr, "cdsprpc_open_iokit failed rc=%d\n", rc);
        return rc;
    }
    FILE *fp = fopen(shell_path, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open shell %s: %s\n", shell_path, strerror(errno));
        cdsprpc_close(&r->sess);
        return -1;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0 || fsz > 16 * 1024 * 1024) {
        fclose(fp);
        cdsprpc_close(&r->sess);
        return -1;
    }
    r->shell_buf = alloc_page_aligned((size_t)fsz);
    if (!r->shell_buf || fread(r->shell_buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        fclose(fp);
        free(r->shell_buf);
        cdsprpc_close(&r->sess);
        return -1;
    }
    fclose(fp);

    struct Sm8750FastRpcMemMapOut smo;
    rc = cdsprpc_mem_map(&r->sess, (uint64_t)(uintptr_t)r->shell_buf,
                         ((size_t)fsz + 4095u) & ~(size_t)4095u,
                         SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_EXEC_SHELL, &smo);
    if (rc != 0) {
        fprintf(stderr, "shell mem_map failed rc=%d\n", rc);
        free(r->shell_buf);
        cdsprpc_close(&r->sess);
        return rc;
    }
    r->shell_map_id = smo.mapId;

    uint64_t t0 = now_us();
    struct Sm8750FastRpcInitCreateUnsignedOut uo;
    static const uint32_t init_mem_candidates[] = {
        8u * 1024u * 1024u,
        4u * 1024u * 1024u,
        3u * 1024u * 1024u,
    };
    uint32_t init_mem_used = init_mem_candidates[0];
    rc = ENOMEM;
    for (size_t i = 0; i < sizeof(init_mem_candidates) / sizeof(init_mem_candidates[0]); ++i) {
        memset(&uo, 0, sizeof(uo));
        init_mem_used = init_mem_candidates[i];
        rc = cdsprpc_init_create_unsigned(&r->sess, Sm8750FastRpcDomainCompute, 2u,
                                          r->shell_map_id, (uint32_t)fsz,
                                          init_mem_used, &uo);
        if (rc == 0 && uo.dspRet == 0) break;
        if (rc != ENOMEM) break;
    }
    if (rc != 0 || uo.dspRet != 0) {
        fprintf(stderr, "INIT_CREATE_UNSIGNED failed rc=%d dspRet=0x%x\n", rc, (unsigned)uo.dspRet);
        cdsprpc_mem_unmap(&r->sess, r->shell_map_id);
        free(r->shell_buf);
        cdsprpc_close(&r->sess);
        return rc ? rc : uo.dspRet;
    }
    printf("[SESSION] INIT_CREATE_UNSIGNED: client_id=0x%x cb=%u shell=%ld B init_mem=%u KiB (%llu us)\n",
           uo.clientId, uo.computeCb, fsz, init_mem_used / 1024u, (unsigned long long)(now_us() - t0));

    const char *dirs[1] = { dir };
    rc = cdsprpc_listener_start(&r->sess, dirs, 1u, &r->listener);
    if (rc != 0) {
        fprintf(stderr, "cdsprpc_listener_start failed rc=%d\n", rc);
        cdsprpc_mem_unmap(&r->sess, r->shell_map_id);
        free(r->shell_buf);
        cdsprpc_close(&r->sess);
        return rc;
    }

    uint64_t t1 = now_us();
    char errbuf[256] = {0};
    rc = cdsprpc_remotectl_open(&r->sess, "file:///liberhai_llm_skel.so?erhai_llm_skel_handle_invoke&_modver=1.0",
                                &r->skel_handle, errbuf, sizeof(errbuf));
    if (rc != 0) {
        fprintf(stderr, "remotectl_open(liberhai_llm_skel.so) failed rc=%d err=%s\n", rc, errbuf);
        cdsprpc_listener_stop(r->listener);
        r->listener = NULL;
        cdsprpc_mem_unmap(&r->sess, r->shell_map_id);
        free(r->shell_buf);
        cdsprpc_close(&r->sess);
        return rc;
    }
    printf("[SESSION] remotectl_open(liberhai_llm_skel.so): handle=0x%x (%llu us)\n",
           r->skel_handle, (unsigned long long)(now_us() - t1));
    return 0;
#else
    (void)dir; (void)shell_path;
    fprintf(stderr, "non-Apple host requires --mock\n");
    return -1;
#endif
}

static void llm_rpc_close(llm_rpc_t *r) {
#if ERHAI_LLM_MOCK_BUILD
    if (r->mock) {
        erhai_llm_skel_handle_invoke(r->mock_handle, make_sc(ERHAI_LLM_METHOD_CLOSE, 0, 0), NULL);
        return;
    }
#endif
    if (r->skel_handle) {
        cdsprpc_remotectl_close(&r->sess, r->skel_handle);
        r->skel_handle = 0;
    }
    if (r->listener) {
        cdsprpc_listener_stop(r->listener);
        r->listener = NULL;
    }
    if (r->shell_map_id) {
        cdsprpc_mem_unmap(&r->sess, r->shell_map_id);
        r->shell_map_id = 0;
    }
    free(r->shell_buf);
    r->shell_buf = NULL;
    cdsprpc_close(&r->sess);
}

/* ---- 1. Power Boost A/B Benchmark (HAP_power_set OFF vs ON) ---- */
static int run_power_ab_bench(llm_rpc_t *r, int quick) {
    printf("\n=== [1] HAP_power_set Turbo + DDR BW Boost A/B & Persistent 4-HVX Pool ===\n");
    dma_buf_t pin_b, pout_b;
    if (dma_buf_alloc(r, &pin_b, sizeof(erhai_llm_power_in_t), SM8750_FASTRPC_MAP_READ) != 0) return -1;
    if (dma_buf_alloc(r, &pout_b, sizeof(erhai_llm_power_out_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) {
        dma_buf_free(r, &pin_b); return -1;
    }

    const uint32_t N = quick ? 1024u : 4096u;
    const uint32_t K = quick ? 1024u : 4096u;
    size_t wi8_sz = (size_t)N * K;
    size_t wq4_sz = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_0);
    size_t wq8_sz = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q8_0);

    uint32_t q_layout = erhai_llm_can_v128_4row(N, K) ? ERHAI_LAYOUT_V128_4ROW : ERHAI_LAYOUT_PLANAR;
    size_t wq4_128_p_sz = (size_t)N * erhai_llm_row_bytes(K, ERHAI_QUANT_Q4_128);
    size_t wq4_128_sz   = erhai_llm_matrix_bytes(N, K, ERHAI_QUANT_Q4_128, q_layout);

    dma_buf_t gcfg_b, wi8_b, wq4_b, wq4_128_b, wq8_b, xi8_b, xf_b, yi32_b, yf_b, gst_b;
    if (dma_buf_alloc(r, &gcfg_b, sizeof(erhai_llm_gemv_cfg_t), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &wi8_b,  wi8_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &wq4_b,  wq4_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &wq4_128_b, wq4_128_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &wq8_b,  wq8_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &xi8_b,  K, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &xf_b,   K * sizeof(float), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &yi32_b, N * sizeof(int32_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0 ||
        dma_buf_alloc(r, &yf_b,   N * sizeof(float), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0 ||
        dma_buf_alloc(r, &gst_b,  sizeof(erhai_llm_gemv_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) {
        fprintf(stderr, "DMA alloc failed in power A/B bench\n");
        return -1;
    }

    uint32_t seed = 0x42421234u;
    int8_t *wi8 = (int8_t *)wi8_b.buf, *xi8 = (int8_t *)xi8_b.buf;
    float *xf = (float *)xf_b.buf;
    for (size_t i = 0; i < wi8_sz; ++i) wi8[i] = (int8_t)((int32_t)(erhai_llm_xorshift32(&seed) % 251u) - 125);
    for (uint32_t i = 0; i < K; ++i) {
        xi8[i] = (int8_t)((int32_t)(erhai_llm_xorshift32(&seed) % 251u) - 125);
        xf[i] = erhai_llm_rand_f32(&seed, 1.0f);
    }
    uint8_t *wq4_planar = (uint8_t *)malloc(wq4_sz);
    uint8_t *wq4_128_planar = (uint8_t *)malloc(wq4_128_p_sz);
    uint8_t *wq8_planar = (uint8_t *)malloc(wq8_sz);
    erhai_llm_fill_q4_0_matrix(wq4_planar, N, K, &seed, 0.03f);
    erhai_llm_fill_q4_128_matrix(wq4_128_planar, N, K, &seed, 0.03f);
    erhai_llm_fill_q8_0_matrix(wq8_planar, N, K, &seed, 0.005f);

    if (q_layout == ERHAI_LAYOUT_V128_4ROW) {
        erhai_llm_repack_q4_0_planar_to_v128(wq4_planar, (uint8_t *)wq4_b.buf, N, K);
        erhai_llm_repack_q4_128_planar_to_v128(wq4_128_planar, (uint8_t *)wq4_128_b.buf, N, K);
        erhai_llm_repack_q8_0_planar_to_v128(wq8_planar, (uint8_t *)wq8_b.buf, N, K);
    } else {
        memcpy(wq4_b.buf, wq4_planar, wq4_sz);
        memcpy(wq4_128_b.buf, wq4_128_planar, wq4_128_p_sz);
        memcpy(wq8_b.buf, wq8_planar, wq8_sz);
    }

    int32_t *yi32_ref = (int32_t *)malloc(N * sizeof(int32_t));
    float *yf4_ref = (float *)malloc(N * sizeof(float));
    float *yf4_128_ref = (float *)malloc(N * sizeof(float));
    float *yf8_ref = (float *)malloc(N * sizeof(float));
    erhai_llm_ref_gemv_i8(wi8, xi8, yi32_ref, N, K);
    erhai_llm_ref_gemv_q4_0(wq4_planar, xf, yf4_ref, N, K);
    erhai_llm_ref_gemv_q4_128(wq4_128_planar, xf, yf4_128_ref, N, K);
    erhai_llm_ref_gemv_q8_0(wq8_planar, xf, yf8_ref, N, K);
    free(wq4_planar); free(wq4_128_planar); free(wq8_planar);

    for (uint32_t boost = 0; boost <= 1u; ++boost) {
        erhai_llm_power_in_t *pin = (erhai_llm_power_in_t *)pin_b.buf;
        pin->enable_boost = boost;
        pin->probe_iters = 65536u;
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_POWER_CTRL, &pin_b, 1, &pout_b, 1) != 0) return -1;
        erhai_llm_power_out_t *po = (erhai_llm_power_out_t *)pout_b.buf;
        double est_mhz = (po->ticks_delta > 0)
                       ? ((double)po->upcycle_delta * 19.2 / (double)po->ticks_delta) : 0.0;
        printf("  [POWER boost=%u] rc(app=%d hvx=%d v3=%d v2=%d mb=%d) pool=%u(hvx=%u) vtcm=%uB udma=0x%x est_mhz=%.1f\n",
               boost, po->rc_apptype, po->rc_hvx, po->rc_dcvs_v3, po->rc_dcvs_v2, po->rc_mips_bw,
               po->pool_threads, po->pool_hvx_locked, po->vtcm_bytes, po->udma_status, est_mhz);

        /* I8 1xNxK (5 reps inside DSP for steady bandwidth) */
        erhai_llm_gemv_cfg_t *gc = (erhai_llm_gemv_cfg_t *)gcfg_b.buf;
        memset(gc, 0, sizeof(*gc));
        gc->K = K; gc->N = N; gc->quant_type = ERHAI_QUANT_I8;
        gc->weight_layout = ERHAI_LAYOUT_PLANAR;
        gc->n_threads = 4u; gc->use_vtcm = 1u; gc->iters_inside_dsp = quick ? 2u : 5u;

        dma_buf_t ins_i8[3] = { gcfg_b, wi8_b, xi8_b };
        dma_buf_t outs_i8[2] = { yi32_b, gst_b };
        uint64_t t0 = now_us();
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_GEMV_BENCH, ins_i8, 3, outs_i8, 2) != 0) return -1;
        double wall_us = (double)(now_us() - t0) / (double)gc->iters_inside_dsp;
        erhai_llm_gemv_stats_t *st = (erhai_llm_gemv_stats_t *)gst_b.buf;
        double dsp_us = (double)st->dsp_ticks / 19.2 / (double)gc->iters_inside_dsp;
        double bw_gbs = (dsp_us > 0.0) ? ((double)wi8_sz / (dsp_us * 1e3)) : 0.0;
        double gops   = (dsp_us > 0.0) ? ((2.0 * (double)N * (double)K) / (dsp_us * 1e3)) : 0.0;
        int32_t max_err_i = 0;
        for (uint32_t i = 0; i < N; ++i) {
            int32_t e = abs(((int32_t *)yi32_b.buf)[i] - yi32_ref[i]);
            if (e > max_err_i) max_err_i = e;
        }
        printf("    gemv_i8_%ux%u (%.2f MiB): wall=%.1f us  dsp=%.1f us  DSP=%.2f GB/s (%.2f GOPS)  hvx=%u  max_err=%d\n",
               N, K, (double)wi8_sz / (1024.0 * 1024.0), wall_us, dsp_us, bw_gbs, gops, st->hvx_used, max_err_i);
        if (max_err_i != 0) { fprintf(stderr, "FAIL: gemv_i8 mismatch!\n"); return -1; }

        /* Q4_0 1xNxK */
        gc->quant_type = ERHAI_QUANT_Q4_0;
        gc->weight_layout = q_layout;
        dma_buf_t ins_q4[3] = { gcfg_b, wq4_b, xf_b };
        dma_buf_t outs_q4[2] = { yf_b, gst_b };
        t0 = now_us();
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_GEMV_BENCH, ins_q4, 3, outs_q4, 2) != 0) return -1;
        wall_us = (double)(now_us() - t0) / (double)gc->iters_inside_dsp;
        dsp_us = (double)st->dsp_ticks / 19.2 / (double)gc->iters_inside_dsp;
        bw_gbs = (dsp_us > 0.0) ? ((double)wq4_sz / (dsp_us * 1e3)) : 0.0;
        gops   = (dsp_us > 0.0) ? ((2.0 * (double)N * (double)K) / (dsp_us * 1e3)) : 0.0;
        erhai_llm_accuracy_t acc4 = erhai_llm_compare_f32(yf4_ref, (const float *)yf_b.buf, N);
        printf("    gemv_q4_%ux%u (%.2f MiB, %s): wall=%.1f us  dsp=%.1f us  DSP=%.2f GB/s (%.2f GOPS)  cos=%.6f\n",
               N, K, (double)wq4_sz / (1024.0 * 1024.0),
               (q_layout == ERHAI_LAYOUT_V128_4ROW) ? "V128" : "Planar",
               wall_us, dsp_us, bw_gbs, gops, acc4.cosine_sim);
        if (!erhai_acc_ok(acc4, 0.9999)) {
            const float *yf = (const float *)yf_b.buf;
            uint32_t bad = N;
            for (uint32_t ii = 0; ii < N; ++ii) {
                if (!isfinite(yf[ii]) || fabsf(yf4_ref[ii] - yf[ii]) > 0.05f) { bad = ii; break; }
            }
            fprintf(stderr, "FAIL: gemv_q4 accuracy (nonfinite=%u cos=%.6f rmse=%.2e)! first_bad=%u ref=%.4f out=%.4f\n",
                    acc4.nonfinite_count, acc4.cosine_sim, acc4.rmse,
                    bad, (bad < N) ? yf4_ref[bad] : 0.0f, (bad < N) ? yf[bad] : 0.0f);
            return -1;
        }

        /* Q4_128 1xNxK super-block */
        gc->quant_type = ERHAI_QUANT_Q4_128;
        gc->weight_layout = q_layout;
        dma_buf_t ins_q4_128[3] = { gcfg_b, wq4_128_b, xf_b };
        dma_buf_t outs_q4_128[2] = { yf_b, gst_b };
        t0 = now_us();
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_GEMV_BENCH, ins_q4_128, 3, outs_q4_128, 2) != 0) return -1;
        wall_us = (double)(now_us() - t0) / (double)gc->iters_inside_dsp;
        dsp_us = (double)st->dsp_ticks / 19.2 / (double)gc->iters_inside_dsp;
        bw_gbs = (dsp_us > 0.0) ? ((double)wq4_128_sz / (dsp_us * 1e3)) : 0.0;
        gops   = (dsp_us > 0.0) ? ((2.0 * (double)N * (double)K) / (dsp_us * 1e3)) : 0.0;
        erhai_llm_accuracy_t acc4_128 = erhai_llm_compare_f32(yf4_128_ref, (const float *)yf_b.buf, N);
        printf("    gemv_q4_128_%ux%u (%.2f MiB, %s): wall=%.1f us  dsp=%.1f us  DSP=%.2f GB/s (%.2f GOPS)  cos=%.6f\n",
               N, K, (double)wq4_128_sz / (1024.0 * 1024.0),
               (q_layout == ERHAI_LAYOUT_V128_4ROW) ? "V128" : "Planar",
               wall_us, dsp_us, bw_gbs, gops, acc4_128.cosine_sim);
        if (!erhai_acc_ok(acc4_128, 0.9999)) {
            const float *yf = (const float *)yf_b.buf;
            fprintf(stderr, "FAIL: gemv_q4_128 accuracy (nonfinite=%u cos=%.6f rmse=%.2e)! ref=[%.4f,%.4f] out=[%.4f,%.4f]\n",
                    acc4_128.nonfinite_count, acc4_128.cosine_sim, acc4_128.rmse,
                    yf4_128_ref[0], yf4_128_ref[1], yf[0], yf[1]);
            return -1;
        }

        /* Q8_0 1xNxK */
        gc->quant_type = ERHAI_QUANT_Q8_0;
        gc->weight_layout = q_layout;
        dma_buf_t ins_q8[3] = { gcfg_b, wq8_b, xf_b };
        dma_buf_t outs_q8[2] = { yf_b, gst_b };
        t0 = now_us();
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_GEMV_BENCH, ins_q8, 3, outs_q8, 2) != 0) return -1;
        wall_us = (double)(now_us() - t0) / (double)gc->iters_inside_dsp;
        dsp_us = (double)st->dsp_ticks / 19.2 / (double)gc->iters_inside_dsp;
        bw_gbs = (dsp_us > 0.0) ? ((double)wq8_sz / (dsp_us * 1e3)) : 0.0;
        gops   = (dsp_us > 0.0) ? ((2.0 * (double)N * (double)K) / (dsp_us * 1e3)) : 0.0;
        erhai_llm_accuracy_t acc8 = erhai_llm_compare_f32(yf8_ref, (const float *)yf_b.buf, N);
        printf("    gemv_q8_%ux%u (%.2f MiB, %s): wall=%.1f us  dsp=%.1f us  DSP=%.2f GB/s (%.2f GOPS)  cos=%.6f\n",
               N, K, (double)wq8_sz / (1024.0 * 1024.0),
               (q_layout == ERHAI_LAYOUT_V128_4ROW) ? "V128" : "Planar",
               wall_us, dsp_us, bw_gbs, gops, acc8.cosine_sim);
        if (!erhai_acc_ok(acc8, 0.9999)) {
            const float *yf = (const float *)yf_b.buf;
            fprintf(stderr, "FAIL: gemv_q8 accuracy (nonfinite=%u cos=%.6f rmse=%.2e)! ref=[%.4f,%.4f,%.4f,%.4f] out=[%.4f,%.4f,%.4f,%.4f]\n",
                    acc8.nonfinite_count, acc8.cosine_sim, acc8.rmse,
                    yf8_ref[0], yf8_ref[1], yf8_ref[2], yf8_ref[3], yf[0], yf[1], yf[2], yf[3]);
            return -1;
        }
    }

    free(yi32_ref); free(yf4_ref); free(yf4_128_ref); free(yf8_ref);
    dma_buf_free(r, &pin_b); dma_buf_free(r, &pout_b);
    dma_buf_free(r, &gcfg_b); dma_buf_free(r, &wi8_b); dma_buf_free(r, &wq4_b); dma_buf_free(r, &wq4_128_b); dma_buf_free(r, &wq8_b);
    dma_buf_free(r, &xi8_b); dma_buf_free(r, &xf_b); dma_buf_free(r, &yi32_b);
    dma_buf_free(r, &yf_b); dma_buf_free(r, &gst_b);
    return 0;
}

/* ---- 1b. Turbo HMX 32x32 FP16 Peak Probe ---- */
static int run_hmx_turbo_probe(llm_rpc_t *r, int quick) {
    dma_buf_t in_b, out_b;
    if (dma_buf_alloc(r, &in_b, sizeof(erhai_llm_hmx_bench_in_t), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &out_b, sizeof(erhai_llm_hmx_bench_out_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) {
        fprintf(stderr, "DMA alloc failed for HMX probe\n");
        return -1;
    }

    erhai_llm_hmx_bench_in_t *bin = (erhai_llm_hmx_bench_in_t *)in_b.buf;
    erhai_llm_hmx_bench_out_t *bout = (erhai_llm_hmx_bench_out_t *)out_b.buf;

    uint32_t mac_iters = quick ? 2000u : 100000u;
    memset(bin, 0, sizeof(*bin));
    bin->iters = mac_iters;
    bin->mode = 0u;
    if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_HMX_BENCH, &in_b, 1, &out_b, 1) != 0) {
        dma_buf_free(r, &in_b); dma_buf_free(r, &out_b);
        return -1;
    }
    erhai_llm_hmx_bench_out_t mac_out = *bout;

    uint32_t e2e_iters = quick ? 200u : 10000u;
    bin->iters = e2e_iters;
    bin->mode = 1u;
    if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_HMX_BENCH, &in_b, 1, &out_b, 1) != 0) {
        dma_buf_free(r, &in_b); dma_buf_free(r, &out_b);
        return -1;
    }
    erhai_llm_hmx_bench_out_t e2e_out = *bout;

    double mac_sec = (double)mac_out.hmx_ticks / 19.2e6;
    double mac_ns  = (mac_iters > 0u) ? (mac_sec * 1e9 / (double)mac_iters) : 0.0;
    double mac_tflops = (mac_sec > 0.0) ? ((65536.0 * (double)mac_iters) / mac_sec / 1e12) : 0.0;
    double mac_cyc = (mac_iters > 0u) ? ((double)mac_out.hmx_upcycles / (double)mac_iters) : 0.0;

    double e2e_sec = (double)e2e_out.hmx_ticks / 19.2e6;
    double e2e_ns  = (e2e_iters > 0u) ? (e2e_sec * 1e9 / (double)e2e_iters) : 0.0;
    double e2e_tflops = (e2e_sec > 0.0) ? ((65536.0 * (double)e2e_iters) / e2e_sec / 1e12) : 0.0;

    printf("\n=== [1b: Turbo HMX 32x32 FP16 Peak Probe] ===\n");
    printf("  hmx_ready=%u rc_pwr=%d cr_ctx=0x%x vtcm=%uB status=%d bit_mism=%u/1024\n",
           mac_out.hmx_ready, mac_out.rc_hmx_power, mac_out.cr_ctx_id,
           mac_out.vtcm_bytes, mac_out.status, mac_out.bit_mismatches);
    printf("  sustained MAC (%u tiles): %.2f ns/tile (%.3f TFLOPS, %.2f cyc/tile)\n",
           mac_iters, mac_ns, mac_tflops, mac_cyc);
    printf("  end-to-end    (%u tiles): %.2f ns/tile (%.3f TFLOPS)\n",
           e2e_iters, e2e_ns, e2e_tflops);

    dma_buf_free(r, &in_b); dma_buf_free(r, &out_b);
    if (mac_out.hmx_ready && mac_out.status == 0 && mac_out.bit_mismatches != 0u) {
        fprintf(stderr, "FAIL: HMX bit_mismatches=%u!\n", mac_out.bit_mismatches);
        return -1;
    }
    return 0;
}

static void reassert_turbo_boost(llm_rpc_t *r) {
    if (!r->mock) {
        struct Sm8750FastRpcControlIn cin;
        struct Sm8750FastRpcControlOut cout;
        memset(&cin, 0, sizeof(cin));
        memset(&cout, 0, sizeof(cout));
        cin.request = Sm8750FastRpcControlSetPerf;
        cin.perfLevel = Sm8750FastRpcPerfTurbo;
        (void)cdsprpc_control(&r->sess, &cin, &cout);
    }
    dma_buf_t pin_b, pout_b;
    if (dma_buf_alloc(r, &pin_b, sizeof(erhai_llm_power_in_t), SM8750_FASTRPC_MAP_READ) != 0) return;
    if (dma_buf_alloc(r, &pout_b, sizeof(erhai_llm_power_out_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) {
        dma_buf_free(r, &pin_b);
        return;
    }
    erhai_llm_power_in_t *pin = (erhai_llm_power_in_t *)pin_b.buf;
    memset(pin, 0, sizeof(*pin));
    pin->enable_boost = 1u;
    pin->probe_iters = 8192u;
    (void)llm_rpc_invoke(r, ERHAI_LLM_METHOD_POWER_CTRL, &pin_b, 1, &pout_b, 1);
    dma_buf_free(r, &pin_b);
    dma_buf_free(r, &pout_b);
}

/* ---- 2. Fused Multi-Layer Transformer Benchmark (CPU NEON vs CDSP HMX+HVX) ---- */
static int run_transformer_1b_bench(llm_rpc_t *r, const char *label,
                                    uint32_t dim, uint32_t hidden,
                                    uint32_t n_layers, uint32_t n_heads, uint32_t n_kv,
                                    uint32_t quant_type, uint32_t n_prefill,
                                    uint32_t n_decode, int rounds, int disable_hmx,
                                    int force_tok1, uint32_t prefill_threads,
                                    uint32_t decode_threads) {
    uint32_t hd = dim / n_heads;
    uint32_t kv_dim = n_kv * hd;
    uint32_t max_seq = n_prefill + n_decode + 16u;
    if (max_seq < 64u) max_seq = 64u;

    uint32_t use_v128 = erhai_llm_can_v128_4row_quant(dim, dim, quant_type) &&
                        erhai_llm_can_v128_4row_quant(kv_dim, dim, quant_type) &&
                        erhai_llm_can_v128_4row_quant(hidden, dim, quant_type) &&
                        erhai_llm_can_v128_4row_quant(dim, hidden, quant_type);
    uint32_t w_layout = use_v128 ? ERHAI_LAYOUT_V128_4ROW : ERHAI_LAYOUT_PLANAR;

    /* Planar sizes (for CPU reference) */
    size_t row_dim_p = erhai_llm_row_bytes(dim, quant_type);
    size_t row_hid_p = erhai_llm_row_bytes(hidden, quant_type);
    size_t sz_wq_p = dim * row_dim_p;
    size_t sz_wk_p = kv_dim * row_dim_p;
    size_t sz_wv_p = kv_dim * row_dim_p;
    size_t sz_wo_p = dim * row_dim_p;
    size_t attn_sz_p = sz_wq_p + sz_wk_p + sz_wv_p + sz_wo_p;

    size_t sz_wg_p = hidden * row_dim_p;
    size_t sz_wu_p = hidden * row_dim_p;
    size_t sz_wd_p = dim * row_hid_p;
    size_t ffn_sz_p = sz_wg_p + sz_wu_p + sz_wd_p;

    /* Device sizes (for V128_4ROW or Planar DMA buffers) */
    size_t sz_wq = erhai_llm_matrix_bytes(dim, dim, quant_type, w_layout);
    size_t sz_wk = erhai_llm_matrix_bytes(kv_dim, dim, quant_type, w_layout);
    size_t sz_wv = erhai_llm_matrix_bytes(kv_dim, dim, quant_type, w_layout);
    size_t sz_wo = erhai_llm_matrix_bytes(dim, dim, quant_type, w_layout);
    size_t attn_sz = sz_wq + sz_wk + sz_wv + sz_wo;

    size_t sz_wg = erhai_llm_matrix_bytes(hidden, dim, quant_type, w_layout);
    size_t sz_wu = erhai_llm_matrix_bytes(hidden, dim, quant_type, w_layout);
    size_t sz_wd = erhai_llm_matrix_bytes(dim, hidden, quant_type, w_layout);
    size_t ffn_sz = sz_wg + sz_wu + sz_wd;
    double layer_mib = (double)(attn_sz + ffn_sz) / (1024.0 * 1024.0);
    double model_mib = layer_mib * (double)n_layers;
    const char *qname = (quant_type == ERHAI_QUANT_Q4_0) ? "Q4_0"
                      : (quant_type == ERHAI_QUANT_Q4_128) ? "Q4_128" : "Q8_0";

    printf("\n=== [%s] dim=%u hidden=%u layers=%u heads=%u/%u quant=%s (%.2f MiB/layer, %.1f MiB total) ===\n",
           label, dim, hidden, n_layers, n_heads, n_kv, qname, layer_mib, model_mib);

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;

    /* With 4 GiB CdspStage1 IOVA window and 512 MiB single MEM_MAP limit, split only above 256 MiB */
    int split_ffn = (ffn_sz > 256u * 1024u * 1024u);
    int alias_wup = 0;
    size_t ffn_up_sz = split_ffn ? (sz_wg + sz_wu) : ffn_sz;
    dma_buf_t cfg_b, attn_b, ffn_b, ffn_down_b, norms_b, hidden_b, kv_b, st_b;
    memset(&ffn_down_b, 0, sizeof(ffn_down_b));
    if (dma_buf_alloc(r, &cfg_b,    sizeof(erhai_llm_step_cfg_t), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &attn_b,   attn_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &ffn_b,    ffn_up_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        (split_ffn && dma_buf_alloc(r, &ffn_down_b, sz_wd, SM8750_FASTRPC_MAP_READ) != 0) ||
        dma_buf_alloc(r, &norms_b,  norms_cnt * sizeof(float), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &hidden_b, (size_t)n_prefill * dim * sizeof(float), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0 ||
        dma_buf_alloc(r, &kv_b,     kv_cnt * sizeof(uint16_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0 ||
        dma_buf_alloc(r, &st_b,     sizeof(erhai_llm_step_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) {
        fprintf(stderr, "DMA alloc failed for %s\n", label);
        return -1;
    }

    uint8_t *attn_planar = (uint8_t *)malloc(attn_sz_p);
    uint8_t *ffn_planar  = (uint8_t *)malloc(ffn_sz_p);
    uint32_t seed = 0x20261230u + quant_type + n_layers;
    float q4_scale = (n_layers >= 24u) ? 0.0025f : 0.005f;
    /* Xavier-matched weight scales (~1/sqrt(dim)) keep deep activations O(1) without fp16 KV saturation */
    if (quant_type == ERHAI_QUANT_Q4_0) {
        erhai_llm_fill_q4_0_matrix(attn_planar, dim + 2u * kv_dim + dim, dim, &seed, q4_scale);
        erhai_llm_fill_q4_0_matrix(ffn_planar, 2u * hidden, dim, &seed, q4_scale);
        erhai_llm_fill_q4_0_matrix(ffn_planar + sz_wg_p + sz_wu_p, dim, hidden, &seed, q4_scale);
    } else if (quant_type == ERHAI_QUANT_Q4_128) {
        erhai_llm_fill_q4_128_matrix(attn_planar, dim + 2u * kv_dim + dim, dim, &seed, q4_scale);
        erhai_llm_fill_q4_128_matrix(ffn_planar, 2u * hidden, dim, &seed, q4_scale);
        erhai_llm_fill_q4_128_matrix(ffn_planar + sz_wg_p + sz_wu_p, dim, hidden, &seed, q4_scale);
    } else {
        erhai_llm_fill_q8_0_matrix(attn_planar, dim + 2u * kv_dim + dim, dim, &seed, 0.00018f);
        erhai_llm_fill_q8_0_matrix(ffn_planar, 2u * hidden, dim, &seed, 0.00018f);
        erhai_llm_fill_q8_0_matrix(ffn_planar + sz_wg_p + sz_wu_p, dim, hidden, &seed, 0.00018f);
    }

    uint8_t *wdown_dst = split_ffn ? (uint8_t *)ffn_down_b.buf : ((uint8_t *)ffn_b.buf + sz_wg + sz_wu);
    if (use_v128) {
        if (quant_type == ERHAI_QUANT_Q4_0) {
            erhai_llm_repack_q4_0_planar_to_v128(attn_planar, (uint8_t *)attn_b.buf, dim, dim);
            erhai_llm_repack_q4_0_planar_to_v128(attn_planar + sz_wq_p, (uint8_t *)attn_b.buf + sz_wq, kv_dim, dim);
            erhai_llm_repack_q4_0_planar_to_v128(attn_planar + sz_wq_p + sz_wk_p, (uint8_t *)attn_b.buf + sz_wq + sz_wk, kv_dim, dim);
            erhai_llm_repack_q4_0_planar_to_v128(attn_planar + sz_wq_p + sz_wk_p + sz_wv_p, (uint8_t *)attn_b.buf + sz_wq + sz_wk + sz_wv, dim, dim);
            erhai_llm_repack_q4_0_planar_to_v128(ffn_planar, (uint8_t *)ffn_b.buf, hidden, dim);
            if (!alias_wup) erhai_llm_repack_q4_0_planar_to_v128(ffn_planar + sz_wg_p, (uint8_t *)ffn_b.buf + sz_wg, hidden, dim);
            erhai_llm_repack_q4_0_planar_to_v128(ffn_planar + sz_wg_p + sz_wu_p, wdown_dst, dim, hidden);
        } else if (quant_type == ERHAI_QUANT_Q4_128) {
            erhai_llm_repack_q4_128_planar_to_v128(attn_planar, (uint8_t *)attn_b.buf, dim, dim);
            erhai_llm_repack_q4_128_planar_to_v128(attn_planar + sz_wq_p, (uint8_t *)attn_b.buf + sz_wq, kv_dim, dim);
            erhai_llm_repack_q4_128_planar_to_v128(attn_planar + sz_wq_p + sz_wk_p, (uint8_t *)attn_b.buf + sz_wq + sz_wk, kv_dim, dim);
            erhai_llm_repack_q4_128_planar_to_v128(attn_planar + sz_wq_p + sz_wk_p + sz_wv_p, (uint8_t *)attn_b.buf + sz_wq + sz_wk + sz_wv, dim, dim);
            erhai_llm_repack_q4_128_planar_to_v128(ffn_planar, (uint8_t *)ffn_b.buf, hidden, dim);
            if (!alias_wup) erhai_llm_repack_q4_128_planar_to_v128(ffn_planar + sz_wg_p, (uint8_t *)ffn_b.buf + sz_wg, hidden, dim);
            erhai_llm_repack_q4_128_planar_to_v128(ffn_planar + sz_wg_p + sz_wu_p, wdown_dst, dim, hidden);
        } else {
            erhai_llm_repack_q8_0_planar_to_v128(attn_planar, (uint8_t *)attn_b.buf, dim, dim);
            erhai_llm_repack_q8_0_planar_to_v128(attn_planar + sz_wq_p, (uint8_t *)attn_b.buf + sz_wq, kv_dim, dim);
            erhai_llm_repack_q8_0_planar_to_v128(attn_planar + sz_wq_p + sz_wk_p, (uint8_t *)attn_b.buf + sz_wq + sz_wk, kv_dim, dim);
            erhai_llm_repack_q8_0_planar_to_v128(attn_planar + sz_wq_p + sz_wk_p + sz_wv_p, (uint8_t *)attn_b.buf + sz_wq + sz_wk + sz_wv, dim, dim);
            erhai_llm_repack_q8_0_planar_to_v128(ffn_planar, (uint8_t *)ffn_b.buf, hidden, dim);
            if (!alias_wup) erhai_llm_repack_q8_0_planar_to_v128(ffn_planar + sz_wg_p, (uint8_t *)ffn_b.buf + sz_wg, hidden, dim);
            erhai_llm_repack_q8_0_planar_to_v128(ffn_planar + sz_wg_p + sz_wu_p, wdown_dst, dim, hidden);
        }
    } else {
        memcpy(attn_b.buf, attn_planar, attn_sz_p);
        if (split_ffn) {
            memcpy(ffn_b.buf, ffn_planar, alias_wup ? sz_wg_p : (sz_wg_p + sz_wu_p));
            memcpy(ffn_down_b.buf, ffn_planar + sz_wg_p + sz_wu_p, sz_wd_p);
        } else {
            memcpy(ffn_b.buf, ffn_planar, ffn_sz_p);
        }
    }

    float *norms = (float *)norms_b.buf;
    for (uint32_t i = 0; i < 2u * n_layers * dim; ++i) {
        norms[i] = 0.9f + 0.2f * (float)(erhai_llm_xorshift32(&seed) & 0xFFu) / 255.0f;
    }
    float *rcos = norms + (size_t)2u * n_layers * dim;
    float *rsin = rcos + (size_t)max_seq * (hd / 2u);
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, 500000.0f);

    float *prompt_in = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    float *x_cpu = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
    uint16_t *kv_cpu = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
    for (uint32_t i = 0; i < n_prefill * dim; ++i) prompt_in[i] = erhai_llm_rand_f32(&seed, 0.25f);

    erhai_llm_step_cfg_t *cfg = (erhai_llm_step_cfg_t *)cfg_b.buf;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim; cfg->hidden_dim = hidden;
    cfg->n_heads = n_heads; cfg->n_kv_heads = n_kv; cfg->head_dim = hd;
    cfg->max_seq_len = max_seq;
    cfg->n_layers = n_layers; cfg->layer_start = 0; cfg->layer_count = n_layers;
    cfg->weight_quant = quant_type; cfg->weight_layout = w_layout;
    cfg->phase_mask = ERHAI_LLM_PHASE_ALL
                    | (disable_hmx ? ERHAI_LLM_PHASE_DISABLE_HMX : 0u)
                    | (force_tok1  ? ERHAI_LLM_PHASE_FORCE_TOK1  : 0u);
    cfg->shared_layer_weights = 1u;
    cfg->n_threads = prefill_threads;
    cfg->use_vtcm = 1u;
    cfg->rms_eps = 1e-5f;
    cfg->off_wq = 0u;
    cfg->off_wk = (uint32_t)sz_wq;
    cfg->off_wv = (uint32_t)(sz_wq + sz_wk);
    cfg->off_wo = (uint32_t)(sz_wq + sz_wk + sz_wv);
    cfg->off_wgate = 0u;
    cfg->off_wup   = alias_wup ? 0u : (uint32_t)sz_wg;
    cfg->off_wdown = split_ffn ? 0u : (uint32_t)(sz_wg + sz_wu);
    cfg->decode_steps = 1u;

    erhai_llm_step_cfg_t cfg_ref = *cfg;
    cfg_ref.weight_layout = ERHAI_LAYOUT_PLANAR;
    cfg_ref.off_wq = 0u;
    cfg_ref.off_wk = (uint32_t)sz_wq_p;
    cfg_ref.off_wv = (uint32_t)(sz_wq_p + sz_wk_p);
    cfg_ref.off_wo = (uint32_t)(sz_wq_p + sz_wk_p + sz_wv_p);
    cfg_ref.off_wgate = 0u;
    cfg_ref.off_wup   = alias_wup ? 0u : (uint32_t)sz_wg_p;
    cfg_ref.off_wdown = (uint32_t)(sz_wg_p + sz_wu_p);

    /* ---- Prefill CPU Reference ---- */
    cfg->seq_pos = 0u;
    cfg->n_tokens = n_prefill;
    cfg->decode_steps = 1u;
    cfg_ref.seq_pos = 0u;
    cfg_ref.n_tokens = n_prefill;
    memcpy(x_cpu, prompt_in, (size_t)n_prefill * dim * sizeof(float));
    uint64_t t0 = now_us();
    erhai_llm_ref_transformer_step(&cfg_ref, attn_planar, ffn_planar, norms, x_cpu, kv_cpu);
    double cpu_prefill_ms = (double)(now_us() - t0) / 1000.0;

    /* ---- CPU Decode Reference (computed BEFORE CDSP rounds to avoid >2.5s idle downclock) ---- */
    float *dec_in = (float *)malloc(dim * sizeof(float));
    for (uint32_t i = 0; i < dim; ++i) dec_in[i] = erhai_llm_rand_f32(&seed, 0.25f);
    float *x_cpu_dec = (float *)malloc(dim * sizeof(float));
    memcpy(x_cpu_dec, dec_in, dim * sizeof(float));
    double cpu_dec_p50 = 0.0;
    if (n_decode > 0u) {
        t0 = now_us();
        for (uint32_t d = 0; d < n_decode; ++d) {
            cfg_ref.seq_pos = n_prefill + d;
            cfg_ref.n_tokens = 1u;
            erhai_llm_ref_transformer_step(&cfg_ref, attn_planar, ffn_planar, norms, x_cpu_dec, kv_cpu);
        }
        cpu_dec_p50 = (double)(now_us() - t0) / 1000.0 / (double)n_decode;
    }

    /* Re-assert DCVS_v3 Turbo boost right before CDSP timing */
    reassert_turbo_boost(r);

    /* ---- Prefill CDSP (steady-state over rounds, 1st run verified against CPU) ---- */
    dma_buf_t prefill_scratch_b;
    memset(&prefill_scratch_b, 0, sizeof(prefill_scratch_b));
    int has_prefill_scratch = 0;
    if (!disable_hmx && !force_tok1 && n_prefill >= 8u) {
        uint32_t hmx_b = (n_prefill >= 96u) ? 128u : ((n_prefill >= 48u) ? 64u : 32u);
        size_t attn_need = (size_t)hmx_b * (2u * dim + 2u * kv_dim) * sizeof(float) + 512u;
        size_t ffn_need  = (size_t)hmx_b * (2u * hidden) * sizeof(float) + 512u;
        size_t union_sz  = (attn_need > ffn_need) ? attn_need : ffn_need;
        size_t act_bytes = (size_t)hmx_b * dim * sizeof(float) + union_sz
                         + 6u * (size_t)max_seq * sizeof(float) + 8192u;
        act_bytes = (act_bytes + 16383u) & ~(size_t)16383u;
        if (dma_buf_alloc(r, &prefill_scratch_b, act_bytes, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) return -1;
        has_prefill_scratch = 1;
    }
    dma_buf_t ins[5] = { cfg_b, attn_b, ffn_b, norms_b, ffn_down_b };
    uint32_t n_in = split_ffn ? 5u : 4u;
    dma_buf_t outs[4] = { hidden_b, kv_b, st_b, prefill_scratch_b };
    uint32_t n_out_pre = has_prefill_scratch ? 4u : 3u;
    erhai_llm_step_stats_t *st = (erhai_llm_step_stats_t *)st_b.buf;

    double *pre_wall_ms = (double *)malloc((size_t)rounds * sizeof(double));
    double *pre_pure_ms = (double *)malloc((size_t)rounds * sizeof(double));
    erhai_llm_accuracy_t acc_pre;
    memset(&acc_pre, 0, sizeof(acc_pre));
    uint32_t pre_vtcm = 0u;
    uint64_t pre_prof[ERHAI_PROF_COUNT];
    memset(pre_prof, 0, sizeof(pre_prof));
    for (int rd = 0; rd < rounds; ++rd) {
        cfg->seq_pos = 0u;
        cfg->n_tokens = n_prefill;
        cfg->decode_steps = 1u;
        cfg->n_threads = prefill_threads;
        memcpy(hidden_b.buf, prompt_in, (size_t)n_prefill * dim * sizeof(float));
        memset(kv_b.buf, 0, kv_cnt * sizeof(uint16_t));
        t0 = now_us();
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, n_out_pre) != 0) return -1;
        pre_wall_ms[rd] = (double)(now_us() - t0) / 1000.0;
        pre_pure_ms[rd] = (double)st->dsp_ticks / 19200.0;
        pre_vtcm = st->vtcm_used_bytes;
        if (rd == rounds - 1) {
            memcpy(pre_prof, st->prof_ticks, sizeof(pre_prof));
        }
        if (rd == 0) {
            acc_pre = erhai_llm_compare_f32(
                x_cpu + (size_t)(n_prefill - 1u) * dim,
                (const float *)hidden_b.buf + (size_t)(n_prefill - 1u) * dim, dim);
        }
    }
    qsort(pre_wall_ms, (size_t)rounds, sizeof(double), cmp_double);
    qsort(pre_pure_ms, (size_t)rounds, sizeof(double), cmp_double);
    double pre_wall_p50 = pct_sorted(pre_wall_ms, rounds, 50.0);
    double pre_pure_p50 = pct_sorted(pre_pure_ms, rounds, 50.0);
    double prefill_flops = (double)n_layers * (double)n_prefill * 2.0 *
        ((double)dim * dim * 2.0 + (double)kv_dim * dim * 2.0 + (double)hidden * dim * 3.0);
    double pre_tflops = (pre_pure_p50 > 0.0) ? (prefill_flops / (pre_pure_p50 * 1e9)) : 0.0;
    const char *mode_tag = force_tok1 ? "TOK1" : (disable_hmx ? "HVX" : "HMX");

    printf("  [PREFILL %u tok, %s, %s, %uT] CPU-NEON: TTFT=%.2f ms (%.2f tok/s) | CDSP: TTFT=%.2f ms (%.2f tok/s, pure=%.2f ms / %.2f tok/s, eff=%.2f TFLOPS) | cos=%.6f rmse=%.2e max_err=%.2e vtcm=%uB\n",
           n_prefill, use_v128 ? "V128" : "Planar", mode_tag, prefill_threads,
           cpu_prefill_ms, (double)n_prefill * 1000.0 / cpu_prefill_ms,
           pre_wall_p50, (double)n_prefill * 1000.0 / pre_wall_p50,
           pre_pure_p50, (pre_pure_p50 > 0.0) ? ((double)n_prefill * 1000.0 / pre_pure_p50) : 0.0,
           pre_tflops,
           acc_pre.cosine_sim, acc_pre.rmse, acc_pre.max_abs_err, pre_vtcm);
    {
        double pl_div = 19200.0 * (double)n_layers; /* ticks -> ms per layer */
        double p_qkv = (double)pre_prof[ERHAI_PROF_QKV] / pl_div;
        double p_o   = (double)pre_prof[ERHAI_PROF_OPROJ] / pl_div;
        double p_gu  = (double)pre_prof[ERHAI_PROF_GATE_UP] / pl_div;
        double p_dn  = (double)pre_prof[ERHAI_PROF_DOWN] / pl_div;
        double p_rms = (double)pre_prof[ERHAI_PROF_RMSNORM] / pl_div;
        double p_rk  = (double)pre_prof[ERHAI_PROF_ROPE_KV] / pl_div;
        double p_att = (double)pre_prof[ERHAI_PROF_ATTN] / pl_div;
        double p_swi = (double)pre_prof[ERHAI_PROF_SWIGLU] / pl_div;
        double p_res = (double)pre_prof[ERHAI_PROF_RESIDUAL] / pl_div;
        double p_syn = (double)pre_prof[ERHAI_PROF_SYNC] / pl_div;
        printf("    Prefill Prof/layer (ms): GEMM=%.2f (QKV=%.2f O=%.2f GateUp=%.2f Down=%.2f) | NonGEMM=%.2f (RMS=%.2f RoPE+KV=%.2f Attn=%.2f SwiGLU=%.2f Res=%.2f) | Sync=%.2f\n",
               p_qkv + p_o + p_gu + p_dn, p_qkv, p_o, p_gu, p_dn,
               p_rms + p_rk + p_att + p_swi + p_res, p_rms, p_rk, p_att, p_swi, p_res, p_syn);
    }
    if (!erhai_acc_ok(acc_pre, 0.999)) {
        fprintf(stderr, "FAIL: Prefill accuracy (nonfinite=%u cos=%.6f rmse=%.2e)!\n",
                acc_pre.nonfinite_count, acc_pre.cosine_sim, acc_pre.rmse);
        return -1;
    }

    if (n_decode > 0u) {
        /* ---- Decode A: Single-Step (1 INVOKE per token) ---- */
        cfg->n_threads = (decode_threads > 0u) ? decode_threads : 4u;
        double *dsp_wall_ms = (double *)malloc((size_t)rounds * sizeof(double));
        double *dsp_pure_ms = (double *)malloc((size_t)rounds * sizeof(double));
        double *multi_wall_ms = (double *)malloc((size_t)rounds * sizeof(double));
        double *multi_pure_ms = (double *)malloc((size_t)rounds * sizeof(double));
        double last_cos = 1.0, last_rmse = 0.0, last_max = 0.0;
        double multi_cos = 1.0, multi_rmse = 0.0;
        uint64_t total_wbytes = 0;
        uint64_t prof_sum[ERHAI_PROF_COUNT];
        memset(prof_sum, 0, sizeof(prof_sum));

        /* Save post-prefill KV cache snapshot so multi-step Decode starts from identical state */
        uint16_t *kv_post_pre = (uint16_t *)malloc(kv_cnt * sizeof(uint16_t));
        memcpy(kv_post_pre, kv_b.buf, kv_cnt * sizeof(uint16_t));

        hidden_b.len = dim * sizeof(float);
        for (int rd = 0; rd < rounds; ++rd) {
            memcpy(hidden_b.buf, dec_in, dim * sizeof(float));
            memcpy(kv_b.buf, kv_post_pre, kv_cnt * sizeof(uint16_t));
            uint64_t rd_wall_us = 0;
            uint64_t rd_ticks = 0;
            for (uint32_t d = 0; d < n_decode; ++d) {
                cfg->seq_pos = n_prefill + d;
                cfg->n_tokens = 1u;
                cfg->decode_steps = 1u;
                t0 = now_us();
                if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, 3) != 0) return -1;
                rd_wall_us += (now_us() - t0);
                rd_ticks += st->dsp_ticks;
                total_wbytes = st->weight_bytes_read;
                for (uint32_t pi = 0; pi < ERHAI_PROF_COUNT; ++pi) {
                    prof_sum[pi] += st->prof_ticks[pi];
                }
            }
            dsp_wall_ms[rd] = (double)rd_wall_us / 1000.0 / (double)n_decode;
            dsp_pure_ms[rd] = (double)rd_ticks / 19200.0 / (double)n_decode;

            erhai_llm_accuracy_t acc_dec = erhai_llm_compare_f32(x_cpu_dec, (const float *)hidden_b.buf, dim);
            last_cos = acc_dec.cosine_sim; last_rmse = acc_dec.rmse; last_max = acc_dec.max_abs_err;
            if (!erhai_acc_ok(acc_dec, 0.999)) {
                fprintf(stderr, "FAIL: Decode round %d accuracy (nonfinite=%u cos=%.6f rmse=%.2e)!\n",
                        rd, acc_dec.nonfinite_count, acc_dec.cosine_sim, acc_dec.rmse);
                return -1;
            }
        }

        /* ---- Decode B: Multi-Step Autoregressive (1 INVOKE for n_decode tokens) ---- */
        for (int rd = 0; rd < rounds; ++rd) {
            memcpy(hidden_b.buf, dec_in, dim * sizeof(float));
            memcpy(kv_b.buf, kv_post_pre, kv_cnt * sizeof(uint16_t));
            cfg->seq_pos = n_prefill;
            cfg->n_tokens = 1u;
            cfg->decode_steps = n_decode;
            t0 = now_us();
            if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, 3) != 0) return -1;
            multi_wall_ms[rd] = (double)(now_us() - t0) / 1000.0 / (double)n_decode;
            multi_pure_ms[rd] = (double)st->dsp_ticks / 19200.0 / (double)n_decode;
            if (rd == 0) {
                erhai_llm_accuracy_t acc_m = erhai_llm_compare_f32(x_cpu_dec, (const float *)hidden_b.buf, dim);
                multi_cos = acc_m.cosine_sim;
                multi_rmse = acc_m.rmse;
                if (!erhai_acc_ok(acc_m, 0.999)) {
                    fprintf(stderr, "FAIL: Multi-step Decode accuracy (nonfinite=%u cos=%.6f rmse=%.2e)!\n",
                            acc_m.nonfinite_count, acc_m.cosine_sim, acc_m.rmse);
                    return -1;
                }
            }
        }

        qsort(dsp_wall_ms, (size_t)rounds, sizeof(double), cmp_double);
        qsort(dsp_pure_ms, (size_t)rounds, sizeof(double), cmp_double);
        qsort(multi_wall_ms, (size_t)rounds, sizeof(double), cmp_double);
        qsort(multi_pure_ms, (size_t)rounds, sizeof(double), cmp_double);

        double wall_p50 = pct_sorted(dsp_wall_ms, rounds, 50.0);
        double wall_min = dsp_wall_ms[0], wall_p95 = pct_sorted(dsp_wall_ms, rounds, 95.0);
        double pure_p50 = pct_sorted(dsp_pure_ms, rounds, 50.0);
        double mwall_p50 = pct_sorted(multi_wall_ms, rounds, 50.0);
        double mwall_min = multi_wall_ms[0], mwall_p95 = pct_sorted(multi_wall_ms, rounds, 95.0);
        double mpure_p50 = pct_sorted(multi_pure_ms, rounds, 50.0);
        double layer_wall_us = wall_p50 * 1000.0 / (double)n_layers;
        double layer_pure_us = pure_p50 * 1000.0 / (double)n_layers;
        double eff_bw_gbs = (pure_p50 > 0.0) ? ((double)total_wbytes / (pure_p50 * 1e6)) : 0.0;
        double meff_bw_gbs = (mpure_p50 > 0.0) ? ((double)total_wbytes / (mpure_p50 * 1e6)) : 0.0;

        printf("  [DECODE %d rounds x %u tok]\n", rounds, n_decode);
        printf("    CPU-NEON        : P50=%.2f ms/tok (%.2f tok/s)\n", cpu_dec_p50, 1000.0 / cpu_dec_p50);
        printf("    CDSP-1step      : Min=%.2f  P50=%.2f  P95=%.2f ms/tok (%.2f tok/s) | pureDSP=%.2f ms/tok (%.2f tok/s)\n",
               wall_min, wall_p50, wall_p95, 1000.0 / wall_p50,
               pure_p50, (pure_p50 > 0.0) ? (1000.0 / pure_p50) : 0.0);
        printf("    CDSP-Multi(%2ust): Min=%.2f  P50=%.2f  P95=%.2f ms/tok (%.2f tok/s) | pureDSP=%.2f ms/tok (%.2f tok/s) | eff_BW=%.2f GB/s cos=%.6f rmse=%.2e\n",
               n_decode, mwall_min, mwall_p50, mwall_p95, 1000.0 / mwall_p50,
               mpure_p50, (mpure_p50 > 0.0) ? (1000.0 / mpure_p50) : 0.0,
               meff_bw_gbs, multi_cos, multi_rmse);
        printf("    Per-layer(1step): wall=%.1f us  pureDSP=%.1f us  eff_BW=%.2f GB/s  cos=%.6f rmse=%.2e max_err=%.2e  peak_RSS=%.1f MiB\n",
               layer_wall_us, layer_pure_us, eff_bw_gbs, last_cos, last_rmse, last_max, peak_rss_mib());
        double total_layers_run = (double)rounds * (double)n_decode * (double)n_layers;
        if (total_layers_run > 0.0 && prof_sum[ERHAI_PROF_QKV] > 0u) {
            double u_rms  = (double)prof_sum[ERHAI_PROF_RMSNORM]  / 19.2 / total_layers_run;
            double u_qnt  = (double)prof_sum[ERHAI_PROF_QUANT]    / 19.2 / total_layers_run;
            double u_qkv  = (double)prof_sum[ERHAI_PROF_QKV]      / 19.2 / total_layers_run;
            double u_rope = (double)prof_sum[ERHAI_PROF_ROPE_KV]  / 19.2 / total_layers_run;
            double u_attn = (double)prof_sum[ERHAI_PROF_ATTN]     / 19.2 / total_layers_run;
            double u_opro = (double)prof_sum[ERHAI_PROF_OPROJ]    / 19.2 / total_layers_run;
            double u_gup  = (double)prof_sum[ERHAI_PROF_GATE_UP]  / 19.2 / total_layers_run;
            double u_swig = (double)prof_sum[ERHAI_PROF_SWIGLU]   / 19.2 / total_layers_run;
            double u_down = (double)prof_sum[ERHAI_PROF_DOWN]     / 19.2 / total_layers_run;
            double u_res  = (double)prof_sum[ERHAI_PROF_RESIDUAL] / 19.2 / total_layers_run;
            double u_sync = (double)prof_sum[ERHAI_PROF_SYNC]     / 19.2 / total_layers_run;
            double u_gemv = u_qkv + u_opro + u_gup + u_down;
            double u_non  = u_rms + u_qnt + u_rope + u_attn + u_swig + u_res;
            printf("    Prof/layer (us): GEMV=%.1f (QKV=%.1f O=%.1f GateUp=%.1f Down=%.1f) | NonGEMV=%.1f (RMS=%.1f Quant=%.1f RoPE+KV=%.1f Attn=%.1f SwiGLU=%.1f Res=%.1f) | Sync=%.1f\n",
                   u_gemv, u_qkv, u_opro, u_gup, u_down,
                   u_non, u_rms, u_qnt, u_rope, u_attn, u_swig, u_res, u_sync);
        }

        free(dsp_wall_ms); free(dsp_pure_ms);
        free(multi_wall_ms); free(multi_pure_ms);
        free(kv_post_pre);
    }

    free(attn_planar); free(ffn_planar);
    free(pre_wall_ms); free(pre_pure_ms);
    free(prompt_in); free(x_cpu); free(x_cpu_dec); free(kv_cpu); free(dec_in);
    dma_buf_free(r, &cfg_b); dma_buf_free(r, &attn_b); dma_buf_free(r, &ffn_b);
    if (split_ffn) dma_buf_free(r, &ffn_down_b);
    if (has_prefill_scratch) dma_buf_free(r, &prefill_scratch_b);
    dma_buf_free(r, &norms_b); dma_buf_free(r, &hidden_b); dma_buf_free(r, &kv_b); dma_buf_free(r, &st_b);
    return 0;
}

/* ---- 3. Native GGUF Resident NPU Inference & Benchmark (Qwen2 / Llama Q4_0) ---- */
#define ERHAI_GGML_TYPE_F32  0u
#define ERHAI_GGML_TYPE_F16  1u
#define ERHAI_GGML_TYPE_Q4_0 2u
#define ERHAI_GGML_TYPE_Q8_0 8u
#define ERHAI_GGML_TYPE_Q6_K 14u

static void ggml_q4_0_to_planar(const uint8_t *src, uint8_t *dst, uint32_t N, uint32_t K) {
    uint32_t nb = K >> 5;
    size_t qs_bytes = (size_t)nb * 16u;
    size_t dst_row = qs_bytes + (size_t)nb * 2u;
    size_t src_row = (size_t)nb * 18u;
    for (uint32_t r = 0u; r < N; ++r) {
        const uint8_t *sr = src + (size_t)r * src_row;
        uint8_t *dq = dst + (size_t)r * dst_row;
        uint16_t *dd = (uint16_t *)(dq + qs_bytes);
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *blk = sr + (size_t)b * 18u;
            uint16_t d = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            dd[b] = d;
            memcpy(dq + (size_t)b * 16u, blk + 2u, 16u);
        }
    }
}

static void ggml_dequant_embed_row(const uint8_t *base, uint32_t ggml_type,
                                   uint32_t tok_id, uint32_t dim, float *out) {
    if (ggml_type == ERHAI_GGML_TYPE_Q4_0) {
        uint32_t nb = dim >> 5;
        const uint8_t *row = base + (size_t)tok_id * (size_t)nb * 18u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *blk = row + (size_t)b * 18u;
            uint16_t d_u16 = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float d = erhai_fp16_to_fp32(d_u16);
            const uint8_t *qs = blk + 2u;
            float *dst = out + (size_t)b * 32u;
            for (uint32_t k = 0u; k < 16u; ++k) {
                dst[k]       = (float)((int32_t)(qs[k] & 0x0Fu) - 8) * d;
                dst[k + 16u] = (float)((int32_t)(qs[k] >> 4) - 8) * d;
            }
        }
    } else if (ggml_type == ERHAI_GGML_TYPE_Q8_0) {
        uint32_t nb = dim >> 5;
        const uint8_t *row = base + (size_t)tok_id * (size_t)nb * 34u;
        for (uint32_t b = 0u; b < nb; ++b) {
            const uint8_t *blk = row + (size_t)b * 34u;
            uint16_t d_u16 = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
            float d = erhai_fp16_to_fp32(d_u16);
            const int8_t *qs = (const int8_t *)(blk + 2u);
            float *dst = out + (size_t)b * 32u;
            for (uint32_t k = 0u; k < 32u; ++k) dst[k] = (float)qs[k] * d;
        }
    } else if (ggml_type == ERHAI_GGML_TYPE_F16) {
        const uint16_t *row = (const uint16_t *)base + (size_t)tok_id * dim;
        for (uint32_t k = 0u; k < dim; ++k) out[k] = erhai_fp16_to_fp32(row[k]);
    } else {
        const float *row = (const float *)base + (size_t)tok_id * dim;
        memcpy(out, row, (size_t)dim * sizeof(float));
    }
}

#ifdef __aarch64__
static inline int32_t neon_dot16_s8(int8x16_t a, int8x16_t b) {
#ifdef __ARM_FEATURE_DOTPROD
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), a, b));
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p1 = vmlal_s8(p0, vget_high_s8(a), vget_high_s8(b));
    return vaddvq_s32(vpaddlq_s16(p1));
#endif
}
#endif

static float ggml_dot_q6_k_row_q8(const uint8_t *row, const int8_t *xq, const float *xd, uint32_t dim) {
    uint32_t nblk = dim >> 8;
    float total = 0.0f;
#ifdef __aarch64__
    uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    uint8x16_t m03 = vdupq_n_u8(0x03u);
    int8x16_t  v32 = vdupq_n_s8(32);
#endif
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint8_t *blk = row + (size_t)b * 210u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t  *sc = (const int8_t *)(blk + 192u);
        uint16_t d_u16 = (uint16_t)((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        float d = erhai_fp16_to_fp32(d_u16);
        const int8_t *xb = xq + (size_t)b * 256u;
        const float  *db = xd + (size_t)b * 16u;
        float bsum = 0.0f;
        for (uint32_t n = 0u; n < 2u; ++n) {
            const int8_t *xn = xb + (size_t)n * 128u;
            const float  *dn = db + (size_t)n * 8u;
            for (uint32_t half = 0u; half < 2u; ++half) {
                uint32_t l0 = half * 16u;
#ifdef __aarch64__
                uint8x16_t vql0 = vld1q_u8(ql + l0);
                uint8x16_t vql1 = vld1q_u8(ql + 32u + l0);
                uint8x16_t vqh  = vld1q_u8(qh + l0);
                int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vql0, m0f), vshlq_n_u8(vandq_u8(vqh, m03), 4))), v32);
                int8x16_t w2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vql1, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(vqh, 2), m03), 4))), v32);
                int8x16_t w3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(vqh, 4), m03), 4))), v32);
                int8x16_t w4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vql1, 4), vshlq_n_u8(vshrq_n_u8(vqh, 6), 4))), v32);
                int32_t i0 = neon_dot16_s8(w1, vld1q_s8(xn + l0));
                int32_t i1 = neon_dot16_s8(w2, vld1q_s8(xn + 32u + l0));
                int32_t i2 = neon_dot16_s8(w3, vld1q_s8(xn + 64u + l0));
                int32_t i3 = neon_dot16_s8(w4, vld1q_s8(xn + 96u + l0));
#else
                int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                for (uint32_t l = l0; l < l0 + 16u; ++l) {
                    uint8_t ql0 = ql[l], ql1 = ql[l + 32u], qhv = qh[l];
                    i0 += ((int32_t)((ql0 & 0x0Fu) | ((qhv & 0x03u) << 4)) - 32) * (int32_t)xn[l];
                    i1 += ((int32_t)((ql1 & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4)) - 32) * (int32_t)xn[l + 32u];
                    i2 += ((int32_t)((ql0 >> 4)    | (((qhv >> 4) & 0x03u) << 4)) - 32) * (int32_t)xn[l + 64u];
                    i3 += ((int32_t)((ql1 >> 4)    | (((qhv >> 6) & 0x03u) << 4)) - 32) * (int32_t)xn[l + 96u];
                }
#endif
                bsum += (float)sc[half + 0u] * dn[half + 0u] * (float)i0
                      + (float)sc[half + 2u] * dn[half + 2u] * (float)i1
                      + (float)sc[half + 4u] * dn[half + 4u] * (float)i2
                      + (float)sc[half + 6u] * dn[half + 6u] * (float)i3;
            }
            ql += 64u;
            qh += 32u;
            sc += 8u;
        }
        total += d * bsum;
    }
    return total;
}

static float ggml_dot_q4_0_row(const uint8_t *row, const float *x, uint32_t dim) {
    uint32_t nb = dim >> 5;
    float total = 0.0f;
    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * 18u;
        uint16_t d_u16 = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        float d = erhai_fp16_to_fp32(d_u16);
        const uint8_t *qs = blk + 2u;
        const float *xb = x + (size_t)b * 32u;
        float s = 0.0f;
        for (uint32_t k = 0u; k < 16u; ++k) {
            s += (float)((int32_t)(qs[k] & 0x0Fu) - 8) * xb[k];
            s += (float)((int32_t)(qs[k] >> 4) - 8) * xb[k + 16u];
        }
        total += d * s;
    }
    return total;
}

#define ERHAI_LM_HEAD_THREADS 8u
typedef struct {
    const uint8_t *w_base;
    uint32_t       w_type;
    uint32_t       vocab;
    uint32_t       dim;
    const float   *x;
    int8_t        *xq;
    float         *xd;
    uint32_t       best_id[ERHAI_LM_HEAD_THREADS];
    float          best_val[ERHAI_LM_HEAD_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t  cv_go;
    pthread_cond_t  cv_done;
    uint32_t        gen;
    uint32_t        pending;
    int             stop;
    pthread_t       th[ERHAI_LM_HEAD_THREADS];
    uint32_t        tids[ERHAI_LM_HEAD_THREADS];
    uint32_t        nth;
} lm_head_pool_t;

typedef struct {
    lm_head_pool_t *pool;
    uint32_t        tid;
} lm_head_arg_t;

static void *lm_head_worker(void *varg) {
    lm_head_arg_t *a = (lm_head_arg_t *)varg;
    lm_head_pool_t *p = a->pool;
    uint32_t tid = a->tid;
    free(a);
    uint32_t my_gen = 0u;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && p->gen == my_gen) {
            pthread_cond_wait(&p->cv_go, &p->mu);
        }
        if (p->stop) {
            pthread_mutex_unlock(&p->mu);
            return NULL;
        }
        my_gen = p->gen;
        pthread_mutex_unlock(&p->mu);

        uint32_t chunk = (p->vocab + p->nth - 1u) / p->nth;
        uint32_t r0 = tid * chunk;
        uint32_t r1 = r0 + chunk;
        if (r1 > p->vocab) r1 = p->vocab;

        uint32_t bid = r0;
        float bval = -1e30f;
        if (p->w_type == ERHAI_GGML_TYPE_Q6_K) {
            size_t row_bytes = (size_t)(p->dim >> 8) * 210u;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint8_t *rp = p->w_base + (size_t)r * row_bytes;
                if (r + 2u < r1) __builtin_prefetch(rp + 2u * row_bytes, 0, 0);
                float v = ggml_dot_q6_k_row_q8(rp, p->xq, p->xd, p->dim);
                if (v > bval) { bval = v; bid = r; }
            }
        } else if (p->w_type == ERHAI_GGML_TYPE_Q4_0) {
            size_t row_bytes = (size_t)(p->dim >> 5) * 18u;
            for (uint32_t r = r0; r < r1; ++r) {
                float v = ggml_dot_q4_0_row(p->w_base + (size_t)r * row_bytes, p->x, p->dim);
                if (v > bval) { bval = v; bid = r; }
            }
        } else if (p->w_type == ERHAI_GGML_TYPE_F16) {
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t *wr = (const uint16_t *)p->w_base + (size_t)r * p->dim;
                float v = 0.0f;
                for (uint32_t k = 0u; k < p->dim; ++k) v += erhai_fp16_to_fp32(wr[k]) * p->x[k];
                if (v > bval) { bval = v; bid = r; }
            }
        } else {
            for (uint32_t r = r0; r < r1; ++r) {
                const float *wr = (const float *)p->w_base + (size_t)r * p->dim;
                float v = 0.0f;
                for (uint32_t k = 0u; k < p->dim; ++k) v += wr[k] * p->x[k];
                if (v > bval) { bval = v; bid = r; }
            }
        }
        p->best_id[tid] = bid;
        p->best_val[tid] = bval;

        pthread_mutex_lock(&p->mu);
        if (--p->pending == 0u) pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
}

static void lm_head_pool_init(lm_head_pool_t *p, const uint8_t *w_base, uint32_t w_type,
                              uint32_t vocab, uint32_t dim, uint32_t nth) {
    memset(p, 0, sizeof(*p));
    p->w_base = w_base;
    p->w_type = w_type;
    p->vocab = vocab;
    p->dim = dim;
    p->xq = (int8_t *)malloc((size_t)dim);
    p->xd = (float *)malloc((size_t)((dim >> 4) + 1u) * sizeof(float));
    p->nth = (nth > 0u && nth <= ERHAI_LM_HEAD_THREADS) ? nth : ERHAI_LM_HEAD_THREADS;
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_go, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    for (uint32_t t = 0u; t < p->nth; ++t) {
        lm_head_arg_t *a = (lm_head_arg_t *)malloc(sizeof(*a));
        a->pool = p;
        a->tid = t;
        pthread_create(&p->th[t], NULL, lm_head_worker, a);
    }
}

static void lm_head_pool_destroy(lm_head_pool_t *p) {
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
    for (uint32_t t = 0u; t < p->nth; ++t) pthread_join(p->th[t], NULL);
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->cv_go);
    pthread_cond_destroy(&p->cv_done);
    free(p->xq);
    free(p->xd);
}

static uint32_t lm_head_argmax(lm_head_pool_t *p, const float *x_in,
                               const float *out_norm_w, float *x_tmp, float eps,
                               float *out_max_logit) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < p->dim; ++i) ss += (double)x_in[i] * (double)x_in[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)p->dim) + eps);
    for (uint32_t i = 0u; i < p->dim; ++i) x_tmp[i] = x_in[i] * inv * out_norm_w[i];
    /* Quantize x_tmp per 16-elem sub-block for NEON int8 Q6_K lm_head */
    uint32_t nb16 = p->dim >> 4;
    for (uint32_t b = 0u; b < nb16; ++b) {
        const float *xb = x_tmp + (size_t)b * 16u;
        float amax = 0.0f;
        for (uint32_t k = 0u; k < 16u; ++k) {
            float a = fabsf(xb[k]);
            if (a > amax) amax = a;
        }
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        p->xd[b] = d;
        int8_t *dst = p->xq + (size_t)b * 16u;
        for (uint32_t k = 0u; k < 16u; ++k) {
            int v = (int)lrintf(xb[k] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            dst[k] = (int8_t)v;
        }
    }
    pthread_mutex_lock(&p->mu);
    p->x = x_tmp;
    p->pending = p->nth;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    while (p->pending > 0u) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);

    uint32_t bid = p->best_id[0];
    float bval = p->best_val[0];
    for (uint32_t t = 1u; t < p->nth; ++t) {
        if (p->best_val[t] > bval) {
            bval = p->best_val[t];
            bid = p->best_id[t];
        }
    }
    if (out_max_logit) *out_max_logit = bval;
    return bid;
}

static void ggml_dequant_q6_k_row(const uint8_t *row, uint32_t dim, float *out) {
    uint32_t nblk = dim >> 8;
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint8_t *blk = row + (size_t)b * 210u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128u;
        const int8_t  *sc = (const int8_t *)(blk + 192u);
        uint16_t d_u16 = (uint16_t)((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        float d = erhai_fp16_to_fp32(d_u16);
        float *yb = out + (size_t)b * 256u;
        for (uint32_t n = 0u; n < 2u; ++n) {
            float *yn = yb + (size_t)n * 128u;
            for (uint32_t l = 0u; l < 32u; ++l) {
                uint32_t is = l >> 4;
                uint8_t ql0 = ql[l], ql1 = ql[l + 32u], qhv = qh[l];
                int32_t q1 = (int32_t)((ql0 & 0x0Fu) | ((qhv & 0x03u) << 4)) - 32;
                int32_t q2 = (int32_t)((ql1 & 0x0Fu) | (((qhv >> 2) & 0x03u) << 4)) - 32;
                int32_t q3 = (int32_t)((ql0 >> 4)    | (((qhv >> 4) & 0x03u) << 4)) - 32;
                int32_t q4 = (int32_t)((ql1 >> 4)    | (((qhv >> 6) & 0x03u) << 4)) - 32;
                yn[l +  0u] = d * (float)sc[is + 0u] * (float)q1;
                yn[l + 32u] = d * (float)sc[is + 2u] * (float)q2;
                yn[l + 64u] = d * (float)sc[is + 4u] * (float)q3;
                yn[l + 96u] = d * (float)sc[is + 6u] * (float)q4;
            }
            ql += 64u;
            qh += 32u;
            sc += 8u;
        }
    }
}

static void ggml_dequant_any_row(const uint8_t *base, uint32_t ggml_type,
                                 uint32_t row_id, uint32_t dim, float *out) {
    if (ggml_type == ERHAI_GGML_TYPE_Q6_K) {
        size_t row_bytes = (size_t)(dim >> 8) * 210u;
        ggml_dequant_q6_k_row(base + (size_t)row_id * row_bytes, dim, out);
    } else {
        ggml_dequant_embed_row(base, ggml_type, row_id, dim, out);
    }
}

typedef struct {
    const uint8_t *src;
    uint32_t       src_type;
    uint8_t       *dst_v128;
    uint32_t       vocab;
    uint32_t       vocab_pad;
    uint32_t       dim;
    uint32_t       dst_quant;
    uint32_t       g0;
    uint32_t       g1;
} lm_repack_task_t;

static void *lm_repack_v128_worker(void *varg) {
    const lm_repack_task_t *t = (const lm_repack_task_t *)varg;
    uint32_t dim = t->dim;
    uint32_t nb = dim >> 5;
    uint32_t nb_full = nb & ~31u;
    uint32_t tail_sub = (nb & 31u) >> 3;
    size_t group_bytes = erhai_llm_v128_group_bytes(dim, t->dst_quant);
    float *rows = (float *)malloc((size_t)4u * dim * sizeof(float));
    if (!rows) return NULL;

    for (uint32_t g = t->g0; g < t->g1; ++g) {
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            uint32_t r = (g << 2) + rr;
            float *rf = rows + (size_t)rr * dim;
            if (r < t->vocab) {
                ggml_dequant_any_row(t->src, t->src_type, r, dim, rf);
            } else {
                memset(rf, 0, (size_t)dim * sizeof(float));
            }
        }
        uint8_t *out = t->dst_v128 + (size_t)g * group_bytes;
        if (t->dst_quant == ERHAI_QUANT_Q4_0) {
            uint16_t d_blk[4][32];
            uint8_t  q_blk[4][32 * 16];
            for (uint32_t b0 = 0u; b0 < nb; b0 += 32u) {
                uint32_t ncur = (b0 < nb_full) ? 32u : (tail_sub * 8u);
                uint32_t nsub = (b0 < nb_full) ? 4u  : tail_sub;
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    const float *rf = rows + (size_t)rr * dim;
                    for (uint32_t bi = 0u; bi < ncur; ++bi) {
                        const float *xb = rf + (size_t)(b0 + bi) * 32u;
                        float amax = 0.0f;
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            float a = fabsf(xb[k]);
                            if (a > amax) amax = a;
                        }
                        float d = amax / 7.0f;
                        float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
                        d_blk[rr][bi] = erhai_fp32_to_fp16(d);
                        uint8_t *qd = q_blk[rr] + (size_t)bi * 16u;
                        for (uint32_t k = 0u; k < 16u; ++k) {
                            int q0 = (int)lrintf(xb[k] * id) + 8;
                            int q1 = (int)lrintf(xb[k + 16u] * id) + 8;
                            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                            qd[k] = (uint8_t)((uint32_t)q0 | ((uint32_t)q1 << 4));
                        }
                    }
                    for (uint32_t bi = ncur; bi < 32u; ++bi) d_blk[rr][bi] = 0u;
                    memcpy(out, d_blk[rr], 64u);
                    out += 64u;
                }
                for (uint32_t m = 0u; m < nsub; ++m) {
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        memcpy(out, q_blk[rr] + (size_t)m * 128u, 128u);
                        out += 128u;
                    }
                }
            }
        } else {
            uint16_t d_blk[4][32];
            int8_t   q_blk[4][32 * 32];
            for (uint32_t b0 = 0u; b0 < nb; b0 += 32u) {
                uint32_t ncur = (b0 < nb_full) ? 32u : (tail_sub * 8u);
                uint32_t nsub = (b0 < nb_full) ? 8u  : (tail_sub * 2u);
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    const float *rf = rows + (size_t)rr * dim;
                    for (uint32_t bi = 0u; bi < ncur; ++bi) {
                        const float *xb = rf + (size_t)(b0 + bi) * 32u;
                        float amax = 0.0f;
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            float a = fabsf(xb[k]);
                            if (a > amax) amax = a;
                        }
                        float d = amax / 127.0f;
                        float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
                        d_blk[rr][bi] = erhai_fp32_to_fp16(d);
                        int8_t *qd = q_blk[rr] + (size_t)bi * 32u;
                        for (uint32_t k = 0u; k < 32u; ++k) {
                            int qv = (int)lrintf(xb[k] * id);
                            if (qv < -127) qv = -127; else if (qv > 127) qv = 127;
                            qd[k] = (int8_t)qv;
                        }
                    }
                    for (uint32_t bi = ncur; bi < 32u; ++bi) d_blk[rr][bi] = 0u;
                    memcpy(out, d_blk[rr], 64u);
                    out += 64u;
                }
                for (uint32_t m = 0u; m < nsub; ++m) {
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        memcpy(out, q_blk[rr] + (size_t)m * 128u, 128u);
                        out += 128u;
                    }
                }
            }
        }
    }
    free(rows);
    return NULL;
}

static void repack_lm_head_to_v128_mt(const uint8_t *src, uint32_t src_type,
                                      uint8_t *dst_v128, uint32_t vocab, uint32_t vocab_pad,
                                      uint32_t dim, uint32_t dst_quant, uint32_t nth) {
    if (src_type == ERHAI_GGML_TYPE_Q4_0 && dst_quant == ERHAI_QUANT_Q4_0 && vocab == vocab_pad) {
        erhai_llm_repack_ggml_q4_0_to_v128(src, dst_v128, vocab, dim);
        return;
    }
    uint32_t n_groups = vocab_pad >> 2;
    if (nth < 1u) nth = 1u;
    if (nth > ERHAI_LM_HEAD_THREADS) nth = ERHAI_LM_HEAD_THREADS;
    if (n_groups < nth) nth = n_groups ? n_groups : 1u;
    pthread_t th[ERHAI_LM_HEAD_THREADS];
    lm_repack_task_t tasks[ERHAI_LM_HEAD_THREADS];
    uint32_t chunk = (n_groups + nth - 1u) / nth;
    for (uint32_t i = 0u; i < nth; ++i) {
        uint32_t g0 = i * chunk;
        uint32_t g1 = g0 + chunk;
        if (g0 > n_groups) g0 = n_groups;
        if (g1 > n_groups) g1 = n_groups;
        tasks[i].src = src;
        tasks[i].src_type = src_type;
        tasks[i].dst_v128 = dst_v128;
        tasks[i].vocab = vocab;
        tasks[i].vocab_pad = vocab_pad;
        tasks[i].dim = dim;
        tasks[i].dst_quant = dst_quant;
        tasks[i].g0 = g0;
        tasks[i].g1 = g1;
        pthread_create(&th[i], NULL, lm_repack_v128_worker, &tasks[i]);
    }
    for (uint32_t i = 0u; i < nth; ++i) pthread_join(th[i], NULL);
}

static int run_gguf_npu(llm_rpc_t *r, const char *gguf_path,
                        int bench_gguf, const char *prompt, const char *sys_prompt,
                        int raw_prompt, uint32_t max_new_tokens,
                        uint32_t n_prefill, uint32_t n_decode, int rounds,
                        uint32_t prefill_threads, uint32_t decode_threads,
                        int disable_hmx, int verify_cpu, int lm_head_mode) {
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open GGUF %s: %s\n", gguf_path, strerror(errno));
        return -1;
    }
    struct stat st_file;
    if (fstat(fd, &st_file) != 0 || st_file.st_size < 64) {
        close(fd);
        return -1;
    }
    size_t fsize = (size_t)st_file.st_size;
    const uint8_t *fmap = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (fmap == MAP_FAILED) {
        fprintf(stderr, "mmap failed for %s: %s\n", gguf_path, strerror(errno));
        return -1;
    }

    erhai_gguf_t g;
    if (erhai_gguf_parse(fmap, fsize, &g) != 0) {
        fprintf(stderr, "GGUF parse failed for %s\n", gguf_path);
        munmap((void *)fmap, fsize);
        return -1;
    }
    const uint8_t *data_base = fmap + g.data_offset;
    uint32_t dim = g.dim, hidden = g.hidden_dim, n_layers = g.n_layers;
    uint32_t n_heads = g.n_heads, n_kv = g.n_kv_heads;
    if (!dim || !hidden || !n_layers || !n_heads || !n_kv) {
        fprintf(stderr, "GGUF missing required model dims\n");
        erhai_gguf_free(&g); munmap((void *)fmap, fsize);
        return -1;
    }
    uint32_t hd = dim / n_heads;
    uint32_t kv_dim = n_kv * hd;
    int is_qwen = (strncmp(g.arch, "qwen", 4) == 0);
    int has_qkv_bias = (erhai_gguf_find_tensor(&g, "blk.0.attn_q.bias") != NULL);

    const erhai_gguf_tensor_t *t_emb = erhai_gguf_find_tensor(&g, "token_embd.weight");
    const erhai_gguf_tensor_t *t_out_norm = erhai_gguf_find_tensor(&g, "output_norm.weight");
    const erhai_gguf_tensor_t *t_out_w = erhai_gguf_find_tensor(&g, "output.weight");
    if (!t_out_w) t_out_w = t_emb;
    if (!t_emb || !t_out_norm || !t_out_w) {
        fprintf(stderr, "GGUF missing token_embd/output_norm/output tensors\n");
        erhai_gguf_free(&g); munmap((void *)fmap, fsize);
        return -1;
    }
    uint32_t vocab = (uint32_t)t_emb->dims[1];

    uint32_t use_v128 = erhai_llm_can_v128_4row_quant(dim, dim, ERHAI_QUANT_Q4_0) &&
                        erhai_llm_can_v128_4row_quant(kv_dim, dim, ERHAI_QUANT_Q4_0) &&
                        erhai_llm_can_v128_4row_quant(hidden, dim, ERHAI_QUANT_Q4_0) &&
                        erhai_llm_can_v128_4row_quant(dim, hidden, ERHAI_QUANT_Q4_0);
    uint32_t w_layout = use_v128 ? ERHAI_LAYOUT_V128_4ROW : ERHAI_LAYOUT_PLANAR;

    size_t sz_wq = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, w_layout);
    size_t sz_wk = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, w_layout);
    size_t sz_wv = erhai_llm_matrix_bytes(kv_dim, dim, ERHAI_QUANT_Q4_0, w_layout);
    size_t sz_wo = erhai_llm_matrix_bytes(dim, dim, ERHAI_QUANT_Q4_0, w_layout);
    size_t attn_layer_sz = sz_wq + sz_wk + sz_wv + sz_wo;

    size_t sz_wg = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, w_layout);
    size_t sz_wu = erhai_llm_matrix_bytes(hidden, dim, ERHAI_QUANT_Q4_0, w_layout);
    size_t sz_wd = erhai_llm_matrix_bytes(dim, hidden, ERHAI_QUANT_Q4_0, w_layout);
    size_t ffn_up_layer_sz = sz_wg + sz_wu;

    size_t total_attn_sz = (size_t)n_layers * attn_layer_sz;
    size_t total_ffn_up_sz = (size_t)n_layers * ffn_up_layer_sz;
    size_t total_ffn_dn_sz = (size_t)n_layers * sz_wd;
    double total_mib = (double)(total_attn_sz + total_ffn_up_sz + total_ffn_dn_sz) / (1024.0 * 1024.0);

    printf("[GGUF-NPU] arch=%s dim=%u kv_dim=%u hidden=%u layers=%u heads=%u/%u vocab=%u theta=%.1f eps=%.1e qkv_bias=%d rope_neox=%d layout=%s\n",
           g.arch[0] ? g.arch : "unknown", dim, kv_dim, hidden, n_layers, n_heads, n_kv, vocab,
           g.rope_theta, g.rms_eps, has_qkv_bias, is_qwen, use_v128 ? "V128_4ROW" : "PLANAR");
    printf("[GGUF-NPU] 100%% Resident %u-Layer DMA: attn=%.1f MiB, ffn_up=%.1f MiB, ffn_down=%.1f MiB (total=%.1f MiB, zero padding)\n",
           n_layers, (double)total_attn_sz / (1024.0 * 1024.0),
           (double)total_ffn_up_sz / (1024.0 * 1024.0),
           (double)total_ffn_dn_sz / (1024.0 * 1024.0), total_mib);

    uint32_t max_seq = 512u;
    if (n_prefill + n_decode + 64u > max_seq) max_seq = n_prefill + n_decode + 64u;
    if (max_new_tokens + 256u > max_seq) max_seq = max_new_tokens + 256u;

    uint32_t lm_vocab_pad = (vocab + 3u) & ~3u;
    uint32_t lm_quant = (lm_head_mode == 1) ? ERHAI_QUANT_Q8_0 : ERHAI_QUANT_Q4_0;
    int use_cdsp_lm_head = (lm_head_mode != 2) && erhai_llm_can_v128_4row_quant(lm_vocab_pad, dim, lm_quant);
    size_t lm_head_sz = use_cdsp_lm_head
                      ? erhai_llm_matrix_bytes(lm_vocab_pad, dim, lm_quant, ERHAI_LAYOUT_V128_4ROW)
                      : 0u;

    size_t norms_cnt = (size_t)2u * n_layers * dim + (size_t)2u * max_seq * (hd / 2u);
    if (has_qkv_bias) {
        norms_cnt += (size_t)n_layers * (dim + 2u * kv_dim);
    }
    size_t out_norm_off = norms_cnt;
    norms_cnt += (size_t)dim;
    size_t kv_cnt = (size_t)n_layers * 2u * max_seq * kv_dim;
    uint32_t max_batch_tok = (n_prefill > 256u) ? n_prefill : 256u;

    dma_buf_t cfg_b = {0}, attn_b = {0}, ffn_b = {0}, ffn_dn_b = {0}, lm_head_b = {0}, emb_b = {0};
    dma_buf_t norms_b = {0}, hidden_b = {0}, kv_b = {0}, st_b = {0}, scratch_b = {0}, tok_out_b = {0};
    if (dma_buf_alloc(r, &cfg_b, sizeof(erhai_llm_step_cfg_t), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &attn_b, total_attn_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &ffn_b, total_ffn_up_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &ffn_dn_b, total_ffn_dn_sz, SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &norms_b, norms_cnt * sizeof(float), SM8750_FASTRPC_MAP_READ) != 0 ||
        dma_buf_alloc(r, &hidden_b, (size_t)max_batch_tok * dim * sizeof(float), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0 ||
        dma_buf_alloc(r, &kv_b, kv_cnt * sizeof(uint16_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0 ||
        dma_buf_alloc(r, &st_b, sizeof(erhai_llm_step_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) != 0) {
        fprintf(stderr, "[GGUF-NPU] DMA allocation failed\n");
        if (st_b.buf) dma_buf_free(r, &st_b);
        if (kv_b.buf) dma_buf_free(r, &kv_b);
        if (hidden_b.buf) dma_buf_free(r, &hidden_b);
        if (norms_b.buf) dma_buf_free(r, &norms_b);
        if (ffn_dn_b.buf) dma_buf_free(r, &ffn_dn_b);
        if (ffn_b.buf) dma_buf_free(r, &ffn_b);
        if (attn_b.buf) dma_buf_free(r, &attn_b);
        if (cfg_b.buf) dma_buf_free(r, &cfg_b);
        erhai_gguf_free(&g); munmap((void *)fmap, fsize);
        return -1;
    }
    if (use_cdsp_lm_head) {
        if (dma_buf_alloc(r, &lm_head_b, lm_head_sz, SM8750_FASTRPC_MAP_READ) != 0) {
            fprintf(stderr, "[GGUF-NPU] warn: lm_head DMA alloc (%.1f MiB) failed, falling back to CPU lm_head\n",
                    (double)lm_head_sz / (1024.0 * 1024.0));
            use_cdsp_lm_head = 0;
        }
    }

    uint32_t emb_quant = 0xFFFFFFFFu;
    size_t emb_row_bytes = 0u;
    if (t_emb->ggml_type == 0u)      { emb_quant = ERHAI_QUANT_F32;  emb_row_bytes = (size_t)dim * sizeof(float); }
    else if (t_emb->ggml_type == 1u) { emb_quant = ERHAI_QUANT_F16;  emb_row_bytes = (size_t)dim * sizeof(uint16_t); }
    else if (t_emb->ggml_type == 2u) { emb_quant = ERHAI_QUANT_Q4_0; emb_row_bytes = (size_t)(dim >> 5) * sizeof(erhai_block_q4_0_t); }
    else if (t_emb->ggml_type == 8u) { emb_quant = ERHAI_QUANT_Q8_0; emb_row_bytes = (size_t)(dim >> 5) * sizeof(erhai_block_q8_0_t); }

    uint32_t max_auto_toks = (n_decode > max_new_tokens) ? n_decode : max_new_tokens;
    if (max_auto_toks < 64u) max_auto_toks = 64u;
    int use_auto_decode = 0;
    if (use_cdsp_lm_head && emb_quant != 0xFFFFFFFFu && emb_row_bytes > 0u && (dim & 31u) == 0u) {
        uint64_t emb_sz64 = (uint64_t)vocab * (uint64_t)emb_row_bytes;
        if (emb_sz64 <= fsize && t_emb->offset <= fsize - emb_sz64 &&
            g.data_offset <= fsize - t_emb->offset - emb_sz64) {
            size_t emb_sz = (size_t)emb_sz64;
            if (dma_buf_alloc(r, &emb_b, emb_sz, SM8750_FASTRPC_MAP_READ) == 0 &&
                dma_buf_alloc(r, &tok_out_b, (size_t)max_auto_toks * sizeof(uint32_t),
                              SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) == 0) {
                memcpy(emb_b.buf, data_base + t_emb->offset, emb_sz);
                use_auto_decode = 1;
            } else {
                if (emb_b.buf) dma_buf_free(r, &emb_b);
                if (tok_out_b.buf) dma_buf_free(r, &tok_out_b);
            }
        }
    }

    size_t prefill_scratch_sz = (size_t)128u * ((size_t)dim + 2u * hidden) * sizeof(float)
                              + (size_t)24u * max_seq * sizeof(float) + 65536u;
    int has_scratch = (dma_buf_alloc(r, &scratch_b, prefill_scratch_sz,
                                     SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) == 0);

    /* Optional CPU reference planar weight buffers when --verify-cpu is requested */
    size_t row_dim_p = erhai_llm_row_bytes(dim, ERHAI_QUANT_Q4_0);
    size_t row_hid_p = erhai_llm_row_bytes(hidden, ERHAI_QUANT_Q4_0);
    size_t sz_wq_p = (size_t)dim * row_dim_p, sz_wk_p = (size_t)kv_dim * row_dim_p;
    size_t sz_wv_p = (size_t)kv_dim * row_dim_p, sz_wo_p = (size_t)dim * row_dim_p;
    size_t sz_wg_p = (size_t)hidden * row_dim_p, sz_wu_p = (size_t)hidden * row_dim_p;
    size_t sz_wd_p = (size_t)dim * row_hid_p;
    size_t attn_p_stride = sz_wq_p + sz_wk_p + sz_wv_p + sz_wo_p;
    size_t ffn_p_stride = sz_wg_p + sz_wu_p + sz_wd_p;
    uint8_t *attn_planar_all = verify_cpu ? (uint8_t *)malloc((size_t)n_layers * attn_p_stride) : NULL;
    uint8_t *ffn_planar_all  = verify_cpu ? (uint8_t *)malloc((size_t)n_layers * ffn_p_stride) : NULL;

    uint64_t t_load0 = now_us();
    float *norms = (float *)norms_b.buf;
    float *rms_att_all = norms;
    float *rms_ffn_all = rms_att_all + (size_t)n_layers * dim;
    float *rcos = rms_ffn_all + (size_t)n_layers * dim;
    float *rsin = rcos + (size_t)max_seq * (hd / 2u);
    float *q_bias_all = has_qkv_bias ? (rsin + (size_t)max_seq * (hd / 2u)) : NULL;
    float *k_bias_all = has_qkv_bias ? (q_bias_all + (size_t)n_layers * dim) : NULL;
    float *v_bias_all = has_qkv_bias ? (k_bias_all + (size_t)n_layers * kv_dim) : NULL;
    erhai_llm_precompute_rope(rcos, rsin, max_seq, hd, g.rope_theta);

    for (uint32_t l = 0u; l < n_layers; ++l) {
        char nm[96];
        const erhai_gguf_tensor_t *t;
        snprintf(nm, sizeof(nm), "blk.%u.attn_norm.weight", l);
        t = erhai_gguf_find_tensor(&g, nm);
        if (!t) { fprintf(stderr, "missing %s\n", nm); return -1; }
        memcpy(rms_att_all + (size_t)l * dim, data_base + t->offset, (size_t)dim * sizeof(float));

        snprintf(nm, sizeof(nm), "blk.%u.ffn_norm.weight", l);
        t = erhai_gguf_find_tensor(&g, nm);
        if (!t) { fprintf(stderr, "missing %s\n", nm); return -1; }
        memcpy(rms_ffn_all + (size_t)l * dim, data_base + t->offset, (size_t)dim * sizeof(float));

        if (has_qkv_bias) {
            snprintf(nm, sizeof(nm), "blk.%u.attn_q.bias", l);
            t = erhai_gguf_find_tensor(&g, nm);
            if (t) memcpy(q_bias_all + (size_t)l * dim, data_base + t->offset, (size_t)dim * sizeof(float));
            else   memset(q_bias_all + (size_t)l * dim, 0, (size_t)dim * sizeof(float));

            snprintf(nm, sizeof(nm), "blk.%u.attn_k.bias", l);
            t = erhai_gguf_find_tensor(&g, nm);
            if (t) memcpy(k_bias_all + (size_t)l * kv_dim, data_base + t->offset, (size_t)kv_dim * sizeof(float));
            else   memset(k_bias_all + (size_t)l * kv_dim, 0, (size_t)kv_dim * sizeof(float));

            snprintf(nm, sizeof(nm), "blk.%u.attn_v.bias", l);
            t = erhai_gguf_find_tensor(&g, nm);
            if (t) memcpy(v_bias_all + (size_t)l * kv_dim, data_base + t->offset, (size_t)kv_dim * sizeof(float));
            else   memset(v_bias_all + (size_t)l * kv_dim, 0, (size_t)kv_dim * sizeof(float));
        }

        const char *mnames[7] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
        };
        uint32_t mN[7] = { dim, kv_dim, kv_dim, dim, hidden, hidden, dim };
        uint32_t mK[7] = { dim, dim, dim, dim, dim, dim, hidden };
        uint8_t *dsts[7] = {
            (uint8_t *)attn_b.buf + (size_t)l * attn_layer_sz,
            (uint8_t *)attn_b.buf + (size_t)l * attn_layer_sz + sz_wq,
            (uint8_t *)attn_b.buf + (size_t)l * attn_layer_sz + sz_wq + sz_wk,
            (uint8_t *)attn_b.buf + (size_t)l * attn_layer_sz + sz_wq + sz_wk + sz_wv,
            (uint8_t *)ffn_b.buf + (size_t)l * ffn_up_layer_sz,
            (uint8_t *)ffn_b.buf + (size_t)l * ffn_up_layer_sz + sz_wg,
            (uint8_t *)ffn_dn_b.buf + (size_t)l * sz_wd,
        };
        uint8_t *pdsts[7] = {
            attn_planar_all ? (attn_planar_all + (size_t)l * attn_p_stride) : NULL,
            attn_planar_all ? (attn_planar_all + (size_t)l * attn_p_stride + sz_wq_p) : NULL,
            attn_planar_all ? (attn_planar_all + (size_t)l * attn_p_stride + sz_wq_p + sz_wk_p) : NULL,
            attn_planar_all ? (attn_planar_all + (size_t)l * attn_p_stride + sz_wq_p + sz_wk_p + sz_wv_p) : NULL,
            ffn_planar_all  ? (ffn_planar_all + (size_t)l * ffn_p_stride) : NULL,
            ffn_planar_all  ? (ffn_planar_all + (size_t)l * ffn_p_stride + sz_wg_p) : NULL,
            ffn_planar_all  ? (ffn_planar_all + (size_t)l * ffn_p_stride + sz_wg_p + sz_wu_p) : NULL,
        };
        for (int mi = 0; mi < 7; ++mi) {
            snprintf(nm, sizeof(nm), "blk.%u.%s", l, mnames[mi]);
            t = erhai_gguf_find_tensor(&g, nm);
            if (!t || t->ggml_type != ERHAI_GGML_TYPE_Q4_0) {
                fprintf(stderr, "[GGUF-NPU] unsupported/missing tensor %s (type=%u)\n",
                        nm, t ? t->ggml_type : 999u);
                return -1;
            }
            if (use_v128) {
                erhai_llm_repack_ggml_q4_0_to_v128(data_base + t->offset, dsts[mi], mN[mi], mK[mi]);
            } else {
                ggml_q4_0_to_planar(data_base + t->offset, dsts[mi], mN[mi], mK[mi]);
            }
            if (pdsts[mi]) {
                ggml_q4_0_to_planar(data_base + t->offset, pdsts[mi], mN[mi], mK[mi]);
            }
        }
    }
    const uint8_t *emb_data = data_base + t_emb->offset;
    const float *out_norm_w = (const float *)(data_base + t_out_norm->offset);
    const uint8_t *out_w_data = data_base + t_out_w->offset;
    memcpy(norms + out_norm_off, out_norm_w, (size_t)dim * sizeof(float));
    if (use_cdsp_lm_head) {
        uint64_t t_lm0 = now_us();
        repack_lm_head_to_v128_mt(out_w_data, t_out_w->ggml_type, (uint8_t *)lm_head_b.buf,
                                  vocab, lm_vocab_pad, dim, lm_quant, ERHAI_LM_HEAD_THREADS);
        printf("[GGUF-NPU] Packed CDSP lm_head (%u x %u -> V128_4ROW %s, %.1f MiB) in %.1f ms\n",
               vocab, dim, (lm_quant == ERHAI_QUANT_Q8_0) ? "Q8_0" : "Q4_0",
               (double)lm_head_sz / (1024.0 * 1024.0), (double)(now_us() - t_lm0) / 1000.0);
    }
    printf("[GGUF-NPU] Packed %u layers in %.1f ms (peak_RSS=%.1f MiB)\n",
           n_layers, (double)(now_us() - t_load0) / 1000.0, peak_rss_mib());

    erhai_llm_step_cfg_t *cfg = (erhai_llm_step_cfg_t *)cfg_b.buf;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim; cfg->hidden_dim = hidden;
    cfg->n_heads = n_heads; cfg->n_kv_heads = n_kv; cfg->head_dim = hd;
    cfg->max_seq_len = max_seq;
    cfg->n_layers = n_layers; cfg->layer_start = 0u; cfg->layer_count = n_layers;
    cfg->weight_quant = ERHAI_QUANT_Q4_0;
    cfg->weight_layout = w_layout;
    uint32_t base_phase_mask = ERHAI_LLM_PHASE_ALL
                             | (has_qkv_bias ? ERHAI_LLM_PHASE_QKV_BIAS : 0u)
                             | (is_qwen ? ERHAI_LLM_PHASE_ROPE_NEOX : 0u)
                             | (disable_hmx ? ERHAI_LLM_PHASE_DISABLE_HMX : 0u);
    cfg->phase_mask = base_phase_mask | (use_cdsp_lm_head ? ERHAI_LLM_PHASE_LM_HEAD : 0u);
    cfg->shared_layer_weights = 0u;
    cfg->use_vtcm = 1u;
    cfg->rms_eps = g.rms_eps;
    cfg->off_wq = 0u;
    cfg->off_wk = (uint32_t)sz_wq;
    cfg->off_wv = (uint32_t)(sz_wq + sz_wk);
    cfg->off_wo = (uint32_t)(sz_wq + sz_wk + sz_wv);
    cfg->attn_layer_stride = (uint32_t)attn_layer_sz;
    cfg->off_wgate = 0u;
    cfg->off_wup = (uint32_t)sz_wg;
    cfg->off_wdown = 0u;
    cfg->ffn_layer_stride = (uint32_t)ffn_up_layer_sz;
    cfg->decode_steps = 1u;
    if (use_cdsp_lm_head) {
        cfg->lm_vocab_size = vocab;
        cfg->lm_vocab_padded = lm_vocab_pad;
        cfg->lm_weight_quant = lm_quant;
        cfg->lm_weight_layout = ERHAI_LAYOUT_V128_4ROW;
        cfg->lm_out_norm_off = (uint32_t)out_norm_off;
    }
    if (use_auto_decode) {
        cfg->emb_quant_type = emb_quant;
    }

    dma_buf_t ins[7] = { cfg_b, attn_b, ffn_b, norms_b, ffn_dn_b, lm_head_b, emb_b };
    int n_in = use_cdsp_lm_head ? 6 : 5;
    dma_buf_t outs[4] = { hidden_b, kv_b, st_b, scratch_b };
    int n_out = has_scratch ? 4 : 3;
    erhai_llm_step_stats_t *st = (erhai_llm_step_stats_t *)st_b.buf;

    int need_cpu_lm = (!use_cdsp_lm_head || verify_cpu);
    lm_head_pool_t lm_pool;
    memset(&lm_pool, 0, sizeof(lm_pool));
    if (need_cpu_lm) {
        lm_head_pool_init(&lm_pool, out_w_data, t_out_w->ggml_type, vocab, dim, ERHAI_LM_HEAD_THREADS);
    }
    float *x_norm_tmp = (float *)malloc((size_t)dim * sizeof(float));

    uint32_t dec_nth = (decode_threads > 0u) ? decode_threads : 6u;

    if (bench_gguf) {
        printf("\n=== [GGUF-NPU BENCH] %s (P=%u, D=%u, %d rounds, pre=%uT, dec=%uT) ===\n",
               gguf_path, n_prefill, n_decode, rounds, prefill_threads, dec_nth);
        float *prompt_emb = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
        for (uint32_t t = 0u; t < n_prefill; ++t) {
            uint32_t tid = 100u + (t * 37u) % (vocab - 200u);
            ggml_dequant_embed_row(emb_data, t_emb->ggml_type, tid, dim, prompt_emb + (size_t)t * dim);
        }

        double *pre_wall = (double *)malloc((size_t)rounds * sizeof(double));
        double *pre_pure = (double *)malloc((size_t)rounds * sizeof(double));
        uint64_t pre_prof[ERHAI_PROF_COUNT];
        memset(pre_prof, 0, sizeof(pre_prof));

        reassert_turbo_boost(r);
        hidden_b.len = (size_t)n_prefill * dim * sizeof(float);
        outs[0] = hidden_b;
        cfg->n_threads = prefill_threads;
        for (int rd = 0; rd < rounds; ++rd) {
            memcpy(hidden_b.buf, prompt_emb, (size_t)n_prefill * dim * sizeof(float));
            memset(kv_b.buf, 0, kv_cnt * sizeof(uint16_t));
            cfg->seq_pos = 0u;
            cfg->n_tokens = n_prefill;
            cfg->decode_steps = 1u;
            uint64_t t0 = now_us();
            if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, n_out) != 0) {
                fprintf(stderr, "[GGUF-NPU] Prefill invoke failed\n");
                return -1;
            }
            pre_wall[rd] = (double)(now_us() - t0) / 1000.0;
            pre_pure[rd] = (double)st->dsp_ticks / 19200.0;
            if (rd == rounds - 1) memcpy(pre_prof, st->prof_ticks, sizeof(pre_prof));
        }

        double pre_cos = 1.0, pre_rmse = 0.0;
        if (verify_cpu && attn_planar_all && ffn_planar_all) {
            float *x_cpu = (float *)malloc((size_t)n_prefill * dim * sizeof(float));
            uint16_t *kv_cpu = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
            memcpy(x_cpu, prompt_emb, (size_t)n_prefill * dim * sizeof(float));
            erhai_llm_step_cfg_t cfg_ref = *cfg;
            cfg_ref.weight_layout = ERHAI_LAYOUT_PLANAR;
            cfg_ref.off_wq = 0u; cfg_ref.off_wk = (uint32_t)sz_wq_p;
            cfg_ref.off_wv = (uint32_t)(sz_wq_p + sz_wk_p);
            cfg_ref.off_wo = (uint32_t)(sz_wq_p + sz_wk_p + sz_wv_p);
            cfg_ref.attn_layer_stride = (uint32_t)attn_p_stride;
            cfg_ref.off_wgate = 0u; cfg_ref.off_wup = (uint32_t)sz_wg_p;
            cfg_ref.off_wdown = (uint32_t)(sz_wg_p + sz_wu_p);
            cfg_ref.ffn_layer_stride = (uint32_t)ffn_p_stride;
            erhai_llm_ref_transformer_step(&cfg_ref, attn_planar_all, ffn_planar_all, norms, x_cpu, kv_cpu);
            erhai_llm_accuracy_t acc = erhai_llm_compare_f32(
                x_cpu + (size_t)(n_prefill - 1u) * dim,
                (const float *)hidden_b.buf + (size_t)(n_prefill - 1u) * dim, dim);
            pre_cos = acc.cosine_sim; pre_rmse = acc.rmse;
            free(x_cpu); free(kv_cpu);
        }

        qsort(pre_wall, (size_t)rounds, sizeof(double), cmp_double);
        qsort(pre_pure, (size_t)rounds, sizeof(double), cmp_double);
        double pw = pct_sorted(pre_wall, rounds, 50.0);
        double pp = pct_sorted(pre_pure, rounds, 50.0);
        printf("  [PREFILL P=%u, %uT] TTFT=%.2f ms (%.2f tok/s) | pureDSP=%.2f ms (%.2f tok/s)%s\n",
               n_prefill, prefill_threads, pw, (double)n_prefill * 1000.0 / pw,
               pp, (pp > 0.0) ? ((double)n_prefill * 1000.0 / pp) : 0.0,
               verify_cpu ? "" : "");
        if (verify_cpu) {
            printf("    CPU-Verify Prefill last-tok: cos=%.6f rmse=%.2e\n", pre_cos, pre_rmse);
        }
        {
            double d = 19200.0 * (double)n_layers;
            printf("    Prefill Prof/layer (ms): GEMM=%.2f (QKV=%.2f O=%.2f GateUp=%.2f Down=%.2f) | NonGEMM=%.2f (RMS=%.2f RoPE+KV=%.2f Attn=%.2f SwiGLU=%.2f Res=%.2f) | Sync=%.2f\n",
                   (double)(pre_prof[ERHAI_PROF_QKV] + pre_prof[ERHAI_PROF_OPROJ] + pre_prof[ERHAI_PROF_GATE_UP] + pre_prof[ERHAI_PROF_DOWN]) / d,
                   (double)pre_prof[ERHAI_PROF_QKV] / d, (double)pre_prof[ERHAI_PROF_OPROJ] / d,
                   (double)pre_prof[ERHAI_PROF_GATE_UP] / d, (double)pre_prof[ERHAI_PROF_DOWN] / d,
                   (double)(pre_prof[ERHAI_PROF_RMSNORM] + pre_prof[ERHAI_PROF_ROPE_KV] + pre_prof[ERHAI_PROF_ATTN] + pre_prof[ERHAI_PROF_SWIGLU] + pre_prof[ERHAI_PROF_RESIDUAL]) / d,
                   (double)pre_prof[ERHAI_PROF_RMSNORM] / d, (double)pre_prof[ERHAI_PROF_ROPE_KV] / d,
                   (double)pre_prof[ERHAI_PROF_ATTN] / d, (double)pre_prof[ERHAI_PROF_SWIGLU] / d,
                   (double)pre_prof[ERHAI_PROF_RESIDUAL] / d, (double)pre_prof[ERHAI_PROF_SYNC] / d);
        }

        if (n_decode > 0u) {
            uint16_t *kv_snap = (uint16_t *)malloc(kv_cnt * sizeof(uint16_t));
            memcpy(kv_snap, kv_b.buf, kv_cnt * sizeof(uint16_t));
            float *dec_seed = (float *)malloc((size_t)dim * sizeof(float));
            memcpy(dec_seed, (const float *)hidden_b.buf + (size_t)(n_prefill - 1u) * dim, (size_t)dim * sizeof(float));

            double *dw_1s = (double *)malloc((size_t)rounds * sizeof(double));
            double *dp_1s = (double *)malloc((size_t)rounds * sizeof(double));
            double *dw_e2e = (double *)malloc((size_t)rounds * sizeof(double));
            double *lm_ms_arr = (double *)malloc((size_t)rounds * sizeof(double));
            uint64_t dec_prof[ERHAI_PROF_COUNT];
            memset(dec_prof, 0, sizeof(dec_prof));
            uint64_t wbytes = 0;

            uint32_t seed_tok = use_cdsp_lm_head ? st->argmax_token_id
                              : lm_head_argmax(&lm_pool, dec_seed, out_norm_w, x_norm_tmp, g.rms_eps, NULL);
            hidden_b.len = (size_t)dim * sizeof(float);
            outs[0] = hidden_b;
            cfg->n_threads = dec_nth;
            for (int rd = 0; rd < rounds; ++rd) {
                memcpy(kv_b.buf, kv_snap, kv_cnt * sizeof(uint16_t));
                uint32_t cur_tok = seed_tok;
                uint64_t npu_us = 0, lm_us = 0, ticks = 0, lm_ticks = 0;
                if (use_auto_decode) {
                    ggml_dequant_embed_row(emb_data, t_emb->ggml_type, cur_tok, dim, (float *)hidden_b.buf);
                    cfg->phase_mask = base_phase_mask | ERHAI_LLM_PHASE_LM_HEAD | ERHAI_LLM_PHASE_AUTONOMOUS_DECODE;
                    cfg->seq_pos = n_prefill;
                    cfg->n_tokens = 1u;
                    cfg->decode_steps = n_decode;
                    cfg->n_eos_tokens = 0u;
                    outs[3] = tok_out_b;
                    uint64_t t0 = now_us();
                    int rc_dec = llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, 7, outs, 4);
                    uint64_t t1 = now_us();
                    outs[3] = scratch_b;
                    cfg->phase_mask = base_phase_mask | ERHAI_LLM_PHASE_LM_HEAD;
                    if (rc_dec != 0) return -1;
                    npu_us   = (t1 - t0);
                    ticks    = st->dsp_ticks;
                    lm_ticks = st->prof_lm_head_ticks;
                    uint32_t n_exec = st->tokens_executed ? st->tokens_executed : n_decode;
                    wbytes   = st->weight_bytes_read / n_exec;
                    for (uint32_t pi = 0u; pi < ERHAI_PROF_COUNT; ++pi) dec_prof[pi] += st->prof_ticks[pi];
                } else {
                    for (uint32_t d = 0u; d < n_decode; ++d) {
                        ggml_dequant_embed_row(emb_data, t_emb->ggml_type, cur_tok, dim, (float *)hidden_b.buf);
                        cfg->seq_pos = n_prefill + d;
                        cfg->n_tokens = 1u;
                        cfg->decode_steps = 1u;
                        uint64_t t0 = now_us();
                        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, 3) != 0) return -1;
                        uint64_t t1 = now_us();
                        if (use_cdsp_lm_head) {
                            cur_tok = st->argmax_token_id;
                            npu_us += (t1 - t0);
                            ticks  += st->dsp_ticks;
                            lm_ticks += st->prof_lm_head_ticks;
                        } else {
                            cur_tok = lm_head_argmax(&lm_pool, (const float *)hidden_b.buf, out_norm_w, x_norm_tmp, g.rms_eps, NULL);
                            uint64_t t2 = now_us();
                            npu_us += (t1 - t0);
                            lm_us  += (t2 - t1);
                            ticks  += st->dsp_ticks;
                        }
                        wbytes = st->weight_bytes_read;
                        for (uint32_t pi = 0u; pi < ERHAI_PROF_COUNT; ++pi) dec_prof[pi] += st->prof_ticks[pi];
                    }
                }
                dw_1s[rd] = (double)npu_us / 1000.0 / (double)n_decode;
                dp_1s[rd] = (double)ticks / 19200.0 / (double)n_decode;
                dw_e2e[rd] = (double)(npu_us + lm_us) / 1000.0 / (double)n_decode;
                lm_ms_arr[rd] = use_cdsp_lm_head ? ((double)lm_ticks / 19200.0 / (double)n_decode)
                                                 : ((double)lm_us / 1000.0 / (double)n_decode);
            }
            qsort(dw_1s, (size_t)rounds, sizeof(double), cmp_double);
            qsort(dp_1s, (size_t)rounds, sizeof(double), cmp_double);
            qsort(dw_e2e, (size_t)rounds, sizeof(double), cmp_double);
            qsort(lm_ms_arr, (size_t)rounds, sizeof(double), cmp_double);

            double w1 = pct_sorted(dw_1s, rounds, 50.0);
            double p1 = pct_sorted(dp_1s, rounds, 50.0);
            double we = pct_sorted(dw_e2e, rounds, 50.0);
            double lm = pct_sorted(lm_ms_arr, rounds, 50.0);
            double eff_bw = (p1 > 0.0) ? ((double)wbytes / (p1 * 1e6)) : 0.0;

            printf("  [DECODE D=%u, %uT, 100%% NPU 28L%s]\n", n_decode, dec_nth,
                   use_auto_decode ? "+CDSP-lm_head+AUTO" : (use_cdsp_lm_head ? "+CDSP-lm_head" : ""));
            if (use_cdsp_lm_head) {
                printf("    Full-E2E(CDSP)  : P50=%.2f ms/tok (%.2f tok/s) | pureDSP=%.2f ms/tok (%.2f tok/s) | 28L_DSP=%.2f ms + lm_head_DSP=%.2f ms | eff_BW=%.2f GB/s\n",
                       we, 1000.0 / we, p1, (p1 > 0.0) ? (1000.0 / p1) : 0.0, p1 - lm, lm, eff_bw);
            } else {
                printf("    Transformer-only: P50=%.2f ms/tok (%.2f tok/s) | pureDSP=%.2f ms/tok (%.2f tok/s) | eff_BW=%.2f GB/s\n",
                       w1, 1000.0 / w1, p1, (p1 > 0.0) ? (1000.0 / p1) : 0.0, eff_bw);
                printf("    Full-E2E(+lm)   : P50=%.2f ms/tok (%.2f tok/s) | NPU=%.2f ms + lm_head(CPU)=%.2f ms\n",
                       we, 1000.0 / we, w1, lm);
            }
            double denom = 19.2 * (double)rounds * (double)n_decode * (double)n_layers;
            printf("    Decode Prof/layer (us): GEMV=%.1f (QKV=%.1f O=%.1f GateUp=%.1f Down=%.1f) | NonGEMV=%.1f (RMS=%.1f Quant=%.1f RoPE+KV=%.1f Attn=%.1f SwiGLU=%.1f Res=%.1f) | Sync=%.1f\n",
                   (double)(dec_prof[ERHAI_PROF_QKV] + dec_prof[ERHAI_PROF_OPROJ] + dec_prof[ERHAI_PROF_GATE_UP] + dec_prof[ERHAI_PROF_DOWN]) / denom,
                   (double)dec_prof[ERHAI_PROF_QKV] / denom, (double)dec_prof[ERHAI_PROF_OPROJ] / denom,
                   (double)dec_prof[ERHAI_PROF_GATE_UP] / denom, (double)dec_prof[ERHAI_PROF_DOWN] / denom,
                   (double)(dec_prof[ERHAI_PROF_RMSNORM] + dec_prof[ERHAI_PROF_QUANT] + dec_prof[ERHAI_PROF_ROPE_KV] + dec_prof[ERHAI_PROF_ATTN] + dec_prof[ERHAI_PROF_SWIGLU] + dec_prof[ERHAI_PROF_RESIDUAL]) / denom,
                   (double)dec_prof[ERHAI_PROF_RMSNORM] / denom, (double)dec_prof[ERHAI_PROF_QUANT] / denom,
                   (double)dec_prof[ERHAI_PROF_ROPE_KV] / denom, (double)dec_prof[ERHAI_PROF_ATTN] / denom,
                   (double)dec_prof[ERHAI_PROF_SWIGLU] / denom, (double)dec_prof[ERHAI_PROF_RESIDUAL] / denom,
                   (double)dec_prof[ERHAI_PROF_SYNC] / denom);
            free(kv_snap); free(dec_seed); free(dw_1s); free(dp_1s); free(dw_e2e); free(lm_ms_arr);
        }
        free(prompt_emb); free(pre_wall); free(pre_pure);
    }

    if (prompt) {
        erhai_gguf_bpe_t bpe;
        if (erhai_gguf_bpe_load(fmap, fsize, &g, &bpe) != 0) {
            fprintf(stderr, "[GGUF-NPU] failed to load BPE tokenizer from GGUF\n");
            return -1;
        }
        char formatted[4096];
        if (raw_prompt || bpe.im_start_id < 0) {
            snprintf(formatted, sizeof(formatted), "%s", prompt);
        } else {
            const char *sp = sys_prompt ? sys_prompt : "You are a helpful assistant.";
            snprintf(formatted, sizeof(formatted),
                     "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
                     sp, prompt);
        }
        uint32_t prompt_ids[512];
        uint32_t n_ptok = erhai_gguf_bpe_encode(&bpe, formatted, prompt_ids, 512u);
        if (n_ptok == 0u || n_ptok > max_batch_tok) {
            fprintf(stderr, "[GGUF-NPU] invalid prompt token count %u\n", n_ptok);
            erhai_gguf_bpe_free(&bpe);
            return -1;
        }
        printf("\n=== [GGUF-NPU GENERATE] prompt_tokens=%u max_new=%u pre=%uT dec=%uT ===\n",
               n_ptok, max_new_tokens, prefill_threads, dec_nth);

        for (uint32_t t = 0u; t < n_ptok; ++t) {
            ggml_dequant_embed_row(emb_data, t_emb->ggml_type, prompt_ids[t], dim,
                                   (float *)hidden_b.buf + (size_t)t * dim);
        }
        memset(kv_b.buf, 0, kv_cnt * sizeof(uint16_t));
        hidden_b.len = (size_t)n_ptok * dim * sizeof(float);
        outs[0] = hidden_b;
        outs[3] = scratch_b;
        cfg->phase_mask = base_phase_mask | (use_cdsp_lm_head ? ERHAI_LLM_PHASE_LM_HEAD : 0u);
        cfg->seq_pos = 0u;
        cfg->n_tokens = n_ptok;
        cfg->decode_steps = 1u;
        cfg->n_threads = prefill_threads;
        reassert_turbo_boost(r);

        uint64_t tp0 = now_us();
        if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, n_out) != 0) {
            fprintf(stderr, "[GGUF-NPU] Prefill failed\n");
            erhai_gguf_bpe_free(&bpe);
            return -1;
        }
        uint64_t tp1 = now_us();
        double pre_ms = (double)(tp1 - tp0) / 1000.0;
        double pre_pure_ms = (double)st->dsp_ticks / 19200.0;

        float *last_npu_h = (float *)malloc((size_t)dim * sizeof(float));
        memcpy(last_npu_h, (const float *)hidden_b.buf + (size_t)(n_ptok - 1u) * dim, (size_t)dim * sizeof(float));
        float first_logit = 0.0f;
        uint32_t next_tok;
        if (use_cdsp_lm_head) {
            next_tok = st->argmax_token_id;
            first_logit = st->argmax_logit;
        } else {
            next_tok = lm_head_argmax(&lm_pool, last_npu_h, out_norm_w, x_norm_tmp, g.rms_eps, &first_logit);
        }

        uint32_t *gen_ids = (uint32_t *)malloc((size_t)(max_new_tokens + 1u) * sizeof(uint32_t));
        uint32_t n_gen = 0u;
        uint64_t dec_npu_us = 0u, dec_lm_us = 0u, dec_ticks = 0u, dec_lm_ticks = 0u;
        uint32_t dec_steps = 0u;

        printf("Output: ");
        fflush(stdout);
        hidden_b.len = (size_t)dim * sizeof(float);
        outs[0] = hidden_b;
        cfg->n_threads = dec_nth;
        int first_is_eos = ((int32_t)next_tok == bpe.im_end_id || (int32_t)next_tok == bpe.eot_id ||
                            (g.has_eos && next_tok == g.eos_token_id));
        if (use_auto_decode && !first_is_eos && max_new_tokens >= 1u) {
            gen_ids[n_gen++] = next_tok;
            uint8_t piece[256];
            size_t plen = erhai_gguf_bpe_decode_token(&bpe, next_tok, piece, sizeof(piece) - 1u);
            if (plen > 0u) {
                fwrite(piece, 1, plen, stdout);
                fflush(stdout);
            }
            if (max_new_tokens > 1u) {
                ggml_dequant_embed_row(emb_data, t_emb->ggml_type, next_tok, dim, (float *)hidden_b.buf);
                uint32_t n_eos = 0u;
                if (bpe.im_end_id >= 0 && n_eos < 4u) cfg->eos_tokens[n_eos++] = (uint32_t)bpe.im_end_id;
                if (bpe.eot_id >= 0 && n_eos < 4u)    cfg->eos_tokens[n_eos++] = (uint32_t)bpe.eot_id;
                if (g.has_eos && n_eos < 4u)          cfg->eos_tokens[n_eos++] = g.eos_token_id;
                cfg->n_eos_tokens = n_eos;
                cfg->phase_mask = base_phase_mask | ERHAI_LLM_PHASE_LM_HEAD | ERHAI_LLM_PHASE_AUTONOMOUS_DECODE;
                cfg->seq_pos = n_ptok;
                cfg->n_tokens = 1u;
                cfg->decode_steps = max_new_tokens - 1u;
                outs[3] = tok_out_b;
                uint64_t td0 = now_us();
                int rc_gen = llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, 7, outs, 4);
                uint64_t td1 = now_us();
                outs[3] = scratch_b;
                cfg->phase_mask = base_phase_mask | ERHAI_LLM_PHASE_LM_HEAD;
                if (rc_gen == 0) {
                    dec_npu_us   = (td1 - td0);
                    dec_ticks    = st->dsp_ticks;
                    dec_lm_ticks = st->prof_lm_head_ticks;
                    dec_steps    = st->tokens_executed;
                    const uint32_t *out_ids = (const uint32_t *)tok_out_b.buf;
                    for (uint32_t gi = 0u; gi < dec_steps && n_gen < max_new_tokens; ++gi) {
                        uint32_t tid = out_ids[gi];
                        if ((int32_t)tid == bpe.im_end_id || (int32_t)tid == bpe.eot_id ||
                            (g.has_eos && tid == g.eos_token_id)) {
                            break;
                        }
                        gen_ids[n_gen++] = tid;
                        plen = erhai_gguf_bpe_decode_token(&bpe, tid, piece, sizeof(piece) - 1u);
                        if (plen > 0u) {
                            fwrite(piece, 1, plen, stdout);
                        }
                    }
                    fflush(stdout);
                }
            }
        } else {
            for (uint32_t step = 0u; step < max_new_tokens; ++step) {
                if ((int32_t)next_tok == bpe.im_end_id || (int32_t)next_tok == bpe.eot_id ||
                    (g.has_eos && next_tok == g.eos_token_id)) {
                    break;
                }
                gen_ids[n_gen++] = next_tok;
                uint8_t piece[256];
                size_t plen = erhai_gguf_bpe_decode_token(&bpe, next_tok, piece, sizeof(piece) - 1u);
                if (plen > 0u) {
                    fwrite(piece, 1, plen, stdout);
                    fflush(stdout);
                }
                if (step + 1u >= max_new_tokens) break;
                ggml_dequant_embed_row(emb_data, t_emb->ggml_type, next_tok, dim, (float *)hidden_b.buf);
                cfg->seq_pos = n_ptok + step;
                cfg->n_tokens = 1u;
                cfg->decode_steps = 1u;
                uint64_t td0 = now_us();
                if (llm_rpc_invoke(r, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, n_in, outs, 3) != 0) break;
                uint64_t td1 = now_us();
                dec_steps++;
                if (use_cdsp_lm_head) {
                    next_tok = st->argmax_token_id;
                    dec_npu_us += (td1 - td0);
                    dec_ticks  += st->dsp_ticks;
                    dec_lm_ticks += st->prof_lm_head_ticks;
                } else {
                    next_tok = lm_head_argmax(&lm_pool, (const float *)hidden_b.buf, out_norm_w, x_norm_tmp, g.rms_eps, NULL);
                    uint64_t td2 = now_us();
                    dec_npu_us += (td1 - td0);
                    dec_lm_us  += (td2 - td1);
                    dec_ticks  += st->dsp_ticks;
                }
            }
        }
        printf("\n");
        if (dec_steps == 0u) dec_steps = 1u;
        double e2e_ms = (double)(dec_npu_us + dec_lm_us) / 1000.0 / (double)dec_steps;
        double npu_ms = (double)dec_npu_us / 1000.0 / (double)dec_steps;
        double lm_ms  = use_cdsp_lm_head ? ((double)dec_lm_ticks / 19200.0 / (double)dec_steps)
                                         : ((double)dec_lm_us / 1000.0 / (double)dec_steps);
        double dsp_ms = (double)dec_ticks / 19200.0 / (double)dec_steps;
        printf("  [GEN STATS] Prefill(%u tok): %.2f ms (%.2f tok/s, pureDSP=%.2f ms / %.2f tok/s)\n",
               n_ptok, pre_ms, (double)n_ptok * 1000.0 / pre_ms,
               pre_pure_ms, (pre_pure_ms > 0.0) ? ((double)n_ptok * 1000.0 / pre_pure_ms) : 0.0);
        if (use_cdsp_lm_head) {
            printf("  [GEN STATS] Decode(%u tok, %s): E2E=%.2f ms/tok (%.2f tok/s) | pureDSP=%.2f ms (%.2f tok/s) [28L=%.2f + lm_head=%.2f ms]\n",
                   n_gen, use_auto_decode ? "CDSP-lm_head+AUTO" : "CDSP-lm_head",
                   e2e_ms, 1000.0 / e2e_ms,
                   dsp_ms, (dsp_ms > 0.0) ? (1000.0 / dsp_ms) : 0.0, dsp_ms - lm_ms, lm_ms);
        } else {
            printf("  [GEN STATS] Decode(%u tok): E2E=%.2f ms/tok (%.2f tok/s) | NPU=%.2f ms (%.2f tok/s) + lm_head=%.2f ms | pureDSP=%.2f ms (%.2f tok/s)\n",
                   n_gen, e2e_ms, 1000.0 / e2e_ms, npu_ms, 1000.0 / npu_ms, lm_ms,
                   dsp_ms, (dsp_ms > 0.0) ? (1000.0 / dsp_ms) : 0.0);
        }

        if (verify_cpu && attn_planar_all && ffn_planar_all) {
            float *x_cpu = (float *)malloc((size_t)n_ptok * dim * sizeof(float));
            uint16_t *kv_cpu = (uint16_t *)calloc(kv_cnt, sizeof(uint16_t));
            for (uint32_t t = 0u; t < n_ptok; ++t) {
                ggml_dequant_embed_row(emb_data, t_emb->ggml_type, prompt_ids[t], dim, x_cpu + (size_t)t * dim);
            }
            erhai_llm_step_cfg_t cfg_ref = *cfg;
            cfg_ref.weight_layout = ERHAI_LAYOUT_PLANAR;
            cfg_ref.off_wq = 0u; cfg_ref.off_wk = (uint32_t)sz_wq_p;
            cfg_ref.off_wv = (uint32_t)(sz_wq_p + sz_wk_p);
            cfg_ref.off_wo = (uint32_t)(sz_wq_p + sz_wk_p + sz_wv_p);
            cfg_ref.attn_layer_stride = (uint32_t)attn_p_stride;
            cfg_ref.off_wgate = 0u; cfg_ref.off_wup = (uint32_t)sz_wg_p;
            cfg_ref.off_wdown = (uint32_t)(sz_wg_p + sz_wu_p);
            cfg_ref.ffn_layer_stride = (uint32_t)ffn_p_stride;
            cfg_ref.seq_pos = 0u; cfg_ref.n_tokens = n_ptok;
            erhai_llm_ref_transformer_step(&cfg_ref, attn_planar_all, ffn_planar_all, norms, x_cpu, kv_cpu);
            erhai_llm_accuracy_t acc_p = erhai_llm_compare_f32(
                x_cpu + (size_t)(n_ptok - 1u) * dim, last_npu_h, dim);
            float cpu_logit = 0.0f;
            uint32_t cpu_tok = lm_head_argmax(&lm_pool, x_cpu + (size_t)(n_ptok - 1u) * dim,
                                              out_norm_w, x_norm_tmp, g.rms_eps, &cpu_logit);
            uint32_t exact_match = 0u;
            uint32_t check_n = (n_gen < 32u) ? n_gen : 32u;
            float *x_c1 = (float *)malloc((size_t)dim * sizeof(float));
            for (uint32_t s = 0u; s < check_n; ++s) {
                if (cpu_tok == gen_ids[s]) exact_match++;
                if (s + 1u >= check_n) break;
                ggml_dequant_embed_row(emb_data, t_emb->ggml_type, cpu_tok, dim, x_c1);
                cfg_ref.seq_pos = n_ptok + s;
                cfg_ref.n_tokens = 1u;
                erhai_llm_ref_transformer_step(&cfg_ref, attn_planar_all, ffn_planar_all, norms, x_c1, kv_cpu);
                cpu_tok = lm_head_argmax(&lm_pool, x_c1, out_norm_w, x_norm_tmp, g.rms_eps, NULL);
            }
            printf("  [CPU-VERIFY] Prefill hidden cos=%.6f rmse=%.2e | first_logit NPU=%.4f CPU=%.4f | token_match=%u/%u\n",
                   acc_p.cosine_sim, acc_p.rmse, first_logit, cpu_logit, exact_match, check_n);
            free(x_c1); free(x_cpu); free(kv_cpu);
        }

        free(last_npu_h);
        free(gen_ids);
        erhai_gguf_bpe_free(&bpe);
    }

    if (need_cpu_lm) lm_head_pool_destroy(&lm_pool);
    free(x_norm_tmp);
    free(attn_planar_all);
    free(ffn_planar_all);
    dma_buf_free(r, &cfg_b); dma_buf_free(r, &attn_b); dma_buf_free(r, &ffn_b);
    dma_buf_free(r, &ffn_dn_b); dma_buf_free(r, &norms_b); dma_buf_free(r, &hidden_b);
    dma_buf_free(r, &kv_b); dma_buf_free(r, &st_b);
    if (use_cdsp_lm_head) dma_buf_free(r, &lm_head_b);
    if (use_auto_decode) { dma_buf_free(r, &emb_b); dma_buf_free(r, &tok_out_b); }
    if (has_scratch) dma_buf_free(r, &scratch_b);
    erhai_gguf_free(&g);
    munmap((void *)fmap, fsize);
    return 0;
}

static int inspect_gguf_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "cannot open GGUF %s: %s\n", path, strerror(errno));
        return -1;
    }
    /* Read header + metadata + tensor table (up to 16 MiB) */
    size_t cap = 16u * 1024u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) { fclose(fp); return -1; }
    size_t n = fread(buf, 1, cap, fp);
    fclose(fp);

    erhai_gguf_t g;
    if (erhai_gguf_parse(buf, n, &g) != 0) {
        fprintf(stderr, "GGUF parse failed for %s\n", path);
        free(buf);
        return -1;
    }
    printf("[GGUF] %s: v%u arch=%s tensors=%llu kv=%llu dim=%u hidden=%u layers=%u heads=%u/%u theta=%.1f eps=%.1e data_off=%llu\n",
           path, g.version, g.arch[0] ? g.arch : "unknown",
           (unsigned long long)g.tensor_count, (unsigned long long)g.kv_count,
           g.dim, g.hidden_dim, g.n_layers, g.n_heads, g.n_kv_heads,
           g.rope_theta, g.rms_eps, (unsigned long long)g.data_offset);
    erhai_gguf_free(&g);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    const char *dir = "/usr/local/share/erhai-npu";
    const char *shell_path = "/usr/local/share/erhai-npu/fastrpc_shell_unsigned_3";
    const char *gguf_path = NULL;
    const char *only_model = NULL;
    const char *prompt = NULL;
    const char *sys_prompt = NULL;
    int bench_gguf = 0;
    int raw_prompt = 0;
    int verify_cpu = 0;
    int lm_head_mode = 0; /* 0=cdsp_q4_0, 1=cdsp_q8_0, 2=cpu */
    uint32_t max_new_tokens = 64u;
    int mock = 0;
    int quick = 0;
    int disable_hmx = 0;
    int force_tok1 = 0;
    int rounds = 5;
    uint32_t n_prefill = 32u;
    uint32_t n_decode = 8u;
    uint32_t prefill_threads = 0u;
    uint32_t decode_threads = 0u;
    int lifecycle_rounds = 1;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mock") == 0) mock = 1;
        else if (strcmp(argv[i], "--quick") == 0) quick = 1;
        else if (strcmp(argv[i], "--no-hmx") == 0) disable_hmx = 1;
        else if (strcmp(argv[i], "--tok1") == 0) { force_tok1 = 1; disable_hmx = 1; }
        else if (strcmp(argv[i], "--bench-gguf") == 0) bench_gguf = 1;
        else if (strcmp(argv[i], "--raw-prompt") == 0) raw_prompt = 1;
        else if (strcmp(argv[i], "--verify-cpu") == 0) verify_cpu = 1;
        else if (strcmp(argv[i], "--lm-head-quant") == 0 && i + 1 < argc) {
            const char *q = argv[++i];
            if (strcmp(q, "q8_0") == 0 || strcmp(q, "q8") == 0) lm_head_mode = 1;
            else if (strcmp(q, "cpu") == 0) lm_head_mode = 2;
            else lm_head_mode = 0;
        }
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) prefill_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--decode-threads") == 0 && i + 1 < argc) decode_threads = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--shell") == 0 && i + 1 < argc) shell_path = argv[++i];
        else if (strcmp(argv[i], "--gguf") == 0 && i + 1 < argc) gguf_path = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) sys_prompt = argv[++i];
        else if (strcmp(argv[i], "--max-tokens") == 0 && i + 1 < argc) max_new_tokens = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--only") == 0 && i + 1 < argc) only_model = argv[++i];
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill") == 0 && i + 1 < argc) n_prefill = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--decode") == 0 && i + 1 < argc) n_decode = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--lifecycle") == 0 && i + 1 < argc) lifecycle_rounds = atoi(argv[++i]);
    }
    if (rounds < 1) rounds = 1;
    if (prefill_threads == 0u) prefill_threads = (disable_hmx || force_tok1) ? 4u : 6u;
    if (prefill_threads > 6u) prefill_threads = 6u;
    if (decode_threads > 6u) decode_threads = 6u;
    if (quick) {
        if (rounds > 2) rounds = 2;
        n_prefill = 4u;
        n_decode = 4u;
    }

    if (gguf_path && !bench_gguf && !prompt) {
        if (inspect_gguf_file(gguf_path) != 0) return 1;
    }

    if (gguf_path && (bench_gguf || prompt)) {
        llm_rpc_t rpc;
        if (llm_rpc_open(&rpc, mock, dir, shell_path) != 0) return 1;
        reassert_turbo_boost(&rpc);
        int rc = run_gguf_npu(&rpc, gguf_path, bench_gguf, prompt, sys_prompt,
                              raw_prompt, max_new_tokens, n_prefill, n_decode, rounds,
                              prefill_threads, decode_threads, disable_hmx, verify_cpu, lm_head_mode);
        llm_rpc_close(&rpc);
        if (rc != 0) return 1;
        printf("\nerhai-npu-llm: GGUF-NPU PASS (peak_RSS=%.1f MiB)\n", peak_rss_mib());
        return 0;
    }

    for (int lc = 0; lc < lifecycle_rounds; ++lc) {
        if (lifecycle_rounds > 1) {
            printf("\n================ LIFECYCLE ROUND %d / %d ================\n", lc + 1, lifecycle_rounds);
        }
        llm_rpc_t rpc;
        if (llm_rpc_open(&rpc, mock, dir, shell_path) != 0) return 1;

        if (!only_model) {
            if (run_power_ab_bench(&rpc, quick) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
            if (run_hmx_turbo_probe(&rpc, quick) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        } else {
            reassert_turbo_boost(&rpc);
        }

        /* Benchmark 1: Llama-3.2-1B Q4_0 (dim=2048, hidden=8192, layers=16, 32.63 MiB/layer) */
        uint32_t dim1 = quick ? 256u : 2048u;
        uint32_t hid1 = quick ? 512u : 8192u;
        uint32_t lay1 = quick ? 4u   : 16u;
        uint32_t nh1  = quick ? 8u   : 32u;
        uint32_t nkv1 = quick ? 2u   : 8u;
        if (!only_model || strcmp(only_model, "1b-q4") == 0) {
            if (run_transformer_1b_bench(&rpc, "2: Llama-3.2-1B Q4_0", dim1, hid1, lay1, nh1, nkv1,
                                         ERHAI_QUANT_Q4_0, n_prefill, n_decode, rounds, disable_hmx,
                                         force_tok1, prefill_threads, decode_threads) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        }

        /* Benchmark 2: 1B-class Q8_0 (dim=2048, hidden=5120, layers=16, 42.50 MiB/layer) */
        uint32_t hid2 = quick ? 512u : 5120u;
        if (!only_model || strcmp(only_model, "1b-q8") == 0) {
            if (run_transformer_1b_bench(&rpc, "3: Llama-1B Q8_0", dim1, hid2, lay1, nh1, nkv1,
                                         ERHAI_QUANT_Q8_0, n_prefill, n_decode, rounds, disable_hmx,
                                         force_tok1, prefill_threads, decode_threads) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        }

        /* Benchmark 3: Llama-3.2-1B Q4_128 super-block (dim=2048, hidden=8192, layers=16) */
        if (!only_model || strcmp(only_model, "1b-q4-128") == 0) {
            if (run_transformer_1b_bench(&rpc, "4: Llama-3.2-1B Q4_128", dim1, hid1, lay1, nh1, nkv1,
                                         ERHAI_QUANT_Q4_128, n_prefill, n_decode, rounds, disable_hmx,
                                         force_tok1, prefill_threads, decode_threads) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        }

        /* Benchmark 4: Llama-3.2-3B Q4_0 (dim=3072, hidden=8192, layers=28, heads=24/8, 54.0 MiB/layer) */
        uint32_t dim3 = quick ? 256u : 3072u;
        uint32_t hid3 = quick ? 512u : 8192u;
        uint32_t lay3 = quick ? 4u   : 28u;
        uint32_t nh3  = quick ? 4u   : 24u;
        uint32_t nkv3 = quick ? 2u   : 8u;
        if (!only_model || strcmp(only_model, "3b-q4") == 0) {
            if (run_transformer_1b_bench(&rpc, "5: Llama-3.2-3B Q4_0", dim3, hid3, lay3, nh3, nkv3,
                                         ERHAI_QUANT_Q4_0, n_prefill, n_decode, rounds, disable_hmx,
                                         force_tok1, prefill_threads, decode_threads) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        }

        /* Benchmark 5: Qwen3-4B-class Q4_0 (dim=2560, hidden=9728, layers=36, heads=32/8) */
        if (only_model && strcmp(only_model, "4b-q4") == 0) {
            uint32_t dim4 = quick ? 256u : 2560u;
            uint32_t hid4 = quick ? 512u : 9728u;
            uint32_t lay4 = quick ? 4u   : 36u;
            uint32_t nh4  = quick ? 8u   : 32u;
            uint32_t nkv4 = quick ? 2u   : 8u;
            if (run_transformer_1b_bench(&rpc, "6: Qwen3-4B Q4_0", dim4, hid4, lay4, nh4, nkv4,
                                         ERHAI_QUANT_Q4_0, n_prefill, n_decode, rounds, disable_hmx,
                                         force_tok1, prefill_threads, decode_threads) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        }

        /* Benchmark 6: Llama-3-8B Q4_0 (dim=4096, hidden=14336, layers=32, heads=32/8, 121.5 MiB/layer) */
        if (only_model && strcmp(only_model, "8b-q4") == 0) {
            uint32_t dim8 = quick ? 256u : 4096u;
            uint32_t hid8 = quick ? 512u : 14336u;
            uint32_t lay8 = quick ? 4u   : 32u;
            uint32_t nh8  = quick ? 8u   : 32u;
            uint32_t nkv8 = quick ? 2u   : 8u;
            if (run_transformer_1b_bench(&rpc, "7: Llama-3-8B Q4_0", dim8, hid8, lay8, nh8, nkv8,
                                         ERHAI_QUANT_Q4_0, n_prefill, n_decode, rounds, disable_hmx,
                                         force_tok1, prefill_threads, decode_threads) != 0) {
                llm_rpc_close(&rpc);
                return 1;
            }
        }

        llm_rpc_close(&rpc);
    }

    printf("\nerhai-npu-llm: ALL PASS (peak_RSS=%.1f MiB)\n", peak_rss_mib());
    return 0;
}
