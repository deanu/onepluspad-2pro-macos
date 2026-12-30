/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Clean-room Hexagon v79 + HVX 128B Transformer LLM inference engine skeleton
 * (liberhai_llm_skel.so). Built with upstream LLVM/Clang 21 + LLD 21 with zero
 * closed-source SDK headers or libraries. Also compiles as host C11 for
 * ASan/UBSan unit tests and --mock execution.
 */
#include <stddef.h>
#include <stdint.h>
#include "erhai_llm_abi.h"

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef HVX_Vector erhai_hvx_u_t __attribute__((aligned(1)));
static inline void *erhai_memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)c;
    return dst;
}
static inline void *erhai_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}
#define memset erhai_memset
#define memcpy erhai_memcpy
#else
#include <string.h>
#endif

/* ---- Standard FastRPC 64-bit remote_handle64 ABI ---- */
#define REMOTE_SCALARS_METHOD(sc)  (((sc) >> 24) & 0xFFu)
#define REMOTE_SCALARS_INBUFS(sc)  (((sc) >> 16) & 0xFFu)
#define REMOTE_SCALARS_OUTBUFS(sc) (((sc) >> 8) & 0xFFu)

typedef struct {
    void    *pv;
    uint32_t nLen;
} erhai_remote_buf_t;

typedef union {
    erhai_remote_buf_t buf;
    uint32_t           h;
} erhai_remote_arg_t;

/* ---- Weak QuRT / POSIX / HAP symbols resolved dynamically inside UserPD ---- */
#ifdef __hexagon__
extern int      qurt_hvx_lock(int mode) __attribute__((weak));
extern int      qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
extern void    *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag) __attribute__((weak));
extern int      HAP_release_VTCM(void *pVA) __attribute__((weak));
extern int      HAP_power_set(void *context, void *request) __attribute__((weak));
extern void    *malloc(size_t n) __attribute__((weak));
extern void     free(void *p) __attribute__((weak));

typedef uint32_t erhai_pthread_t;
typedef struct { uint32_t opaque[16]; } erhai_pthread_mutex_t;
typedef struct { uint32_t opaque[16]; } erhai_pthread_cond_t;

extern int pthread_create(erhai_pthread_t *t, const void *attr,
                          void *(*fn)(void *), void *arg) __attribute__((weak));
extern int pthread_join(erhai_pthread_t t, void **retval) __attribute__((weak));
extern int pthread_mutex_init(erhai_pthread_mutex_t *m, const void *attr) __attribute__((weak));
extern int pthread_mutex_destroy(erhai_pthread_mutex_t *m) __attribute__((weak));
extern int pthread_mutex_lock(erhai_pthread_mutex_t *m) __attribute__((weak));
extern int pthread_mutex_unlock(erhai_pthread_mutex_t *m) __attribute__((weak));
extern int pthread_cond_init(erhai_pthread_cond_t *c, const void *attr) __attribute__((weak));
extern int pthread_cond_destroy(erhai_pthread_cond_t *c) __attribute__((weak));
extern int pthread_cond_wait(erhai_pthread_cond_t *c, erhai_pthread_mutex_t *m) __attribute__((weak));
extern int pthread_cond_broadcast(erhai_pthread_cond_t *c) __attribute__((weak));
#else
#include <stdlib.h>
#endif

/* ---- Clean-room HAP_power_request_t ABI (Hexagon SDK binary-stable layout) ---- */
enum {
    ERHAI_HAP_POWER_SET_MIPS_BW  = 1,
    ERHAI_HAP_POWER_SET_HVX      = 5,
    ERHAI_HAP_POWER_SET_APPTYPE  = 6,
    ERHAI_HAP_POWER_SET_DCVS_V2  = 8,
    ERHAI_HAP_POWER_SET_DCVS_V3  = 11,
};

enum {
    ERHAI_HAP_APP_COMPUTE        = 4,    /* HAP_POWER_COMPUTE_CLIENT_CLASS */
    ERHAI_HAP_DCVS_PERF_MODE     = 0x10, /* HAP_DCVS_V2_PERFORMANCE_MODE */
    ERHAI_HAP_VCORNER_DISABLE    = 0x10,
    ERHAI_HAP_VCORNER_TURBO_PLUS = 0x90,
    ERHAI_HAP_VCORNER_MAX        = 0xA0,
};

typedef struct {
    uint32_t target_corner;
    uint32_t min_corner;
    uint32_t max_corner;
} erhai_hap_dcvs_params_t;

typedef struct {
    uint32_t type;
    uint32_t _pad0; /* 8-byte alignment for union containing uint64_t */
    union {
        int32_t  apptype;
        uint32_t hvx_power_up;
        struct {
            uint32_t set_mips;
            uint32_t mipsPerThread;
            uint32_t mipsTotal;
            uint32_t set_bus_bw;
            uint64_t bwBytePerSec;
            uint16_t busbwUsagePercentage;
            uint16_t _pad1;
            uint32_t set_latency;
            int32_t  latency;
        } mips_bw;
        struct {
            uint32_t dcvs_enable;
            uint32_t dcvs_option;
            uint32_t set_dcvs_params;
            erhai_hap_dcvs_params_t dcvs_params;
            uint32_t set_latency;
            int32_t  latency;
        } dcvs_v2;
        struct {
            uint32_t set_dcvs_enable;
            uint32_t dcvs_enable;
            uint32_t dcvs_option;
            uint32_t set_bus_params;
            erhai_hap_dcvs_params_t bus_params;
            uint32_t set_core_params;
            erhai_hap_dcvs_params_t core_params;
            uint32_t set_sleep_disable;
            uint32_t sleep_disable;
            uint32_t set_latency;
            int32_t  latency;
        } dcvs_v3;
        uint8_t raw[128];
    } u;
} erhai_hap_power_req_t;

/* ---- Zero-libm / zero-divsf3 / zero-udivsi3 math helpers ---- */
static inline uint64_t erhai_read_upcycle(void) {
#ifdef __hexagon__
    uint64_t v = 0;
    __asm__ volatile("%0 = upcycle" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

static inline uint64_t erhai_read_hw_ticks(void) {
#ifdef __hexagon__
    if (qurt_sysclock_get_hw_ticks) return qurt_sysclock_get_hw_ticks();
#endif
    return 0;
}

static inline uint32_t erhai_div_1to4(uint32_t x, uint32_t n) {
    if (n <= 1u) return x;
    if (n == 2u) return x >> 1;
    if (n == 3u) return (uint32_t)(((uint64_t)x * 0xAAAAAAABull) >> 33);
    return x >> 2;
}

/* Pure-C reciprocal 1.0f / x (x > 0, no __hexagon_divsf3). */
static inline float erhai_rcpf_pos(float x) {
    if (x <= 1e-30f) return 0.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x7EF311C2u - v.u;
    float y = v.f;
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    y = y * (2.0f - x * y);
    return y;
}

/* Pure-C inverse square root 1.0f / sqrt(x) (x > 0, < 1 ULP). */
static inline float erhai_rsqrtf(float x) {
    if (x <= 1e-30f) return 0.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5F375A86u - (v.u >> 1);
    float y = v.f;
    float x2 = 0.5f * x;
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    y = y * (1.5f - x2 * y * y);
    return y;
}

/* Pure-C expf(x) via range reduction x = k*ln(2) + r, |r| <= ln(2)/2. */
static inline float erhai_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.6931457519531250f;
    const float ln2_lo  = 1.4286067653301870e-6f;
    float kf = x * inv_ln2;
    int32_t k = (kf >= 0.0f) ? (int32_t)(kf + 0.5f) : (int32_t)(kf - 0.5f);
    float fk = (float)k;
    float r = (x - fk * ln2_hi) - fk * ln2_lo;
    /* Degree-5 minimax / Taylor polynomial on [-0.347, 0.347] */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * 0.008333334f))));
    int32_t exp_bits = (k + 127);
    if (exp_bits <= 0) return 0.0f;
    if (exp_bits >= 255) exp_bits = 254;
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)exp_bits << 23;
    return p * s.f;
}

/* ---- Persistent 4-HVX Worker Thread Pool + VTCM Context ---- */
#define ERHAI_LLM_MAX_THREADS 4u

typedef void (*erhai_work_fn_t)(void *ctx, uint32_t tid, uint32_t nthreads);

typedef struct {
    int                   initialized;
    int                   boost_active;
    void                 *vtcm_ptr;
    uint32_t              vtcm_bytes;
    void                 *heap_scratch;
    uint32_t              heap_scratch_bytes;

    /* Persistent worker pool state */
    uint32_t              pool_threads;     /* 1..4 */
    uint32_t              pool_hvx_locked;  /* count of workers that proved HVX lock */
    int                   power_ctx_tag;
#ifdef __hexagon__
    erhai_pthread_t       workers[ERHAI_LLM_MAX_THREADS - 1u];
    erhai_pthread_mutex_t mu;
    erhai_pthread_cond_t  cv_start;
    erhai_pthread_cond_t  cv_done;
    int                   pool_stop;
    uint32_t              job_gen;
    uint32_t              job_active_workers;
    uint32_t              job_done_workers;
    erhai_work_fn_t       job_fn;
    void                 *job_ctx;
    uint32_t              job_nthreads;
    int                   pool_live;
#endif
} erhai_llm_ctx_t;

static erhai_llm_ctx_t g_llm_ctx;

#ifdef __hexagon__
typedef struct {
    erhai_llm_ctx_t *ctx;
    uint32_t         tid;
} erhai_worker_arg_t;

static erhai_worker_arg_t g_worker_args[ERHAI_LLM_MAX_THREADS - 1u];

static void *erhai_pool_worker_main(void *arg) {
    erhai_worker_arg_t *wa = (erhai_worker_arg_t *)arg;
    erhai_llm_ctx_t *c = wa->ctx;
    uint32_t tid = wa->tid;
    uint32_t seen_gen = 0;

    /* Probe HVX 128B lock capability once on startup */
    if (qurt_hvx_lock && qurt_hvx_unlock) {
        if (qurt_hvx_lock(1) == 0) {
            __atomic_fetch_add(&c->pool_hvx_locked, 1u, __ATOMIC_RELAXED);
            qurt_hvx_unlock();
        }
    }

    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (!c->pool_stop && c->job_gen == seen_gen) {
            pthread_cond_wait(&c->cv_start, &c->mu);
        }
        if (c->pool_stop) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        seen_gen = c->job_gen;
        erhai_work_fn_t fn = c->job_fn;
        void *jctx = c->job_ctx;
        uint32_t nth = c->job_nthreads;
        pthread_mutex_unlock(&c->mu);

        if (fn && tid < nth) {
            int locked = 0;
            if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) {
                locked = 1;
            }
            fn(jctx, tid, nth);
            if (locked) qurt_hvx_unlock();
        }

        pthread_mutex_lock(&c->mu);
        c->job_done_workers++;
        if (c->job_done_workers >= c->job_active_workers) {
            pthread_cond_broadcast(&c->cv_done);
        }
        pthread_mutex_unlock(&c->mu);
    }
    return NULL;
}
#endif

static void erhai_pool_dispatch(erhai_llm_ctx_t *c, erhai_work_fn_t fn,
                                void *jctx, uint32_t nthreads) {
    if (nthreads < 1u) nthreads = 1u;
    if (nthreads > ERHAI_LLM_MAX_THREADS) nthreads = ERHAI_LLM_MAX_THREADS;
#ifdef __hexagon__
    if (c->pool_live && nthreads > 1u && nthreads <= c->pool_threads) {
        pthread_mutex_lock(&c->mu);
        c->job_fn = fn;
        c->job_ctx = jctx;
        c->job_nthreads = nthreads;
        c->job_active_workers = c->pool_threads - 1u;
        c->job_done_workers = 0u;
        c->job_gen++;
        pthread_cond_broadcast(&c->cv_start);
        pthread_mutex_unlock(&c->mu);

        /* Caller executes tid=0 concurrently with workers 1..nthreads-1 */
        fn(jctx, 0u, nthreads);

        pthread_mutex_lock(&c->mu);
        while (c->job_done_workers < c->job_active_workers) {
            pthread_cond_wait(&c->cv_done, &c->mu);
        }
        pthread_mutex_unlock(&c->mu);
        return;
    }
#else
    (void)c;
#endif
    fn(jctx, 0u, 1u);
}

/* ---- HAP_power_set Turbo + DDR Bandwidth Boost / Symmetric Release ---- */
static void erhai_llm_apply_power(erhai_llm_ctx_t *c, uint32_t enable,
                                  erhai_llm_power_out_t *out) {
#ifdef __hexagon__
    if (!HAP_power_set) {
        if (out) {
            out->rc_apptype = -1;
            out->rc_hvx = -1;
            out->rc_dcvs_v3 = -1;
            out->rc_dcvs_v2 = -1;
            out->rc_mips_bw = -1;
        }
        return;
    }
    void *pctx = (void *)&c->power_ctx_tag;
    erhai_hap_power_req_t req;

    /* 1. Client class = COMPUTE */
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_APPTYPE;
    req.u.apptype = ERHAI_HAP_APP_COMPUTE;
    int rc_app = HAP_power_set(pctx, &req);

    /* 2. HVX power_up */
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_HVX;
    req.u.hvx_power_up = enable ? 1u : 0u;
    int rc_hvx = HAP_power_set(pctx, &req);

    /* 3. DCVS_v3 Turbo/MAX core + bus corners & sleep disable */
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_DCVS_V3;
    req.u.dcvs_v3.set_dcvs_enable = 1u;
    req.u.dcvs_v3.dcvs_enable = enable ? 0u : 1u; /* 0 = lock at target corner */
    req.u.dcvs_v3.dcvs_option = ERHAI_HAP_DCVS_PERF_MODE;
    req.u.dcvs_v3.set_bus_params = 1u;
    req.u.dcvs_v3.bus_params.min_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.bus_params.max_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.bus_params.target_corner = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.set_core_params = 1u;
    req.u.dcvs_v3.core_params.min_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.core_params.max_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.core_params.target_corner = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.set_sleep_disable = 1u;
    req.u.dcvs_v3.sleep_disable = enable ? 1u : 0u;
    req.u.dcvs_v3.set_latency = 1u;
    req.u.dcvs_v3.latency = enable ? 40 : 65535;
    int rc_v3 = HAP_power_set(pctx, &req);

    /* 4. DCVS_v2 fallback if v3 returned error */
    int rc_v2 = 0;
    if (rc_v3 != 0) {
        memset(&req, 0, sizeof(req));
        req.type = ERHAI_HAP_POWER_SET_DCVS_V2;
        req.u.dcvs_v2.dcvs_enable = enable ? 0u : 1u;
        req.u.dcvs_v2.dcvs_option = ERHAI_HAP_DCVS_PERF_MODE;
        req.u.dcvs_v2.set_dcvs_params = 1u;
        req.u.dcvs_v2.dcvs_params.min_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
        req.u.dcvs_v2.dcvs_params.max_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
        req.u.dcvs_v2.dcvs_params.target_corner = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
        req.u.dcvs_v2.set_latency = 1u;
        req.u.dcvs_v2.latency = enable ? 40 : 65535;
        rc_v2 = HAP_power_set(pctx, &req);
    }

    /* 5. Explicit MIPS + DDR Bus BW vote */
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_MIPS_BW;
    req.u.mips_bw.set_mips = 1u;
    req.u.mips_bw.mipsPerThread = enable ? 2500u : 0u;
    req.u.mips_bw.mipsTotal = enable ? 6000u : 0u;
    req.u.mips_bw.set_bus_bw = 1u;
    req.u.mips_bw.bwBytePerSec = enable ? (60ull * 1024ull * 1024ull * 1024ull) : 0ull;
    req.u.mips_bw.busbwUsagePercentage = enable ? 100u : 0u;
    req.u.mips_bw.set_latency = 1u;
    req.u.mips_bw.latency = enable ? 40 : 65535;
    int rc_mb = HAP_power_set(pctx, &req);

    c->boost_active = enable ? 1 : 0;
    if (out) {
        out->rc_apptype = rc_app;
        out->rc_hvx = rc_hvx;
        out->rc_dcvs_v3 = rc_v3;
        out->rc_dcvs_v2 = rc_v2;
        out->rc_mips_bw = rc_mb;
    }
#else
    c->boost_active = enable ? 1 : 0;
    if (out) {
        out->rc_apptype = 0;
        out->rc_hvx = 0;
        out->rc_dcvs_v3 = 0;
        out->rc_dcvs_v2 = 0;
        out->rc_mips_bw = 0;
    }
#endif
}

/* ---- Context Open / Close ---- */
static void erhai_llm_ctx_open(erhai_llm_ctx_t *c) {
    if (c->initialized) return;
    memset(c, 0, sizeof(*c));
    c->pool_threads = 1u;

#ifdef __hexagon__
    /* Acquire 8 MiB VTCM (fallback 4 MiB -> 2 MiB) */
    if (HAP_request_VTCM) {
        static const uint32_t sizes[3] = {
            8u * 1024u * 1024u,
            4u * 1024u * 1024u,
            2u * 1024u * 1024u
        };
        for (uint32_t i = 0; i < 3u; ++i) {
            void *p = HAP_request_VTCM(sizes[i], 0u);
            if (p) {
                c->vtcm_ptr = p;
                c->vtcm_bytes = sizes[i];
                break;
            }
        }
    }
    if (!c->vtcm_ptr && malloc) {
        c->heap_scratch_bytes = 512u * 1024u;
        c->heap_scratch = malloc(c->heap_scratch_bytes);
    }

    /* Spawn persistent 3 background worker threads (+ caller = 4 HVX threads) */
    if (pthread_create && pthread_join && pthread_mutex_init &&
        pthread_cond_init && pthread_mutex_lock && pthread_mutex_unlock &&
        pthread_cond_wait && pthread_cond_broadcast) {
        if (pthread_mutex_init(&c->mu, NULL) == 0 &&
            pthread_cond_init(&c->cv_start, NULL) == 0 &&
            pthread_cond_init(&c->cv_done, NULL) == 0) {
            uint32_t spawned = 0;
            for (uint32_t i = 0; i < ERHAI_LLM_MAX_THREADS - 1u; ++i) {
                g_worker_args[i].ctx = c;
                g_worker_args[i].tid = i + 1u;
                if (pthread_create(&c->workers[i], NULL, erhai_pool_worker_main,
                                   &g_worker_args[i]) == 0) {
                    spawned++;
                } else {
                    break;
                }
            }
            if (spawned == ERHAI_LLM_MAX_THREADS - 1u) {
                c->pool_threads = ERHAI_LLM_MAX_THREADS;
                c->pool_live = 1;
            } else {
                /* Tear down partial pool */
                pthread_mutex_lock(&c->mu);
                c->pool_stop = 1;
                pthread_cond_broadcast(&c->cv_start);
                pthread_mutex_unlock(&c->mu);
                for (uint32_t i = 0; i < spawned; ++i) pthread_join(c->workers[i], NULL);
                if (pthread_cond_destroy) {
                    pthread_cond_destroy(&c->cv_start);
                    pthread_cond_destroy(&c->cv_done);
                }
                if (pthread_mutex_destroy) pthread_mutex_destroy(&c->mu);
            }
        }
    }
#else
    c->heap_scratch_bytes = 2u * 1024u * 1024u;
    c->heap_scratch = malloc(c->heap_scratch_bytes);
#endif
    c->initialized = 1;
}

static void erhai_llm_ctx_close(erhai_llm_ctx_t *c) {
    if (!c->initialized) return;
    if (c->boost_active) {
        erhai_llm_apply_power(c, 0u, NULL);
    }
#ifdef __hexagon__
    if (c->pool_live) {
        pthread_mutex_lock(&c->mu);
        c->pool_stop = 1;
        pthread_cond_broadcast(&c->cv_start);
        pthread_mutex_unlock(&c->mu);
        for (uint32_t i = 0; i < ERHAI_LLM_MAX_THREADS - 1u; ++i) {
            pthread_join(c->workers[i], NULL);
        }
        if (pthread_cond_destroy) {
            pthread_cond_destroy(&c->cv_start);
            pthread_cond_destroy(&c->cv_done);
        }
        if (pthread_mutex_destroy) pthread_mutex_destroy(&c->mu);
        c->pool_live = 0;
    }
    if (c->vtcm_ptr && HAP_release_VTCM) {
        HAP_release_VTCM(c->vtcm_ptr);
        c->vtcm_ptr = NULL;
        c->vtcm_bytes = 0;
    }
    if (c->heap_scratch && free) {
        free(c->heap_scratch);
        c->heap_scratch = NULL;
    }
#else
    free(c->heap_scratch);
    c->heap_scratch = NULL;
#endif
    c->initialized = 0;
}

/* ---- On-the-fly Q8_0 activation quantization (stored in VTCM) ---- */
static void erhai_skel_quantize_q8_0(const float *src, float *scales_out,
                                     int8_t *qs_out, int8_t *q4_lo_out,
                                     int8_t *q4_hi_out, uint32_t K) {
    uint32_t nb = K >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        const float *x = src + (b << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            float v = x[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float d = amax * (1.0f / 127.0f);
        /* Round scale through fp16 to match GGML Q8_0 bit-for-bit */
        uint16_t dh = erhai_fp32_to_fp16(d);
        scales_out[b] = erhai_fp16_to_fp32(dh);
        float id = (amax > 1e-30f) ? (127.0f * erhai_rcpf_pos(amax)) : 0.0f;
        int8_t *qd = qs_out + (b << 5);
        int8_t *qlo = q4_lo_out + (b << 4);
        int8_t *qhi = q4_hi_out + (b << 4);
        for (uint32_t i = 0; i < 16u; ++i) {
            float v0 = x[i] * id;
            int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
            if (q0 > 127) q0 = 127;
            if (q0 < -127) q0 = -127;
            qd[i] = (int8_t)q0;
            qlo[i] = (int8_t)q0;
            float v1 = x[i + 16u] * id;
            int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
            if (q1 > 127) q1 = 127;
            if (q1 < -127) q1 = -127;
            qd[i + 16u] = (int8_t)q1;
            qhi[i] = (int8_t)q1;
        }
    }
}

/* ---- HVX 128B Accelerated GEMV Kernels ---- */

/* Raw INT8 GEMV: y[N] = W[N,K] * x[K] (1x4 row unrolled, native vrmpy) */
typedef struct {
    const int8_t *W;
    const int8_t *x;
    int32_t      *y;
    uint32_t      N;
    uint32_t      K;
} erhai_gemv_i8_job_t;

static void erhai_gemv_i8_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_gemv_i8_job_t *j = (erhai_gemv_i8_job_t *)vctx;
    uint32_t chunk = erhai_div_1to4(j->N + nth - 1u, nth);
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= j->N) return;
    if (r1 > j->N) r1 = j->N;

    uint32_t K = j->K;
#ifdef __hexagon__
    uint32_t k128 = K & ~127u;
    uint32_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        const int8_t *w0 = j->W + (size_t)(r + 0u) * K;
        const int8_t *w1 = j->W + (size_t)(r + 1u) * K;
        const int8_t *w2 = j->W + (size_t)(r + 2u) * K;
        const int8_t *w3 = j->W + (size_t)(r + 3u) * K;
        HVX_Vector a0 = Q6_V_vzero();
        HVX_Vector a1 = Q6_V_vzero();
        HVX_Vector a2 = Q6_V_vzero();
        HVX_Vector a3 = Q6_V_vzero();
        for (uint32_t k = 0; k < k128; k += 128u) {
            HVX_Vector vx = *(const erhai_hvx_u_t *)(j->x + k);
            a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, *(const erhai_hvx_u_t *)(w0 + k), vx);
            a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, *(const erhai_hvx_u_t *)(w1 + k), vx);
            a2 = Q6_Vw_vrmpyacc_VwVbVb(a2, *(const erhai_hvx_u_t *)(w2 + k), vx);
            a3 = Q6_Vw_vrmpyacc_VwVbVb(a3, *(const erhai_hvx_u_t *)(w3 + k), vx);
        }
        int32_t buf0[32] __attribute__((aligned(128)));
        int32_t buf1[32] __attribute__((aligned(128)));
        int32_t buf2[32] __attribute__((aligned(128)));
        int32_t buf3[32] __attribute__((aligned(128)));
        *(HVX_Vector *)buf0 = a0;
        *(HVX_Vector *)buf1 = a1;
        *(HVX_Vector *)buf2 = a2;
        *(HVX_Vector *)buf3 = a3;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint32_t i = 0; i < 32u; ++i) {
            s0 += buf0[i]; s1 += buf1[i]; s2 += buf2[i]; s3 += buf3[i];
        }
        for (uint32_t k = k128; k < K; ++k) {
            int32_t xv = (int32_t)j->x[k];
            s0 += (int32_t)w0[k] * xv;
            s1 += (int32_t)w1[k] * xv;
            s2 += (int32_t)w2[k] * xv;
            s3 += (int32_t)w3[k] * xv;
        }
        j->y[r + 0u] = s0; j->y[r + 1u] = s1;
        j->y[r + 2u] = s2; j->y[r + 3u] = s3;
    }
    for (; r < r1; ++r) {
        const int8_t *w0 = j->W + (size_t)r * K;
        HVX_Vector a0 = Q6_V_vzero();
        for (uint32_t k = 0; k < k128; k += 128u) {
            HVX_Vector vx = *(const erhai_hvx_u_t *)(j->x + k);
            a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, *(const erhai_hvx_u_t *)(w0 + k), vx);
        }
        int32_t buf0[32] __attribute__((aligned(128)));
        *(HVX_Vector *)buf0 = a0;
        int32_t s0 = 0;
        for (uint32_t i = 0; i < 32u; ++i) s0 += buf0[i];
        for (uint32_t k = k128; k < K; ++k) s0 += (int32_t)w0[k] * (int32_t)j->x[k];
        j->y[r] = s0;
    }
#else
    for (uint32_t r = r0; r < r1; ++r) {
        const int8_t *w0 = j->W + (size_t)r * K;
        int32_t s0 = 0;
        for (uint32_t k = 0; k < K; ++k) s0 += (int32_t)w0[k] * (int32_t)j->x[k];
        j->y[r] = s0;
    }
#endif
}

/* Quantized Planar Q4_0 / Q8_0 GEMV worker: zero scalar gather, 1-cycle 128B vmemu */
typedef struct {
    const uint8_t *W;
    const float   *x_scales;
    const int8_t  *x_qs;
    const int8_t  *x_q4_lo;
    const int8_t  *x_q4_hi;
    float         *y;
    uint32_t       N;
    uint32_t       K;
    uint32_t       quant_type;
} erhai_gemv_q_job_t;

/* Fast branchless fp16->fp32 for scalar tail / non-Hexagon host */
static inline float erhai_fp16_fast(uint16_t h) {
    uint32_t exp = (uint32_t)(h & 0x7C00u);
    if (__builtin_expect(exp == 0u || exp == 0x7C00u, 0)) {
        return erhai_fp16_to_fp32(h);
    }
    uint32_t f = ((uint32_t)(h & 0x8000u) << 16)
               | (((uint32_t)(h & 0x7FFFu) + 0x1C000u) << 13);
    union { uint32_t u; float f; } u;
    u.u = f;
    return u.f;
}

#ifdef __hexagon__
/* IEEE fp32 multiply via native HVX qf32 (works on all HVX v68-v79) */
static inline HVX_Vector erhai_hvx_vmpy_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

/* Bit-exact IEEE-754 fp16->fp32 for 32 zero-extended u32 lanes (normals + +-0) */
static inline HVX_Vector erhai_hvx_u16w_to_f32(HVX_Vector u) {
    HVX_Vector v_sign = Q6_Vw_vasl_VwR(Q6_V_vand_VV(u, Q6_V_vsplat_R(0x00008000)), 16);
    HVX_Vector v_em   = Q6_V_vand_VV(u, Q6_V_vsplat_R(0x00007FFF));
    HVX_VectorPred qz = Q6_Q_vcmp_eq_VwVw(v_em, Q6_V_vzero());
    HVX_Vector v_body = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_em, Q6_V_vsplat_R(0x0001C000)), 13);
    return Q6_V_vmux_QVV(qz, v_sign, Q6_V_vor_VV(v_sign, v_body));
}

/* Convert 64 packed IEEE fp16 values -> 2x32 linear IEEE fp32 vectors */
static inline void erhai_hvx_fp16_to_f32_pair(HVX_Vector vh,
                                              HVX_Vector *lo_out,
                                              HVX_Vector *hi_out) {
    HVX_VectorPair up = Q6_Wuw_vunpack_Vuh(vh);
    *lo_out = erhai_hvx_u16w_to_f32(Q6_V_lo_W(up));
    *hi_out = erhai_hvx_u16w_to_f32(Q6_V_hi_W(up));
}

/* Reduce 32-lane qf32 HVX accumulator to a single scalar float (once per row) */
static inline float erhai_hvx_reduce_qf32(HVX_Vector vacc) {
    /* Vector-domain tree reduction across 32 lanes (5 steps), then 1 scalar read */
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 64));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 32));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 16));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 8));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 4));
    float out[32] __attribute__((aligned(128)));
    *(HVX_Vector *)out = Q6_Vsf_equals_Vqf32(vacc);
    return out[0];
}
#endif

static void erhai_gemv_q_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_gemv_q_job_t *j = (erhai_gemv_q_job_t *)vctx;
    uint32_t chunk = erhai_div_1to4(j->N + nth - 1u, nth);
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= j->N) return;
    if (r1 > j->N) r1 = j->N;

    uint32_t nb = j->K >> 5;
    if (j->quant_type == ERHAI_QUANT_Q4_0) {
        size_t qs_bytes = (size_t)nb << 4;
        size_t row_bytes = qs_bytes + ((size_t)nb << 1);
#ifdef __hexagon__
        HVX_Vector v_mask_lo = Q6_V_vsplat_R(0x0F0F0F0F);
        HVX_Vector v_mask_hi = Q6_V_vsplat_R(0xF0F0F0F0);
        HVX_Vector v_eight   = Q6_V_vsplat_R(0x08080808);
        uint32_t nb64 = nb & ~63u;
        uint32_t nb8  = nb & ~7u;
        int32_t psum0[32] __attribute__((aligned(128)));

        uint32_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            const uint8_t *wqs0 = j->W + (size_t)(r + 0u) * row_bytes;
            const uint16_t *wd0 = (const uint16_t *)(wqs0 + qs_bytes);
            const uint8_t *wqs1 = j->W + (size_t)(r + 1u) * row_bytes;
            const uint16_t *wd1 = (const uint16_t *)(wqs1 + qs_bytes);
            HVX_Vector vacc0 = Q6_V_vzero();
            HVX_Vector vacc1 = Q6_V_vzero();
            uint32_t b = 0;

            /* Full HVX-domain 64-block (2048 weights) inner loop: zero scalar stores */
            for (; b < nb64; b += 64u) {
                HVX_Vector xs_lo = *(const HVX_Vector *)(j->x_scales + b);
                HVX_Vector xs_hi = *(const HVX_Vector *)(j->x_scales + b + 32u);

                /* Row 0 & Row 1: convert 64 IEEE fp16 scales -> 2x32 linear fp32 * x_scales */
                HVX_Vector d0_lo, d0_hi, d1_lo, d1_hi;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(wd0 + b), &d0_lo, &d0_hi);
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(wd1 + b), &d1_lo, &d1_hi);
                HVX_Vector s0_lo = erhai_hvx_vmpy_sf(d0_lo, xs_lo);
                HVX_Vector s0_hi = erhai_hvx_vmpy_sf(d0_hi, xs_hi);
                HVX_Vector s1_lo = erhai_hvx_vmpy_sf(d1_lo, xs_lo);
                HVX_Vector s1_hi = erhai_hvx_vmpy_sf(d1_hi, xs_hi);

                /* Expand each 32-scale vector into 4x (8 scales repeated x4 lanes) */
                HVX_Vector vs0_arr[8], vs1_arr[8];
                {
                    HVX_VectorPair p0a = Q6_W_vshuff_VVR(s0_lo, s0_lo, -4);
                    HVX_VectorPair p0b = Q6_W_vshuff_VVR(Q6_V_lo_W(p0a), Q6_V_lo_W(p0a), -4);
                    HVX_VectorPair p0c = Q6_W_vshuff_VVR(Q6_V_hi_W(p0a), Q6_V_hi_W(p0a), -4);
                    vs0_arr[0] = Q6_V_lo_W(p0b); vs0_arr[1] = Q6_V_hi_W(p0b);
                    vs0_arr[2] = Q6_V_lo_W(p0c); vs0_arr[3] = Q6_V_hi_W(p0c);
                    HVX_VectorPair p0d = Q6_W_vshuff_VVR(s0_hi, s0_hi, -4);
                    HVX_VectorPair p0e = Q6_W_vshuff_VVR(Q6_V_lo_W(p0d), Q6_V_lo_W(p0d), -4);
                    HVX_VectorPair p0f = Q6_W_vshuff_VVR(Q6_V_hi_W(p0d), Q6_V_hi_W(p0d), -4);
                    vs0_arr[4] = Q6_V_lo_W(p0e); vs0_arr[5] = Q6_V_hi_W(p0e);
                    vs0_arr[6] = Q6_V_lo_W(p0f); vs0_arr[7] = Q6_V_hi_W(p0f);

                    HVX_VectorPair p1a = Q6_W_vshuff_VVR(s1_lo, s1_lo, -4);
                    HVX_VectorPair p1b = Q6_W_vshuff_VVR(Q6_V_lo_W(p1a), Q6_V_lo_W(p1a), -4);
                    HVX_VectorPair p1c = Q6_W_vshuff_VVR(Q6_V_hi_W(p1a), Q6_V_hi_W(p1a), -4);
                    vs1_arr[0] = Q6_V_lo_W(p1b); vs1_arr[1] = Q6_V_hi_W(p1b);
                    vs1_arr[2] = Q6_V_lo_W(p1c); vs1_arr[3] = Q6_V_hi_W(p1c);
                    HVX_VectorPair p1d = Q6_W_vshuff_VVR(s1_hi, s1_hi, -4);
                    HVX_VectorPair p1e = Q6_W_vshuff_VVR(Q6_V_lo_W(p1d), Q6_V_lo_W(p1d), -4);
                    HVX_VectorPair p1f = Q6_W_vshuff_VVR(Q6_V_hi_W(p1d), Q6_V_hi_W(p1d), -4);
                    vs1_arr[4] = Q6_V_lo_W(p1e); vs1_arr[5] = Q6_V_hi_W(p1e);
                    vs1_arr[6] = Q6_V_lo_W(p1f); vs1_arr[7] = Q6_V_hi_W(p1f);
                }

                for (uint32_t g = 0; g < 8u; ++g) {
                    size_t boff = (size_t)(b + (g << 3)) << 4;
                    HVX_Vector vxlo = *(const HVX_Vector *)(j->x_q4_lo + boff);
                    HVX_Vector vxhi = *(const HVX_Vector *)(j->x_q4_hi + boff);
                    HVX_Vector vr0  = *(const erhai_hvx_u_t *)(wqs0 + boff);
                    HVX_Vector vr1  = *(const erhai_hvx_u_t *)(wqs1 + boff);
                    HVX_Vector vlo0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vr0, v_mask_lo), v_eight);
                    HVX_Vector vhi0 = Q6_Vb_vsub_VbVb(Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(vr0, v_mask_hi), 4), v_eight);
                    HVX_Vector vlo1 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vr1, v_mask_lo), v_eight);
                    HVX_Vector vhi1 = Q6_Vb_vsub_VbVb(Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(vr1, v_mask_hi), 4), v_eight);
                    HVX_Vector vp0  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(vlo0, vxlo), vhi0, vxhi);
                    HVX_Vector vp1  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(vlo1, vxlo), vhi1, vxhi);
                    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vp0), vs0_arr[g]));
                    vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vp1), vs1_arr[g]));
                }
            }

            float sum0 = erhai_hvx_reduce_qf32(vacc0);
            float sum1 = erhai_hvx_reduce_qf32(vacc1);

            for (; b < nb8; b += 8u) {
                size_t boff = (size_t)b << 4;
                HVX_Vector vxlo = *(const HVX_Vector *)(j->x_q4_lo + boff);
                HVX_Vector vxhi = *(const HVX_Vector *)(j->x_q4_hi + boff);
                HVX_Vector vr0  = *(const erhai_hvx_u_t *)(wqs0 + boff);
                HVX_Vector vr1  = *(const erhai_hvx_u_t *)(wqs1 + boff);
                HVX_Vector vlo0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vr0, v_mask_lo), v_eight);
                HVX_Vector vhi0 = Q6_Vb_vsub_VbVb(Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(vr0, v_mask_hi), 4), v_eight);
                HVX_Vector vlo1 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vr1, v_mask_lo), v_eight);
                HVX_Vector vhi1 = Q6_Vb_vsub_VbVb(Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(vr1, v_mask_hi), 4), v_eight);
                HVX_Vector vp0  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(vlo0, vxlo), vhi0, vxhi);
                HVX_Vector vp1  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(vlo1, vxlo), vhi1, vxhi);
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 4));
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 8));
                *(HVX_Vector *)psum0 = vp0;
                for (uint32_t g = 0; g < 8u; ++g) {
                    sum0 += (float)psum0[g * 4u] * (erhai_fp16_fast(wd0[b + g]) * j->x_scales[b + g]);
                }
                vp1 = Q6_Vw_vadd_VwVw(vp1, Q6_V_vror_VR(vp1, 4));
                vp1 = Q6_Vw_vadd_VwVw(vp1, Q6_V_vror_VR(vp1, 8));
                *(HVX_Vector *)psum0 = vp1;
                for (uint32_t g = 0; g < 8u; ++g) {
                    sum1 += (float)psum0[g * 4u] * (erhai_fp16_fast(wd1[b + g]) * j->x_scales[b + g]);
                }
            }
            for (; b < nb; ++b) {
                const uint8_t *q0 = wqs0 + ((size_t)b << 4);
                const uint8_t *q1 = wqs1 + ((size_t)b << 4);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t is0 = 0, is1 = 0;
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint8_t b0 = q0[i], b1 = q1[i];
                    int32_t xl = (int32_t)xq[i], xh = (int32_t)xq[i + 16u];
                    is0 += ((int32_t)(b0 & 0x0Fu) - 8) * xl + ((int32_t)(b0 >> 4) - 8) * xh;
                    is1 += ((int32_t)(b1 & 0x0Fu) - 8) * xl + ((int32_t)(b1 >> 4) - 8) * xh;
                }
                float xs = j->x_scales[b];
                sum0 += (float)is0 * (erhai_fp16_fast(wd0[b]) * xs);
                sum1 += (float)is1 * (erhai_fp16_fast(wd1[b]) * xs);
            }
            j->y[r + 0u] = sum0;
            j->y[r + 1u] = sum1;
        }
        for (; r < r1; ++r) {
            const uint8_t *wqs0 = j->W + (size_t)r * row_bytes;
            const uint16_t *wd0 = (const uint16_t *)(wqs0 + qs_bytes);
            HVX_Vector vacc0 = Q6_V_vzero();
            uint32_t b = 0;
            for (; b < nb64; b += 64u) {
                HVX_Vector xs_lo = *(const HVX_Vector *)(j->x_scales + b);
                HVX_Vector xs_hi = *(const HVX_Vector *)(j->x_scales + b + 32u);
                HVX_Vector d0_lo, d0_hi;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(wd0 + b), &d0_lo, &d0_hi);
                HVX_Vector s0_lo = erhai_hvx_vmpy_sf(d0_lo, xs_lo);
                HVX_Vector s0_hi = erhai_hvx_vmpy_sf(d0_hi, xs_hi);
                HVX_Vector vs0_arr[8];
                HVX_VectorPair p0a = Q6_W_vshuff_VVR(s0_lo, s0_lo, -4);
                HVX_VectorPair p0b = Q6_W_vshuff_VVR(Q6_V_lo_W(p0a), Q6_V_lo_W(p0a), -4);
                HVX_VectorPair p0c = Q6_W_vshuff_VVR(Q6_V_hi_W(p0a), Q6_V_hi_W(p0a), -4);
                vs0_arr[0] = Q6_V_lo_W(p0b); vs0_arr[1] = Q6_V_hi_W(p0b);
                vs0_arr[2] = Q6_V_lo_W(p0c); vs0_arr[3] = Q6_V_hi_W(p0c);
                HVX_VectorPair p0d = Q6_W_vshuff_VVR(s0_hi, s0_hi, -4);
                HVX_VectorPair p0e = Q6_W_vshuff_VVR(Q6_V_lo_W(p0d), Q6_V_lo_W(p0d), -4);
                HVX_VectorPair p0f = Q6_W_vshuff_VVR(Q6_V_hi_W(p0d), Q6_V_hi_W(p0d), -4);
                vs0_arr[4] = Q6_V_lo_W(p0e); vs0_arr[5] = Q6_V_hi_W(p0e);
                vs0_arr[6] = Q6_V_lo_W(p0f); vs0_arr[7] = Q6_V_hi_W(p0f);
                for (uint32_t g = 0; g < 8u; ++g) {
                    size_t boff = (size_t)(b + (g << 3)) << 4;
                    HVX_Vector vxlo = *(const HVX_Vector *)(j->x_q4_lo + boff);
                    HVX_Vector vxhi = *(const HVX_Vector *)(j->x_q4_hi + boff);
                    HVX_Vector vr0  = *(const erhai_hvx_u_t *)(wqs0 + boff);
                    HVX_Vector vlo0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vr0, v_mask_lo), v_eight);
                    HVX_Vector vhi0 = Q6_Vb_vsub_VbVb(Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(vr0, v_mask_hi), 4), v_eight);
                    HVX_Vector vp0  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(vlo0, vxlo), vhi0, vxhi);
                    vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vp0), vs0_arr[g]));
                }
            }
            float sum0 = erhai_hvx_reduce_qf32(vacc0);
            for (; b < nb8; b += 8u) {
                size_t boff = (size_t)b << 4;
                HVX_Vector vxlo = *(const HVX_Vector *)(j->x_q4_lo + boff);
                HVX_Vector vxhi = *(const HVX_Vector *)(j->x_q4_hi + boff);
                HVX_Vector vr0  = *(const erhai_hvx_u_t *)(wqs0 + boff);
                HVX_Vector vlo0 = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vr0, v_mask_lo), v_eight);
                HVX_Vector vhi0 = Q6_Vb_vsub_VbVb(Q6_Vuh_vlsr_VuhR(Q6_V_vand_VV(vr0, v_mask_hi), 4), v_eight);
                HVX_Vector vp0  = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(vlo0, vxlo), vhi0, vxhi);
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 4));
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 8));
                *(HVX_Vector *)psum0 = vp0;
                for (uint32_t g = 0; g < 8u; ++g) {
                    sum0 += (float)psum0[g * 4u] * (erhai_fp16_fast(wd0[b + g]) * j->x_scales[b + g]);
                }
            }
            for (; b < nb; ++b) {
                const uint8_t *q0 = wqs0 + ((size_t)b << 4);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t is0 = 0;
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint8_t b0 = q0[i];
                    is0 += ((int32_t)(b0 & 0x0Fu) - 8) * (int32_t)xq[i]
                         + ((int32_t)(b0 >> 4) - 8) * (int32_t)xq[i + 16u];
                }
                sum0 += (float)is0 * (erhai_fp16_fast(wd0[b]) * j->x_scales[b]);
            }
            j->y[r] = sum0;
        }
#else
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t *wqs = j->W + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)(wqs + qs_bytes);
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint8_t *q = wqs + ((size_t)b << 4);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t isum = 0;
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint8_t byte = q[i];
                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                          + ((int32_t)(byte >> 4) - 8)    * (int32_t)xq[i + 16u];
                }
                sum += (float)isum * (erhai_fp16_fast(wd[b]) * j->x_scales[b]);
            }
            j->y[r] = sum;
        }
#endif
    } else {
        /* ERHAI_QUANT_Q8_0 Planar */
        size_t qs_bytes = (size_t)nb << 5;
        size_t row_bytes = qs_bytes + ((size_t)nb << 1);
#ifdef __hexagon__
        uint32_t nb64 = nb & ~63u;
        uint32_t nb4  = nb & ~3u;
        int32_t psum0[32] __attribute__((aligned(128)));
        uint32_t r = r0;
        for (; r + 2u <= r1; r += 2u) {
            const int8_t *wqs0 = (const int8_t *)(j->W + (size_t)(r + 0u) * row_bytes);
            const uint16_t *wd0 = (const uint16_t *)((const uint8_t *)wqs0 + qs_bytes);
            const int8_t *wqs1 = (const int8_t *)(j->W + (size_t)(r + 1u) * row_bytes);
            const uint16_t *wd1 = (const uint16_t *)((const uint8_t *)wqs1 + qs_bytes);
            HVX_Vector vacc0 = Q6_V_vzero();
            HVX_Vector vacc1 = Q6_V_vzero();
            uint32_t b = 0;

            /* Full HVX-domain 64-block (2048 weights) inner loop: zero scalar stores */
            for (; b < nb64; b += 64u) {
                HVX_Vector xs_lo = *(const HVX_Vector *)(j->x_scales + b);
                HVX_Vector xs_hi = *(const HVX_Vector *)(j->x_scales + b + 32u);

                HVX_Vector d0_lo, d0_hi, d1_lo, d1_hi;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(wd0 + b), &d0_lo, &d0_hi);
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(wd1 + b), &d1_lo, &d1_hi);
                HVX_Vector s0_lo = erhai_hvx_vmpy_sf(d0_lo, xs_lo);
                HVX_Vector s0_hi = erhai_hvx_vmpy_sf(d0_hi, xs_hi);
                HVX_Vector s1_lo = erhai_hvx_vmpy_sf(d1_lo, xs_lo);
                HVX_Vector s1_hi = erhai_hvx_vmpy_sf(d1_hi, xs_hi);

                /* Process 2 halves of 32 blocks (each 32 blocks -> 8x 128B Q8_0 chunks) */
                HVX_Vector s0_halves[2] = { s0_lo, s0_hi };
                HVX_Vector s1_halves[2] = { s1_lo, s1_hi };
                for (uint32_t h = 0; h < 2u; ++h) {
                    HVX_VectorPair p0a = Q6_W_vshuff_VVR(s0_halves[h], s0_halves[h], -4);
                    HVX_VectorPair p0b = Q6_W_vshuff_VVR(Q6_V_lo_W(p0a), Q6_V_lo_W(p0a), -4);
                    HVX_VectorPair p0c = Q6_W_vshuff_VVR(Q6_V_hi_W(p0a), Q6_V_hi_W(p0a), -4);
                    HVX_Vector q0_4[4] = { Q6_V_lo_W(p0b), Q6_V_hi_W(p0b), Q6_V_lo_W(p0c), Q6_V_hi_W(p0c) };

                    HVX_VectorPair p1a = Q6_W_vshuff_VVR(s1_halves[h], s1_halves[h], -4);
                    HVX_VectorPair p1b = Q6_W_vshuff_VVR(Q6_V_lo_W(p1a), Q6_V_lo_W(p1a), -4);
                    HVX_VectorPair p1c = Q6_W_vshuff_VVR(Q6_V_hi_W(p1a), Q6_V_hi_W(p1a), -4);
                    HVX_Vector q1_4[4] = { Q6_V_lo_W(p1b), Q6_V_hi_W(p1b), Q6_V_lo_W(p1c), Q6_V_hi_W(p1c) };

                    for (uint32_t q = 0; q < 4u; ++q) {
                        HVX_VectorPair e0 = Q6_W_vshuff_VVR(q0_4[q], q0_4[q], -4);
                        HVX_VectorPair e1 = Q6_W_vshuff_VVR(q1_4[q], q1_4[q], -4);
                        uint32_t b0 = b + (h << 5) + (q << 3);
                        size_t boff0 = (size_t)b0 << 5;
                        size_t boff1 = (size_t)(b0 + 4u) << 5;

                        HVX_Vector vx0  = *(const HVX_Vector *)(j->x_qs + boff0);
                        HVX_Vector vw0a = *(const erhai_hvx_u_t *)(wqs0 + boff0);
                        HVX_Vector vw1a = *(const erhai_hvx_u_t *)(wqs1 + boff0);
                        vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vw0a, vx0)), Q6_V_lo_W(e0)));
                        vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vw1a, vx0)), Q6_V_lo_W(e1)));

                        HVX_Vector vx1  = *(const HVX_Vector *)(j->x_qs + boff1);
                        HVX_Vector vw0b = *(const erhai_hvx_u_t *)(wqs0 + boff1);
                        HVX_Vector vw1b = *(const erhai_hvx_u_t *)(wqs1 + boff1);
                        vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vw0b, vx1)), Q6_V_hi_W(e0)));
                        vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vw1b, vx1)), Q6_V_hi_W(e1)));
                    }
                }
            }

            float sum0 = erhai_hvx_reduce_qf32(vacc0);
            float sum1 = erhai_hvx_reduce_qf32(vacc1);

            for (; b < nb4; b += 4u) {
                size_t boff = (size_t)b << 5;
                HVX_Vector vx  = *(const HVX_Vector *)(j->x_qs + boff);
                HVX_Vector vw0 = *(const erhai_hvx_u_t *)(wqs0 + boff);
                HVX_Vector vw1 = *(const erhai_hvx_u_t *)(wqs1 + boff);
                HVX_Vector vp0 = Q6_Vw_vrmpy_VbVb(vw0, vx);
                HVX_Vector vp1 = Q6_Vw_vrmpy_VbVb(vw1, vx);
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 4));
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 8));
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 16));
                *(HVX_Vector *)psum0 = vp0;
                for (uint32_t g = 0; g < 4u; ++g) {
                    sum0 += (float)psum0[g << 3] * (erhai_fp16_fast(wd0[b + g]) * j->x_scales[b + g]);
                }
                vp1 = Q6_Vw_vadd_VwVw(vp1, Q6_V_vror_VR(vp1, 4));
                vp1 = Q6_Vw_vadd_VwVw(vp1, Q6_V_vror_VR(vp1, 8));
                vp1 = Q6_Vw_vadd_VwVw(vp1, Q6_V_vror_VR(vp1, 16));
                *(HVX_Vector *)psum0 = vp1;
                for (uint32_t g = 0; g < 4u; ++g) {
                    sum1 += (float)psum0[g << 3] * (erhai_fp16_fast(wd1[b + g]) * j->x_scales[b + g]);
                }
            }
            for (; b < nb; ++b) {
                const int8_t *q0 = wqs0 + ((size_t)b << 5);
                const int8_t *q1 = wqs1 + ((size_t)b << 5);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t is0 = 0, is1 = 0;
                for (uint32_t i = 0; i < 32u; ++i) {
                    int32_t xv = (int32_t)xq[i];
                    is0 += (int32_t)q0[i] * xv;
                    is1 += (int32_t)q1[i] * xv;
                }
                float xs = j->x_scales[b];
                sum0 += (float)is0 * (erhai_fp16_fast(wd0[b]) * xs);
                sum1 += (float)is1 * (erhai_fp16_fast(wd1[b]) * xs);
            }
            j->y[r + 0u] = sum0;
            j->y[r + 1u] = sum1;
        }
        for (; r < r1; ++r) {
            const int8_t *wqs0 = (const int8_t *)(j->W + (size_t)r * row_bytes);
            const uint16_t *wd0 = (const uint16_t *)((const uint8_t *)wqs0 + qs_bytes);
            HVX_Vector vacc0 = Q6_V_vzero();
            uint32_t b = 0;
            for (; b < nb64; b += 64u) {
                HVX_Vector xs_lo = *(const HVX_Vector *)(j->x_scales + b);
                HVX_Vector xs_hi = *(const HVX_Vector *)(j->x_scales + b + 32u);
                HVX_Vector d0_lo, d0_hi;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(wd0 + b), &d0_lo, &d0_hi);
                HVX_Vector s0_halves[2] = {
                    erhai_hvx_vmpy_sf(d0_lo, xs_lo),
                    erhai_hvx_vmpy_sf(d0_hi, xs_hi)
                };
                for (uint32_t h = 0; h < 2u; ++h) {
                    HVX_VectorPair p0a = Q6_W_vshuff_VVR(s0_halves[h], s0_halves[h], -4);
                    HVX_VectorPair p0b = Q6_W_vshuff_VVR(Q6_V_lo_W(p0a), Q6_V_lo_W(p0a), -4);
                    HVX_VectorPair p0c = Q6_W_vshuff_VVR(Q6_V_hi_W(p0a), Q6_V_hi_W(p0a), -4);
                    HVX_Vector q0_4[4] = { Q6_V_lo_W(p0b), Q6_V_hi_W(p0b), Q6_V_lo_W(p0c), Q6_V_hi_W(p0c) };
                    for (uint32_t q = 0; q < 4u; ++q) {
                        HVX_VectorPair e0 = Q6_W_vshuff_VVR(q0_4[q], q0_4[q], -4);
                        uint32_t b0 = b + (h << 5) + (q << 3);
                        size_t boff0 = (size_t)b0 << 5;
                        size_t boff1 = (size_t)(b0 + 4u) << 5;
                        HVX_Vector vx0  = *(const HVX_Vector *)(j->x_qs + boff0);
                        HVX_Vector vw0a = *(const erhai_hvx_u_t *)(wqs0 + boff0);
                        vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vw0a, vx0)), Q6_V_lo_W(e0)));
                        HVX_Vector vx1  = *(const HVX_Vector *)(j->x_qs + boff1);
                        HVX_Vector vw0b = *(const erhai_hvx_u_t *)(wqs0 + boff1);
                        vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vw0b, vx1)), Q6_V_hi_W(e0)));
                    }
                }
            }
            float sum0 = erhai_hvx_reduce_qf32(vacc0);
            for (; b < nb4; b += 4u) {
                size_t boff = (size_t)b << 5;
                HVX_Vector vx  = *(const HVX_Vector *)(j->x_qs + boff);
                HVX_Vector vw0 = *(const erhai_hvx_u_t *)(wqs0 + boff);
                HVX_Vector vp0 = Q6_Vw_vrmpy_VbVb(vw0, vx);
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 4));
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 8));
                vp0 = Q6_Vw_vadd_VwVw(vp0, Q6_V_vror_VR(vp0, 16));
                *(HVX_Vector *)psum0 = vp0;
                for (uint32_t g = 0; g < 4u; ++g) {
                    sum0 += (float)psum0[g << 3] * (erhai_fp16_fast(wd0[b + g]) * j->x_scales[b + g]);
                }
            }
            for (; b < nb; ++b) {
                const int8_t *q0 = wqs0 + ((size_t)b << 5);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t is0 = 0;
                for (uint32_t i = 0; i < 32u; ++i) is0 += (int32_t)q0[i] * (int32_t)xq[i];
                sum0 += (float)is0 * (erhai_fp16_fast(wd0[b]) * j->x_scales[b]);
            }
            j->y[r] = sum0;
        }
#else
        for (uint32_t r = r0; r < r1; ++r) {
            const int8_t *wqs = (const int8_t *)(j->W + (size_t)r * row_bytes);
            const uint16_t *wd = (const uint16_t *)((const uint8_t *)wqs + qs_bytes);
            float sum = 0.0f;
            for (uint32_t b = 0; b < nb; ++b) {
                const int8_t *wq = wqs + ((size_t)b << 5);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t isum = 0;
                for (uint32_t i = 0; i < 32u; ++i) isum += (int32_t)wq[i] * (int32_t)xq[i];
                sum += (float)isum * (erhai_fp16_fast(wd[b]) * j->x_scales[b]);
            }
            j->y[r] = sum;
        }
#endif
    }
}

static void erhai_skel_gemv_q(erhai_llm_ctx_t *c, const uint8_t *W,
                              const float *x_scales, const int8_t *x_qs,
                              const int8_t *x_q4_lo, const int8_t *x_q4_hi,
                              float *y, uint32_t N, uint32_t K,
                              uint32_t quant_type, uint32_t nthreads) {
    erhai_gemv_q_job_t job;
    job.W = W;
    job.x_scales = x_scales;
    job.x_qs = x_qs;
    job.x_q4_lo = x_q4_lo;
    job.x_q4_hi = x_q4_hi;
    job.y = y;
    job.N = N;
    job.K = K;
    job.quant_type = quant_type;
    erhai_pool_dispatch(c, erhai_gemv_q_worker, &job, nthreads);
}

/* ---- Fused Multi-Layer Transformer Execution inside VTCM ---- */
static inline uintptr_t align128(uintptr_t p) {
    return (p + 127u) & ~(uintptr_t)127u;
}

static int erhai_skel_transformer_step(
    erhai_llm_ctx_t *c,
    const erhai_llm_step_cfg_t *cfg,
    const uint8_t *attn_w,
    const uint8_t *ffn_w,
    const float *norms_and_rope,
    float *hidden_states,
    uint16_t *kv_cache,
    erhai_llm_step_stats_t *stats)
{
    uint32_t dim = cfg->dim;
    uint32_t hidden = cfg->hidden_dim;
    uint32_t n_heads = cfg->n_heads;
    uint32_t n_kv = cfg->n_kv_heads;
    uint32_t hd = cfg->head_dim;
    uint32_t kv_dim = n_kv * hd;
    uint32_t half_hd = hd >> 1;
    uint32_t max_seq = cfg->max_seq_len;
    if (!dim || !hidden || !n_heads || !n_kv || !hd || !max_seq || (dim & 31u) || (hidden & 31u)) {
        return -1;
    }
    uint32_t kv_group = 1u;
    {
        uint32_t g = n_kv;
        while (g < n_heads) { g += n_kv; kv_group++; }
    }

    uint32_t max_k = (hidden > dim) ? hidden : dim;
    uint32_t max_nb = max_k >> 5;

    /* Carve hot activation scratch out of 8 MiB VTCM (or fallback heap) */
    uint8_t *scratch = (cfg->use_vtcm && c->vtcm_ptr) ? (uint8_t *)c->vtcm_ptr
                                                      : (uint8_t *)c->heap_scratch;
    uint32_t scratch_cap = (cfg->use_vtcm && c->vtcm_ptr) ? c->vtcm_bytes
                                                          : c->heap_scratch_bytes;
    if (!scratch) return -2;

    uintptr_t base = (uintptr_t)scratch;
    uintptr_t cur = align128(base);
    float  *x_norm   = (float *)cur;  cur = align128(cur + (size_t)dim * sizeof(float));
    float  *q        = (float *)cur;  cur = align128(cur + (size_t)dim * sizeof(float));
    float  *k        = (float *)cur;  cur = align128(cur + (size_t)kv_dim * sizeof(float));
    float  *v        = (float *)cur;  cur = align128(cur + (size_t)kv_dim * sizeof(float));
    float  *att_out  = (float *)cur;  cur = align128(cur + (size_t)dim * sizeof(float));
    float  *gate     = (float *)cur;  cur = align128(cur + (size_t)hidden * sizeof(float));
    float  *up       = (float *)cur;  cur = align128(cur + (size_t)hidden * sizeof(float));
    float  *ffn_out  = (float *)cur;  cur = align128(cur + (size_t)dim * sizeof(float));
    float  *scores   = (float *)cur;  cur = align128(cur + (size_t)max_seq * sizeof(float));
    float  *x_scales = (float *)cur;  cur = align128(cur + (size_t)max_nb * sizeof(float));
    int8_t *x_qs     = (int8_t *)cur; cur = align128(cur + (size_t)max_k);
    int8_t *x_q4_lo  = (int8_t *)cur; cur = align128(cur + ((size_t)max_k >> 1));
    int8_t *x_q4_hi  = (int8_t *)cur; cur = align128(cur + ((size_t)max_k >> 1));
    uint32_t used_bytes = (uint32_t)(cur - base);
    if (used_bytes > scratch_cap) return -3;

    const float *rms_att_all = norms_and_rope;
    const float *rms_ffn_all = rms_att_all + (size_t)cfg->n_layers * dim;
    const float *rope_cos = rms_ffn_all + (size_t)cfg->n_layers * dim;
    const float *rope_sin = rope_cos + (size_t)max_seq * half_hd;

    float inv_dim = erhai_rcpf_pos((float)dim);
    float inv_sqrt_hd = erhai_rsqrtf((float)hd);
    uint32_t nth = cfg->n_threads;
    if (nth < 1u) nth = 1u;
    if (nth > c->pool_threads) nth = c->pool_threads;

    int hvx_locked = 0;
#ifdef __hexagon__
    if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) {
        hvx_locked = 1;
    }
#endif

    uint64_t t0 = erhai_read_hw_ticks();
    uint64_t c0 = erhai_read_upcycle();
    uint64_t weight_bytes = 0;
    uint32_t layers_done = 0;
    uint32_t tokens_done = 0;

    size_t row_dim = erhai_llm_row_bytes(dim, cfg->weight_quant);
    size_t row_hid = erhai_llm_row_bytes(hidden, cfg->weight_quant);

    for (uint32_t tok = 0; tok < cfg->n_tokens; ++tok) {
        uint32_t pos = cfg->seq_pos + tok;
        if (pos >= max_seq) break;
        float *x = hidden_states + (size_t)tok * dim;
        const float *rcos = rope_cos + (size_t)pos * half_hd;
        const float *rsin = rope_sin + (size_t)pos * half_hd;

        for (uint32_t li = 0; li < cfg->layer_count; ++li) {
            uint32_t layer = cfg->layer_start + li;
            size_t a_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->attn_layer_stride;
            size_t f_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->ffn_layer_stride;

            if (cfg->phase_mask & ERHAI_LLM_PHASE_ATTN) {
                /* 1. RMSNorm */
                const float *rw = rms_att_all + (size_t)layer * dim;
                float ss = 0.0f;
                for (uint32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
                float inv_rms = erhai_rsqrtf(ss * inv_dim + cfg->rms_eps);
                for (uint32_t i = 0; i < dim; ++i) x_norm[i] = x[i] * inv_rms * rw[i];

                /* 2. Quantize x_norm once in VTCM, run Q/K/V GEMVs */
                erhai_skel_quantize_q8_0(x_norm, x_scales, x_qs, x_q4_lo, x_q4_hi, dim);
                erhai_skel_gemv_q(c, attn_w + a_base + cfg->off_wq, x_scales, x_qs, x_q4_lo, x_q4_hi, q, dim,    dim, cfg->weight_quant, nth);
                erhai_skel_gemv_q(c, attn_w + a_base + cfg->off_wk, x_scales, x_qs, x_q4_lo, x_q4_hi, k, kv_dim, dim, cfg->weight_quant, nth);
                erhai_skel_gemv_q(c, attn_w + a_base + cfg->off_wv, x_scales, x_qs, x_q4_lo, x_q4_hi, v, kv_dim, dim, cfg->weight_quant, nth);
                weight_bytes += (uint64_t)(dim + 2u * kv_dim) * row_dim;

                /* 3. RoPE on Q and K */
                for (uint32_t h = 0; h < n_heads; ++h) {
                    float *qh = q + (size_t)h * hd;
                    for (uint32_t i = 0; i < half_hd; ++i) {
                        float q0 = qh[2u * i], q1 = qh[2u * i + 1u];
                        qh[2u * i]      = q0 * rcos[i] - q1 * rsin[i];
                        qh[2u * i + 1u] = q0 * rsin[i] + q1 * rcos[i];
                    }
                }
                for (uint32_t h = 0; h < n_kv; ++h) {
                    float *kh = k + (size_t)h * hd;
                    for (uint32_t i = 0; i < half_hd; ++i) {
                        float k0 = kh[2u * i], k1 = kh[2u * i + 1u];
                        kh[2u * i]      = k0 * rcos[i] - k1 * rsin[i];
                        kh[2u * i + 1u] = k0 * rsin[i] + k1 * rcos[i];
                    }
                }

                /* 4. Store K/V to fp16 KV-cache */
                size_t kv_layer_stride = (size_t)2u * max_seq * kv_dim;
                uint16_t *k_cache = kv_cache + (size_t)layer * kv_layer_stride;
                uint16_t *v_cache = k_cache + (size_t)max_seq * kv_dim;
                uint16_t *k_dst = k_cache + (size_t)pos * kv_dim;
                uint16_t *v_dst = v_cache + (size_t)pos * kv_dim;
                for (uint32_t i = 0; i < kv_dim; ++i) {
                    k_dst[i] = erhai_fp32_to_fp16(k[i]);
                    v_dst[i] = erhai_fp32_to_fp16(v[i]);
                }

                /* 5. GQA Attention */
                uint32_t kvh = 0, grp_rem = kv_group;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const float *qh = q + (size_t)h * hd;
                    float max_s = -1e30f;
                    for (uint32_t t = 0; t <= pos; ++t) {
                        const uint16_t *kt = k_cache + (size_t)t * kv_dim + (size_t)kvh * hd;
                        float dot = 0.0f;
                        for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * erhai_fp16_to_fp32(kt[d]);
                        float s = dot * inv_sqrt_hd;
                        scores[t] = s;
                        if (s > max_s) max_s = s;
                    }
                    float esum = 0.0f;
                    for (uint32_t t = 0; t <= pos; ++t) {
                        float e = erhai_expf(scores[t] - max_s);
                        scores[t] = e;
                        esum += e;
                    }
                    float inv_e = erhai_rcpf_pos(esum);
                    float *oh = att_out + (size_t)h * hd;
                    for (uint32_t d = 0; d < hd; ++d) oh[d] = 0.0f;
                    for (uint32_t t = 0; t <= pos; ++t) {
                        float w = scores[t] * inv_e;
                        const uint16_t *vt = v_cache + (size_t)t * kv_dim + (size_t)kvh * hd;
                        for (uint32_t d = 0; d < hd; ++d) oh[d] += w * erhai_fp16_to_fp32(vt[d]);
                    }
                    if (--grp_rem == 0u) {
                        grp_rem = kv_group;
                        kvh++;
                    }
                }

                /* 6. O-proj + Residual */
                erhai_skel_quantize_q8_0(att_out, x_scales, x_qs, x_q4_lo, x_q4_hi, dim);
                erhai_skel_gemv_q(c, attn_w + a_base + cfg->off_wo, x_scales, x_qs, x_q4_lo, x_q4_hi, ffn_out, dim, dim, cfg->weight_quant, nth);
                weight_bytes += (uint64_t)dim * row_dim;
                for (uint32_t i = 0; i < dim; ++i) x[i] += ffn_out[i];
            }

            if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_UP) {
                /* 7. FFN RMSNorm + Gate/Up + SiLU*Mul */
                const float *rw = rms_ffn_all + (size_t)layer * dim;
                float ss = 0.0f;
                for (uint32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
                float inv_rms = erhai_rsqrtf(ss * inv_dim + cfg->rms_eps);
                for (uint32_t i = 0; i < dim; ++i) x_norm[i] = x[i] * inv_rms * rw[i];

                erhai_skel_quantize_q8_0(x_norm, x_scales, x_qs, x_q4_lo, x_q4_hi, dim);
                erhai_skel_gemv_q(c, ffn_w + f_base + cfg->off_wgate, x_scales, x_qs, x_q4_lo, x_q4_hi, gate, hidden, dim, cfg->weight_quant, nth);
                erhai_skel_gemv_q(c, ffn_w + f_base + cfg->off_wup,   x_scales, x_qs, x_q4_lo, x_q4_hi, up,   hidden, dim, cfg->weight_quant, nth);
                weight_bytes += (uint64_t)(2u * hidden) * row_dim;

                for (uint32_t i = 0; i < hidden; ++i) {
                    float g = gate[i];
                    float silu = g * erhai_rcpf_pos(1.0f + erhai_expf(-g));
                    gate[i] = silu * up[i];
                }
            }

            if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_DOWN) {
                /* 8. FFN Down-proj + Residual */
                erhai_skel_quantize_q8_0(gate, x_scales, x_qs, x_q4_lo, x_q4_hi, hidden);
                erhai_skel_gemv_q(c, ffn_w + f_base + cfg->off_wdown, x_scales, x_qs, x_q4_lo, x_q4_hi, ffn_out, dim, hidden, cfg->weight_quant, nth);
                weight_bytes += (uint64_t)dim * row_hid;
                for (uint32_t i = 0; i < dim; ++i) x[i] += ffn_out[i];
            }
            layers_done++;
        }
        tokens_done++;
    }

    uint64_t c1 = erhai_read_upcycle();
    uint64_t t1 = erhai_read_hw_ticks();
#ifdef __hexagon__
    if (hvx_locked) qurt_hvx_unlock();
#endif

    if (stats) {
        stats->dsp_ticks = t1 - t0;
        stats->dsp_upcycles = c1 - c0;
        stats->weight_bytes_read = weight_bytes;
        stats->layers_executed = layers_done;
        stats->tokens_executed = tokens_done;
        stats->hvx_used = (uint32_t)hvx_locked;
        stats->threads_used = nth;
        stats->vtcm_used_bytes = (cfg->use_vtcm && c->vtcm_ptr) ? used_bytes : 0u;
        stats->status = 0;
    }
    return 0;
}

/* ---- Main FastRPC 64-bit remote_handle64 Dispatcher ---- */
__attribute__((visibility("default")))
int erhai_llm_skel_handle_invoke(uint64_t handle, uint32_t sc, erhai_remote_arg_t *pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(sc);
    uint32_t in_n   = REMOTE_SCALARS_INBUFS(sc);
    uint32_t out_n  = REMOTE_SCALARS_OUTBUFS(sc);
    (void)handle;

    if (method == ERHAI_LLM_METHOD_OPEN) {
        erhai_llm_ctx_open(&g_llm_ctx);
        if (out_n >= 1u && pra && pra[in_n].buf.pv && pra[in_n].buf.nLen >= 8u) {
            uint64_t *h_out = (uint64_t *)pra[in_n].buf.pv;
            *h_out = 0x45524C4C4D000001ull; /* "ERLLM\0\0\1" */
        }
        return 0;
    }
    if (method == ERHAI_LLM_METHOD_CLOSE) {
        erhai_llm_ctx_close(&g_llm_ctx);
        return 0;
    }
    if (!g_llm_ctx.initialized) {
        erhai_llm_ctx_open(&g_llm_ctx);
    }

    if (method == ERHAI_LLM_METHOD_POWER_CTRL) {
        if (in_n < 1u || out_n < 1u || !pra) return -1;
        if (pra[0].buf.nLen < sizeof(erhai_llm_power_in_t) ||
            pra[in_n].buf.nLen < sizeof(erhai_llm_power_out_t)) return -2;
        const erhai_llm_power_in_t *pin = (const erhai_llm_power_in_t *)pra[0].buf.pv;
        erhai_llm_power_out_t *pout = (erhai_llm_power_out_t *)pra[in_n].buf.pv;
        memset(pout, 0, sizeof(*pout));
        pout->abi_version = ERHAI_LLM_ABI_VERSION;

        erhai_llm_apply_power(&g_llm_ctx, pin->enable_boost, pout);

        pout->boost_active = (uint32_t)g_llm_ctx.boost_active;
        pout->pool_threads = g_llm_ctx.pool_threads;
        pout->pool_hvx_locked = g_llm_ctx.pool_hvx_locked;
        pout->vtcm_bytes = g_llm_ctx.vtcm_bytes;
#ifdef __hexagon__
        pout->hw_ticks_avail = qurt_sysclock_get_hw_ticks ? 1u : 0u;
#endif
        /* Measure live clock frequency via upcycle / hw_ticks (19.2 MHz XO) */
        uint32_t spins = pin->probe_iters ? pin->probe_iters : 16384u;
        uint64_t t0 = erhai_read_hw_ticks();
        uint64_t c0 = erhai_read_upcycle();
        volatile uint32_t acc = 0x12345678u;
        for (uint32_t i = 0; i < spins; ++i) {
            acc = (acc * 1664525u) + 1013904223u;
        }
        uint64_t c1 = erhai_read_upcycle();
        uint64_t t1 = erhai_read_hw_ticks();
        (void)acc;
        pout->upcycle_delta = c1 - c0;
        pout->ticks_delta = t1 - t0;
        return 0;
    }

    if (method == ERHAI_LLM_METHOD_GEMV_BENCH) {
        /* in: [0]=cfg, [1]=W, [2]=x; out: [0]=y, [1]=stats */
        if (in_n < 3u || out_n < 2u || !pra) return -1;
        const erhai_llm_gemv_cfg_t *cfg = (const erhai_llm_gemv_cfg_t *)pra[0].buf.pv;
        const uint8_t *W = (const uint8_t *)pra[1].buf.pv;
        const void *x = pra[2].buf.pv;
        void *y = pra[in_n].buf.pv;
        erhai_llm_gemv_stats_t *st = (erhai_llm_gemv_stats_t *)pra[in_n + 1u].buf.pv;
        if (!cfg || !W || !x || !y || !st) return -2;

        uint32_t nth = cfg->n_threads;
        if (nth < 1u) nth = 1u;
        if (nth > g_llm_ctx.pool_threads) nth = g_llm_ctx.pool_threads;
        uint32_t reps = cfg->iters_inside_dsp ? cfg->iters_inside_dsp : 1u;

        int hvx_locked = 0;
#ifdef __hexagon__
        if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) hvx_locked = 1;
#endif
        uint8_t *scratch = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr)
                         ? (uint8_t *)g_llm_ctx.vtcm_ptr
                         : (uint8_t *)g_llm_ctx.heap_scratch;
        uint32_t vtcm_used = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr) ? 1u : 0u;

        uint64_t t0 = erhai_read_hw_ticks();
        uint64_t c0 = erhai_read_upcycle();

        if (cfg->quant_type == ERHAI_QUANT_I8) {
            const int8_t *x_ptr = (const int8_t *)x;
            if (scratch && cfg->K <= 65536u) {
                memcpy(scratch, x, cfg->K);
                x_ptr = (const int8_t *)scratch;
            }
            erhai_gemv_i8_job_t job = { (const int8_t *)W, x_ptr, (int32_t *)y, cfg->N, cfg->K };
            for (uint32_t r = 0; r < reps; ++r) {
                erhai_pool_dispatch(&g_llm_ctx, erhai_gemv_i8_worker, &job, nth);
            }
        } else {
            if (!scratch) {
#ifdef __hexagon__
                if (hvx_locked) qurt_hvx_unlock();
#endif
                return -3;
            }
            uintptr_t cur = align128((uintptr_t)scratch);
            float *xs = (float *)cur; cur = align128(cur + (size_t)(cfg->K >> 5) * sizeof(float));
            int8_t *xq = (int8_t *)cur; cur = align128(cur + (size_t)cfg->K);
            int8_t *xlo = (int8_t *)cur; cur = align128(cur + ((size_t)cfg->K >> 1));
            int8_t *xhi = (int8_t *)cur;
            erhai_skel_quantize_q8_0((const float *)x, xs, xq, xlo, xhi, cfg->K);
            for (uint32_t r = 0; r < reps; ++r) {
                erhai_skel_gemv_q(&g_llm_ctx, W, xs, xq, xlo, xhi, (float *)y, cfg->N, cfg->K, cfg->quant_type, nth);
            }
        }

        uint64_t c1 = erhai_read_upcycle();
        uint64_t t1 = erhai_read_hw_ticks();
#ifdef __hexagon__
        if (hvx_locked) qurt_hvx_unlock();
#endif
        st->dsp_ticks = t1 - t0;
        st->dsp_upcycles = c1 - c0;
        st->hvx_used = (uint32_t)hvx_locked;
        st->threads_used = nth;
        st->vtcm_used = vtcm_used;
        st->status = 0;
        return 0;
    }

    if (method == ERHAI_LLM_METHOD_TRANSFORMER_STEP) {
        /* in: [0]=cfg, [1]=attn_w, [2]=ffn_w, [3]=norms_and_rope
         * out: [0]=hidden_states (in/out), [1]=kv_cache (in/out), [2]=stats */
        if (in_n < 4u || out_n < 3u || !pra) return -1;
        const erhai_llm_step_cfg_t *cfg = (const erhai_llm_step_cfg_t *)pra[0].buf.pv;
        const uint8_t *attn_w = (const uint8_t *)pra[1].buf.pv;
        const uint8_t *ffn_w  = (const uint8_t *)pra[2].buf.pv;
        const float   *norms  = (const float *)pra[3].buf.pv;
        float         *hidden = (float *)pra[in_n + 0u].buf.pv;
        uint16_t      *kv     = (uint16_t *)pra[in_n + 1u].buf.pv;
        erhai_llm_step_stats_t *st = (erhai_llm_step_stats_t *)pra[in_n + 2u].buf.pv;
        if (!cfg || !attn_w || !ffn_w || !norms || !hidden || !kv || !st) return -2;

        int rc = erhai_skel_transformer_step(&g_llm_ctx, cfg, attn_w, ffn_w, norms, hidden, kv, st);
        st->status = rc;
        return rc;
    }

    return -1;
}
