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
#include "hexagon_hmx_isa.h"

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
typedef HVX_Vector erhai_hvx_u_t __attribute__((aligned(1)));
static inline void erhai_l2fetch_1d(const void *addr, uint32_t bytes) {
    if (bytes > 0u && bytes <= 65535u) {
        uint64_t desc = (1ull << 48) | ((uint64_t)bytes << 32) | ((uint64_t)bytes << 16);
        Q6_l2fetch_AP((void *)(uintptr_t)addr, desc);
    }
}
__attribute__((visibility("hidden")))
void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    for (size_t i = 0; i < n; ++i) p[i] = (uint8_t)c;
    return dst;
}
__attribute__((visibility("hidden")))
void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
    return dst;
}
static inline __attribute__((unused)) void *erhai_memset(void *dst, int c, size_t n) { return memset(dst, c, n); }
static inline __attribute__((unused)) void *erhai_memcpy(void *dst, const void *src, size_t n) { return memcpy(dst, src, n); }
#else
#include <string.h>
static inline __attribute__((unused)) void erhai_l2fetch_1d(const void *addr, uint32_t bytes) {
    (void)addr; (void)bytes;
}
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

/* ---- Weak QuRT / POSIX / HAP / Compute-Resource symbols resolved inside UserPD ---- */
#ifdef __hexagon__
extern int      qurt_hvx_lock(int mode) __attribute__((weak));
extern int      qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
extern int      qurt_mem_cache_clean(uintptr_t addr, size_t size, int opcode, int type) __attribute__((weak));
extern void    *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag) __attribute__((weak));
extern int      HAP_release_VTCM(void *pVA) __attribute__((weak));
extern int      HAP_power_set(void *context, void *request) __attribute__((weak));
extern int      compute_resource_attr_init(void *attr) __attribute__((weak));
extern int      compute_resource_attr_set_hmx_param(void *attr, uint8_t enable) __attribute__((weak));
extern int      compute_resource_attr_set_vtcm_param(void *attr, uint32_t size, uint8_t single_page) __attribute__((weak));
extern void    *compute_resource_attr_get_vtcm_ptr(void *attr) __attribute__((weak));
extern uint32_t compute_resource_acquire(void *attr, uint32_t timeout_us) __attribute__((weak));
extern int      compute_resource_release(uint32_t context_id) __attribute__((weak));
extern int      compute_resource_hmx_lock(uint32_t context_id) __attribute__((weak));
extern int      compute_resource_hmx_unlock(void) __attribute__((weak));
extern int      sysmon_set_dcvs_v3_core_perf_mode(void *request, uint32_t perf_mode) __attribute__((weak));
extern int      sysmon_set_dcvs_v3_bus_perf_mode(void *request, uint32_t perf_mode) __attribute__((weak));
extern int      sysmon_set_dcvs_v3_protected_bus_corners(void *request, uint8_t enable) __attribute__((weak));
extern int      sysmon_set_ddr_perf_mode(void *request, uint32_t perf_mode) __attribute__((weak));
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
/* Note: Qualcomm AEEStdDef boolean is unsigned char (1 byte), NOT uint32_t. */
enum {
    ERHAI_HAP_POWER_SET_MIPS_BW  = 1,
    ERHAI_HAP_POWER_SET_HVX      = 5,
    ERHAI_HAP_POWER_SET_APPTYPE  = 6,
    ERHAI_HAP_POWER_SET_DCVS_V2  = 7,
    ERHAI_HAP_POWER_SET_DCVS_V3  = 12,
    ERHAI_HAP_POWER_SET_HMX      = 13,
};

enum {
    ERHAI_HAP_APP_COMPUTE        = 4,    /* HAP_POWER_COMPUTE_CLIENT_CLASS */
    ERHAI_HAP_DCVS_PERF_MODE     = 0x10, /* HAP_DCVS_V2_PERFORMANCE_MODE */
    ERHAI_HAP_VCORNER_DISABLE    = 0x10,
    ERHAI_HAP_VCORNER_TURBO      = 0x80,
    ERHAI_HAP_VCORNER_TURBO_PLUS = 0x90,
    ERHAI_HAP_VCORNER_MAX        = 0xA0,
};

typedef struct {
    uint32_t target_corner;
    uint32_t min_corner;
    uint32_t max_corner;
} erhai_hap_dcvs_params_t;

typedef struct {
    uint32_t min_corner;
    uint32_t max_corner;
    uint32_t target_corner;
    uint32_t param1;
} erhai_hap_dcvs_v3_params_t;

typedef struct {
    uint32_t type;
    uint32_t _pad0; /* 8-byte alignment for union containing uint64_t */
    union {
        int32_t  apptype;
        struct {
            uint8_t power_up;
        } hvx;
        struct {
            uint8_t power_up;
        } hmx;
        struct {
            uint8_t  set_mips;
            uint8_t  _pad_m[3];
            uint32_t mipsPerThread;
            uint32_t mipsTotal;
            uint8_t  set_bus_bw;
            uint8_t  _pad_b[7];
            uint64_t bwBytePerSec;
            uint16_t busbwUsagePercentage;
            uint16_t _pad1;
            uint8_t  set_latency;
            uint8_t  _pad_l[3];
            int32_t  latency;
        } mips_bw;
        struct {
            uint8_t  dcvs_enable;
            uint8_t  dcvs_option;
            uint8_t  set_latency;
            uint8_t  _pad0;
            int32_t  latency;
            uint8_t  set_dcvs_params;
            uint8_t  _pad_p[3];
            erhai_hap_dcvs_params_t dcvs_params;
        } dcvs_v2;
        struct {
            uint8_t  set_dcvs_enable;      /* +0x08 */
            uint8_t  dcvs_enable;          /* +0x09 */
            uint8_t  dcvs_option;          /* +0x0a (1B short-enum) */
            uint8_t  set_latency;          /* +0x0b */
            int32_t  latency;              /* +0x0c */
            uint8_t  set_core_params;      /* +0x10 */
            uint8_t  _pad_c;               /* +0x11 */
            uint16_t core_min_corner;      /* +0x12 (2B short-enum) */
            uint16_t core_max_corner;      /* +0x14 */
            uint16_t core_target_corner;   /* +0x16 */
            uint32_t core_param1;          /* +0x18 */
            uint32_t core_perf_mode;       /* +0x1c */
            uint32_t core_param3;          /* +0x20 */
            uint8_t  set_bus_params;       /* +0x24 */
            uint8_t  _pad_b;               /* +0x25 */
            uint16_t bus_min_corner;       /* +0x26 (2B short-enum) */
            uint16_t bus_max_corner;       /* +0x28 */
            uint16_t bus_target_corner;    /* +0x2a */
            uint32_t bus_param1;           /* +0x2c */
            uint32_t bus_perf_mode;        /* +0x30 */
            uint32_t bus_protected_corners;/* +0x34 */
            uint8_t  set_duty_cycle;       /* +0x38 */
            uint8_t  _pad_dc[3];
            uint32_t active_time;          /* +0x3c */
            uint32_t period;               /* +0x40 */
            uint32_t ddr_perf_mode;        /* +0x44 */
            uint32_t _res[3];              /* +0x48..+0x53 */
            uint8_t  set_sleep_disable;    /* +0x54 */
            uint8_t  sleep_disable;        /* +0x55 */
        } dcvs_v3;
        uint8_t raw[112]; /* total sizeof(erhai_hap_power_req_t) == 0x78 (120B) */
    } u;
} erhai_hap_power_req_t;

_Static_assert(sizeof(erhai_hap_power_req_t) == 120u, "HAP_power_request_t must be 120B");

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

static inline uint32_t erhai_div_1to6(uint32_t x, uint32_t n) {
    if (n <= 1u) return x;
    if (n == 2u) return x >> 1;
    if (n == 3u) return (uint32_t)(((uint64_t)x * 0xAAAAAAABull) >> 33);
    if (n == 4u) return x >> 2;
    if (n == 5u) return (uint32_t)(((uint64_t)x * 0xCCCCCCCDull) >> 34);
    return (uint32_t)(((uint64_t)x * 0xAAAAAAABull) >> 34);
}
static inline uint32_t erhai_div_1to4(uint32_t x, uint32_t n) {
    return erhai_div_1to6(x, n);
}

static inline __attribute__((unused)) uint32_t erhai_udiv32(uint32_t num, uint32_t den) {
    if (den == 0u) return 0u;
    uint32_t q = 0u, rem = 0u;
    for (int i = 31; i >= 0; --i) {
        rem = (rem << 1) | ((num >> i) & 1u);
        if (rem >= den) {
            rem -= den;
            q |= (1u << i);
        }
    }
    return q;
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

/* ---- Persistent 6-HVX Worker Thread Pool + VTCM Context ---- */
#define ERHAI_LLM_MAX_THREADS 6u

typedef void (*erhai_work_fn_t)(void *ctx, uint32_t tid, uint32_t nthreads);

typedef struct {
    int                   initialized;
    int                   boost_active;
    void                 *vtcm_ptr;
    uint32_t              vtcm_bytes;
    void                 *heap_scratch;
    uint32_t              heap_scratch_bytes;
    void                 *prefill_act_buf;
    size_t                prefill_act_bytes;

    /* Persistent worker pool state */
    uint32_t              pool_threads;     /* 1..6 */
    uint32_t              pool_hvx_locked;  /* count of workers that proved HVX lock */
    int                   power_ctx_tag;
    /* Hexagon v79 UserDMA (DDR -> VTCM async double-buffering) state */
    void                 *udma_desc_raw;    /* malloc'd DDR backing (NEVER VTCM!) */
    void                 *udma_desc_aligned;/* 64B-aligned descriptors: 2 per thread */
    uint8_t              *vtcm_dma_base;    /* free VTCM slice after hot activations */
    uint32_t              vtcm_dma_bytes;
    uint32_t              udma_probed;
    uint32_t              udma_ok;
    uint32_t              udma_status;
    /* Hexagon v79 HMX (compute_resource + HAP_power_set HMX) state */
    uint32_t              cr_ctx_id;
    uint32_t              vtcm_via_cr;
    uint32_t              hmx_ready;
    uint32_t              hmx_powered;
    int32_t               rc_hmx_power;
    /* N6-4 LUT2/LUT4 activation cache in VTCM (K fp16 even/odd + f32 pointer) */
    uint16_t             *lut_x_hf_eo;
    const float          *lut_x_f32;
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
    /* Lock-free spin-barrier state for active inference steps */
    uint32_t              busy_mode;
    uint32_t              spin_gen;
    uint32_t              spin_done;
    uint32_t              spin_entered;
#endif
    uint64_t              sync_ticks_acc;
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
        while (!c->pool_stop && c->job_gen == seen_gen && !c->busy_mode) {
            pthread_cond_wait(&c->cv_start, &c->mu);
        }
        if (c->pool_stop) {
            pthread_mutex_unlock(&c->mu);
            break;
        }
        if (c->busy_mode) {
            pthread_mutex_unlock(&c->mu);
            /* Lock HVX once for the entire active inference step */
            int locked = 0;
            if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) {
                locked = 1;
            }
            uint32_t sgen = __atomic_load_n(&c->spin_gen, __ATOMIC_ACQUIRE);
            __atomic_fetch_add(&c->spin_entered, 1u, __ATOMIC_RELEASE);
            for (;;) {
                uint32_t cur_gen;
                do {
                    cur_gen = __atomic_load_n(&c->spin_gen, __ATOMIC_ACQUIRE);
                } while (cur_gen == sgen);
                sgen = cur_gen;
                if (!__atomic_load_n(&c->busy_mode, __ATOMIC_ACQUIRE)) {
                    break;
                }
                erhai_work_fn_t fn = c->job_fn;
                void *jctx = c->job_ctx;
                uint32_t nth = c->job_nthreads;
                if (fn && tid < nth) {
                    fn(jctx, tid, nth);
                }
                __atomic_fetch_add(&c->spin_done, 1u, __ATOMIC_RELEASE);
            }
            if (locked) qurt_hvx_unlock();
            __atomic_fetch_add(&c->spin_done, 1u, __ATOMIC_RELEASE);
            continue;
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

static void erhai_pool_enter_busy(erhai_llm_ctx_t *c, uint32_t nthreads) {
#ifdef __hexagon__
    if (c->pool_live && nthreads > 1u && nthreads <= c->pool_threads && !c->busy_mode) {
        uint32_t nworkers = c->pool_threads - 1u;
        pthread_mutex_lock(&c->mu);
        __atomic_store_n(&c->spin_entered, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&c->spin_done, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&c->busy_mode, 1u, __ATOMIC_RELEASE);
        pthread_cond_broadcast(&c->cv_start);
        pthread_mutex_unlock(&c->mu);
        while (__atomic_load_n(&c->spin_entered, __ATOMIC_ACQUIRE) < nworkers) {
            /* wait for all workers to lock HVX and enter spin loop */
        }
    }
#else
    (void)c; (void)nthreads;
#endif
}

static void erhai_pool_leave_busy(erhai_llm_ctx_t *c) {
#ifdef __hexagon__
    if (c->pool_live && c->busy_mode) {
        uint32_t nworkers = c->pool_threads - 1u;
        __atomic_store_n(&c->spin_done, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&c->busy_mode, 0u, __ATOMIC_RELEASE);
        __atomic_fetch_add(&c->spin_gen, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&c->spin_done, __ATOMIC_ACQUIRE) < nworkers) {
            /* wait for all workers to unlock HVX and exit spin loop */
        }
    }
#else
    (void)c;
#endif
}

static void erhai_pool_dispatch(erhai_llm_ctx_t *c, erhai_work_fn_t fn,
                                void *jctx, uint32_t nthreads) {
    if (nthreads < 1u) nthreads = 1u;
    if (nthreads > ERHAI_LLM_MAX_THREADS) nthreads = ERHAI_LLM_MAX_THREADS;
#ifdef __hexagon__
    if (c->pool_live && nthreads > 1u && nthreads <= c->pool_threads) {
        if (c->busy_mode) {
            uint64_t ts0 = erhai_read_hw_ticks();
            uint32_t nworkers = c->pool_threads - 1u;
            c->job_fn = fn;
            c->job_ctx = jctx;
            c->job_nthreads = nthreads;
            __atomic_store_n(&c->spin_done, 0u, __ATOMIC_RELAXED);
            __atomic_fetch_add(&c->spin_gen, 1u, __ATOMIC_RELEASE);
            uint64_t ts1 = erhai_read_hw_ticks();

            fn(jctx, 0u, nthreads);

            uint64_t ts2 = erhai_read_hw_ticks();
            while (__atomic_load_n(&c->spin_done, __ATOMIC_ACQUIRE) < nworkers) {
                /* spin-wait barrier */
            }
            uint64_t ts3 = erhai_read_hw_ticks();
            c->sync_ticks_acc += (ts1 - ts0) + (ts3 - ts2);
            return;
        }
        uint64_t ts0 = erhai_read_hw_ticks();
        pthread_mutex_lock(&c->mu);
        c->job_fn = fn;
        c->job_ctx = jctx;
        c->job_nthreads = nthreads;
        c->job_active_workers = c->pool_threads - 1u;
        c->job_done_workers = 0u;
        c->job_gen++;
        pthread_cond_broadcast(&c->cv_start);
        pthread_mutex_unlock(&c->mu);
        uint64_t ts1 = erhai_read_hw_ticks();

        /* Caller executes tid=0 concurrently with workers 1..nthreads-1 */
        fn(jctx, 0u, nthreads);

        uint64_t ts2 = erhai_read_hw_ticks();
        pthread_mutex_lock(&c->mu);
        while (c->job_done_workers < c->job_active_workers) {
            pthread_cond_wait(&c->cv_done, &c->mu);
        }
        pthread_mutex_unlock(&c->mu);
        uint64_t ts3 = erhai_read_hw_ticks();
        c->sync_ticks_acc += (ts1 - ts0) + (ts3 - ts2);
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
    req.u.hvx.power_up = enable ? 1u : 0u;
    int rc_hvx = HAP_power_set(pctx, &req);

    /* 3. Explicit MIPS + DDR Bus BW vote (issued before DCVS_v3 so DCVS_v3 wins) */
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_MIPS_BW;
    req.u.mips_bw.set_mips = 1u;
    req.u.mips_bw.mipsPerThread = enable ? 2500u : 0u;
    req.u.mips_bw.mipsTotal = enable ? 6000u : 0u;
    req.u.mips_bw.set_bus_bw = 1u;
    req.u.mips_bw.bwBytePerSec = enable ? (76ull * 1024ull * 1024ull * 1024ull) : 0ull;
    req.u.mips_bw.busbwUsagePercentage = enable ? 100u : 0u;
    req.u.mips_bw.set_latency = 1u;
    req.u.mips_bw.latency = enable ? 40 : 65535;
    int rc_mb = HAP_power_set(pctx, &req);

    /* 4. DCVS_v3 MAX core + bus corners (with protected bus corners) & sleep disable */
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_DCVS_V3;
    req.u.dcvs_v3.set_dcvs_enable = 1u;
    req.u.dcvs_v3.dcvs_enable = enable ? 0u : 1u; /* 0 = lock at target corner */
    req.u.dcvs_v3.dcvs_option = ERHAI_HAP_DCVS_PERF_MODE;
    req.u.dcvs_v3.set_latency = 1u;
    req.u.dcvs_v3.latency = enable ? 40 : 65535;
    req.u.dcvs_v3.set_core_params = 1u;
    req.u.dcvs_v3.core_min_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.core_max_corner    = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.core_target_corner = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.set_bus_params = 1u;
    req.u.dcvs_v3.bus_min_corner     = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.bus_max_corner     = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.bus_target_corner  = enable ? ERHAI_HAP_VCORNER_MAX : ERHAI_HAP_VCORNER_DISABLE;
    req.u.dcvs_v3.set_sleep_disable = 1u;
    req.u.dcvs_v3.sleep_disable = enable ? 1u : 0u;
    if (sysmon_set_dcvs_v3_protected_bus_corners) {
        sysmon_set_dcvs_v3_protected_bus_corners(&req, enable ? 1u : 0u);
    }
    if (enable) {
        if (sysmon_set_dcvs_v3_core_perf_mode) sysmon_set_dcvs_v3_core_perf_mode(&req, 0u /* HIGH */);
        if (sysmon_set_dcvs_v3_bus_perf_mode)  sysmon_set_dcvs_v3_bus_perf_mode(&req, 0u /* HIGH */);
        if (sysmon_set_ddr_perf_mode)          sysmon_set_ddr_perf_mode(&req, 0u /* HIGH */);
    }
    int rc_v3 = HAP_power_set(pctx, &req);

    /* 5. DCVS_v2 fallback if v3 returned error */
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

/* ---- Hexagon v79 UserDMA (DDR -> VTCM async double-buffering) ---- */
#ifdef __hexagon__
static inline hexagon_udma_descriptor_type0_t *erhai_udma_desc_slot(
    erhai_llm_ctx_t *c, uint32_t tid, uint32_t slot) {
    /* 64-byte stride per descriptor so each slot sits in its own L1D cache line */
    return (hexagon_udma_descriptor_type0_t *)((uint8_t *)c->udma_desc_aligned +
                                               ((size_t)(tid * 2u + slot) << 6));
}

static inline void erhai_udma_flush_desc(void *desc) {
    Q6_dccleaninva_A(desc);
    __asm__ volatile("release(%0):at" :: "r"(desc) : "memory");
}

static inline void erhai_udma_start_1d(hexagon_udma_descriptor_type0_t *desc,
                                       const void *src_ddr, void *dst_vtcm,
                                       uint32_t bytes) {
    desc->next      = NULL;
    desc->length    = bytes;
    desc->desctype  = 0u; /* Type 0: 1D contiguous */
    desc->dstcomp   = 0u;
    desc->srccomp   = 0u;
    desc->dstbypass = 1u; /* VTCM bypass */
    desc->srcbypass = 1u; /* DDR bypass L2 cache */
    desc->order     = 0u;
    desc->dstate    = 0u;
    desc->src       = (void *)(uintptr_t)src_ddr;
    desc->dst       = dst_vtcm;
    erhai_udma_flush_desc(desc);
    Q6_dmstart_A(desc);
}

static inline uint32_t erhai_udma_wait(void) {
    return (uint32_t)Q6_R_dmwait();
}

static void erhai_udma_probe(erhai_llm_ctx_t *c) {
    if (c->udma_probed) return;
    c->udma_probed = 1u;
    c->udma_ok = 0u;
    c->udma_status = 0u;
    if (!c->vtcm_ptr || c->vtcm_bytes < 65536u || !c->udma_desc_aligned || !malloc || !free) {
        c->udma_status = 1u; /* missing VTCM or DDR descriptor pool */
        return;
    }
    if (!qurt_hvx_lock || !qurt_hvx_unlock || qurt_hvx_lock(1) != 0) {
        c->udma_status = 2u; /* HVX lock failed */
        return;
    }
    const uint32_t test_bytes = 4096u;
    uint8_t *src_raw = (uint8_t *)malloc(test_bytes + 128u);
    if (!src_raw) {
        qurt_hvx_unlock();
        c->udma_status = 3u;
        return;
    }
    uint8_t *src = (uint8_t *)(((uintptr_t)src_raw + 127u) & ~(uintptr_t)127u);
    uint8_t *dst = (uint8_t *)c->vtcm_ptr + c->vtcm_bytes - test_bytes;
    for (uint32_t i = 0; i < test_bytes; ++i) {
        src[i] = (uint8_t)((i * 37u + 0x5Au) & 0xFFu);
        dst[i] = 0u;
    }
    if (qurt_mem_cache_clean) {
        qurt_mem_cache_clean((uintptr_t)src, test_bytes, 0 /* FLUSH */, 1 /* DCACHE */);
    } else {
        for (uint32_t i = 0; i < test_bytes; i += 64u) Q6_dccleana_A(src + i);
    }
    hexagon_udma_descriptor_type0_t *desc = erhai_udma_desc_slot(c, 0u, 0u);
    erhai_udma_start_1d(desc, src, dst, test_bytes);
    uint32_t st = erhai_udma_wait();
    uint32_t mismatches = 0u;
    for (uint32_t i = 0; i < test_bytes; ++i) {
        if (dst[i] != src[i]) mismatches++;
    }
    free(src_raw);
    qurt_hvx_unlock();
    if (mismatches == 0u) {
        c->udma_ok = 1u;
        c->udma_status = 0x10000u | (st & 0xFFFFu);
    } else {
        c->udma_ok = 0u;
        c->udma_status = 0x20000u | (mismatches & 0xFFFFu);
    }
}
#endif

/* ---- Context Open / Close ---- */
#ifdef __hexagon__
static int erhai_llm_set_hmx_power(erhai_llm_ctx_t *c, uint8_t power_up) {
    if (!HAP_power_set) return -1;
    void *pctx = (void *)&c->power_ctx_tag;
    erhai_hap_power_req_t req;
    if (power_up) {
        memset(&req, 0, sizeof(req));
        req.type = ERHAI_HAP_POWER_SET_APPTYPE;
        req.u.apptype = ERHAI_HAP_APP_COMPUTE;
        (void)HAP_power_set(pctx, &req);
    }
    memset(&req, 0, sizeof(req));
    req.type = ERHAI_HAP_POWER_SET_HMX;
    req.u.hmx.power_up = power_up;
    return HAP_power_set(pctx, &req);
}
#endif

static void erhai_llm_ctx_open(erhai_llm_ctx_t *c) {
    if (c->initialized) return;
    memset(c, 0, sizeof(*c));
    c->pool_threads = 1u;
    c->power_ctx_tag = 0x4552484D;

#ifdef __hexagon__
    /* 1. Power up HMX rail/clock before compute_resource_acquire(VTCM+HMX) */
    c->rc_hmx_power = erhai_llm_set_hmx_power(c, 1u);
    if (c->rc_hmx_power == 0) c->hmx_powered = 1u;

    /* 2. Acquire 8 MiB VTCM + HMX via compute_resource_acquire (fallback HAP_request_VTCM) */
    static const uint32_t sizes[3] = {
        8u * 1024u * 1024u,
        4u * 1024u * 1024u,
        2u * 1024u * 1024u
    };
    if (compute_resource_attr_init && compute_resource_attr_set_hmx_param &&
        compute_resource_attr_set_vtcm_param && compute_resource_attr_get_vtcm_ptr &&
        compute_resource_acquire) {
        for (uint32_t i = 0; i < 3u && !c->vtcm_ptr; ++i) {
            for (uint32_t sp = 1u; sp <= 2u && !c->vtcm_ptr; ++sp) {
                uint8_t single_page = (sp == 1u) ? 1u : 0u;
                uint8_t attr[128];
                memset(attr, 0, sizeof(attr));
                if (compute_resource_attr_init(attr) != 0) continue;
                (void)compute_resource_attr_set_hmx_param(attr, c->hmx_powered ? 1u : 0u);
                if (compute_resource_attr_set_vtcm_param(attr, sizes[i], single_page) != 0) continue;
                uint32_t cid = compute_resource_acquire(attr, 0u);
                if (cid != 0u) {
                    void *vp = compute_resource_attr_get_vtcm_ptr(attr);
                    if (vp) {
                        c->vtcm_ptr = vp;
                        c->vtcm_bytes = sizes[i];
                        c->cr_ctx_id = cid;
                        c->vtcm_via_cr = 1u;
                        if (c->hmx_powered && compute_resource_hmx_lock && compute_resource_hmx_unlock) {
                            c->hmx_ready = 1u;
                        }
                    } else if (compute_resource_release) {
                        compute_resource_release(cid);
                    }
                }
            }
        }
    }
    if (!c->vtcm_ptr && HAP_request_VTCM) {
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
    /* Allocate DDR-resident 64B-aligned UserDMA descriptors (NEVER in VTCM!) */
    if (malloc) {
        c->udma_desc_raw = malloc(ERHAI_LLM_MAX_THREADS * 2u * 64u + 128u);
        if (c->udma_desc_raw) {
            uintptr_t a = ((uintptr_t)c->udma_desc_raw + 63u) & ~(uintptr_t)63u;
            c->udma_desc_aligned = (void *)a;
            memset(c->udma_desc_aligned, 0, ERHAI_LLM_MAX_THREADS * 2u * 64u);
        }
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
    c->heap_scratch_bytes = 8u * 1024u * 1024u;
    c->heap_scratch = malloc(c->heap_scratch_bytes);
    c->hmx_ready = 1u;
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
    if (c->vtcm_via_cr && c->cr_ctx_id && compute_resource_release) {
        compute_resource_release(c->cr_ctx_id);
        c->cr_ctx_id = 0u;
        c->vtcm_via_cr = 0u;
        c->vtcm_ptr = NULL;
        c->vtcm_bytes = 0u;
    } else if (c->vtcm_ptr && HAP_release_VTCM) {
        HAP_release_VTCM(c->vtcm_ptr);
        c->vtcm_ptr = NULL;
        c->vtcm_bytes = 0u;
    }
    if (c->hmx_powered) {
        (void)erhai_llm_set_hmx_power(c, 0u);
        c->hmx_powered = 0u;
    }
    c->hmx_ready = 0u;
    if (c->udma_desc_raw && free) {
        free(c->udma_desc_raw);
        c->udma_desc_raw = NULL;
        c->udma_desc_aligned = NULL;
    }
    if (c->heap_scratch && free) {
        free(c->heap_scratch);
        c->heap_scratch = NULL;
    }
    if (c->prefill_act_buf && free) {
        free(c->prefill_act_buf);
        c->prefill_act_buf = NULL;
        c->prefill_act_bytes = 0u;
    }
#else
    free(c->heap_scratch);
    c->heap_scratch = NULL;
    free(c->prefill_act_buf);
    c->prefill_act_buf = NULL;
    c->prefill_act_bytes = 0u;
#endif
    c->initialized = 0;
}

/* ---- HVX 128B Accelerated GEMV Kernels ---- */

/* Raw INT8 GEMV: y[N] = W[N,K] * x[K] (1x4 row unrolled, native vrmpy + l2fetch) */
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
    chunk = (chunk + 3u) & ~3u;
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= j->N) return;
    if (r1 > j->N) r1 = j->N;

    uint32_t K = j->K;
#ifdef __hexagon__
    uint32_t k128 = K & ~127u;
    /* Fast path: UserDMA Ping-Pong double-buffering from DDR into 8 MiB VTCM */
    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base && (K & 127u) == 0u && K > 0u)
                        ? ((g_llm_ctx.vtcm_dma_bytes >> 2) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 512u * 1024u) slot_cap = 512u * 1024u;
    uint32_t tile_rows = (K > 0u && slot_cap >= (K << 2)) ? (erhai_udiv32(slot_cap, K) & ~3u) : 0u;
    if (tile_rows >= 4u && (r1 - r0) >= 4u) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t r_cur = r0;
        uint32_t n_cur = (r1 - r_cur > tile_rows) ? tile_rows : (r1 - r_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)r_cur * K, vbuf[0], n_cur * K);

        while (r_cur < r1) {
            erhai_udma_wait();
            uint32_t r_next = r_cur + n_cur;
            uint32_t n_next = 0u;
            if (r_next < r1) {
                n_next = (r1 - r_next > tile_rows) ? tile_rows : (r1 - r_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)r_next * K, vbuf[cur ^ 1u], n_next * K);
            }
            const int8_t *wt = (const int8_t *)vbuf[cur];
            uint32_t rr = 0u;
            for (; rr + 4u <= n_cur; rr += 4u) {
                const int8_t *w0 = wt + (size_t)(rr + 0u) * K;
                const int8_t *w1 = wt + (size_t)(rr + 1u) * K;
                const int8_t *w2 = wt + (size_t)(rr + 2u) * K;
                const int8_t *w3 = wt + (size_t)(rr + 3u) * K;
                HVX_Vector a0 = Q6_V_vzero();
                HVX_Vector a1 = Q6_V_vzero();
                HVX_Vector a2 = Q6_V_vzero();
                HVX_Vector a3 = Q6_V_vzero();
                for (uint32_t k = 0; k < K; k += 128u) {
                    HVX_Vector vx = *(const HVX_Vector *)(j->x + k);
                    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, *(const HVX_Vector *)(w0 + k), vx);
                    a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, *(const HVX_Vector *)(w1 + k), vx);
                    a2 = Q6_Vw_vrmpyacc_VwVbVb(a2, *(const HVX_Vector *)(w2 + k), vx);
                    a3 = Q6_Vw_vrmpyacc_VwVbVb(a3, *(const HVX_Vector *)(w3 + k), vx);
                }
                /* Vector reduction of 4 int32 accumulators into 4 words */
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 64));
                a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 64));
                a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vror_VR(a2, 64));
                a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vror_VR(a3, 64));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 32));
                a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 32));
                a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vror_VR(a2, 32));
                a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vror_VR(a3, 32));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 16));
                a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 16));
                a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vror_VR(a2, 16));
                a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vror_VR(a3, 16));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 8));
                a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 8));
                a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vror_VR(a2, 8));
                a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vror_VR(a3, 8));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 4));
                a1 = Q6_Vw_vadd_VwVw(a1, Q6_V_vror_VR(a1, 4));
                a2 = Q6_Vw_vadd_VwVw(a2, Q6_V_vror_VR(a2, 4));
                a3 = Q6_Vw_vadd_VwVw(a3, Q6_V_vror_VR(a3, 4));
                HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -4));
                HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(a3, a2, -4));
                HVX_Vector p0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8));
                int32_t out4[32] __attribute__((aligned(128)));
                *(HVX_Vector *)out4 = p0123;
                uint32_t gr = r_cur + rr;
                j->y[gr + 0u] = out4[0]; j->y[gr + 1u] = out4[1];
                j->y[gr + 2u] = out4[2]; j->y[gr + 3u] = out4[3];
            }
            for (; rr < n_cur; ++rr) {
                const int8_t *w0 = wt + (size_t)rr * K;
                HVX_Vector a0 = Q6_V_vzero();
                for (uint32_t k = 0; k < K; k += 128u) {
                    a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, *(const HVX_Vector *)(w0 + k), *(const HVX_Vector *)(j->x + k));
                }
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 64));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 32));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 16));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 8));
                a0 = Q6_Vw_vadd_VwVw(a0, Q6_V_vror_VR(a0, 4));
                int32_t out1[32] __attribute__((aligned(128)));
                *(HVX_Vector *)out1 = a0;
                j->y[r_cur + rr] = out1[0];
            }
            r_cur = r_next;
            n_cur = n_next;
            cur ^= 1u;
        }
        return;
    }

    uint32_t r = r0;
    for (; r + 4u <= r1; r += 4u) {
        if (r + 8u <= r1 && (K << 2) <= 65535u) {
            erhai_l2fetch_1d(j->W + (size_t)(r + 4u) * K, K << 2);
        }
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

/* Quantized Q4_0 / Q8_0 GEMV worker (Planar & V128_4ROW interleaved) */
typedef struct {
    const uint8_t *W;
    const float   *x_scales;
    const int8_t  *x_qs;
    const int8_t  *x_q4_lo;
    const int8_t  *x_q4_hi;
    const int32_t *x_q4_neg8;
    float         *y;
    uint32_t       N;
    uint32_t       K;
    uint32_t       quant_type;
    uint32_t       weight_layout;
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

/* Reduce 32-lane qf32 HVX accumulator to a broadcast Vsf vector (all 32 lanes = sum) */
static inline HVX_Vector erhai_hvx_reduce_qf32_vec(HVX_Vector vacc) {
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 64));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 32));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 16));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 8));
    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_V_vror_VR(vacc, 4));
    return Q6_Vsf_equals_Vqf32(vacc);
}

static inline float erhai_hvx_reduce_qf32(HVX_Vector vacc) {
    float out[32] __attribute__((aligned(128)));
    *(HVX_Vector *)out = erhai_hvx_reduce_qf32_vec(vacc);
    return out[0];
}

/* Reduce 4 qf32 accumulators into a single 128B stack store (4 floats) */
static inline void erhai_hvx_reduce4_qf32_store(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, float *dst)
{
    HVX_Vector s0 = erhai_hvx_reduce_qf32_vec(v0);
    HVX_Vector s1 = erhai_hvx_reduce_qf32_vec(v1);
    HVX_Vector s2 = erhai_hvx_reduce_qf32_vec(v2);
    HVX_Vector s3 = erhai_hvx_reduce_qf32_vec(v3);
    HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(s1, s0, -4));
    HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(s3, s2, -4));
    HVX_Vector p0123 = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8));
    float out[32] __attribute__((aligned(128)));
    *(HVX_Vector *)out = p0123;
    dst[0] = out[0];
    dst[1] = out[1];
    dst[2] = out[2];
    dst[3] = out[3];
}

static inline uint32_t erhai_f32_to_u32(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}
static inline HVX_Vector erhai_hvx_splat_f32(float f) {
    return Q6_V_vsplat_R((int32_t)erhai_f32_to_u32(f));
}
static inline HVX_Vector erhai_hvx_vadd_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}
static inline HVX_Vector erhai_hvx_vsub_sf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector erhai_hvx_f32_to_u16w(HVX_Vector vf) {
    HVX_Vector v_sign = Q6_Vuw_vlsr_VuwR(Q6_V_vand_VV(vf, Q6_V_vsplat_R((int32_t)0x80000000u)), 16);
    HVX_Vector v_abs  = Q6_V_vand_VV(vf, Q6_V_vsplat_R(0x7FFFFFFF));
    HVX_VectorPred q_small = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(0x38800000), v_abs);
    HVX_Vector v_clamped = Q6_Vw_vmin_VwVw(v_abs, Q6_V_vsplat_R(0x477FE000));
    HVX_Vector v_body = Q6_Vuw_vlsr_VuwR(
        Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(v_clamped, Q6_V_vsplat_R(0x00001000)),
                        Q6_V_vsplat_R(0x38000000)), 13);
    return Q6_V_vor_VV(v_sign, Q6_V_vmux_QVV(q_small, Q6_V_vzero(), v_body));
}

/* 32-lane HVX expf(x) via range reduction + degree-5 Horner polynomial */
static inline HVX_Vector erhai_hvx_expf_v(HVX_Vector vx) {
    HVX_Vector v_sign    = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector v_min_x   = erhai_hvx_splat_f32(-87.0f);
    HVX_Vector v_max_x   = erhai_hvx_splat_f32(88.0f);
    HVX_Vector v_inv_ln2 = erhai_hvx_splat_f32(1.4426950408889634f);
    HVX_Vector v_ln2_hi  = erhai_hvx_splat_f32(0.6931457519531250f);
    HVX_Vector v_ln2_lo  = erhai_hvx_splat_f32(1.4286067653301870e-6f);
    HVX_Vector v_half    = erhai_hvx_splat_f32(0.5f);
    HVX_Vector v_one     = erhai_hvx_splat_f32(1.0f);
    HVX_Vector v_c3      = erhai_hvx_splat_f32(0.16666667f);
    HVX_Vector v_c4      = erhai_hvx_splat_f32(0.041666668f);
    HVX_Vector v_c5      = erhai_hvx_splat_f32(0.008333334f);
    HVX_Vector v_127     = Q6_V_vsplat_R(127);
    HVX_Vector v_zero    = Q6_V_vzero();
    HVX_Vector v_254     = Q6_V_vsplat_R(254);
    vx = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(vx, v_min_x), v_max_x);
    HVX_Vector vkf = erhai_hvx_vmpy_sf(vx, v_inv_ln2);
    HVX_Vector vrnd = Q6_V_vor_VV(Q6_V_vand_VV(vkf, v_sign), v_half);
    HVX_Vector vk = Q6_Vw_equals_Vsf(erhai_hvx_vadd_sf(vkf, vrnd));
    HVX_Vector vfk = Q6_Vsf_equals_Vw(vk);
    HVX_Vector vr = erhai_hvx_vsub_sf(erhai_hvx_vsub_sf(vx, erhai_hvx_vmpy_sf(vfk, v_ln2_hi)),
                                      erhai_hvx_vmpy_sf(vfk, v_ln2_lo));
    HVX_Vector vp = erhai_hvx_vadd_sf(v_c4, erhai_hvx_vmpy_sf(vr, v_c5));
    vp = erhai_hvx_vadd_sf(v_c3, erhai_hvx_vmpy_sf(vr, vp));
    vp = erhai_hvx_vadd_sf(v_half, erhai_hvx_vmpy_sf(vr, vp));
    vp = erhai_hvx_vadd_sf(v_one, erhai_hvx_vmpy_sf(vr, vp));
    vp = erhai_hvx_vadd_sf(v_one, erhai_hvx_vmpy_sf(vr, vp));
    HVX_Vector veb = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(Q6_Vw_vadd_VwVw(vk, v_127), v_zero), v_254);
    HVX_Vector vsc = Q6_Vw_vasl_VwR(veb, 23);
    return erhai_hvx_vmpy_sf(vp, vsc);
}

/* 32-lane HVX in-place softmax on scores[0..len-1] given max_s */
static inline void erhai_hvx_softmax_inplace(float *scores, uint32_t len, float max_s) {
    HVX_Vector vmax = erhai_hvx_splat_f32(max_s);
    HVX_Vector vsum = Q6_V_vzero();
    uint32_t t = 0u;
    for (; t + 32u <= len; t += 32u) {
        HVX_Vector vs = *(const erhai_hvx_u_t *)(scores + t);
        HVX_Vector ve = erhai_hvx_expf_v(erhai_hvx_vsub_sf(vs, vmax));
        *(erhai_hvx_u_t *)(scores + t) = ve;
        vsum = Q6_Vqf32_vadd_Vqf32Vsf(vsum, ve);
    }
    float esum = erhai_hvx_reduce_qf32(vsum);
    for (; t < len; ++t) {
        float e = erhai_expf(scores[t] - max_s);
        scores[t] = e;
        esum += e;
    }
    float inv_e = erhai_rcpf_pos(esum);
    HVX_Vector vinv = erhai_hvx_splat_f32(inv_e);
    t = 0u;
    for (; t + 32u <= len; t += 32u) {
        HVX_Vector ve = *(const erhai_hvx_u_t *)(scores + t);
        *(erhai_hvx_u_t *)(scores + t) = erhai_hvx_vmpy_sf(ve, vinv);
    }
    for (; t < len; ++t) {
        scores[t] *= inv_e;
    }
}
#endif

#ifdef __hexagon__
/* Fold 2x32 int32 lanes into 1x32 int32 lanes by summing adjacent pairs */
static inline HVX_Vector erhai_hvx_fold2_w(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline void erhai_l2fetch_group(const uint8_t *addr, size_t bytes) {
    if (bytes <= 65535u) {
        erhai_l2fetch_1d(addr, (uint32_t)bytes);
    } else {
        size_t half = bytes >> 1;
        erhai_l2fetch_1d(addr, (uint32_t)half);
        erhai_l2fetch_1d(addr + half, (uint32_t)(bytes - half));
    }
}

static inline void erhai_gemv_q4_v128_one_group_out(
    const erhai_gemv_q_job_t *j, const uint8_t *gp,
    uint32_t n_chunks, uint32_t tail_sub, HVX_Vector v_mask_lo, float *out4)
{
    const size_t chunk_bytes = 2304u;
    HVX_Vector vacc0 = Q6_V_vzero();
    HVX_Vector vacc1 = Q6_V_vzero();
    HVX_Vector vacc2 = Q6_V_vzero();
    HVX_Vector vacc3 = Q6_V_vzero();

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint8_t *cp = gp + (size_t)c * chunk_bytes;
        const uint8_t *qp = cp + 256u;
        uint32_t b = c << 5;

        /* Sub 0 (blocks b+0..b+7): 4 rows */
        HVX_Vector vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)b << 4));
        HVX_Vector vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)b << 4));
        HVX_Vector vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)b << 2));
        HVX_Vector vr = *(const HVX_Vector *)(qp + 0u);
        HVX_Vector ab0 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 128u);
        HVX_Vector ab1 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 256u);
        HVX_Vector ab2 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 384u);
        HVX_Vector ab3 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);

        /* Sub 1 (blocks b+8..b+15): fold into ab0..ab3 */
        vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 8u) << 4));
        vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 8u) << 4));
        vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 8u) << 2));
        vr = *(const HVX_Vector *)(qp + 512u);
        ab0 = erhai_hvx_fold2_w(ab0, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        vr = *(const HVX_Vector *)(qp + 640u);
        ab1 = erhai_hvx_fold2_w(ab1, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        vr = *(const HVX_Vector *)(qp + 768u);
        ab2 = erhai_hvx_fold2_w(ab2, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        vr = *(const HVX_Vector *)(qp + 896u);
        ab3 = erhai_hvx_fold2_w(ab3, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));

        /* Sub 2 (blocks b+16..b+23): cd0..cd3 */
        vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 16u) << 4));
        vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 16u) << 4));
        vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 16u) << 2));
        vr = *(const HVX_Vector *)(qp + 1024u);
        HVX_Vector cd0 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 1152u);
        HVX_Vector cd1 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 1280u);
        HVX_Vector cd2 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 1408u);
        HVX_Vector cd3 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);

        /* Sub 3 (blocks b+24..b+31): fold cd and combine with ab -> 32 block sums */
        vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 24u) << 4));
        vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 24u) << 4));
        vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 24u) << 2));
        vr = *(const HVX_Vector *)(qp + 1536u);
        ab0 = erhai_hvx_fold2_w(ab0, erhai_hvx_fold2_w(cd0, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));
        vr = *(const HVX_Vector *)(qp + 1664u);
        ab1 = erhai_hvx_fold2_w(ab1, erhai_hvx_fold2_w(cd1, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));
        vr = *(const HVX_Vector *)(qp + 1792u);
        ab2 = erhai_hvx_fold2_w(ab2, erhai_hvx_fold2_w(cd2, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));
        vr = *(const HVX_Vector *)(qp + 1920u);
        ab3 = erhai_hvx_fold2_w(ab3, erhai_hvx_fold2_w(cd3, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));

        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);
        HVX_Vector d0, d1;
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 0u), &d0, &d1);
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab0), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab1), erhai_hvx_vmpy_sf(d1, xs));
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 128u), &d0, &d1);
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab2), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab3), erhai_hvx_vmpy_sf(d1, xs));
        if (c == 0u) {
            vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
        } else {
            vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
            vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
            vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
            vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
        }
    }
    if (tail_sub > 0u) {
        const uint8_t *cp = gp + (size_t)n_chunks * chunk_bytes;
        const uint8_t *qp = cp + 256u;
        uint32_t b = n_chunks << 5;
        HVX_Vector vz = Q6_V_vzero();

        HVX_Vector vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)b << 4));
        HVX_Vector vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)b << 4));
        HVX_Vector vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)b << 2));
        HVX_Vector vr = *(const HVX_Vector *)(qp + 0u);
        HVX_Vector ab0 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 128u);
        HVX_Vector ab1 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 256u);
        HVX_Vector ab2 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 384u);
        HVX_Vector ab3 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);

        if (tail_sub >= 2u) {
            vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 8u) << 4));
            vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 8u) << 4));
            vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 8u) << 2));
            vr = *(const HVX_Vector *)(qp + 512u);
            ab0 = erhai_hvx_fold2_w(ab0, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
            vr = *(const HVX_Vector *)(qp + 640u);
            ab1 = erhai_hvx_fold2_w(ab1, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
            vr = *(const HVX_Vector *)(qp + 768u);
            ab2 = erhai_hvx_fold2_w(ab2, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
            vr = *(const HVX_Vector *)(qp + 896u);
            ab3 = erhai_hvx_fold2_w(ab3, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        } else {
            ab0 = erhai_hvx_fold2_w(ab0, vz);
            ab1 = erhai_hvx_fold2_w(ab1, vz);
            ab2 = erhai_hvx_fold2_w(ab2, vz);
            ab3 = erhai_hvx_fold2_w(ab3, vz);
        }

        HVX_Vector cd0 = vz, cd1 = vz, cd2 = vz, cd3 = vz;
        if (tail_sub >= 3u) {
            vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 16u) << 4));
            vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 16u) << 4));
            vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 16u) << 2));
            vr = *(const HVX_Vector *)(qp + 1024u);
            cd0 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
            vr = *(const HVX_Vector *)(qp + 1152u);
            cd1 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
            vr = *(const HVX_Vector *)(qp + 1280u);
            cd2 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
            vr = *(const HVX_Vector *)(qp + 1408u);
            cd3 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        }
        ab0 = erhai_hvx_fold2_w(ab0, erhai_hvx_fold2_w(cd0, vz));
        ab1 = erhai_hvx_fold2_w(ab1, erhai_hvx_fold2_w(cd1, vz));
        ab2 = erhai_hvx_fold2_w(ab2, erhai_hvx_fold2_w(cd2, vz));
        ab3 = erhai_hvx_fold2_w(ab3, erhai_hvx_fold2_w(cd3, vz));

        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);
        HVX_Vector d0, d1;
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 0u), &d0, &d1);
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab0), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab1), erhai_hvx_vmpy_sf(d1, xs));
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 128u), &d0, &d1);
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab2), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab3), erhai_hvx_vmpy_sf(d1, xs));
        if (n_chunks == 0u) {
            vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
        } else {
            vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
            vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
            vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
            vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
        }
    }
    erhai_hvx_reduce4_qf32_store(vacc0, vacc1, vacc2, vacc3, out4);
}

static inline void erhai_gemv_q4_v128_one_group(
    const erhai_gemv_q_job_t *j, const uint8_t *gp, uint32_t g,
    uint32_t n_chunks, uint32_t tail_sub, HVX_Vector v_mask_lo)
{
    erhai_gemv_q4_v128_one_group_out(j, gp, n_chunks, tail_sub, v_mask_lo, j->y + (g << 2));
}

static __attribute__((noinline)) void erhai_gemv_q4_v128_hvx(
    const erhai_gemv_q_job_t *j, uint32_t tid, uint32_t nth,
    uint32_t g0, uint32_t g1, uint32_t n_chunks, uint32_t tail_sub)
{
    const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_0);
    HVX_Vector v_mask_lo = Q6_V_vsplat_R(0x0F0F0F0F);

    /* Fast path: UserDMA Ping-Pong double-buffering into VTCM (safe for 1..6 threads, 64 KiB tiles) */
    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 128u * 1024u) slot_cap = 128u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups > 1u && g1 > g0 && (g1 - g0) >= 4u) {
        uint32_t max_tg = (g1 - g0) >> 2;
        if (tile_groups > max_tg) tile_groups = max_tg;
    }
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemv_q4_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks, tail_sub, v_mask_lo);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);

    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) {
            erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        }
        erhai_gemv_q4_v128_one_group(j, gp, g, n_chunks, tail_sub, v_mask_lo);
    }
}

/* ---- N5-1 Q4_128 (128-elem super-block, 2176B/chunk) HVX + UserDMA GEMV ---- */
static inline void erhai_gemv_q4_128_v128_one_group(
    const erhai_gemv_q_job_t *j, const uint8_t *gp, uint32_t g,
    uint32_t n_chunks, uint32_t tail_sub, HVX_Vector v_mask_lo)
{
    const size_t chunk_bytes = 2176u;
    HVX_Vector vacc0 = Q6_V_vzero();
    HVX_Vector vacc1 = Q6_V_vzero();
    HVX_Vector vacc2 = Q6_V_vzero();
    HVX_Vector vacc3 = Q6_V_vzero();

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint8_t *cp = gp + (size_t)c * chunk_bytes;
        const uint8_t *qp = cp + 128u;
        uint32_t b = c << 5;

        /* Sub 0 (blocks b+0..b+7): 4 rows */
        HVX_Vector vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)b << 4));
        HVX_Vector vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)b << 4));
        HVX_Vector vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)b << 2));
        HVX_Vector vr = *(const HVX_Vector *)(qp + 0u);
        HVX_Vector ab0 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 128u);
        HVX_Vector ab1 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 256u);
        HVX_Vector ab2 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 384u);
        HVX_Vector ab3 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);

        /* Sub 1 (blocks b+8..b+15) */
        vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 8u) << 4));
        vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 8u) << 4));
        vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 8u) << 2));
        vr = *(const HVX_Vector *)(qp + 512u);
        ab0 = erhai_hvx_fold2_w(ab0, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        vr = *(const HVX_Vector *)(qp + 640u);
        ab1 = erhai_hvx_fold2_w(ab1, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        vr = *(const HVX_Vector *)(qp + 768u);
        ab2 = erhai_hvx_fold2_w(ab2, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        vr = *(const HVX_Vector *)(qp + 896u);
        ab3 = erhai_hvx_fold2_w(ab3, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));

        /* Sub 2 (blocks b+16..b+23) */
        vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 16u) << 4));
        vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 16u) << 4));
        vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 16u) << 2));
        vr = *(const HVX_Vector *)(qp + 1024u);
        HVX_Vector cd0 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 1152u);
        HVX_Vector cd1 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 1280u);
        HVX_Vector cd2 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 1408u);
        HVX_Vector cd3 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);

        /* Sub 3 (blocks b+24..b+31) */
        vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 24u) << 4));
        vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 24u) << 4));
        vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 24u) << 2));
        vr = *(const HVX_Vector *)(qp + 1536u);
        ab0 = erhai_hvx_fold2_w(ab0, erhai_hvx_fold2_w(cd0, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));
        vr = *(const HVX_Vector *)(qp + 1664u);
        ab1 = erhai_hvx_fold2_w(ab1, erhai_hvx_fold2_w(cd1, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));
        vr = *(const HVX_Vector *)(qp + 1792u);
        ab2 = erhai_hvx_fold2_w(ab2, erhai_hvx_fold2_w(cd2, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));
        vr = *(const HVX_Vector *)(qp + 1920u);
        ab3 = erhai_hvx_fold2_w(ab3, erhai_hvx_fold2_w(cd3, Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi)));

        /* Decode all 4 rows x 8 super-block fp16 scales in ONE u16w->f32 + 3 vshuffs! */
        HVX_Vector vd_all = erhai_hvx_u16w_to_f32(
            Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(*(const HVX_Vector *)(cp + 0u))));
        HVX_VectorPair vp0 = Q6_W_vshuff_VVR(vd_all, vd_all, -4);
        HVX_VectorPair vp_r01 = Q6_W_vshuff_VVR(Q6_V_lo_W(vp0), Q6_V_lo_W(vp0), -4);
        HVX_VectorPair vp_r23 = Q6_W_vshuff_VVR(Q6_V_hi_W(vp0), Q6_V_hi_W(vp0), -4);

        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab0), erhai_hvx_vmpy_sf(Q6_V_lo_W(vp_r01), xs));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab1), erhai_hvx_vmpy_sf(Q6_V_hi_W(vp_r01), xs));
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab2), erhai_hvx_vmpy_sf(Q6_V_lo_W(vp_r23), xs));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab3), erhai_hvx_vmpy_sf(Q6_V_hi_W(vp_r23), xs));
        if (c == 0u) {
            vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
        } else {
            vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
            vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
            vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
            vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
        }
    }
    if (tail_sub > 0u) {
        const uint8_t *cp = gp + (size_t)n_chunks * chunk_bytes;
        const uint8_t *qp = cp + 128u;
        uint32_t b = n_chunks << 5;
        HVX_Vector vz = Q6_V_vzero();

        HVX_Vector vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)b << 4));
        HVX_Vector vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)b << 4));
        HVX_Vector vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)b << 2));
        HVX_Vector vr = *(const HVX_Vector *)(qp + 0u);
        HVX_Vector ab0 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 128u);
        HVX_Vector ab1 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 256u);
        HVX_Vector ab2 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        vr = *(const HVX_Vector *)(qp + 384u);
        HVX_Vector ab3 = Q6_Vw_vrmpyacc_VwVbVb(
            Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
            Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);

        if (tail_sub >= 2u) {
            vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 8u) << 4));
            vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 8u) << 4));
            vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 8u) << 2));
            vr = *(const HVX_Vector *)(qp + 512u);
            ab0 = erhai_hvx_fold2_w(ab0, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
            vr = *(const HVX_Vector *)(qp + 640u);
            ab1 = erhai_hvx_fold2_w(ab1, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
            vr = *(const HVX_Vector *)(qp + 768u);
            ab2 = erhai_hvx_fold2_w(ab2, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
            vr = *(const HVX_Vector *)(qp + 896u);
            ab3 = erhai_hvx_fold2_w(ab3, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi));
        } else {
            ab0 = erhai_hvx_fold2_w(ab0, vz);
            ab1 = erhai_hvx_fold2_w(ab1, vz);
            ab2 = erhai_hvx_fold2_w(ab2, vz);
            ab3 = erhai_hvx_fold2_w(ab3, vz);
        }

        HVX_Vector cd0 = vz, cd1 = vz, cd2 = vz, cd3 = vz;
        if (tail_sub >= 3u) {
            vxlo   = *(const HVX_Vector *)(j->x_q4_lo + ((size_t)(b + 16u) << 4));
            vxhi   = *(const HVX_Vector *)(j->x_q4_hi + ((size_t)(b + 16u) << 4));
            vxneg8 = *(const HVX_Vector *)(j->x_q4_neg8 + ((size_t)(b + 16u) << 2));
            vr = *(const HVX_Vector *)(qp + 1024u);
            cd0 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
            vr = *(const HVX_Vector *)(qp + 1152u);
            cd1 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
            vr = *(const HVX_Vector *)(qp + 1280u);
            cd2 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
            vr = *(const HVX_Vector *)(qp + 1408u);
            cd3 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(vxneg8, Q6_V_vand_VV(vr, v_mask_lo), vxlo),
                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo), vxhi);
        }
        ab0 = erhai_hvx_fold2_w(ab0, erhai_hvx_fold2_w(cd0, vz));
        ab1 = erhai_hvx_fold2_w(ab1, erhai_hvx_fold2_w(cd1, vz));
        ab2 = erhai_hvx_fold2_w(ab2, erhai_hvx_fold2_w(cd2, vz));
        ab3 = erhai_hvx_fold2_w(ab3, erhai_hvx_fold2_w(cd3, vz));

        HVX_Vector vd_all = erhai_hvx_u16w_to_f32(
            Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(*(const HVX_Vector *)(cp + 0u))));
        HVX_VectorPair vp0 = Q6_W_vshuff_VVR(vd_all, vd_all, -4);
        HVX_VectorPair vp_r01 = Q6_W_vshuff_VVR(Q6_V_lo_W(vp0), Q6_V_lo_W(vp0), -4);
        HVX_VectorPair vp_r23 = Q6_W_vshuff_VVR(Q6_V_hi_W(vp0), Q6_V_hi_W(vp0), -4);

        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab0), erhai_hvx_vmpy_sf(Q6_V_lo_W(vp_r01), xs));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab1), erhai_hvx_vmpy_sf(Q6_V_hi_W(vp_r01), xs));
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab2), erhai_hvx_vmpy_sf(Q6_V_lo_W(vp_r23), xs));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab3), erhai_hvx_vmpy_sf(Q6_V_hi_W(vp_r23), xs));
        if (n_chunks == 0u) {
            vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
        } else {
            vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
            vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
            vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
            vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
        }
    }
    erhai_hvx_reduce4_qf32_store(vacc0, vacc1, vacc2, vacc3, j->y + (g << 2));
}

static __attribute__((noinline)) void erhai_gemv_q4_128_v128_hvx(
    const erhai_gemv_q_job_t *j, uint32_t tid, uint32_t nth,
    uint32_t g0, uint32_t g1, uint32_t n_chunks, uint32_t tail_sub)
{
    const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_128);
    HVX_Vector v_mask_lo = Q6_V_vsplat_R(0x0F0F0F0F);

    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 64u * 1024u) slot_cap = 64u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups > 1u && g1 > g0 && (g1 - g0) >= 4u) {
        uint32_t max_tg = (g1 - g0) >> 2;
        if (tile_groups > max_tg) tile_groups = max_tg;
    }
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemv_q4_128_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks, tail_sub, v_mask_lo);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);

    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) {
            erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        }
        erhai_gemv_q4_128_v128_one_group(j, gp, g, n_chunks, tail_sub, v_mask_lo);
    }
}

static inline void erhai_gemv_q8_v128_one_group_out(
    const erhai_gemv_q_job_t *j, const uint8_t *gp,
    uint32_t n_chunks, uint32_t tail_sub, float *out4)
{
    const size_t chunk_bytes = 4352u;
    HVX_Vector vacc0 = Q6_V_vzero();
    HVX_Vector vacc1 = Q6_V_vzero();
    HVX_Vector vacc2 = Q6_V_vzero();
    HVX_Vector vacc3 = Q6_V_vzero();

    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint8_t *cp = gp + (size_t)c * chunk_bytes;
        const uint8_t *qp = cp + 256u;
        uint32_t b = c << 5;

        /* Half 0 (blocks b+0..b+15): 4 groups of 4 blocks -> g0v..g3v (16 blocks x 2 words) */
        HVX_Vector vx = *(const HVX_Vector *)(j->x_qs + ((size_t)b << 5));
        HVX_Vector f0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 0u),   vx);
        HVX_Vector f1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 128u), vx);
        HVX_Vector f2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 256u), vx);
        HVX_Vector f3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 384u), vx);

        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 4u) << 5));
        f0 = erhai_hvx_fold2_w(f0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 512u), vx));
        f1 = erhai_hvx_fold2_w(f1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 640u), vx));
        f2 = erhai_hvx_fold2_w(f2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 768u), vx));
        f3 = erhai_hvx_fold2_w(f3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 896u), vx));

        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 8u) << 5));
        HVX_Vector t0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1024u), vx);
        HVX_Vector t1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1152u), vx);
        HVX_Vector t2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1280u), vx);
        HVX_Vector t3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1408u), vx);

        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 12u) << 5));
        HVX_Vector g0v = erhai_hvx_fold2_w(f0, erhai_hvx_fold2_w(t0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1536u), vx)));
        HVX_Vector g1v = erhai_hvx_fold2_w(f1, erhai_hvx_fold2_w(t1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1664u), vx)));
        HVX_Vector g2v = erhai_hvx_fold2_w(f2, erhai_hvx_fold2_w(t2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1792u), vx)));
        HVX_Vector g3v = erhai_hvx_fold2_w(f3, erhai_hvx_fold2_w(t3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1920u), vx)));

        /* Half 1 (blocks b+16..b+31): fold and combine with g0v..g3v -> 32 linear block sums */
        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 16u) << 5));
        f0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2048u), vx);
        f1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2176u), vx);
        f2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2304u), vx);
        f3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2432u), vx);

        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 20u) << 5));
        f0 = erhai_hvx_fold2_w(f0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2560u), vx));
        f1 = erhai_hvx_fold2_w(f1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2688u), vx));
        f2 = erhai_hvx_fold2_w(f2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2816u), vx));
        f3 = erhai_hvx_fold2_w(f3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2944u), vx));

        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 24u) << 5));
        t0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3072u), vx);
        t1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3200u), vx);
        t2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3328u), vx);
        t3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3456u), vx);

        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 28u) << 5));
        g0v = erhai_hvx_fold2_w(g0v, erhai_hvx_fold2_w(f0, erhai_hvx_fold2_w(t0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3584u), vx))));
        g1v = erhai_hvx_fold2_w(g1v, erhai_hvx_fold2_w(f1, erhai_hvx_fold2_w(t1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3712u), vx))));
        g2v = erhai_hvx_fold2_w(g2v, erhai_hvx_fold2_w(f2, erhai_hvx_fold2_w(t2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3840u), vx))));
        g3v = erhai_hvx_fold2_w(g3v, erhai_hvx_fold2_w(f3, erhai_hvx_fold2_w(t3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 3968u), vx))));

        /* Single fp32 scale multiply-accumulate per row per 32-block super-chunk */
        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);
        HVX_Vector d0, d1;
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 0u), &d0, &d1);
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g0v), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g1v), erhai_hvx_vmpy_sf(d1, xs));
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 128u), &d0, &d1);
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g2v), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g3v), erhai_hvx_vmpy_sf(d1, xs));
        if (c == 0u) {
            vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
        } else {
            vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
            vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
            vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
            vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
        }
    }
    if (tail_sub > 0u) {
        const uint8_t *cp = gp + (size_t)n_chunks * chunk_bytes;
        const uint8_t *qp = cp + 256u;
        uint32_t b = n_chunks << 5;
        HVX_Vector vz = Q6_V_vzero();

        /* tail_sub >= 1: blocks b+0..b+7 */
        HVX_Vector vx = *(const HVX_Vector *)(j->x_qs + ((size_t)b << 5));
        HVX_Vector f0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 0u),   vx);
        HVX_Vector f1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 128u), vx);
        HVX_Vector f2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 256u), vx);
        HVX_Vector f3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 384u), vx);
        vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 4u) << 5));
        f0 = erhai_hvx_fold2_w(f0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 512u), vx));
        f1 = erhai_hvx_fold2_w(f1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 640u), vx));
        f2 = erhai_hvx_fold2_w(f2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 768u), vx));
        f3 = erhai_hvx_fold2_w(f3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 896u), vx));

        HVX_Vector g0v, g1v, g2v, g3v;
        if (tail_sub >= 2u) {
            vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 8u) << 5));
            HVX_Vector t0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1024u), vx);
            HVX_Vector t1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1152u), vx);
            HVX_Vector t2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1280u), vx);
            HVX_Vector t3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1408u), vx);
            vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 12u) << 5));
            g0v = erhai_hvx_fold2_w(f0, erhai_hvx_fold2_w(t0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1536u), vx)));
            g1v = erhai_hvx_fold2_w(f1, erhai_hvx_fold2_w(t1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1664u), vx)));
            g2v = erhai_hvx_fold2_w(f2, erhai_hvx_fold2_w(t2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1792u), vx)));
            g3v = erhai_hvx_fold2_w(f3, erhai_hvx_fold2_w(t3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 1920u), vx)));
        } else {
            g0v = erhai_hvx_fold2_w(f0, vz);
            g1v = erhai_hvx_fold2_w(f1, vz);
            g2v = erhai_hvx_fold2_w(f2, vz);
            g3v = erhai_hvx_fold2_w(f3, vz);
        }

        if (tail_sub >= 3u) {
            vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 16u) << 5));
            f0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2048u), vx);
            f1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2176u), vx);
            f2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2304u), vx);
            f3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2432u), vx);
            vx = *(const HVX_Vector *)(j->x_qs + ((size_t)(b + 20u) << 5));
            f0 = erhai_hvx_fold2_w(f0, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2560u), vx));
            f1 = erhai_hvx_fold2_w(f1, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2688u), vx));
            f2 = erhai_hvx_fold2_w(f2, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2816u), vx));
            f3 = erhai_hvx_fold2_w(f3, Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(qp + 2944u), vx));
            g0v = erhai_hvx_fold2_w(g0v, erhai_hvx_fold2_w(f0, vz));
            g1v = erhai_hvx_fold2_w(g1v, erhai_hvx_fold2_w(f1, vz));
            g2v = erhai_hvx_fold2_w(g2v, erhai_hvx_fold2_w(f2, vz));
            g3v = erhai_hvx_fold2_w(g3v, erhai_hvx_fold2_w(f3, vz));
        } else {
            g0v = erhai_hvx_fold2_w(g0v, vz);
            g1v = erhai_hvx_fold2_w(g1v, vz);
            g2v = erhai_hvx_fold2_w(g2v, vz);
            g3v = erhai_hvx_fold2_w(g3v, vz);
        }

        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);
        HVX_Vector d0, d1;
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 0u), &d0, &d1);
        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g0v), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g1v), erhai_hvx_vmpy_sf(d1, xs));
        erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + 128u), &d0, &d1);
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g2v), erhai_hvx_vmpy_sf(d0, xs));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g3v), erhai_hvx_vmpy_sf(d1, xs));
        if (n_chunks == 0u) {
            vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
        } else {
            vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
            vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
            vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
            vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
        }
    }
    erhai_hvx_reduce4_qf32_store(vacc0, vacc1, vacc2, vacc3, out4);
}

static inline void erhai_gemv_q8_v128_one_group(
    const erhai_gemv_q_job_t *j, const uint8_t *gp, uint32_t g,
    uint32_t n_chunks, uint32_t tail_sub)
{
    erhai_gemv_q8_v128_one_group_out(j, gp, n_chunks, tail_sub, j->y + (g << 2));
}

static __attribute__((noinline)) void erhai_gemv_q8_v128_hvx(
    const erhai_gemv_q_job_t *j, uint32_t tid, uint32_t nth,
    uint32_t g0, uint32_t g1, uint32_t n_chunks, uint32_t tail_sub)
{
    const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q8_0);

    /* Fast path: UserDMA Ping-Pong double-buffering into VTCM (safe for 1..6 threads, 64 KiB tiles) */
    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 64u * 1024u) slot_cap = 64u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups > 1u && g1 > g0 && (g1 - g0) >= 4u) {
        uint32_t max_tg = (g1 - g0) >> 2;
        if (tile_groups > max_tg) tile_groups = max_tg;
    }
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemv_q8_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks, tail_sub);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);

    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) {
            erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        }
        erhai_gemv_q8_v128_one_group(j, gp, g, n_chunks, tail_sub);
    }
}
/* ---- N6-4c: Zero-Spill Pure-HVX vlut32 + vrmpy + fold2_w LUT2 / LUT4 + UserDMA ---- */

static inline __attribute__((always_inline)) HVX_Vector erhai_lut2_row_half_ld(
    const uint8_t *ip, HVX_Vector vl, HVX_Vector v_mask2, const int8_t *xb)
{
    HVX_Vector vi = *(const HVX_Vector *)ip;
    HVX_Vector f = Q6_Vw_vrmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vi, v_mask2), vl, 0), *(const HVX_Vector *)(xb + 0u));
    vi = Q6_Vuh_vlsr_VuhR(vi, 2);
    f = erhai_hvx_fold2_w(f, Q6_Vw_vrmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vi, v_mask2), vl, 0), *(const HVX_Vector *)(xb + 128u)));
    vi = Q6_Vuh_vlsr_VuhR(vi, 2);
    HVX_Vector t = Q6_Vw_vrmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vi, v_mask2), vl, 0), *(const HVX_Vector *)(xb + 256u));
    vi = Q6_Vuh_vlsr_VuhR(vi, 2);
    return erhai_hvx_fold2_w(f, erhai_hvx_fold2_w(t, Q6_Vw_vrmpy_VbVb(Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(vi, v_mask2), vl, 0), *(const HVX_Vector *)(xb + 384u))));
}

static inline __attribute__((always_inline)) HVX_Vector erhai_lut2_row_chunk(
    const uint8_t *cp, uint32_t r, HVX_Vector v_q64, HVX_Vector v_mask2,
    const int8_t *xb, HVX_Vector s_row, HVX_Vector xs)
{
    HVX_Vector vl0 = (r == 0u) ? v_q64 : Q6_V_vror_VR(v_q64, (int)(r << 4));
    HVX_Vector g0 = erhai_lut2_row_half_ld(cp + 128u + ((size_t)r << 7), vl0, v_mask2, xb);
    HVX_Vector g1 = erhai_lut2_row_half_ld(cp + 640u + ((size_t)r << 7), Q6_V_vror_VR(vl0, 8), v_mask2, xb + 512u);
    return Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(erhai_hvx_fold2_w(g0, g1)), erhai_hvx_vmpy_sf(s_row, xs));
}

static inline void erhai_gemv_lut2_v128_one_group(
    const erhai_gemv_q_job_t *j, const uint8_t *gp, uint32_t g, uint32_t n_chunks,
    HVX_Vector v_mask2)
{
    const size_t chunk_bytes = 1152u;
    HVX_Vector vacc0 = Q6_V_vzero();
    HVX_Vector vacc1 = Q6_V_vzero();
    HVX_Vector vacc2 = Q6_V_vzero();
    HVX_Vector vacc3 = Q6_V_vzero();
    HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);

#pragma clang loop unroll(disable)
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint8_t *cp = gp + (size_t)c * chunk_bytes;
        uint32_t b = c << 5;
        const int8_t *xb = j->x_qs + ((size_t)b << 5);
        HVX_Vector xs = *(const HVX_Vector *)(j->x_scales + b);

        /* Single 128B HVX header load: [64..95]=int8 q_lut, [96..127]=fp32 scales */
        HVX_Vector v_hdr = *(const HVX_Vector *)(cp + 0u);
        HVX_Vector v_q0  = Q6_V_vror_VR(v_hdr, 64);
        HVX_Vector v_qd  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_q0, v_q0, -1));
        HVX_Vector v_q64 = Q6_V_vmux_QVV(q_lo16, v_qd, Q6_V_vror_VR(v_qd, 64));

        /* Expand 8 FP32 scales -> 4x 32-word scale vectors (zero scalar VTCM loads) */
        HVX_Vector v_s = Q6_V_vror_VR(v_hdr, 96);
        HVX_Vector p1  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_s, v_s, -4));
        HVX_Vector p2  = Q6_V_lo_W(Q6_W_vshuff_VVR(p1, p1, -4));
        HVX_VectorPair p3 = Q6_W_vshuff_VVR(p2, p2, -4);

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p3), Q6_V_lo_W(p3), -4);
        HVX_Vector q0 = erhai_lut2_row_chunk(cp, 0u, v_q64, v_mask2, xb, Q6_V_lo_W(p01), xs);
        HVX_Vector q1 = erhai_lut2_row_chunk(cp, 1u, v_q64, v_mask2, xb, Q6_V_hi_W(p01), xs);
        vacc0 = (c == 0u) ? q0 : Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, q0);
        vacc1 = (c == 0u) ? q1 : Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, q1);

        HVX_VectorPair p23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_hi_W(p3), -4);
        HVX_Vector q2 = erhai_lut2_row_chunk(cp, 2u, v_q64, v_mask2, xb, Q6_V_lo_W(p23), xs);
        HVX_Vector q3 = erhai_lut2_row_chunk(cp, 3u, v_q64, v_mask2, xb, Q6_V_hi_W(p23), xs);
        vacc2 = (c == 0u) ? q2 : Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, q2);
        vacc3 = (c == 0u) ? q3 : Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, q3);
    }
    erhai_hvx_reduce4_qf32_store(vacc0, vacc1, vacc2, vacc3, j->y + (g << 2));
}

static __attribute__((noinline)) void erhai_gemv_lut2_v128_hvx(
    const erhai_gemv_q_job_t *j, uint32_t tid, uint32_t nth, uint32_t g0, uint32_t g1, uint32_t n_chunks)
{
    const size_t chunk_bytes = 1152u;
    const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
    HVX_Vector v_mask2 = Q6_V_vsplat_R(0x03030303);

    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 64u * 1024u) slot_cap = 64u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));
        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemv_lut2_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks, v_mask2);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }
    for (uint32_t g = g0; g < g1; ++g) {
        erhai_gemv_lut2_v128_one_group(j, j->W + (size_t)g * group_bytes, g, n_chunks, v_mask2);
    }
}

/* Zero-spill direct FP16 vlut16 + qf16 MAC for LUT4 (2560 B chunk unchanged, cos > 0.99999) */
static inline __attribute__((always_inline)) HVX_Vector erhai_lut4_sub_acc(
    HVX_Vector acc, HVX_Vector vi, HVX_Vector vl, HVX_Vector v_mask4, const uint16_t *x_eo)
{
    HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(vi, v_mask4), vl, 0);
    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(w0), *(const HVX_Vector *)(x_eo + 0u)));
    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(w0), *(const HVX_Vector *)(x_eo + 64u)));
    HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhR(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi, 4), v_mask4), vl, 0);
    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(w1), *(const HVX_Vector *)(x_eo + 128u)));
    acc = Q6_Vqf16_vadd_Vqf16Vqf16(acc, Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(w1), *(const HVX_Vector *)(x_eo + 192u)));
    return acc;
}

static inline __attribute__((always_inline)) HVX_Vector erhai_lut4_row_chunk_hf(
    HVX_Vector acc, const uint8_t *cp_row_lut, const uint8_t *ip_row,
    const uint16_t *x_eo, HVX_Vector v_mask4)
{
    HVX_Vector vr = *(const HVX_Vector *)cp_row_lut;
    HVX_VectorPair lp = Q6_W_vshuff_VVR(vr, vr, -2);
    HVX_Vector vl_lo = Q6_V_lo_W(lp);
    HVX_Vector vl_hi = Q6_V_hi_W(lp);
    acc = erhai_lut4_sub_acc(acc, *(const HVX_Vector *)(ip_row + 0u),    vl_lo,                    v_mask4, x_eo + 0u);
    acc = erhai_lut4_sub_acc(acc, *(const HVX_Vector *)(ip_row + 512u),  Q6_V_vror_VR(vl_lo, 64),  v_mask4, x_eo + 256u);
    acc = erhai_lut4_sub_acc(acc, *(const HVX_Vector *)(ip_row + 1024u), vl_hi,                    v_mask4, x_eo + 512u);
    acc = erhai_lut4_sub_acc(acc, *(const HVX_Vector *)(ip_row + 1536u), Q6_V_vror_VR(vl_hi, 64),  v_mask4, x_eo + 768u);
    return acc;
}

static inline __attribute__((always_inline)) HVX_Vector erhai_qf16_to_qf32_sum(HVX_Vector a16) {
    HVX_Vector f0, f1;
    erhai_hvx_fp16_to_f32_pair(Q6_Vhf_equals_Vqf16(a16), &f0, &f1);
    return Q6_Vqf32_vadd_VsfVsf(f0, f1);
}

static inline void erhai_gemv_lut4_v128_one_group(
    const erhai_gemv_q_job_t *j, const uint8_t *gp, uint32_t g, uint32_t n_chunks,
    HVX_Vector v_mask4)
{
    const size_t chunk_bytes = 2560u;
    const uint16_t *x_eo_base = g_llm_ctx.lut_x_hf_eo;
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

#pragma clang loop unroll(disable)
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint8_t *cp = gp + (size_t)c * chunk_bytes;
        const uint8_t *ip = cp + 512u;
        const uint16_t *x_eo = x_eo_base + ((size_t)c << 10);
        acc0 = erhai_lut4_row_chunk_hf(acc0, cp + 0u,   ip + 0u,   x_eo, v_mask4);
        acc1 = erhai_lut4_row_chunk_hf(acc1, cp + 128u, ip + 128u, x_eo, v_mask4);
        acc2 = erhai_lut4_row_chunk_hf(acc2, cp + 256u, ip + 256u, x_eo, v_mask4);
        acc3 = erhai_lut4_row_chunk_hf(acc3, cp + 384u, ip + 384u, x_eo, v_mask4);
    }
    erhai_hvx_reduce4_qf32_store(
        erhai_qf16_to_qf32_sum(acc0),
        erhai_qf16_to_qf32_sum(acc1),
        erhai_qf16_to_qf32_sum(acc2),
        erhai_qf16_to_qf32_sum(acc3),
        j->y + (g << 2));
}

static __attribute__((noinline)) void erhai_gemv_lut4_v128_hvx(
    const erhai_gemv_q_job_t *j, uint32_t tid, uint32_t nth, uint32_t g0, uint32_t g1, uint32_t n_chunks)
{
    const size_t chunk_bytes = 2560u;
    const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
    HVX_Vector v_mask4 = Q6_V_vsplat_R(0x0F0F0F0F);

    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 64u * 1024u) slot_cap = 64u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));
        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemv_lut4_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks, v_mask4);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }
    for (uint32_t g = g0; g < g1; ++g) {
        erhai_gemv_lut4_v128_one_group(j, j->W + (size_t)g * group_bytes, g, n_chunks, v_mask4);
    }
}
#endif

static __attribute__((noinline)) void erhai_gemv_q_legacy_worker(
    const erhai_gemv_q_job_t *j, uint32_t r0, uint32_t r1, uint32_t nb);

static void erhai_gemv_q_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_gemv_q_job_t *j = (erhai_gemv_q_job_t *)vctx;
    uint32_t nb = j->K >> 5;

    /* Fast path: V128_4ROW 4-row HVX 128B interleaved streaming layout + UserDMA/l2fetch */
    if (j->weight_layout == ERHAI_LAYOUT_V128_4ROW && erhai_llm_can_v128_4row_quant(j->N, j->K, j->quant_type)) {
        uint32_t n_groups = j->N >> 2;
        uint32_t g_chunk = erhai_div_1to6(n_groups + nth - 1u, nth);
        uint32_t g0 = tid * g_chunk;
        uint32_t g1 = g0 + g_chunk;
        if (g0 >= n_groups) return;
        if (g1 > n_groups) g1 = n_groups;
        uint32_t n_chunks = nb >> 5;          /* 32 blocks (1024 weights) per full super-chunk */
        uint32_t tail_sub = (nb & 31u) >> 3;  /* 0..3 tail sub-groups of 8 blocks (256 weights) */

        if (j->quant_type == ERHAI_QUANT_Q4_0) {
#ifdef __hexagon__
            erhai_gemv_q4_v128_hvx(j, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 2304u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_0);
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t c = 0; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = c << 5;
                    uint32_t m_end = (c < n_chunks) ? 4u : tail_sub;
                    for (uint32_t m = 0; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t rr = 0; rr < 4u; ++rr) {
                            const uint8_t *rq = qp + (size_t)rr * 128u;
                            for (uint32_t sub = 0; sub < 8u; ++sub) {
                                uint32_t bi = b + (m << 3) + sub;
                                const uint8_t *q = rq + ((size_t)sub << 4);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0; i < 16u; ++i) {
                                    uint8_t byte = q[i];
                                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                                }
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 32u + (m << 3) + sub]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
        } else if (j->quant_type == ERHAI_QUANT_Q4_128) {
#ifdef __hexagon__
            erhai_gemv_q4_128_v128_hvx(j, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 2176u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_128);
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t c = 0; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = c << 5;
                    uint32_t m_end = (c < n_chunks) ? 4u : tail_sub;
                    for (uint32_t m = 0; m < m_end; ++m) {
                        const uint8_t *qp = cp + 128u + (size_t)m * 512u;
                        for (uint32_t rr = 0; rr < 4u; ++rr) {
                            const uint8_t *rq = qp + (size_t)rr * 128u;
                            for (uint32_t sub = 0; sub < 8u; ++sub) {
                                uint32_t bi = b + (m << 3) + sub;
                                const uint8_t *q = rq + ((size_t)sub << 4);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0; i < 16u; ++i) {
                                    uint8_t byte = q[i];
                                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                                }
                                uint32_t di = ((m << 3) + sub) >> 2;
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 8u + di]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
        } else if (j->quant_type == ERHAI_QUANT_LUT2) {
#ifdef __hexagon__
            erhai_gemv_lut2_v128_hvx(j, tid, nth, g0, g1, n_chunks);
#else
            const size_t chunk_bytes = 1152u;
            const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
            const float *xf = g_llm_ctx.lut_x_f32;
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t c = 0u; c < n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *lp = (const uint16_t *)cp;
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint8_t *ip = cp + 128u + (size_t)sub * 512u;
                        const float *xg = xf + (size_t)c * 1024u + (size_t)sub * 512u;
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            float lut[4];
                            for (uint32_t e = 0u; e < 4u; ++e) lut[e] = erhai_fp16_fast(lp[rr * 8u + sub * 4u + e]);
                            const uint8_t *q = ip + (size_t)rr * 128u;
                            for (uint32_t i = 0u; i < 128u; ++i) {
                                uint8_t byte = q[i];
                                sum[rr] += lut[byte & 3u]        * xg[i + 0u];
                                sum[rr] += lut[(byte >> 2) & 3u] * xg[i + 128u];
                                sum[rr] += lut[(byte >> 4) & 3u] * xg[i + 256u];
                                sum[rr] += lut[(byte >> 6) & 3u] * xg[i + 384u];
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
        } else if (j->quant_type == ERHAI_QUANT_LUT4) {
#ifdef __hexagon__
            erhai_gemv_lut4_v128_hvx(j, tid, nth, g0, g1, n_chunks);
#else
            const size_t chunk_bytes = 2560u;
            const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
            const float *xf = g_llm_ctx.lut_x_f32;
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t c = 0u; c < n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *lp = (const uint16_t *)cp;
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const uint8_t *ip = cp + 512u + (size_t)sub * 512u;
                        const float *xg = xf + (size_t)c * 1024u + (size_t)sub * 256u;
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            float lut[16];
                            for (uint32_t e = 0u; e < 16u; ++e) lut[e] = erhai_fp16_fast(lp[rr * 64u + sub * 16u + e]);
                            const uint8_t *q = ip + (size_t)rr * 128u;
                            for (uint32_t i = 0u; i < 128u; ++i) {
                                uint8_t byte = q[i];
                                sum[rr] += lut[byte & 0x0Fu] * xg[i + 0u];
                                sum[rr] += lut[byte >> 4]    * xg[i + 128u];
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
        } else {
#ifdef __hexagon__
            erhai_gemv_q8_v128_hvx(j, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 4352u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q8_0);
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t c = 0; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = c << 5;
                    uint32_t m_end = (c < n_chunks) ? 8u : (tail_sub * 2u);
                    for (uint32_t m = 0; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t rr = 0; rr < 4u; ++rr) {
                            const int8_t *rq = (const int8_t *)(qp + (size_t)rr * 128u);
                            for (uint32_t sub = 0; sub < 4u; ++sub) {
                                uint32_t bi = b + (m << 2) + sub;
                                const int8_t *wq = rq + ((size_t)sub << 5);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0; i < 32u; ++i) isum += (int32_t)wq[i] * (int32_t)xq[i];
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 32u + (m << 2) + sub]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
        }
        return;
    }

    uint32_t chunk = erhai_div_1to4(j->N + nth - 1u, nth);
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= j->N) return;
    if (r1 > j->N) r1 = j->N;
    erhai_gemv_q_legacy_worker(j, r0, r1, nb);
}

static __attribute__((noinline)) void erhai_gemv_q_legacy_worker(
    const erhai_gemv_q_job_t *j, uint32_t r0, uint32_t r1, uint32_t nb)
{
    if (j->quant_type == ERHAI_QUANT_LUT2) {
        uint32_t ng = j->K / ERHAI_QK_LUT2;
        size_t idx_bytes = (size_t)ng * 128u;
        size_t row_bytes = idx_bytes + (size_t)ng * 4u * sizeof(uint16_t);
        const float *xf = g_llm_ctx.lut_x_f32;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t *row_idx = j->W + (size_t)r * row_bytes;
            const uint16_t *row_lut = (const uint16_t *)(row_idx + idx_bytes);
            float sum = 0.0f;
            for (uint32_t g = 0u; g < ng; ++g) {
                float lut[4];
                for (uint32_t e = 0u; e < 4u; ++e) lut[e] = erhai_fp16_fast(row_lut[g * 4u + e]);
                const uint8_t *q = row_idx + (size_t)g * 128u;
                const float *xg = xf + (size_t)g * 512u;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    uint8_t byte = q[i];
                    sum += lut[byte & 3u]        * xg[i + 0u];
                    sum += lut[(byte >> 2) & 3u] * xg[i + 128u];
                    sum += lut[(byte >> 4) & 3u] * xg[i + 256u];
                    sum += lut[(byte >> 6) & 3u] * xg[i + 384u];
                }
            }
            j->y[r] = sum;
        }
        return;
    }
    if (j->quant_type == ERHAI_QUANT_LUT4) {
        uint32_t ng = j->K / ERHAI_QK_LUT4;
        size_t idx_bytes = (size_t)ng * 128u;
        size_t row_bytes = idx_bytes + (size_t)ng * 16u * sizeof(uint16_t);
        const float *xf = g_llm_ctx.lut_x_f32;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t *row_idx = j->W + (size_t)r * row_bytes;
            const uint16_t *row_lut = (const uint16_t *)(row_idx + idx_bytes);
            float sum = 0.0f;
            for (uint32_t g = 0u; g < ng; ++g) {
                float lut[16];
                for (uint32_t e = 0u; e < 16u; ++e) lut[e] = erhai_fp16_fast(row_lut[g * 16u + e]);
                const uint8_t *q = row_idx + (size_t)g * 128u;
                const float *xg = xf + (size_t)g * 256u;
                for (uint32_t i = 0u; i < 128u; ++i) {
                    uint8_t byte = q[i];
                    sum += lut[byte & 0x0Fu] * xg[i + 0u];
                    sum += lut[byte >> 4]    * xg[i + 128u];
                }
            }
            j->y[r] = sum;
        }
        return;
    }
    if (j->quant_type == ERHAI_QUANT_Q4_128) {
        uint32_t nb128 = nb >> 2;
        size_t qs_bytes = (size_t)nb128 * 64u;
        size_t row_bytes = qs_bytes + ((size_t)nb128 << 1);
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
                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                }
                sum += (float)isum * (erhai_fp16_fast(wd[b >> 2]) * j->x_scales[b]);
            }
            j->y[r] = sum;
        }
        return;
    }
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
                              const int32_t *x_q4_neg8,
                              float *y, uint32_t N, uint32_t K,
                              uint32_t quant_type, uint32_t weight_layout,
                              uint32_t nthreads) {
    erhai_gemv_q_job_t job;
    job.W = W;
    job.x_scales = x_scales;
    job.x_qs = x_qs;
    job.x_q4_lo = x_q4_lo;
    job.x_q4_hi = x_q4_hi;
    job.x_q4_neg8 = x_q4_neg8;
    job.y = y;
    job.N = N;
    job.K = K;
    job.quant_type = quant_type;
    job.weight_layout = weight_layout;
    erhai_pool_dispatch(c, erhai_gemv_q_worker, &job, nthreads);
}

/* ---- On-Chip CDSP lm_head GEMV + Argmax (Zero 600 KiB Logits Writeback) ---- */
typedef struct {
    erhai_gemv_q_job_t base;
    uint32_t vocab_size;
    uint32_t best_id[ERHAI_LLM_MAX_THREADS];
    float    best_val[ERHAI_LLM_MAX_THREADS];
} erhai_gemv_argmax_job_t;

#ifdef __hexagon__
static __attribute__((noinline)) void erhai_gemv_argmax_q4_v128_hvx(
    erhai_gemv_argmax_job_t *aj, uint32_t tid, uint32_t nth,
    uint32_t g0, uint32_t g1, uint32_t n_chunks, uint32_t tail_sub)
{
    const erhai_gemv_q_job_t *j = &aj->base;
    const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_0);
    HVX_Vector v_mask_lo = Q6_V_vsplat_R(0x0F0F0F0F);
    uint32_t bid = 0u;
    float bval = -1e30f;
    uint32_t vocab = aj->vocab_size;

    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 128u * 1024u) slot_cap = 128u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups > 1u && g1 > g0 && (g1 - g0) >= 4u) {
        uint32_t max_tg = (g1 - g0) >> 2;
        if (tile_groups > max_tg) tile_groups = max_tg;
    }
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                float out4[4];
                erhai_gemv_q4_v128_one_group_out(j, vt + (size_t)gi * group_bytes, n_chunks, tail_sub, v_mask_lo, out4);
                uint32_t base = (g_cur + gi) << 2;
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    uint32_t r = base + rr;
                    if (r < vocab && out4[rr] > bval) { bval = out4[rr]; bid = r; }
                }
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        aj->best_id[tid] = bid;
        aj->best_val[tid] = bval;
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);
    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        float out4[4];
        erhai_gemv_q4_v128_one_group_out(j, gp, n_chunks, tail_sub, v_mask_lo, out4);
        uint32_t base = g << 2;
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            uint32_t r = base + rr;
            if (r < vocab && out4[rr] > bval) { bval = out4[rr]; bid = r; }
        }
    }
    aj->best_id[tid] = bid;
    aj->best_val[tid] = bval;
}

static __attribute__((noinline)) void erhai_gemv_argmax_q8_v128_hvx(
    erhai_gemv_argmax_job_t *aj, uint32_t tid, uint32_t nth,
    uint32_t g0, uint32_t g1, uint32_t n_chunks, uint32_t tail_sub)
{
    const erhai_gemv_q_job_t *j = &aj->base;
    const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q8_0);
    uint32_t bid = 0u;
    float bval = -1e30f;
    uint32_t vocab = aj->vocab_size;

    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? (erhai_div_1to6(g_llm_ctx.vtcm_dma_bytes, nth) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 64u * 1024u) slot_cap = 64u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups > 1u && g1 > g0 && (g1 - g0) >= 4u) {
        uint32_t max_tg = (g1 - g0) >> 2;
        if (tile_groups > max_tg) tile_groups = max_tg;
    }
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                float out4[4];
                erhai_gemv_q8_v128_one_group_out(j, vt + (size_t)gi * group_bytes, n_chunks, tail_sub, out4);
                uint32_t base = (g_cur + gi) << 2;
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    uint32_t r = base + rr;
                    if (r < vocab && out4[rr] > bval) { bval = out4[rr]; bid = r; }
                }
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        aj->best_id[tid] = bid;
        aj->best_val[tid] = bval;
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);
    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        float out4[4];
        erhai_gemv_q8_v128_one_group_out(j, gp, n_chunks, tail_sub, out4);
        uint32_t base = g << 2;
        for (uint32_t rr = 0u; rr < 4u; ++rr) {
            uint32_t r = base + rr;
            if (r < vocab && out4[rr] > bval) { bval = out4[rr]; bid = r; }
        }
    }
    aj->best_id[tid] = bid;
    aj->best_val[tid] = bval;
}
#endif

static void erhai_gemv_argmax_q_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_gemv_argmax_job_t *aj = (erhai_gemv_argmax_job_t *)vctx;
    erhai_gemv_q_job_t *j = &aj->base;
    uint32_t nb = j->K >> 5;
    uint32_t vocab = aj->vocab_size;
    aj->best_id[tid] = 0u;
    aj->best_val[tid] = -1e30f;

    if (j->weight_layout == ERHAI_LAYOUT_V128_4ROW && erhai_llm_can_v128_4row_quant(j->N, j->K, j->quant_type)) {
        uint32_t n_groups = j->N >> 2;
        uint32_t g_chunk = erhai_div_1to6(n_groups + nth - 1u, nth);
        uint32_t g0 = tid * g_chunk;
        uint32_t g1 = g0 + g_chunk;
        if (g0 >= n_groups) return;
        if (g1 > n_groups) g1 = n_groups;
        uint32_t n_chunks = nb >> 5;
        uint32_t tail_sub = (nb & 31u) >> 3;

        if (j->quant_type == ERHAI_QUANT_Q4_0) {
#ifdef __hexagon__
            erhai_gemv_argmax_q4_v128_hvx(aj, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 2304u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_0);
            uint32_t bid = 0u;
            float bval = -1e30f;
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t c = 0u; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = c << 5;
                    uint32_t m_end = (c < n_chunks) ? 4u : tail_sub;
                    for (uint32_t m = 0u; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            const uint8_t *rq = qp + (size_t)rr * 128u;
                            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                                uint32_t bi = b + (m << 3) + sub;
                                const uint8_t *q = rq + ((size_t)sub << 4);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    uint8_t byte = q[i];
                                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                                }
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 32u + (m << 3) + sub]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t base = g << 2;
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    uint32_t r = base + rr;
                    if (r < vocab && sum[rr] > bval) { bval = sum[rr]; bid = r; }
                }
            }
            aj->best_id[tid] = bid;
            aj->best_val[tid] = bval;
#endif
            return;
        }
        if (j->quant_type == ERHAI_QUANT_Q8_0) {
#ifdef __hexagon__
            erhai_gemv_argmax_q8_v128_hvx(aj, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 4352u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q8_0);
            uint32_t bid = 0u;
            float bval = -1e30f;
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t c = 0u; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = c << 5;
                    uint32_t m_end = (c < n_chunks) ? 8u : (tail_sub * 2u);
                    for (uint32_t m = 0u; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            const int8_t *rq = (const int8_t *)(qp + (size_t)rr * 128u);
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                uint32_t bi = b + (m << 2) + sub;
                                const int8_t *wq = rq + ((size_t)sub << 5);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0u; i < 32u; ++i) isum += (int32_t)wq[i] * (int32_t)xq[i];
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 32u + (m << 2) + sub]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t base = g << 2;
                for (uint32_t rr = 0u; rr < 4u; ++rr) {
                    uint32_t r = base + rr;
                    if (r < vocab && sum[rr] > bval) { bval = sum[rr]; bid = r; }
                }
            }
            aj->best_id[tid] = bid;
            aj->best_val[tid] = bval;
#endif
            return;
        }
    }

    /* Planar Q4_0 / Q8_0 fallback (supports any vocab_size and K % 32 == 0) */
    uint32_t chunk = erhai_div_1to6(vocab + nth - 1u, nth);
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= vocab) return;
    if (r1 > vocab) r1 = vocab;
    uint32_t bid = r0;
    float bval = -1e30f;
    if (j->quant_type == ERHAI_QUANT_Q4_0) {
        size_t qs_bytes = (size_t)nb << 4;
        size_t row_bytes = qs_bytes + ((size_t)nb << 1);
        for (uint32_t r = r0; r < r1; ++r) {
            const uint8_t *wqs = j->W + (size_t)r * row_bytes;
            const uint16_t *wd = (const uint16_t *)(wqs + qs_bytes);
            float sum = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const uint8_t *q = wqs + ((size_t)b << 4);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t isum = 0;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    uint8_t byte = q[i];
                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                }
                sum += (float)isum * (erhai_fp16_fast(wd[b]) * j->x_scales[b]);
            }
            if (sum > bval) { bval = sum; bid = r; }
        }
    } else if (j->quant_type == ERHAI_QUANT_Q8_0) {
        size_t qs_bytes = (size_t)nb << 5;
        size_t row_bytes = qs_bytes + ((size_t)nb << 1);
        for (uint32_t r = r0; r < r1; ++r) {
            const int8_t *wqs = (const int8_t *)(j->W + (size_t)r * row_bytes);
            const uint16_t *wd = (const uint16_t *)((const uint8_t *)wqs + qs_bytes);
            float sum = 0.0f;
            for (uint32_t b = 0u; b < nb; ++b) {
                const int8_t *wq = wqs + ((size_t)b << 5);
                const int8_t *xq = j->x_qs + ((size_t)b << 5);
                int32_t isum = 0;
                for (uint32_t i = 0u; i < 32u; ++i) isum += (int32_t)wq[i] * (int32_t)xq[i];
                sum += (float)isum * (erhai_fp16_fast(wd[b]) * j->x_scales[b]);
            }
            if (sum > bval) { bval = sum; bid = r; }
        }
    }
    aj->best_id[tid] = bid;
    aj->best_val[tid] = bval;
}

static void erhai_skel_gemv_argmax_q(erhai_llm_ctx_t *c, const uint8_t *W,
                                     const float *x_scales, const int8_t *x_qs,
                                     const int8_t *x_q4_lo, const int8_t *x_q4_hi,
                                     const int32_t *x_q4_neg8,
                                     uint32_t vocab_size, uint32_t vocab_padded, uint32_t K,
                                     uint32_t quant_type, uint32_t weight_layout,
                                     uint32_t nthreads,
                                     uint32_t *out_token_id, float *out_max_logit) {
    erhai_gemv_argmax_job_t aj;
    aj.base.W = W;
    aj.base.x_scales = x_scales;
    aj.base.x_qs = x_qs;
    aj.base.x_q4_lo = x_q4_lo;
    aj.base.x_q4_hi = x_q4_hi;
    aj.base.x_q4_neg8 = x_q4_neg8;
    aj.base.y = NULL;
    aj.base.N = (vocab_padded >= vocab_size) ? vocab_padded : vocab_size;
    aj.base.K = K;
    aj.base.quant_type = quant_type;
    aj.base.weight_layout = weight_layout;
    aj.vocab_size = vocab_size;
    for (uint32_t t = 0u; t < ERHAI_LLM_MAX_THREADS; ++t) {
        aj.best_id[t] = 0u;
        aj.best_val[t] = -1e30f;
    }
    erhai_pool_dispatch(c, erhai_gemv_argmax_q_worker, &aj, nthreads);
    uint32_t bid = aj.best_id[0];
    float bval = aj.best_val[0];
    for (uint32_t t = 1u; t < nthreads; ++t) {
        if (aj.best_val[t] > bval || (aj.best_val[t] == bval && aj.best_id[t] < bid)) {
            bval = aj.best_val[t];
            bid = aj.best_id[t];
        }
    }
    if (out_token_id) *out_token_id = bid;
    if (out_max_logit) *out_max_logit = bval;
}

/* ---- Phase 3: 4-Token Batched V128_4ROW Prefill GEMM ---- */
typedef struct {
    const uint8_t *W;
    const float   *x_scales[4];
    const int8_t  *x_qs[4];
    const int8_t  *x_q4_lo[4];
    const int8_t  *x_q4_hi[4];
    const int32_t *x_q4_neg8[4];
    float         *y[4];
    uint32_t N;
    uint32_t K;
    uint32_t quant_type;
    uint32_t btok;
} erhai_gemm4_q_job_t;

#ifdef __hexagon__
static inline void erhai_gemm4_q4_v128_one_group(
    const erhai_gemm4_q_job_t *j, const uint8_t *gp, uint32_t g, uint32_t n_chunks,
    HVX_Vector v_mask_lo, uint32_t is_q4_128)
{
    const size_t chunk_bytes = is_q4_128 ? 2176u : 2304u;
    const size_t qs_off      = is_q4_128 ? 128u  : 256u;
    for (uint32_t rr = 0; rr < 4u; ++rr) {
        HVX_Vector vacc0 = Q6_V_vzero();
        HVX_Vector vacc1 = Q6_V_vzero();
        HVX_Vector vacc2 = Q6_V_vzero();
        HVX_Vector vacc3 = Q6_V_vzero();
        size_t roff = (size_t)rr << 7;
        size_t doff = (size_t)(rr & 2u) << 6;

        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint8_t *cp = gp + (size_t)c * chunk_bytes;
            const uint8_t *qp = cp + qs_off + roff;
            uint32_t b = c << 5;
            size_t bo4 = (size_t)b << 4;
            size_t bo2 = (size_t)b << 2;

            /* Sub 0 (blocks b+0..b+7): unpack weight once, multiply 4 tokens */
            HVX_Vector vr  = *(const HVX_Vector *)(qp + 0u);
            HVX_Vector vlo = Q6_V_vand_VV(vr, v_mask_lo);
            HVX_Vector vhi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo);
            HVX_Vector ab0 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[0] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[0] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[0] + bo4));
            HVX_Vector ab1 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[1] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[1] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[1] + bo4));
            HVX_Vector ab2 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[2] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[2] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[2] + bo4));
            HVX_Vector ab3 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[3] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[3] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[3] + bo4));

            /* Sub 1 (blocks b+8..b+15) */
            bo4 = (size_t)(b + 8u) << 4;
            bo2 = (size_t)(b + 8u) << 2;
            vr  = *(const HVX_Vector *)(qp + 512u);
            vlo = Q6_V_vand_VV(vr, v_mask_lo);
            vhi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo);
            ab0 = erhai_hvx_fold2_w(ab0, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[0] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[0] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[0] + bo4)));
            ab1 = erhai_hvx_fold2_w(ab1, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[1] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[1] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[1] + bo4)));
            ab2 = erhai_hvx_fold2_w(ab2, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[2] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[2] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[2] + bo4)));
            ab3 = erhai_hvx_fold2_w(ab3, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[3] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[3] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[3] + bo4)));

            /* Sub 2 (blocks b+16..b+23) */
            bo4 = (size_t)(b + 16u) << 4;
            bo2 = (size_t)(b + 16u) << 2;
            vr  = *(const HVX_Vector *)(qp + 1024u);
            vlo = Q6_V_vand_VV(vr, v_mask_lo);
            vhi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo);
            HVX_Vector cd0 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[0] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[0] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[0] + bo4));
            HVX_Vector cd1 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[1] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[1] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[1] + bo4));
            HVX_Vector cd2 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[2] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[2] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[2] + bo4));
            HVX_Vector cd3 = Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[3] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[3] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[3] + bo4));

            /* Sub 3 (blocks b+24..b+31) */
            bo4 = (size_t)(b + 24u) << 4;
            bo2 = (size_t)(b + 24u) << 2;
            vr  = *(const HVX_Vector *)(qp + 1536u);
            vlo = Q6_V_vand_VV(vr, v_mask_lo);
            vhi = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vr, 4), v_mask_lo);
            ab0 = erhai_hvx_fold2_w(ab0, erhai_hvx_fold2_w(cd0, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[0] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[0] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[0] + bo4))));
            ab1 = erhai_hvx_fold2_w(ab1, erhai_hvx_fold2_w(cd1, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[1] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[1] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[1] + bo4))));
            ab2 = erhai_hvx_fold2_w(ab2, erhai_hvx_fold2_w(cd2, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[2] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[2] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[2] + bo4))));
            ab3 = erhai_hvx_fold2_w(ab3, erhai_hvx_fold2_w(cd3, Q6_Vw_vrmpyacc_VwVbVb(
                Q6_Vw_vrmpyacc_VwVbVb(*(const HVX_Vector *)(j->x_q4_neg8[3] + bo2), vlo, *(const HVX_Vector *)(j->x_q4_lo[3] + bo4)),
                vhi, *(const HVX_Vector *)(j->x_q4_hi[3] + bo4))));

            HVX_Vector dw;
            if (is_q4_128) {
                HVX_Vector vd_all = erhai_hvx_u16w_to_f32(
                    Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(*(const HVX_Vector *)(cp + 0u))));
                HVX_VectorPair vp0 = Q6_W_vshuff_VVR(vd_all, vd_all, -4);
                HVX_Vector half_v = (rr & 2u) ? Q6_V_hi_W(vp0) : Q6_V_lo_W(vp0);
                HVX_VectorPair vp1 = Q6_W_vshuff_VVR(half_v, half_v, -4);
                dw = (rr & 1u) ? Q6_V_hi_W(vp1) : Q6_V_lo_W(vp1);
            } else {
                HVX_Vector d_lo, d_hi;
                erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + doff), &d_lo, &d_hi);
                dw = (rr & 1u) ? d_hi : d_lo;
            }
            HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab0), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[0] + b)));
            HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab1), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[1] + b)));
            HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab2), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[2] + b)));
            HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(ab3), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[3] + b)));
            if (c == 0u) {
                vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
            } else {
                vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
                vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
                vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
                vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
            }
        }
        float tmp[4];
        erhai_hvx_reduce4_qf32_store(vacc0, vacc1, vacc2, vacc3, tmp);
        uint32_t r = (g << 2) + rr;
        for (uint32_t t = 0; t < j->btok; ++t) {
            j->y[t][r] = tmp[t];
        }
    }
}

static __attribute__((noinline)) void erhai_gemm4_q4_v128_hvx(
    const erhai_gemm4_q_job_t *j, uint32_t tid, uint32_t g0, uint32_t g1,
    uint32_t n_chunks, uint32_t is_q4_128)
{
    const size_t chunk_bytes = is_q4_128 ? 2176u : 2304u;
    const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
    HVX_Vector v_mask_lo = Q6_V_vsplat_R(0x0F0F0F0F);

    /* Fast path: UserDMA Ping-Pong double-buffering into 8 MiB VTCM */
    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? ((g_llm_ctx.vtcm_dma_bytes >> 2) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 512u * 1024u) slot_cap = 512u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemm4_q4_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks, v_mask_lo, is_q4_128);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);

    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) {
            erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        }
        erhai_gemm4_q4_v128_one_group(j, gp, g, n_chunks, v_mask_lo, is_q4_128);
    }
}

static inline void erhai_gemm4_q8_v128_one_group(
    const erhai_gemm4_q_job_t *j, const uint8_t *gp, uint32_t g, uint32_t n_chunks)
{
    const size_t chunk_bytes = 4352u;
    for (uint32_t rr = 0; rr < 4u; ++rr) {
        HVX_Vector vacc0 = Q6_V_vzero();
        HVX_Vector vacc1 = Q6_V_vzero();
        HVX_Vector vacc2 = Q6_V_vzero();
        HVX_Vector vacc3 = Q6_V_vzero();
        size_t roff = (size_t)rr << 7;
        size_t doff = (size_t)(rr & 2u) << 6;

        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint8_t *cp = gp + (size_t)c * chunk_bytes;
            const uint8_t *qp = cp + 256u + roff;
            uint32_t b = c << 5;
            size_t bo = (size_t)b << 5;

            /* Half 0 (blocks b+0..b+15) */
            HVX_Vector vw = *(const HVX_Vector *)(qp + 0u);
            HVX_Vector f0 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo));
            HVX_Vector f1 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo));
            HVX_Vector f2 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo));
            HVX_Vector f3 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo));

            bo = (size_t)(b + 4u) << 5;
            vw = *(const HVX_Vector *)(qp + 512u);
            f0 = erhai_hvx_fold2_w(f0, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo)));
            f1 = erhai_hvx_fold2_w(f1, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo)));
            f2 = erhai_hvx_fold2_w(f2, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo)));
            f3 = erhai_hvx_fold2_w(f3, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo)));

            bo = (size_t)(b + 8u) << 5;
            vw = *(const HVX_Vector *)(qp + 1024u);
            HVX_Vector t0 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo));
            HVX_Vector t1 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo));
            HVX_Vector t2 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo));
            HVX_Vector t3 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo));

            bo = (size_t)(b + 12u) << 5;
            vw = *(const HVX_Vector *)(qp + 1536u);
            HVX_Vector g0v = erhai_hvx_fold2_w(f0, erhai_hvx_fold2_w(t0, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo))));
            HVX_Vector g1v = erhai_hvx_fold2_w(f1, erhai_hvx_fold2_w(t1, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo))));
            HVX_Vector g2v = erhai_hvx_fold2_w(f2, erhai_hvx_fold2_w(t2, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo))));
            HVX_Vector g3v = erhai_hvx_fold2_w(f3, erhai_hvx_fold2_w(t3, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo))));

            /* Half 1 (blocks b+16..b+31) */
            bo = (size_t)(b + 16u) << 5;
            vw = *(const HVX_Vector *)(qp + 2048u);
            f0 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo));
            f1 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo));
            f2 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo));
            f3 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo));

            bo = (size_t)(b + 20u) << 5;
            vw = *(const HVX_Vector *)(qp + 2560u);
            f0 = erhai_hvx_fold2_w(f0, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo)));
            f1 = erhai_hvx_fold2_w(f1, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo)));
            f2 = erhai_hvx_fold2_w(f2, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo)));
            f3 = erhai_hvx_fold2_w(f3, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo)));

            bo = (size_t)(b + 24u) << 5;
            vw = *(const HVX_Vector *)(qp + 3072u);
            t0 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo));
            t1 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo));
            t2 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo));
            t3 = Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo));

            bo = (size_t)(b + 28u) << 5;
            vw = *(const HVX_Vector *)(qp + 3584u);
            g0v = erhai_hvx_fold2_w(g0v, erhai_hvx_fold2_w(f0, erhai_hvx_fold2_w(t0, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[0] + bo)))));
            g1v = erhai_hvx_fold2_w(g1v, erhai_hvx_fold2_w(f1, erhai_hvx_fold2_w(t1, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[1] + bo)))));
            g2v = erhai_hvx_fold2_w(g2v, erhai_hvx_fold2_w(f2, erhai_hvx_fold2_w(t2, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[2] + bo)))));
            g3v = erhai_hvx_fold2_w(g3v, erhai_hvx_fold2_w(f3, erhai_hvx_fold2_w(t3, Q6_Vw_vrmpy_VbVb(vw, *(const HVX_Vector *)(j->x_qs[3] + bo)))));

            HVX_Vector d_lo, d_hi;
            erhai_hvx_fp16_to_f32_pair(*(const HVX_Vector *)(cp + doff), &d_lo, &d_hi);
            HVX_Vector dw = (rr & 1u) ? d_hi : d_lo;
            HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g0v), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[0] + b)));
            HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g1v), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[1] + b)));
            HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g2v), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[2] + b)));
            HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(g3v), erhai_hvx_vmpy_sf(dw, *(const HVX_Vector *)(j->x_scales[3] + b)));
            if (c == 0u) {
                vacc0 = p0; vacc1 = p1; vacc2 = p2; vacc3 = p3;
            } else {
                vacc0 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc0, p0);
                vacc1 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc1, p1);
                vacc2 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc2, p2);
                vacc3 = Q6_Vqf32_vadd_Vqf32Vqf32(vacc3, p3);
            }
        }
        float tmp[4];
        erhai_hvx_reduce4_qf32_store(vacc0, vacc1, vacc2, vacc3, tmp);
        uint32_t r = (g << 2) + rr;
        for (uint32_t t = 0; t < j->btok; ++t) {
            j->y[t][r] = tmp[t];
        }
    }
}

static __attribute__((noinline)) void erhai_gemm4_q8_v128_hvx(
    const erhai_gemm4_q_job_t *j, uint32_t tid, uint32_t g0, uint32_t g1, uint32_t n_chunks)
{
    const size_t chunk_bytes = 4352u;
    const size_t group_bytes = (size_t)n_chunks * chunk_bytes;

    /* Fast path: UserDMA Ping-Pong double-buffering into 8 MiB VTCM */
    uint32_t per_th_dma = (g_llm_ctx.udma_ok && g_llm_ctx.vtcm_dma_base)
                        ? ((g_llm_ctx.vtcm_dma_bytes >> 2) & ~127u) : 0u;
    uint32_t slot_cap = (per_th_dma >> 1) & ~127u;
    if (slot_cap > 512u * 1024u) slot_cap = 512u * 1024u;
    uint32_t tile_groups = (group_bytes > 0u && slot_cap >= group_bytes)
                         ? erhai_udiv32(slot_cap, (uint32_t)group_bytes) : 0u;
    if (tile_groups >= 1u && g0 < g1) {
        uint8_t *vbuf[2];
        vbuf[0] = g_llm_ctx.vtcm_dma_base + (size_t)tid * per_th_dma;
        vbuf[1] = vbuf[0] + slot_cap;
        hexagon_udma_descriptor_type0_t *desc[2] = {
            erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
            erhai_udma_desc_slot(&g_llm_ctx, tid, 1u)
        };
        uint32_t cur = 0u;
        uint32_t g_cur = g0;
        uint32_t ng_cur = (g1 - g_cur > tile_groups) ? tile_groups : (g1 - g_cur);
        erhai_udma_start_1d(desc[0], j->W + (size_t)g_cur * group_bytes, vbuf[0], (uint32_t)((size_t)ng_cur * group_bytes));

        while (g_cur < g1) {
            erhai_udma_wait();
            uint32_t g_next = g_cur + ng_cur;
            uint32_t ng_next = 0u;
            if (g_next < g1) {
                ng_next = (g1 - g_next > tile_groups) ? tile_groups : (g1 - g_next);
                erhai_udma_start_1d(desc[cur ^ 1u], j->W + (size_t)g_next * group_bytes, vbuf[cur ^ 1u], (uint32_t)((size_t)ng_next * group_bytes));
            }
            const uint8_t *vt = vbuf[cur];
            for (uint32_t gi = 0u; gi < ng_cur; ++gi) {
                erhai_gemm4_q8_v128_one_group(j, vt + (size_t)gi * group_bytes, g_cur + gi, n_chunks);
            }
            g_cur = g_next;
            ng_cur = ng_next;
            cur ^= 1u;
        }
        return;
    }

    if (g0 < g1) erhai_l2fetch_group(j->W + (size_t)g0 * group_bytes, group_bytes);
    if (g0 + 1u < g1) erhai_l2fetch_group(j->W + (size_t)(g0 + 1u) * group_bytes, group_bytes);

    for (uint32_t g = g0; g < g1; ++g) {
        const uint8_t *gp = j->W + (size_t)g * group_bytes;
        if (g + 2u < g1) {
            erhai_l2fetch_group(gp + (group_bytes << 1), group_bytes);
        }
        erhai_gemm4_q8_v128_one_group(j, gp, g, n_chunks);
    }
}
#endif

static void erhai_gemm4_q_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_gemm4_q_job_t *j = (erhai_gemm4_q_job_t *)vctx;
    uint32_t n_groups = j->N >> 2;
    uint32_t g_chunk = erhai_div_1to4(n_groups + nth - 1u, nth);
    uint32_t g0 = tid * g_chunk;
    uint32_t g1 = g0 + g_chunk;
    if (g0 >= n_groups) return;
    if (g1 > n_groups) g1 = n_groups;
    uint32_t n_chunks = (j->K >> 5) >> 5;

    if (j->quant_type == ERHAI_QUANT_Q4_0 || j->quant_type == ERHAI_QUANT_Q4_128) {
        uint32_t is_q4_128 = (j->quant_type == ERHAI_QUANT_Q4_128) ? 1u : 0u;
#ifdef __hexagon__
        erhai_gemm4_q4_v128_hvx(j, tid, g0, g1, n_chunks, is_q4_128);
#else
        const size_t chunk_bytes = is_q4_128 ? 2176u : 2304u;
        const size_t qs_off      = is_q4_128 ? 128u  : 256u;
        const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
        for (uint32_t g = g0; g < g1; ++g) {
            const uint8_t *gp = j->W + (size_t)g * group_bytes;
            for (uint32_t rr = 0; rr < 4u; ++rr) {
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t c = 0; c < n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp + (size_t)rr * (is_q4_128 ? 8u : 32u);
                    uint32_t b = c << 5;
                    for (uint32_t m = 0; m < 4u; ++m) {
                        const uint8_t *rq = cp + qs_off + (size_t)m * 512u + (size_t)rr * 128u;
                        for (uint32_t sub = 0; sub < 8u; ++sub) {
                            uint32_t bi = b + (m << 3) + sub;
                            const uint8_t *q = rq + ((size_t)sub << 4);
                            uint32_t di = (m << 3) + sub;
                            float dw = erhai_fp16_fast(dp[is_q4_128 ? (di >> 2) : di]);
                            for (uint32_t t = 0; t < j->btok; ++t) {
                                const int8_t *xq = j->x_qs[t] + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0; i < 16u; ++i) {
                                    uint8_t byte = q[i];
                                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                                }
                                sum[t] += (float)isum * (dw * j->x_scales[t][bi]);
                            }
                        }
                    }
                }
                uint32_t r = (g << 2) + rr;
                for (uint32_t t = 0; t < j->btok; ++t) j->y[t][r] = sum[t];
            }
        }
#endif
    } else {
#ifdef __hexagon__
        erhai_gemm4_q8_v128_hvx(j, tid, g0, g1, n_chunks);
#else
        const size_t chunk_bytes = 4352u;
        const size_t group_bytes = (size_t)n_chunks * chunk_bytes;
        for (uint32_t g = g0; g < g1; ++g) {
            const uint8_t *gp = j->W + (size_t)g * group_bytes;
            for (uint32_t rr = 0; rr < 4u; ++rr) {
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t c = 0; c < n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp + (size_t)rr * 32u;
                    uint32_t b = c << 5;
                    for (uint32_t m = 0; m < 8u; ++m) {
                        const int8_t *rq = (const int8_t *)(cp + 256u + (size_t)m * 512u + (size_t)rr * 128u);
                        for (uint32_t sub = 0; sub < 4u; ++sub) {
                            uint32_t bi = b + (m << 2) + sub;
                            const int8_t *wq = rq + ((size_t)sub << 5);
                            float dw = erhai_fp16_fast(dp[(m << 2) + sub]);
                            for (uint32_t t = 0; t < j->btok; ++t) {
                                const int8_t *xq = j->x_qs[t] + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0; i < 32u; ++i) isum += (int32_t)wq[i] * (int32_t)xq[i];
                                sum[t] += (float)isum * (dw * j->x_scales[t][bi]);
                            }
                        }
                    }
                }
                uint32_t r = (g << 2) + rr;
                for (uint32_t t = 0; t < j->btok; ++t) j->y[t][r] = sum[t];
            }
        }
#endif
    }
}

static void erhai_skel_gemm4_q(erhai_llm_ctx_t *c, const uint8_t *W,
                               float *const x_scales[4], int8_t *const x_qs[4],
                               int8_t *const x_q4_lo[4], int8_t *const x_q4_hi[4],
                               int32_t *const x_q4_neg8[4],
                               float *const y[4], uint32_t N, uint32_t K,
                               uint32_t quant_type, uint32_t btok,
                               uint32_t nthreads) {
    if (btok <= 1u) {
        erhai_skel_gemv_q(c, W, x_scales[0], x_qs[0], x_q4_lo[0], x_q4_hi[0],
                          x_q4_neg8[0], y[0], N, K, quant_type,
                          ERHAI_LAYOUT_V128_4ROW, nthreads);
        return;
    }
    erhai_gemm4_q_job_t job;
    job.W = W;
    for (uint32_t t = 0; t < 4u; ++t) {
        uint32_t s = (t < btok) ? t : 0u;
        job.x_scales[t]  = x_scales[s];
        job.x_qs[t]      = x_qs[s];
        job.x_q4_lo[t]   = x_q4_lo[s];
        job.x_q4_hi[t]   = x_q4_hi[s];
        job.x_q4_neg8[t] = x_q4_neg8[s];
        job.y[t]         = y[s];
    }
    job.N = N;
    job.K = K;
    job.quant_type = quant_type;
    job.btok = btok;
    erhai_pool_dispatch(c, erhai_gemm4_q_worker, &job, nthreads);
}

/* ---- N5-2b: Fused Multi-Matrix Decode GEMV Dispatch (eliminates per-op barriers) ---- */
typedef struct {
    erhai_gemv_q_job_t jobs[3];
    uint32_t           count;
} erhai_gemv_q_multi_job_t;

static void erhai_gemv_q_multi_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_gemv_q_multi_job_t *mj = (erhai_gemv_q_multi_job_t *)vctx;
    for (uint32_t i = 0u; i < mj->count; ++i) {
        erhai_gemv_q_worker(&mj->jobs[i], tid, nth);
    }
}

static void erhai_skel_gemv_q_pair(
    erhai_llm_ctx_t *c,
    const uint8_t *W0, float *y0, uint32_t N0,
    const uint8_t *W1, float *y1, uint32_t N1,
    const float *x_scales, const int8_t *x_qs,
    const int8_t *x_q4_lo, const int8_t *x_q4_hi, const int32_t *x_q4_neg8,
    uint32_t K, uint32_t quant_type, uint32_t weight_layout, uint32_t nthreads)
{
    erhai_gemv_q_multi_job_t mj;
    mj.count = 2u;
    mj.jobs[0].W = W0; mj.jobs[0].x_scales = x_scales; mj.jobs[0].x_qs = x_qs;
    mj.jobs[0].x_q4_lo = x_q4_lo; mj.jobs[0].x_q4_hi = x_q4_hi; mj.jobs[0].x_q4_neg8 = x_q4_neg8;
    mj.jobs[0].y = y0; mj.jobs[0].N = N0; mj.jobs[0].K = K;
    mj.jobs[0].quant_type = quant_type; mj.jobs[0].weight_layout = weight_layout;

    mj.jobs[1] = mj.jobs[0];
    mj.jobs[1].W = W1; mj.jobs[1].y = y1; mj.jobs[1].N = N1;
    erhai_pool_dispatch(c, erhai_gemv_q_multi_worker, &mj, nthreads);
}

static void erhai_skel_gemv_q_qkv(
    erhai_llm_ctx_t *c,
    const uint8_t *Wq, float *q, uint32_t Nq,
    const uint8_t *Wk, float *k, uint32_t Nk,
    const uint8_t *Wv, float *v, uint32_t Nv,
    const float *x_scales, const int8_t *x_qs,
    const int8_t *x_q4_lo, const int8_t *x_q4_hi, const int32_t *x_q4_neg8,
    uint32_t K, uint32_t quant_type, uint32_t weight_layout, uint32_t nthreads)
{
    erhai_gemv_q_multi_job_t mj;
    mj.count = 3u;
    mj.jobs[0].W = Wq; mj.jobs[0].x_scales = x_scales; mj.jobs[0].x_qs = x_qs;
    mj.jobs[0].x_q4_lo = x_q4_lo; mj.jobs[0].x_q4_hi = x_q4_hi; mj.jobs[0].x_q4_neg8 = x_q4_neg8;
    mj.jobs[0].y = q; mj.jobs[0].N = Nq; mj.jobs[0].K = K;
    mj.jobs[0].quant_type = quant_type; mj.jobs[0].weight_layout = weight_layout;

    mj.jobs[1] = mj.jobs[0];
    mj.jobs[1].W = Wk; mj.jobs[1].y = k; mj.jobs[1].N = Nk;

    mj.jobs[2] = mj.jobs[0];
    mj.jobs[2].W = Wv; mj.jobs[2].y = v; mj.jobs[2].N = Nv;
    erhai_pool_dispatch(c, erhai_gemv_q_multi_worker, &mj, nthreads);
}

/* ---- N5-2b: Hexagon v79 HMX FP16 32/64-Token Batched Prefill GEMM Engine ---- */
#ifdef __hexagon__
/* Tight inline-asm K-tile accumulation: C = sum_{kt=0..k_tiles-1} A[kt] * B[kt] */
static __attribute__((noinline)) void erhai_hmx_hw_k_accum_hf(
    const void *a_tiles, const void *b_tiles, void *c_tile, uint32_t k_tiles)
{
    register uint32_t r0 __asm__("r0") = (uint32_t)(uintptr_t)a_tiles;
    register uint32_t r2 __asm__("r2") = (uint32_t)(uintptr_t)b_tiles;
    register uint32_t r4 __asm__("r4") = (uint32_t)(uintptr_t)c_tile;
    register uint32_t r5 __asm__("r5") = k_tiles;
    register uint32_t r1 __asm__("r1") = ERHAI_HMX_TILE_RANGE;
    register uint32_t r3 __asm__("r3") = ERHAI_HMX_TILE_RANGE;
    __asm__ volatile(
        ".word 0xA6E0C013\n"          /* mxclracc.hf */
        "1:\n"
        ".word 0x920041E2\n"          /* { activation.hf = mxmem(r0, r1):deep */
        ".word 0x9202E3EF\n"          /*   weight.hf     = mxmem(r2, r3) }    */
        "r0 = add(r0, #2048)\n"
        "r2 = add(r2, #2048)\n"
        "r5 = add(r5, #-1)\n"
        "p0 = cmp.gtu(r5, #0)\n"
        "if (p0) jump 1b\n"
        "r0 = #2\n"                   /* ERHAI_HMX_CVT_LINEAR_CLEAR */
        ".word 0xA6E0DA10\n"          /* cvt.hf = acc(r0) */
        "r0 = r4\n"
        ".word 0xA6E0C118\n"          /* mxmem(r0, r1) = cvt */
        : "+r"(r0), "+r"(r2), "+r"(r5)
        : "r"(r1), "r"(r3), "r"(r4)
        : "p0", "memory");
}

/* Sustained MAC loop for Turbo peak TFLOPS probe (zero call overhead) */
static __attribute__((noinline)) void erhai_hmx_hw_macloop_hf(
    const void *a_tile, const void *b_tile, uint32_t iters)
{
    register uint32_t r0 __asm__("r0") = (uint32_t)(uintptr_t)a_tile;
    register uint32_t r2 __asm__("r2") = (uint32_t)(uintptr_t)b_tile;
    register uint32_t r4 __asm__("r4") = iters;
    register uint32_t r1 __asm__("r1") = ERHAI_HMX_TILE_RANGE;
    register uint32_t r3 __asm__("r3") = ERHAI_HMX_TILE_RANGE;
    __asm__ volatile(
        ".word 0xA6E0C013\n"          /* mxclracc.hf */
        "1:\n"
        ".word 0x920041E2\n"          /* { activation.hf = mxmem(r0, r1):deep */
        ".word 0x9202E3EF\n"          /*   weight.hf     = mxmem(r2, r3) }    */
        "r4 = add(r4, #-1)\n"
        "p0 = cmp.gtu(r4, #0)\n"
        "if (p0) jump 1b\n"
        : "+r"(r4)
        : "r"(r0), "r"(r1), "r"(r2), "r"(r3)
        : "p0", "memory");
}
#endif

static inline uintptr_t align2048(uintptr_t p) {
    return (p + 2047u) & ~(uintptr_t)2047u;
}
static inline uintptr_t align128_hmx(uintptr_t p) {
    return (p + 127u) & ~(uintptr_t)127u;
}

/* Hexagon v79 VTCM Coherence Guard:
 * Scalar loads/stores and HVX/HMX vector accesses to VTCM are NOT hardware-coherent.
 * Stage all scalar Croton tile packing/unpacking and bias setup in 128B-aligned DDR/BSS
 * buffers, then transfer strictly via 128B HVX vector loads/stores. */
static uint32_t g_hmx_a_stage[ERHAI_LLM_MAX_THREADS][512] __attribute__((aligned(128)));
static uint32_t g_hmx_b_stage[ERHAI_LLM_MAX_THREADS][512] __attribute__((aligned(128)));
static uint32_t g_hmx_c_stage[ERHAI_LLM_MAX_THREADS][512] __attribute__((aligned(128)));
static uint32_t g_hmx_bias_stage[64]                      __attribute__((aligned(128)));

static inline void erhai_vtcm_store_2048(void *vtcm_dst, const void *ddr_src) {
#ifdef __hexagon__
    HVX_Vector *d = (HVX_Vector *)vtcm_dst;
    const HVX_Vector *s = (const HVX_Vector *)ddr_src;
    for (uint32_t i = 0u; i < 16u; ++i) d[i] = s[i];
#else
    memcpy(vtcm_dst, ddr_src, 2048u);
#endif
}

static inline void erhai_vtcm_load_2048(void *ddr_dst, const void *vtcm_src) {
#ifdef __hexagon__
    HVX_Vector *d = (HVX_Vector *)ddr_dst;
    const HVX_Vector *s = (const HVX_Vector *)vtcm_src;
    for (uint32_t i = 0u; i < 16u; ++i) d[i] = s[i];
#else
    memcpy(ddr_dst, vtcm_src, 2048u);
#endif
}

static inline void erhai_vtcm_store_256(void *vtcm_dst, const void *ddr_src) {
#ifdef __hexagon__
    HVX_Vector *d = (HVX_Vector *)vtcm_dst;
    const HVX_Vector *s = (const HVX_Vector *)ddr_src;
    d[0] = s[0];
    d[1] = s[1];
#else
    memcpy(vtcm_dst, ddr_src, 256u);
#endif
}

/* Zero-Transpose HMX Prefill Engine: computes C[N_tile, B_tile] = W[N_tile, K] * X^T[K, B_tile] */
typedef struct {
    float *const *x_rows;
    uint8_t      *b_croton; /* n_b * k_tiles * 2048 B: X^T[K, B] */
    uint32_t      btok;
    uint32_t      n_b;
    uint32_t      k_tiles;
} erhai_hmx_pack_xt_job_t;

static void erhai_hmx_pack_xt_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_hmx_pack_xt_job_t *j = (erhai_hmx_pack_xt_job_t *)vctx;
    uint32_t total_kt = j->n_b * j->k_tiles;
    uint32_t chunk = erhai_div_1to6(total_kt + nth - 1u, nth);
    uint32_t idx0 = tid * chunk;
    uint32_t idx1 = idx0 + chunk;
    if (idx0 >= total_kt) return;
    if (idx1 > total_kt) idx1 = total_kt;

    uint32_t *dst32 = g_hmx_b_stage[tid];
    for (uint32_t idx = idx0; idx < idx1; ++idx) {
        uint32_t bi = 0u;
        uint32_t kt = idx;
        while (kt >= j->k_tiles) { kt -= j->k_tiles; bi++; }
        uint32_t k0 = kt << 5;
        uint32_t t_base = bi << 5;
        uint32_t cols = (j->btok > t_base) ? (j->btok - t_base) : 0u;
        if (cols > 32u) cols = 32u;
#ifdef __hexagon__
        {
            /* Pure-HVX FP32->FP16 + in-place 32x16 -> 16x32 uint32 butterfly (2 KiB stack) */
            HVX_Vector v[16];
            HVX_Vector vzero = Q6_V_vzero();
            for (uint32_t col = 0u; col < 16u; ++col) {
                HVX_Vector h_lo = (col < cols)
                    ? erhai_hvx_f32_to_u16w(*(const erhai_hvx_u_t *)(j->x_rows[t_base + col] + k0))
                    : vzero;
                HVX_Vector h_hi = (col + 16u < cols)
                    ? erhai_hvx_f32_to_u16w(*(const erhai_hvx_u_t *)(j->x_rows[t_base + col + 16u] + k0))
                    : vzero;
                v[col] = Q6_Vh_vpacke_VwVw(h_hi, h_lo);
            }
            for (uint32_t k = 0u; k < 8u; ++k) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(v[2u * k + 1u], v[2u * k], -4);
                v[2u * k]      = Q6_V_lo_W(p);
                v[2u * k + 1u] = Q6_V_hi_W(p);
            }
            for (uint32_t g = 0u; g < 4u; ++g) {
                for (uint32_t s = 0u; s < 2u; ++s) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(v[4u * g + 2u + s], v[4u * g + s], -8);
                    v[4u * g + s]      = Q6_V_lo_W(p);
                    v[4u * g + 2u + s] = Q6_V_hi_W(p);
                }
            }
            for (uint32_t g = 0u; g < 2u; ++g) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(v[8u * g + 4u + k], v[8u * g + k], -16);
                    v[8u * g + k]      = Q6_V_lo_W(p);
                    v[8u * g + 4u + k] = Q6_V_hi_W(p);
                }
            }
            for (uint32_t k = 0u; k < 8u; ++k) {
                HVX_VectorPair p = Q6_W_vshuff_VVR(v[8u + k], v[k], -32);
                v[k]      = Q6_V_lo_W(p);
                v[8u + k] = Q6_V_hi_W(p);
            }
            HVX_Vector *vt = (HVX_Vector *)(j->b_croton + (size_t)idx * 2048u);
            for (uint32_t hi4 = 0u; hi4 < 2u; ++hi4) {
                for (uint32_t k2 = 0u; k2 < 4u; ++k2) {
                    uint32_t di = (hi4 << 3) | (k2 << 1);
                    HVX_VectorPair p = Q6_W_vshuff_VVR(v[di + 1u], v[di], -64);
                    uint32_t j2 = k2 & 1u;
                    uint32_t j3 = (k2 >> 1) & 1u;
                    uint32_t p_even = (j2 << 3) | (j3 << 2) | (hi4 << 1);
                    vt[p_even]      = Q6_V_lo_W(p);
                    vt[p_even + 1u] = Q6_V_hi_W(p);
                }
            }
            continue;
        }
#endif
        for (uint32_t col = 0u; col < cols; ++col) {
            const float *xr = j->x_rows[t_base + col] + k0;
            uint32_t *d = dst32 + col;
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t h0 = (uint32_t)erhai_fp32_to_fp16(xr[2u * p]);
                uint32_t h1 = (uint32_t)erhai_fp32_to_fp16(xr[2u * p + 1u]);
                d[p * 32u] = h0 | (h1 << 16);
            }
        }
        for (uint32_t col = cols; col < 32u; ++col) {
            uint32_t *d = dst32 + col;
            for (uint32_t p = 0u; p < 16u; ++p) d[p * 32u] = 0u;
        }
        erhai_vtcm_store_2048(j->b_croton + (size_t)idx * 2048u, dst32);
    }
}

#ifdef __hexagon__
/* Pure-HVX scale expansion (0 scalar stores, 0 store-forwarding stalls!) */
static inline void erhai_hvx_expand_q4_0_scales(
    const uint16_t *dp, uint32_t pair,
    HVX_Vector vs0_out[4], HVX_Vector vs1_out[4])
{
    /* dp has 4 rows x 32 fp16 = 256 B (128B aligned); pair 0 = r0,r1; pair 1 = r2,r3 */
    HVX_Vector vd = *(const HVX_Vector *)(dp + ((pair == 0u) ? 0u : 64u));
    HVX_VectorPair d2 = Q6_W_vshuff_VVR(vd, vd, -2);
    HVX_Vector r0_x2 = Q6_V_lo_W(d2);
    HVX_Vector r1_x2 = Q6_V_hi_W(d2);

    HVX_VectorPair r0_x4 = Q6_W_vshuff_VVR(r0_x2, r0_x2, -4);
    HVX_VectorPair r0_01 = Q6_W_vshuff_VVR(Q6_V_lo_W(r0_x4), Q6_V_lo_W(r0_x4), -8);
    HVX_VectorPair r0_23 = Q6_W_vshuff_VVR(Q6_V_hi_W(r0_x4), Q6_V_hi_W(r0_x4), -8);
    vs0_out[0] = Q6_V_lo_W(r0_01);
    vs0_out[1] = Q6_V_hi_W(r0_01);
    vs0_out[2] = Q6_V_lo_W(r0_23);
    vs0_out[3] = Q6_V_hi_W(r0_23);

    HVX_VectorPair r1_x4 = Q6_W_vshuff_VVR(r1_x2, r1_x2, -4);
    HVX_VectorPair r1_01 = Q6_W_vshuff_VVR(Q6_V_lo_W(r1_x4), Q6_V_lo_W(r1_x4), -8);
    HVX_VectorPair r1_23 = Q6_W_vshuff_VVR(Q6_V_hi_W(r1_x4), Q6_V_hi_W(r1_x4), -8);
    vs1_out[0] = Q6_V_lo_W(r1_01);
    vs1_out[1] = Q6_V_hi_W(r1_01);
    vs1_out[2] = Q6_V_lo_W(r1_23);
    vs1_out[3] = Q6_V_hi_W(r1_23);
}

static inline void erhai_hvx_expand_q4_128_scales(
    const uint16_t *dp, uint32_t pair,
    HVX_Vector vs0_out[4], HVX_Vector vs1_out[4])
{
    /* dp has 4 rows x 8 fp16 = 64 B in low half of 128B-aligned vector */
    HVX_Vector vd = *(const HVX_Vector *)dp;
    HVX_VectorPair d2 = Q6_W_vshuff_VVR(vd, vd, -2);
    HVX_VectorPair d4 = Q6_W_vshuff_VVR(Q6_V_lo_W(d2), Q6_V_lo_W(d2), -4);
    HVX_Vector vp = (pair == 0u) ? Q6_V_lo_W(d4) : Q6_V_hi_W(d4);
    HVX_VectorPair p8 = Q6_W_vshuff_VVR(vp, vp, -8);

    HVX_Vector r0_8 = Q6_V_lo_W(p8);
    HVX_VectorPair r0_16 = Q6_W_vshuff_VVR(r0_8, r0_8, -16);
    HVX_VectorPair r0_01 = Q6_W_vshuff_VVR(Q6_V_lo_W(r0_16), Q6_V_lo_W(r0_16), -32);
    HVX_VectorPair r0_23 = Q6_W_vshuff_VVR(Q6_V_hi_W(r0_16), Q6_V_hi_W(r0_16), -32);
    vs0_out[0] = Q6_V_lo_W(r0_01);
    vs0_out[1] = Q6_V_hi_W(r0_01);
    vs0_out[2] = Q6_V_lo_W(r0_23);
    vs0_out[3] = Q6_V_hi_W(r0_23);

    HVX_Vector r1_8 = Q6_V_hi_W(p8);
    HVX_VectorPair r1_16 = Q6_W_vshuff_VVR(r1_8, r1_8, -16);
    HVX_VectorPair r1_01 = Q6_W_vshuff_VVR(Q6_V_lo_W(r1_16), Q6_V_lo_W(r1_16), -32);
    HVX_VectorPair r1_23 = Q6_W_vshuff_VVR(Q6_V_hi_W(r1_16), Q6_V_hi_W(r1_16), -32);
    vs1_out[0] = Q6_V_lo_W(r1_01);
    vs1_out[1] = Q6_V_hi_W(r1_01);
    vs1_out[2] = Q6_V_lo_W(r1_23);
    vs1_out[3] = Q6_V_hi_W(r1_23);
}

static inline void erhai_hvx_expand_q8_scales(
    const uint16_t *dp, uint32_t pair,
    HVX_Vector vs0_out[8], HVX_Vector vs1_out[8])
{
    HVX_Vector vd = *(const HVX_Vector *)(dp + ((pair == 0u) ? 0u : 64u));
    HVX_VectorPair d2 = Q6_W_vshuff_VVR(vd, vd, -2);
    HVX_Vector r0_x2 = Q6_V_lo_W(d2);
    HVX_Vector r1_x2 = Q6_V_hi_W(d2);

    HVX_VectorPair r0_x4 = Q6_W_vshuff_VVR(r0_x2, r0_x2, -4);
    HVX_VectorPair r0_01 = Q6_W_vshuff_VVR(Q6_V_lo_W(r0_x4), Q6_V_lo_W(r0_x4), -8);
    HVX_VectorPair r0_23 = Q6_W_vshuff_VVR(Q6_V_hi_W(r0_x4), Q6_V_hi_W(r0_x4), -8);
    HVX_VectorPair a0 = Q6_W_vshuff_VVR(Q6_V_lo_W(r0_01), Q6_V_lo_W(r0_01), -16);
    HVX_VectorPair a1 = Q6_W_vshuff_VVR(Q6_V_hi_W(r0_01), Q6_V_hi_W(r0_01), -16);
    HVX_VectorPair a2 = Q6_W_vshuff_VVR(Q6_V_lo_W(r0_23), Q6_V_lo_W(r0_23), -16);
    HVX_VectorPair a3 = Q6_W_vshuff_VVR(Q6_V_hi_W(r0_23), Q6_V_hi_W(r0_23), -16);
    vs0_out[0] = Q6_V_lo_W(a0); vs0_out[1] = Q6_V_hi_W(a0);
    vs0_out[2] = Q6_V_lo_W(a1); vs0_out[3] = Q6_V_hi_W(a1);
    vs0_out[4] = Q6_V_lo_W(a2); vs0_out[5] = Q6_V_hi_W(a2);
    vs0_out[6] = Q6_V_lo_W(a3); vs0_out[7] = Q6_V_hi_W(a3);

    HVX_VectorPair r1_x4 = Q6_W_vshuff_VVR(r1_x2, r1_x2, -4);
    HVX_VectorPair r1_01 = Q6_W_vshuff_VVR(Q6_V_lo_W(r1_x4), Q6_V_lo_W(r1_x4), -8);
    HVX_VectorPair r1_23 = Q6_W_vshuff_VVR(Q6_V_hi_W(r1_x4), Q6_V_hi_W(r1_x4), -8);
    HVX_VectorPair b0 = Q6_W_vshuff_VVR(Q6_V_lo_W(r1_01), Q6_V_lo_W(r1_01), -16);
    HVX_VectorPair b1 = Q6_W_vshuff_VVR(Q6_V_hi_W(r1_01), Q6_V_hi_W(r1_01), -16);
    HVX_VectorPair b2 = Q6_W_vshuff_VVR(Q6_V_lo_W(r1_23), Q6_V_lo_W(r1_23), -16);
    HVX_VectorPair b3 = Q6_W_vshuff_VVR(Q6_V_hi_W(r1_23), Q6_V_hi_W(r1_23), -16);
    vs1_out[0] = Q6_V_lo_W(b0); vs1_out[1] = Q6_V_hi_W(b0);
    vs1_out[2] = Q6_V_lo_W(b1); vs1_out[3] = Q6_V_hi_W(b1);
    vs1_out[4] = Q6_V_lo_W(b2); vs1_out[5] = Q6_V_hi_W(b2);
    vs1_out[6] = Q6_V_lo_W(b3); vs1_out[7] = Q6_V_hi_W(b3);
}
#endif

typedef struct {
    const uint8_t *W;
    uint8_t       *a_croton_base; /* active * k_tiles * 2048 B */
    uint8_t       *udma_slab[ERHAI_LLM_MAX_THREADS * 2u];
    uint32_t       udma_slab_bytes;
    uint32_t       n_tile_base;
    uint32_t       active;
    uint32_t       N;
    uint32_t       K;
    uint32_t       n_chunks; /* K / 1024 (V128_4ROW) */
    uint32_t       k_tiles;  /* K / 32 */
    uint32_t       quant_type;
    uint32_t       weight_layout;
    uint32_t       use_udma;
} erhai_hmx_deq_w_job_t;

static void erhai_hmx_dequant_w_planar_tile(
    const uint8_t *W, uint8_t *a_out, uint32_t *stage32,
    uint32_t n0, uint32_t N, uint32_t k_tiles, uint32_t quant_type)
{
    uint32_t rows = (N > n0) ? (N - n0) : 0u;
    if (rows > 32u) rows = 32u;
    if (quant_type == ERHAI_QUANT_Q4_0) {
        size_t qs_bytes = (size_t)k_tiles * 16u;
        size_t row_bytes = qs_bytes + (size_t)k_tiles * sizeof(uint16_t);
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t r0 = p << 1;
                uint32_t r1 = r0 + 1u;
                uint32_t *dst32 = stage32 + (size_t)p * 32u;
                if (r0 >= rows) {
                    memset(dst32, 0, 128u);
                    continue;
                }
                const uint8_t *row0 = W + (size_t)(n0 + r0) * row_bytes;
                const uint8_t *q0 = row0 + (size_t)kt * 16u;
                const uint8_t *d0p = row0 + qs_bytes + (size_t)kt * 2u;
                uint16_t d0_u16 = (uint16_t)((uint16_t)d0p[0] | ((uint16_t)d0p[1] << 8));
                float d0 = erhai_fp16_fast(d0_u16);
                if (r1 < rows) {
                    const uint8_t *row1 = W + (size_t)(n0 + r1) * row_bytes;
                    const uint8_t *q1 = row1 + (size_t)kt * 16u;
                    const uint8_t *d1p = row1 + qs_bytes + (size_t)kt * 2u;
                    uint16_t d1_u16 = (uint16_t)((uint16_t)d1p[0] | ((uint16_t)d1p[1] << 8));
                    float d1 = erhai_fp16_fast(d1_u16);
                    for (uint32_t kk = 0u; kk < 16u; ++kk) {
                        uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] & 0x0Fu) - 8) * d0);
                        uint32_t h1 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q1[kk] & 0x0Fu) - 8) * d1);
                        dst32[kk] = h0 | (h1 << 16);
                        uint32_t h2 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] >> 4) - 8) * d0);
                        uint32_t h3 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q1[kk] >> 4) - 8) * d1);
                        dst32[kk + 16u] = h2 | (h3 << 16);
                    }
                } else {
                    for (uint32_t kk = 0u; kk < 16u; ++kk) {
                        uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] & 0x0Fu) - 8) * d0);
                        dst32[kk] = h0;
                        uint32_t h2 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] >> 4) - 8) * d0);
                        dst32[kk + 16u] = h2;
                    }
                }
            }
            erhai_vtcm_store_2048(a_out + (size_t)kt * 2048u, stage32);
        }
    } else {
        /* ERHAI_QUANT_Q8_0 planar: per-row contiguous int8 qs[K] + fp16 d[K/32] */
        size_t qs_bytes = (size_t)k_tiles * 32u;
        size_t row_bytes = qs_bytes + (size_t)k_tiles * sizeof(uint16_t);
        for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
            for (uint32_t p = 0u; p < 16u; ++p) {
                uint32_t r0 = p << 1;
                uint32_t r1 = r0 + 1u;
                uint32_t *dst32 = stage32 + (size_t)p * 32u;
                if (r0 >= rows) {
                    memset(dst32, 0, 128u);
                    continue;
                }
                const uint8_t *row0 = W + (size_t)(n0 + r0) * row_bytes;
                const int8_t *w0 = (const int8_t *)(row0 + (size_t)kt * 32u);
                const uint8_t *d0p = row0 + qs_bytes + (size_t)kt * 2u;
                uint16_t d0_u16 = (uint16_t)((uint16_t)d0p[0] | ((uint16_t)d0p[1] << 8));
                float d0 = erhai_fp16_fast(d0_u16);
                if (r1 < rows) {
                    const uint8_t *row1 = W + (size_t)(n0 + r1) * row_bytes;
                    const int8_t *w1 = (const int8_t *)(row1 + (size_t)kt * 32u);
                    const uint8_t *d1p = row1 + qs_bytes + (size_t)kt * 2u;
                    uint16_t d1_u16 = (uint16_t)((uint16_t)d1p[0] | ((uint16_t)d1p[1] << 8));
                    float d1 = erhai_fp16_fast(d1_u16);
                    for (uint32_t kk = 0u; kk < 32u; ++kk) {
                        uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)w0[kk] * d0);
                        uint32_t h1 = (uint32_t)erhai_fp32_to_fp16((float)w1[kk] * d1);
                        dst32[kk] = h0 | (h1 << 16);
                    }
                } else {
                    for (uint32_t kk = 0u; kk < 32u; ++kk) {
                        uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)w0[kk] * d0);
                        dst32[kk] = h0;
                    }
                }
            }
            erhai_vtcm_store_2048(a_out + (size_t)kt * 2048u, stage32);
        }
    }
}

static void erhai_hmx_dequant_w_v128_tail_tile(
    const uint8_t *w_src, uint8_t *a_out, uint32_t *stage32,
    uint32_t valid_groups, uint32_t n_chunks, uint32_t k_tiles,
    size_t chunk_bytes, size_t group_bytes, uint32_t quant_type)
{
    uint32_t is_128 = (quant_type == ERHAI_QUANT_Q4_128);
    size_t q_off = is_128 ? 128u : 256u;
    for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
        memset(stage32, 0, 2048u);
        uint32_t c = kt >> 5;
        uint32_t rem = kt & 31u;
        for (uint32_t gi = 0u; gi < valid_groups; ++gi) {
            const uint8_t *cp = w_src + (size_t)gi * group_bytes + (size_t)c * chunk_bytes;
            const uint16_t *dp = (const uint16_t *)cp;
            if (quant_type == ERHAI_QUANT_Q4_0 || quant_type == ERHAI_QUANT_Q4_128) {
                uint32_t m = rem >> 3;
                uint32_t sub = rem & 7u;
                const uint8_t *qp = cp + q_off + (size_t)m * 512u;
                for (uint32_t pair = 0u; pair < 2u; ++pair) {
                    uint32_t r0 = pair << 1;
                    uint32_t r1 = r0 + 1u;
                    uint32_t p  = (gi << 1) + pair;
                    float d0 = is_128 ? erhai_fp16_fast(dp[r0 * 8u + (rem >> 2)])
                                      : erhai_fp16_fast(dp[r0 * 32u + rem]);
                    float d1 = is_128 ? erhai_fp16_fast(dp[r1 * 8u + (rem >> 2)])
                                      : erhai_fp16_fast(dp[r1 * 32u + rem]);
                    const uint8_t *q0 = qp + (size_t)r0 * 128u + ((size_t)sub << 4);
                    const uint8_t *q1 = qp + (size_t)r1 * 128u + ((size_t)sub << 4);
                    uint32_t *dst32 = stage32 + (size_t)p * 32u;
                    for (uint32_t kk = 0u; kk < 16u; ++kk) {
                        uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] & 0x0Fu) - 8) * d0);
                        uint32_t h1 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q1[kk] & 0x0Fu) - 8) * d1);
                        dst32[kk] = h0 | (h1 << 16);
                        uint32_t h2 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] >> 4) - 8) * d0);
                        uint32_t h3 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q1[kk] >> 4) - 8) * d1);
                        dst32[kk + 16u] = h2 | (h3 << 16);
                    }
                }
            } else if (quant_type == ERHAI_QUANT_Q8_0) {
                uint32_t m = rem >> 2;
                uint32_t sub = rem & 3u;
                const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                for (uint32_t pair = 0u; pair < 2u; ++pair) {
                    uint32_t r0 = pair << 1;
                    uint32_t r1 = r0 + 1u;
                    uint32_t p  = (gi << 1) + pair;
                    float d0 = erhai_fp16_fast(dp[r0 * 32u + rem]);
                    float d1 = erhai_fp16_fast(dp[r1 * 32u + rem]);
                    const int8_t *w0 = (const int8_t *)(qp + (size_t)r0 * 128u + ((size_t)sub << 5));
                    const int8_t *w1 = (const int8_t *)(qp + (size_t)r1 * 128u + ((size_t)sub << 5));
                    uint32_t *dst32 = stage32 + (size_t)p * 32u;
                    for (uint32_t kk = 0u; kk < 32u; ++kk) {
                        uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)w0[kk] * d0);
                        uint32_t h1 = (uint32_t)erhai_fp32_to_fp16((float)w1[kk] * d1);
                        dst32[kk] = h0 | (h1 << 16);
                    }
                }
            }
        }
        erhai_vtcm_store_2048(a_out + (size_t)kt * 2048u, stage32);
    }
    (void)n_chunks;
}

#ifdef __hexagon__
static inline void erhai_hvx_lut_store_croton4(
    HVX_Vector idx0, HVX_Vector idx1,
    HVX_Vector vl0, HVX_Vector vl1,
    uint8_t *dst_p)
{
    HVX_VectorPair w0 = Q6_Wh_vlut16_VbVhR(idx0, vl0, 0);
    HVX_VectorPair w1 = Q6_Wh_vlut16_VbVhR(idx1, vl1, 0);
    HVX_VectorPair p0 = Q6_W_vshuff_VVR(Q6_V_hi_W(w0), Q6_V_lo_W(w0), -2);
    HVX_VectorPair p1 = Q6_W_vshuff_VVR(Q6_V_hi_W(w1), Q6_V_lo_W(w1), -2);
    HVX_VectorPair s01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -2);
    HVX_VectorPair s23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -2);
    *(HVX_Vector *)(dst_p + 0u * 2048u) = Q6_V_lo_W(s01);
    *(HVX_Vector *)(dst_p + 1u * 2048u) = Q6_V_hi_W(s01);
    *(HVX_Vector *)(dst_p + 2u * 2048u) = Q6_V_lo_W(s23);
    *(HVX_Vector *)(dst_p + 3u * 2048u) = Q6_V_hi_W(s23);
}
#endif

static __attribute__((noinline)) void erhai_hmx_dequant_w_worker(
    void *vctx, uint32_t tid, uint32_t nth)
{
    erhai_hmx_deq_w_job_t *j = (erhai_hmx_deq_w_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->active + nth - 1u, nth);
    uint32_t ti0 = tid * chunk;
    uint32_t ti1 = ti0 + chunk;
    if (ti0 >= j->active) return;
    if (ti1 > j->active) ti1 = j->active;

    size_t a_one_bytes = (size_t)j->k_tiles * 2048u;

    if (j->weight_layout == ERHAI_LAYOUT_PLANAR) {
        for (uint32_t ti = ti0; ti < ti1; ++ti) {
            uint32_t n0 = (j->n_tile_base + ti) << 5;
            uint8_t *a_out = j->a_croton_base + (size_t)ti * a_one_bytes;
            erhai_hmx_dequant_w_planar_tile(j->W, a_out, g_hmx_a_stage[tid],
                                            n0, j->N, j->k_tiles, j->quant_type);
        }
        return;
    }

    size_t chunk_bytes = (j->quant_type == ERHAI_QUANT_Q4_0)   ? 2304u
                       : (j->quant_type == ERHAI_QUANT_Q4_128) ? 2176u
                       : (j->quant_type == ERHAI_QUANT_LUT2)   ? 1152u
                       : (j->quant_type == ERHAI_QUANT_LUT4)   ? 2560u : 4352u;
    uint32_t tail_sub = (j->K & 1023u) >> 8;
    uint32_t total_c = j->n_chunks + (tail_sub ? 1u : 0u);
    size_t group_bytes = erhai_llm_v128_group_bytes(j->K, j->quant_type);
    size_t slab_bytes = 8u * group_bytes;

#ifdef __hexagon__
    uint32_t ping_pong = (j->use_udma && j->udma_slab[tid * 2u] && j->udma_slab[tid * 2u + 1u] &&
                          slab_bytes <= j->udma_slab_bytes) ? 1u : 0u;
    uint32_t cur_slot = 0u;
    uint32_t dma_pending = 0u;
    if (ping_pong && (((j->n_tile_base + ti0) << 5) + 32u <= j->N)) {
        uint32_t n_tile0 = j->n_tile_base + ti0;
        const uint8_t *w0 = j->W + (size_t)(n_tile0 << 3) * group_bytes;
        erhai_udma_start_1d(erhai_udma_desc_slot(&g_llm_ctx, tid, 0u),
                            w0, j->udma_slab[tid * 2u], (uint32_t)slab_bytes);
        dma_pending = 1u;
    }
#endif

    for (uint32_t ti = ti0; ti < ti1; ++ti) {
        uint32_t n_tile = j->n_tile_base + ti;
        uint32_t n0 = n_tile << 5;
        uint32_t g0 = n_tile << 3;
        const uint8_t *w_src = j->W + (size_t)g0 * group_bytes;
        uint8_t *a_out = j->a_croton_base + (size_t)ti * a_one_bytes;

        if (n0 + 32u > j->N) {
#ifdef __hexagon__
            if (dma_pending) {
                erhai_udma_wait();
                dma_pending = 0u;
            }
#endif
            uint32_t valid_groups = (j->N > n0) ? ((j->N - n0) >> 2) : 0u;
            erhai_hmx_dequant_w_v128_tail_tile(w_src, a_out, g_hmx_a_stage[tid],
                                               valid_groups, j->n_chunks, j->k_tiles,
                                               chunk_bytes, group_bytes, j->quant_type);
            continue;
        }

#ifdef __hexagon__
        if (ping_pong && dma_pending) {
            erhai_udma_wait();
            dma_pending = 0u;
            w_src = j->udma_slab[tid * 2u + cur_slot];
            uint32_t next_slot = cur_slot ^ 1u;
            if (ti + 1u < ti1 && (((j->n_tile_base + ti + 1u) << 5) + 32u <= j->N)) {
                uint32_t n_tile_nx = j->n_tile_base + ti + 1u;
                const uint8_t *w_nx = j->W + (size_t)(n_tile_nx << 3) * group_bytes;
                erhai_udma_start_1d(erhai_udma_desc_slot(&g_llm_ctx, tid, next_slot),
                                    w_nx, j->udma_slab[tid * 2u + next_slot], (uint32_t)slab_bytes);
                dma_pending = 1u;
            }
            cur_slot = next_slot;
        }

        if (j->quant_type == ERHAI_QUANT_LUT2) {
            HVX_Vector v_mask2 = Q6_V_vsplat_R(0x03030303);
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < j->n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    HVX_Vector v_lut = *(const HVX_Vector *)cp;
                    HVX_Vector v_dup = Q6_V_lo_W(Q6_W_vshuff_VVR(v_lut, v_lut, -2));
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint8_t *ip = cp + 128u + (size_t)sub * 512u;
                        for (uint32_t pair = 0u; pair < 2u; ++pair) {
                            uint32_t r0 = pair << 1;
                            uint32_t r1 = r0 + 1u;
                            uint32_t p  = (gi << 1) + pair;
                            HVX_Vector vl0, vl1;
                            if (pair == 0u) {
                                vl0 = (sub == 0u) ? v_dup : Q6_V_vror_VR(v_dup, 16);
                                vl1 = (sub == 0u) ? Q6_V_vror_VR(v_dup, 32) : Q6_V_vror_VR(v_dup, 48);
                            } else {
                                vl0 = (sub == 0u) ? Q6_V_vror_VR(v_dup, 64) : Q6_V_vror_VR(v_dup, 80);
                                vl1 = (sub == 0u) ? Q6_V_vror_VR(v_dup, 96) : Q6_V_vror_VR(v_dup, 112);
                            }
                            HVX_Vector vi0 = *(const HVX_Vector *)(ip + (size_t)r0 * 128u);
                            HVX_Vector vi1 = *(const HVX_Vector *)(ip + (size_t)r1 * 128u);
                            uint32_t kt_sub = (c << 5) + (sub << 4);
                            uint8_t *dst_base = a_out + (size_t)kt_sub * 2048u + (size_t)p * 128u;
                            erhai_hvx_lut_store_croton4(
                                Q6_V_vand_VV(vi0, v_mask2),
                                Q6_V_vand_VV(vi1, v_mask2),
                                vl0, vl1, dst_base + 0u * 2048u);
                            erhai_hvx_lut_store_croton4(
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi0, 2), v_mask2),
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi1, 2), v_mask2),
                                vl0, vl1, dst_base + 4u * 2048u);
                            erhai_hvx_lut_store_croton4(
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi0, 4), v_mask2),
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi1, 4), v_mask2),
                                vl0, vl1, dst_base + 8u * 2048u);
                            erhai_hvx_lut_store_croton4(
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi0, 6), v_mask2),
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi1, 6), v_mask2),
                                vl0, vl1, dst_base + 12u * 2048u);
                        }
                    }
                }
            }
        } else if (j->quant_type == ERHAI_QUANT_LUT4) {
            HVX_Vector v_mask4 = Q6_V_vsplat_R(0x0F0F0F0F);
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < j->n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    for (uint32_t pair = 0u; pair < 2u; ++pair) {
                        uint32_t r0 = pair << 1;
                        uint32_t r1 = r0 + 1u;
                        uint32_t p  = (gi << 1) + pair;
                        HVX_Vector vr0 = *(const HVX_Vector *)(cp + (size_t)r0 * 128u);
                        HVX_Vector vr1 = *(const HVX_Vector *)(cp + (size_t)r1 * 128u);
                        HVX_VectorPair lp0 = Q6_W_vshuff_VVR(vr0, vr0, -2);
                        HVX_VectorPair lp1 = Q6_W_vshuff_VVR(vr1, vr1, -2);
                        for (uint32_t sub = 0u; sub < 4u; ++sub) {
                            const uint8_t *ip = cp + 512u + (size_t)sub * 512u;
                            HVX_Vector vl0 = (sub < 2u) ? Q6_V_lo_W(lp0) : Q6_V_hi_W(lp0);
                            HVX_Vector vl1 = (sub < 2u) ? Q6_V_lo_W(lp1) : Q6_V_hi_W(lp1);
                            if (sub & 1u) {
                                vl0 = Q6_V_vror_VR(vl0, 64);
                                vl1 = Q6_V_vror_VR(vl1, 64);
                            }
                            HVX_Vector vi0 = *(const HVX_Vector *)(ip + (size_t)r0 * 128u);
                            HVX_Vector vi1 = *(const HVX_Vector *)(ip + (size_t)r1 * 128u);
                            uint32_t kt_sub = (c << 5) + (sub << 3);
                            uint8_t *dst_base = a_out + (size_t)kt_sub * 2048u + (size_t)p * 128u;
                            /* Low nibble (elems 0..127 -> kt_sub + 0..3) */
                            erhai_hvx_lut_store_croton4(
                                Q6_V_vand_VV(vi0, v_mask4),
                                Q6_V_vand_VV(vi1, v_mask4),
                                vl0, vl1, dst_base + 0u * 2048u);
                            /* High nibble (elems 128..255 -> kt_sub + 4..7) */
                            erhai_hvx_lut_store_croton4(
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi0, 4), v_mask4),
                                Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vi1, 4), v_mask4),
                                vl0, vl1, dst_base + 4u * 2048u);
                        }
                    }
                }
            }
        } else if (j->quant_type == ERHAI_QUANT_Q4_0 || j->quant_type == ERHAI_QUANT_Q4_128) {
            uint32_t is_128 = (j->quant_type == ERHAI_QUANT_Q4_128);
            size_t q_off = is_128 ? 128u : 256u;
            HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
            HVX_Vector v_8  = Q6_V_vsplat_R(0x08080808);

            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t m_end = (c < j->n_chunks) ? 4u : tail_sub;
                    for (uint32_t pair = 0u; pair < 2u; ++pair) {
                        uint32_t r0 = pair << 1;
                        uint32_t r1 = r0 + 1u;
                        uint32_t p  = (gi << 1) + pair;
                        HVX_Vector vs0_arr[4], vs1_arr[4];
                        if (is_128) {
                            erhai_hvx_expand_q4_128_scales(dp, pair, vs0_arr, vs1_arr);
                        } else {
                            erhai_hvx_expand_q4_0_scales(dp, pair, vs0_arr, vs1_arr);
                        }
                        for (uint32_t m = 0u; m < m_end; ++m) {
                            const uint8_t *qp = cp + q_off + (size_t)m * 512u;
                            uint32_t kt_base = (c << 5) + (m << 3);
                            HVX_Vector vs0 = vs0_arr[m];
                            HVX_Vector vs1 = vs1_arr[m];

                            HVX_Vector vq0 = *(const HVX_Vector *)(qp + (size_t)r0 * 128u);
                            HVX_Vector vq1 = *(const HVX_Vector *)(qp + (size_t)r1 * 128u);

                            /* Low nibbles (k = 0..15 of each 32-elem sub-block) */
                            HVX_VectorPair wl0 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v_0f), v_8));
                            HVX_Vector fl0_e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wl0)), vs0));
                            HVX_Vector fl0_o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wl0)), vs0));
                            HVX_VectorPair pl0 = Q6_W_vshuff_VVR(fl0_o, fl0_e, -2);

                            HVX_VectorPair wl1 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, v_0f), v_8));
                            HVX_Vector fl1_e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wl1)), vs1));
                            HVX_Vector fl1_o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wl1)), vs1));
                            HVX_VectorPair pl1 = Q6_W_vshuff_VVR(fl1_o, fl1_e, -2);

                            /* High nibbles (k = 16..31 of each 32-elem sub-block) */
                            HVX_VectorPair wh0 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vq0, 4), v_0f), v_8));
                            HVX_Vector fh0_e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wh0)), vs0));
                            HVX_Vector fh0_o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wh0)), vs0));
                            HVX_VectorPair ph0 = Q6_W_vshuff_VVR(fh0_o, fh0_e, -2);

                            HVX_VectorPair wh1 = Q6_Wh_vsxt_Vb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(vq1, 4), v_0f), v_8));
                            HVX_Vector fh1_e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(wh1)), vs1));
                            HVX_Vector fh1_o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(wh1)), vs1));
                            HVX_VectorPair ph1 = Q6_W_vshuff_VVR(fh1_o, fh1_e, -2);

                            /* Interleave r0 & r1 directly into Croton row-pair p (100% 128B HVX stores!) */
                            HVX_VectorPair ilo_a = Q6_W_vshuff_VVR(Q6_V_lo_W(pl1), Q6_V_lo_W(pl0), -2);
                            HVX_VectorPair ihi_a = Q6_W_vshuff_VVR(Q6_V_lo_W(ph1), Q6_V_lo_W(ph0), -2);
                            HVX_VectorPair s01 = Q6_W_vshuff_VVR(Q6_V_lo_W(ihi_a), Q6_V_lo_W(ilo_a), -64);
                            HVX_VectorPair s23 = Q6_W_vshuff_VVR(Q6_V_hi_W(ihi_a), Q6_V_hi_W(ilo_a), -64);

                            HVX_VectorPair ilo_b = Q6_W_vshuff_VVR(Q6_V_hi_W(pl1), Q6_V_hi_W(pl0), -2);
                            HVX_VectorPair ihi_b = Q6_W_vshuff_VVR(Q6_V_hi_W(ph1), Q6_V_hi_W(ph0), -2);
                            HVX_VectorPair s45 = Q6_W_vshuff_VVR(Q6_V_lo_W(ihi_b), Q6_V_lo_W(ilo_b), -64);
                            HVX_VectorPair s67 = Q6_W_vshuff_VVR(Q6_V_hi_W(ihi_b), Q6_V_hi_W(ilo_b), -64);

                            uint8_t *dst_p = a_out + (size_t)kt_base * 2048u + (size_t)p * 128u;
                            *(HVX_Vector *)(dst_p + 0u * 2048u) = Q6_V_lo_W(s01);
                            *(HVX_Vector *)(dst_p + 1u * 2048u) = Q6_V_hi_W(s01);
                            *(HVX_Vector *)(dst_p + 2u * 2048u) = Q6_V_lo_W(s23);
                            *(HVX_Vector *)(dst_p + 3u * 2048u) = Q6_V_hi_W(s23);
                            *(HVX_Vector *)(dst_p + 4u * 2048u) = Q6_V_lo_W(s45);
                            *(HVX_Vector *)(dst_p + 5u * 2048u) = Q6_V_hi_W(s45);
                            *(HVX_Vector *)(dst_p + 6u * 2048u) = Q6_V_lo_W(s67);
                            *(HVX_Vector *)(dst_p + 7u * 2048u) = Q6_V_hi_W(s67);
                        }
                    }
                }
            }
        } else {
            /* Q8_0: 4352 B/chunk, 8 groups of 4 blocks per 1024 K */
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t m_end = (c < j->n_chunks) ? 8u : (tail_sub << 1);
                    for (uint32_t pair = 0u; pair < 2u; ++pair) {
                        uint32_t r0 = pair << 1;
                        uint32_t r1 = r0 + 1u;
                        uint32_t p  = (gi << 1) + pair;
                        HVX_Vector vs0_arr[8], vs1_arr[8];
                        erhai_hvx_expand_q8_scales(dp, pair, vs0_arr, vs1_arr);
                        for (uint32_t m = 0u; m < m_end; ++m) {
                            const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                            uint32_t kt_base = (c << 5) + (m << 2);
                            HVX_Vector vs0 = vs0_arr[m];
                            HVX_Vector vs1 = vs1_arr[m];
                            HVX_VectorPair w0 = Q6_Wh_vsxt_Vb(*(const HVX_Vector *)(qp + (size_t)r0 * 128u));
                            HVX_VectorPair w1 = Q6_Wh_vsxt_Vb(*(const HVX_Vector *)(qp + (size_t)r1 * 128u));
                            HVX_Vector f0_e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(w0)), vs0));
                            HVX_Vector f0_o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(w0)), vs0));
                            HVX_VectorPair p0 = Q6_W_vshuff_VVR(f0_o, f0_e, -2);
                            HVX_Vector f1_e = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(w1)), vs1));
                            HVX_Vector f1_o = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(w1)), vs1));
                            HVX_VectorPair p1 = Q6_W_vshuff_VVR(f1_o, f1_e, -2);
                            HVX_VectorPair s01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -2);
                            HVX_VectorPair s23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -2);
                            uint8_t *dst_p = a_out + (size_t)kt_base * 2048u + (size_t)p * 128u;
                            *(HVX_Vector *)(dst_p + 0u * 2048u) = Q6_V_lo_W(s01);
                            *(HVX_Vector *)(dst_p + 1u * 2048u) = Q6_V_hi_W(s01);
                            *(HVX_Vector *)(dst_p + 2u * 2048u) = Q6_V_lo_W(s23);
                            *(HVX_Vector *)(dst_p + 3u * 2048u) = Q6_V_hi_W(s23);
                        }
                    }
                }
            }
        }
#else
        (void)slab_bytes;
        if (j->quant_type == ERHAI_QUANT_LUT2) {
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < j->n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *lp = (const uint16_t *)cp;
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint8_t *ip = cp + 128u + (size_t)sub * 512u;
                        for (uint32_t pair = 0u; pair < 2u; ++pair) {
                            uint32_t r0 = pair << 1;
                            uint32_t r1 = r0 + 1u;
                            uint32_t p  = (gi << 1) + pair;
                            const uint16_t *l0 = lp + (size_t)r0 * 8u + sub * 4u;
                            const uint16_t *l1 = lp + (size_t)r1 * 8u + sub * 4u;
                            const uint8_t *q0 = ip + (size_t)r0 * 128u;
                            const uint8_t *q1 = ip + (size_t)r1 * 128u;
                            for (uint32_t sh = 0u; sh < 4u; ++sh) {
                                uint32_t rsh = sh * 2u;
                                for (uint32_t b32 = 0u; b32 < 4u; ++b32) {
                                    uint32_t kt = (c << 5) + (sub << 4) + (sh << 2) + b32;
                                    uint32_t *dst32 = (uint32_t *)(a_out + (size_t)kt * 2048u + (size_t)p * 128u);
                                    const uint8_t *s0 = q0 + (size_t)b32 * 32u;
                                    const uint8_t *s1 = q1 + (size_t)b32 * 32u;
                                    for (uint32_t kk = 0u; kk < 32u; ++kk) {
                                        uint32_t h0 = (uint32_t)l0[(s0[kk] >> rsh) & 3u];
                                        uint32_t h1 = (uint32_t)l1[(s1[kk] >> rsh) & 3u];
                                        dst32[kk] = h0 | (h1 << 16);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if (j->quant_type == ERHAI_QUANT_LUT4) {
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < j->n_chunks; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *lp = (const uint16_t *)cp;
                    for (uint32_t sub = 0u; sub < 4u; ++sub) {
                        const uint8_t *ip = cp + 512u + (size_t)sub * 512u;
                        for (uint32_t pair = 0u; pair < 2u; ++pair) {
                            uint32_t r0 = pair << 1;
                            uint32_t r1 = r0 + 1u;
                            uint32_t p  = (gi << 1) + pair;
                            const uint16_t *l0 = lp + (size_t)r0 * 64u + sub * 16u;
                            const uint16_t *l1 = lp + (size_t)r1 * 64u + sub * 16u;
                            const uint8_t *q0 = ip + (size_t)r0 * 128u;
                            const uint8_t *q1 = ip + (size_t)r1 * 128u;
                            for (uint32_t sh = 0u; sh < 2u; ++sh) {
                                uint32_t rsh = sh * 4u;
                                for (uint32_t b32 = 0u; b32 < 4u; ++b32) {
                                    uint32_t kt = (c << 5) + (sub << 3) + (sh << 2) + b32;
                                    uint32_t *dst32 = (uint32_t *)(a_out + (size_t)kt * 2048u + (size_t)p * 128u);
                                    const uint8_t *s0 = q0 + (size_t)b32 * 32u;
                                    const uint8_t *s1 = q1 + (size_t)b32 * 32u;
                                    for (uint32_t kk = 0u; kk < 32u; ++kk) {
                                        uint32_t h0 = (uint32_t)l0[(s0[kk] >> rsh) & 15u];
                                        uint32_t h1 = (uint32_t)l1[(s1[kk] >> rsh) & 15u];
                                        dst32[kk] = h0 | (h1 << 16);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if (j->quant_type == ERHAI_QUANT_Q4_0 || j->quant_type == ERHAI_QUANT_Q4_128) {
            uint32_t is_128 = (j->quant_type == ERHAI_QUANT_Q4_128);
            size_t q_off = is_128 ? 128u : 256u;
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t m_end = (c < j->n_chunks) ? 4u : tail_sub;
                    for (uint32_t m = 0u; m < m_end; ++m) {
                        const uint8_t *qp = cp + q_off + (size_t)m * 512u;
                        for (uint32_t pair = 0u; pair < 2u; ++pair) {
                            uint32_t r0 = pair << 1;
                            uint32_t r1 = r0 + 1u;
                            uint32_t p  = (gi << 1) + pair;
                            const uint8_t *rq0 = qp + (size_t)r0 * 128u;
                            const uint8_t *rq1 = qp + (size_t)r1 * 128u;
                            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                                uint32_t kt = (c << 5) + (m << 3) + sub;
                                float d0 = is_128 ? erhai_fp16_fast(dp[r0 * 8u + (((m << 3) + sub) >> 2)])
                                                  : erhai_fp16_fast(dp[r0 * 32u + (m << 3) + sub]);
                                float d1 = is_128 ? erhai_fp16_fast(dp[r1 * 8u + (((m << 3) + sub) >> 2)])
                                                  : erhai_fp16_fast(dp[r1 * 32u + (m << 3) + sub]);
                                const uint8_t *q0 = rq0 + ((size_t)sub << 4);
                                const uint8_t *q1 = rq1 + ((size_t)sub << 4);
                                uint32_t *dst32 = (uint32_t *)(a_out + (size_t)kt * 2048u + (size_t)p * 128u);
                                for (uint32_t kk = 0u; kk < 16u; ++kk) {
                                    uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] & 0x0Fu) - 8) * d0);
                                    uint32_t h1 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q1[kk] & 0x0Fu) - 8) * d1);
                                    dst32[kk] = h0 | (h1 << 16);
                                    uint32_t h2 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q0[kk] >> 4) - 8) * d0);
                                    uint32_t h3 = (uint32_t)erhai_fp32_to_fp16((float)((int32_t)(q1[kk] >> 4) - 8) * d1);
                                    dst32[kk + 16u] = h2 | (h3 << 16);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (uint32_t gi = 0u; gi < 8u; ++gi) {
                const uint8_t *gp = w_src + (size_t)gi * group_bytes;
                for (uint32_t c = 0u; c < total_c; ++c) {
                    const uint8_t *cp = gp + (size_t)c * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t m_end = (c < j->n_chunks) ? 8u : (tail_sub << 1);
                    for (uint32_t m = 0u; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t pair = 0u; pair < 2u; ++pair) {
                            uint32_t r0 = pair << 1;
                            uint32_t r1 = r0 + 1u;
                            uint32_t p  = (gi << 1) + pair;
                            const int8_t *rq0 = (const int8_t *)(qp + (size_t)r0 * 128u);
                            const int8_t *rq1 = (const int8_t *)(qp + (size_t)r1 * 128u);
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                uint32_t kt = (c << 5) + (m << 2) + sub;
                                float d0 = erhai_fp16_fast(dp[r0 * 32u + (m << 2) + sub]);
                                float d1 = erhai_fp16_fast(dp[r1 * 32u + (m << 2) + sub]);
                                const int8_t *w0 = rq0 + ((size_t)sub << 5);
                                const int8_t *w1 = rq1 + ((size_t)sub << 5);
                                uint32_t *dst32 = (uint32_t *)(a_out + (size_t)kt * 2048u + (size_t)p * 128u);
                                for (uint32_t kk = 0u; kk < 32u; ++kk) {
                                    uint32_t h0 = (uint32_t)erhai_fp32_to_fp16((float)w0[kk] * d0);
                                    uint32_t h1 = (uint32_t)erhai_fp32_to_fp16((float)w1[kk] * d1);
                                    dst32[kk] = h0 | (h1 << 16);
                                }
                            }
                        }
                    }
                }
            }
        }
#endif
    }
}

typedef struct {
    const uint8_t *c_croton; /* active * n_b * 2048 B: C[N_tile, B_tile] */
    float *const  *y_rows;
    uint32_t       n_tile_base;
    uint32_t       active;
    uint32_t       N;
    uint32_t       btok;
    uint32_t       n_b;
} erhai_hmx_unpack_c_job_t;

static void erhai_hmx_unpack_c_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_hmx_unpack_c_job_t *j = (erhai_hmx_unpack_c_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->active + nth - 1u, nth);
    uint32_t ti0 = tid * chunk;
    uint32_t ti1 = ti0 + chunk;
    if (ti0 >= j->active) return;
    if (ti1 > j->active) ti1 = j->active;

    uint32_t *stage32 = g_hmx_c_stage[tid];
    for (uint32_t ti = ti0; ti < ti1; ++ti) {
        uint32_t n0 = (j->n_tile_base + ti) << 5;
        uint32_t rows = (j->N > n0) ? (j->N - n0) : 0u;
        if (rows > 32u) rows = 32u;
        for (uint32_t bi = 0u; bi < j->n_b; ++bi) {
            const uint8_t *ctile = j->c_croton + (size_t)(ti * j->n_b + bi) * 2048u;
            uint32_t t_base = bi << 5;
            uint32_t cols = (j->btok > t_base) ? (j->btok - t_base) : 0u;
            if (cols > 32u) cols = 32u;
#ifdef __hexagon__
            if (rows == 32u) {
                /* Pure-HVX VTCM load + 16x32 -> 32x16 uint32 butterfly + FP16->FP32 vector store */
                const HVX_Vector *vt = (const HVX_Vector *)ctile;
                HVX_Vector v[16];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(vt[2u * i + 1u], vt[2u * i], -4);
                    v[2u * i]      = Q6_V_lo_W(p);
                    v[2u * i + 1u] = Q6_V_hi_W(p);
                }
                for (uint32_t g = 0u; g < 4u; ++g) {
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        HVX_VectorPair p = Q6_W_vshuff_VVR(v[4u * g + 2u + s], v[4u * g + s], -8);
                        v[4u * g + s]      = Q6_V_lo_W(p);
                        v[4u * g + 2u + s] = Q6_V_hi_W(p);
                    }
                }
                for (uint32_t g = 0u; g < 2u; ++g) {
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        HVX_VectorPair p = Q6_W_vshuff_VVR(v[8u * g + 4u + k], v[8u * g + k], -16);
                        v[8u * g + k]      = Q6_V_lo_W(p);
                        v[8u * g + 4u + k] = Q6_V_hi_W(p);
                    }
                }
                for (uint32_t k = 0u; k < 8u; ++k) {
                    HVX_VectorPair p = Q6_W_vshuff_VVR(v[8u + k], v[k], -32);
                    uint32_t s  = k & 1u;
                    uint32_t j2 = (k >> 1) & 1u;
                    uint32_t j3 = (k >> 2) & 1u;
                    uint32_t cp0 = (s << 3) | (j2 << 2) | (j3 << 1);
                    uint32_t col0 = cp0 << 1;
                    if (col0 < cols) {
                        HVX_Vector vf0, vf1;
                        erhai_hvx_fp16_to_f32_pair(Q6_V_lo_W(p), &vf0, &vf1);
                        *(erhai_hvx_u_t *)(j->y_rows[t_base + col0] + n0) = vf0;
                        if (col0 + 1u < cols) {
                            *(erhai_hvx_u_t *)(j->y_rows[t_base + col0 + 1u] + n0) = vf1;
                        }
                    }
                    uint32_t col2 = (cp0 | 1u) << 1;
                    if (col2 < cols) {
                        HVX_Vector vf2, vf3;
                        erhai_hvx_fp16_to_f32_pair(Q6_V_hi_W(p), &vf2, &vf3);
                        *(erhai_hvx_u_t *)(j->y_rows[t_base + col2] + n0) = vf2;
                        if (col2 + 1u < cols) {
                            *(erhai_hvx_u_t *)(j->y_rows[t_base + col2 + 1u] + n0) = vf3;
                        }
                    }
                }
                continue;
            }
#endif
            erhai_vtcm_load_2048(stage32, ctile);
            const uint32_t *src32 = stage32;
            if (rows == 32u) {
                for (uint32_t col = 0u; col < cols; ++col) {
                    float *yr = j->y_rows[t_base + col] + n0;
                    const uint32_t *s = src32 + col;
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        uint32_t w = s[p * 32u];
                        yr[2u * p + 0u] = erhai_fp16_fast((uint16_t)(w & 0xFFFFu));
                        yr[2u * p + 1u] = erhai_fp16_fast((uint16_t)(w >> 16));
                    }
                }
            } else {
                for (uint32_t col = 0u; col < cols; ++col) {
                    float *yr = j->y_rows[t_base + col] + n0;
                    const uint32_t *s = src32 + col;
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        uint32_t r0 = 2u * p;
                        if (r0 >= rows) break;
                        uint32_t w = s[p * 32u];
                        yr[r0] = erhai_fp16_fast((uint16_t)(w & 0xFFFFu));
                        if (r0 + 1u < rows) {
                            yr[r0 + 1u] = erhai_fp16_fast((uint16_t)(w >> 16));
                        }
                    }
                }
            }
        }
    }
}

static void erhai_hmx_run_tiles(const uint8_t *a_base, const uint8_t *b_croton,
                                uint8_t *c_base, uint32_t active, uint32_t n_b,
                                uint32_t k_tiles, size_t a_one_bytes) {
    for (uint32_t ti = 0u; ti < active; ++ti) {
        const uint8_t *a_ptr = a_base + (size_t)ti * a_one_bytes;
        for (uint32_t bi = 0u; bi < n_b; ++bi) {
            const uint8_t *b_ptr = b_croton + (size_t)bi * k_tiles * 2048u;
            uint8_t *c_ptr = c_base + (size_t)(ti * n_b + bi) * 2048u;
#ifdef __hexagon__
            erhai_hmx_hw_k_accum_hf(a_ptr, b_ptr, c_ptr, k_tiles);
#else
            float acc[32u * 32u];
            memset(acc, 0, sizeof(acc));
            uint16_t a_rm[1024], b_rm[1024], c_rm[1024];
            for (uint32_t kt = 0u; kt < k_tiles; ++kt) {
                erhai_hmx_unpack_croton_hf(a_rm, (const uint16_t *)(a_ptr + (size_t)kt * 2048u));
                erhai_hmx_unpack_croton_hf(b_rm, (const uint16_t *)(b_ptr + (size_t)kt * 2048u));
                for (uint32_t r = 0u; r < 32u; ++r) {
                    for (uint32_t col = 0u; col < 32u; ++col) {
                        float s = acc[r * 32u + col];
                        for (uint32_t kk = 0u; kk < 32u; ++kk) {
                            s += erhai_fp16_to_fp32(a_rm[r * 32u + kk]) *
                                 erhai_fp16_to_fp32(b_rm[kk * 32u + col]);
                        }
                        acc[r * 32u + col] = s;
                    }
                }
            }
            for (uint32_t i = 0u; i < 1024u; ++i) c_rm[i] = erhai_fp32_to_fp16(acc[i]);
            erhai_hmx_pack_croton_hf((uint16_t *)c_ptr, c_rm);
#endif
        }
    }
}

typedef struct {
    int                    do_hmx;
    const uint8_t         *hmx_a_base;
    const uint8_t         *hmx_b_croton;
    uint8_t               *hmx_c_base;
    uint32_t               hmx_active;
    uint32_t               hmx_n_b;
    uint32_t               hmx_k_tiles;
    size_t                 hmx_a_one_bytes;
    int                    do_unpack;
    erhai_hmx_unpack_c_job_t ujob;
    int                    do_deq;
    erhai_hmx_deq_w_job_t  djob;
} erhai_hmx_pipe_job_t;

static void erhai_hmx_pipe_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_hmx_pipe_job_t *pj = (erhai_hmx_pipe_job_t *)vctx;
    if (tid == 0u) {
        if (pj->do_hmx) {
            erhai_hmx_run_tiles(pj->hmx_a_base, pj->hmx_b_croton, pj->hmx_c_base,
                                pj->hmx_active, pj->hmx_n_b, pj->hmx_k_tiles, pj->hmx_a_one_bytes);
        }
        return;
    }
    uint32_t hvx_tid = tid - 1u;
    uint32_t hvx_nth = nth - 1u;
    if (pj->do_unpack && hvx_tid < pj->ujob.active) {
        uint32_t un = (pj->ujob.active < hvx_nth) ? pj->ujob.active : hvx_nth;
        if (hvx_tid < un) erhai_hmx_unpack_c_worker(&pj->ujob, hvx_tid, un);
    }
    if (pj->do_deq && hvx_tid < pj->djob.active) {
        uint32_t dn = (pj->djob.active < hvx_nth) ? pj->djob.active : hvx_nth;
        if (hvx_tid < dn) erhai_hmx_dequant_w_worker(&pj->djob, hvx_tid, dn);
    }
}

typedef struct {
    const uint8_t  *W;
    float *const   *y_rows;
    uint32_t        N;
} erhai_hmx_mat_desc_t;

static int erhai_skel_gemm_hmx_q_multi(
    erhai_llm_ctx_t *c,
    const erhai_hmx_mat_desc_t *mats,
    uint32_t n_mats,
    float *const *x_rows,
    uint32_t K,
    uint32_t quant_type,
    uint32_t weight_layout,
    uint32_t btok,
    uint32_t nthreads)
{
    if (!c->hmx_ready || !c->vtcm_dma_base || btok == 0u || btok > 128u || n_mats == 0u || K == 0u) return -1;
    uint32_t max_n_tiles = 0u;
    for (uint32_t m = 0u; m < n_mats; ++m) {
        uint32_t N = mats[m].N;
        if (N == 0u) return -1;
        if (weight_layout == ERHAI_LAYOUT_V128_4ROW) {
            if (!erhai_llm_can_v128_4row_quant(N, K, quant_type)) return -1;
        } else if (weight_layout == ERHAI_LAYOUT_PLANAR) {
            if ((K & 31u) != 0u) return -1;
            if (quant_type != ERHAI_QUANT_Q4_0 && quant_type != ERHAI_QUANT_Q8_0) return -1;
        } else {
            return -1;
        }
        uint32_t nt = (N + 31u) >> 5;
        if (nt > max_n_tiles) max_n_tiles = nt;
    }

    uint32_t n_b = (btok + 31u) >> 5;
    uint32_t k_tiles = K >> 5;
    uint32_t n_chunks = K >> 10;
    size_t slab_bytes = 8u * erhai_llm_v128_group_bytes(K, quant_type);
    size_t b_x_bytes = (size_t)n_b * k_tiles * 2048u;
    size_t a_one_bytes = (size_t)k_tiles * 2048u;

    uintptr_t base = align2048((uintptr_t)c->vtcm_dma_base);
    uintptr_t limit = (uintptr_t)c->vtcm_dma_base + c->vtcm_dma_bytes;
    uint32_t nth = (nthreads > ERHAI_LLM_MAX_THREADS) ? ERHAI_LLM_MAX_THREADS : nthreads;
    if (nth < 1u) nth = 1u;

    uintptr_t cur = base;
    uint8_t *b_croton = (uint8_t *)cur; cur = align2048(cur + b_x_bytes);
    uint32_t *bias256 = (uint32_t *)cur; cur = align2048(cur + 256u);
    if (cur >= limit) return -2;

    uint8_t *udma_slab[ERHAI_LLM_MAX_THREADS * 2u];
    uint32_t use_udma = 0u;
    size_t slab_aligned = (slab_bytes + 127u) & ~(size_t)127u;
    size_t one_tile_bytes = a_one_bytes + (size_t)n_b * 2048u;
    size_t min_tile_need = (size_t)nth * one_tile_bytes;
    if (weight_layout == ERHAI_LAYOUT_V128_4ROW && c->udma_ok && slab_bytes > 0u &&
        cur + (size_t)(nth * 2u) * slab_aligned + min_tile_need <= limit) {
        use_udma = 1u;
        for (uint32_t i = 0u; i < nth * 2u; ++i) {
            udma_slab[i] = (uint8_t *)cur;
            cur = align128_hmx(cur + slab_bytes);
        }
        for (uint32_t i = nth * 2u; i < ERHAI_LLM_MAX_THREADS * 2u; ++i) udma_slab[i] = NULL;
        cur = align2048(cur);
    } else {
        for (uint32_t i = 0u; i < ERHAI_LLM_MAX_THREADS * 2u; ++i) udma_slab[i] = NULL;
    }

    size_t avail = (limit > cur) ? (size_t)(limit - cur) : 0u;
    if (one_tile_bytes == 0u || avail < one_tile_bytes) return -2;

    /* Check if double-buffered HVX/HMX overlap pipeline fits (needs 2 slots of pipe_par tiles) */
    uint32_t hvx_nth = (nth >= 2u) ? (nth - 1u) : 1u;
    uint32_t pipe_par = 2u * hvx_nth;
    if (pipe_par > max_n_tiles) pipe_par = max_n_tiles;
    while (pipe_par > 1u && (size_t)(2u * pipe_par) * one_tile_bytes > avail) {
        pipe_par--;
    }
    if (pipe_par > hvx_nth) {
        pipe_par = erhai_div_1to6(pipe_par, hvx_nth) * hvx_nth;
    }
    int use_pipe = (nth >= 3u && pipe_par >= hvx_nth &&
                    (size_t)(2u * pipe_par) * one_tile_bytes <= avail &&
                    max_n_tiles >= 2u * pipe_par);

    uint32_t n_par = 3u * nth;
    if (n_par > max_n_tiles) n_par = max_n_tiles;
    while (n_par > 1u && (size_t)n_par * one_tile_bytes > avail) {
        n_par--;
    }
    if (n_par > nth) {
        n_par = erhai_div_1to6(n_par, nth) * nth;
    }
    if (n_par < 1u) n_par = 1u;
    if (cur + (size_t)n_par * one_tile_bytes > limit) return -2;

    /* 1. Pack X^T[K, btok] -> B_croton ONCE for all matrices sharing X */
    erhai_hmx_pack_xt_job_t pjob;
    pjob.x_rows = x_rows; pjob.b_croton = b_croton;
    pjob.btok = btok; pjob.n_b = n_b; pjob.k_tiles = k_tiles;
    erhai_pool_dispatch(c, erhai_hmx_pack_xt_worker, &pjob, nth);

    /* 2. Init bias block & acquire HMX lock ONCE for all matrices */
    erhai_hmx_init_bias_block(g_hmx_bias_stage, ERHAI_HMX_FP16_ONE, ERHAI_HMX_FP16_ZERO);
    erhai_vtcm_store_256(bias256, g_hmx_bias_stage);

#ifdef __hexagon__
    if (!compute_resource_hmx_lock || !compute_resource_hmx_unlock ||
        compute_resource_hmx_lock(c->cr_ctx_id) != 0) {
        return -3;
    }
    erhai_hmx_hw_load_bias2(bias256);
#endif

    for (uint32_t m = 0u; m < n_mats; ++m) {
        const uint8_t *W = mats[m].W;
        float *const *y_rows = mats[m].y_rows;
        uint32_t N = mats[m].N;
        uint32_t n_tiles = (N + 31u) >> 5;

        if (use_pipe && n_tiles >= 2u * pipe_par) {
            uint8_t *a_buf[2];
            uint8_t *c_buf[2];
            uintptr_t pc = cur;
            a_buf[0] = (uint8_t *)pc; pc = align2048(pc + (size_t)pipe_par * a_one_bytes);
            a_buf[1] = (uint8_t *)pc; pc = align2048(pc + (size_t)pipe_par * a_one_bytes);
            c_buf[0] = (uint8_t *)pc; pc = align2048(pc + (size_t)pipe_par * n_b * 2048u);
            c_buf[1] = (uint8_t *)pc;

            /* Prologue: dequant first batch into slot 0 using all nth threads */
            uint32_t cur_slot = 0u;
            uint32_t cur_nt = 0u;
            uint32_t cur_act = (n_tiles > pipe_par) ? pipe_par : n_tiles;
            {
                erhai_hmx_deq_w_job_t d0;
                d0.W = W; d0.a_croton_base = a_buf[0];
                for (uint32_t i = 0u; i < ERHAI_LLM_MAX_THREADS * 2u; ++i) d0.udma_slab[i] = udma_slab[i];
                d0.udma_slab_bytes = (uint32_t)slab_bytes;
                d0.n_tile_base = 0u; d0.active = cur_act;
                d0.N = N; d0.K = K; d0.n_chunks = n_chunks; d0.k_tiles = k_tiles;
                d0.quant_type = quant_type; d0.weight_layout = weight_layout; d0.use_udma = use_udma;
                erhai_pool_dispatch(c, erhai_hmx_dequant_w_worker, &d0, (cur_act < nth) ? cur_act : nth);
            }

            uint32_t prev_nt = 0u, prev_act = 0u, prev_slot = 0u;
            int has_prev = 0;

            while (cur_nt < n_tiles) {
                uint32_t next_nt = cur_nt + cur_act;
                uint32_t next_act = (next_nt < n_tiles)
                                  ? ((n_tiles - next_nt > pipe_par) ? pipe_par : (n_tiles - next_nt))
                                  : 0u;
                uint32_t next_slot = cur_slot ^ 1u;

                erhai_hmx_pipe_job_t pj;
                memset(&pj, 0, sizeof(pj));
                pj.do_hmx = 1;
                pj.hmx_a_base = a_buf[cur_slot];
                pj.hmx_b_croton = b_croton;
                pj.hmx_c_base = c_buf[cur_slot];
                pj.hmx_active = cur_act;
                pj.hmx_n_b = n_b;
                pj.hmx_k_tiles = k_tiles;
                pj.hmx_a_one_bytes = a_one_bytes;

                if (has_prev) {
                    pj.do_unpack = 1;
                    pj.ujob.c_croton = c_buf[prev_slot];
                    pj.ujob.y_rows = y_rows;
                    pj.ujob.n_tile_base = prev_nt;
                    pj.ujob.active = prev_act;
                    pj.ujob.N = N; pj.ujob.btok = btok; pj.ujob.n_b = n_b;
                }
                if (next_act > 0u) {
                    pj.do_deq = 1;
                    pj.djob.W = W;
                    pj.djob.a_croton_base = a_buf[next_slot];
                    for (uint32_t i = 0u; i < ERHAI_LLM_MAX_THREADS * 2u; ++i) pj.djob.udma_slab[i] = udma_slab[i];
                    pj.djob.udma_slab_bytes = (uint32_t)slab_bytes;
                    pj.djob.n_tile_base = next_nt;
                    pj.djob.active = next_act;
                    pj.djob.N = N; pj.djob.K = K; pj.djob.n_chunks = n_chunks; pj.djob.k_tiles = k_tiles;
                    pj.djob.quant_type = quant_type; pj.djob.weight_layout = weight_layout; pj.djob.use_udma = use_udma;
                }
                erhai_pool_dispatch(c, erhai_hmx_pipe_worker, &pj, nth);

                prev_nt = cur_nt; prev_act = cur_act; prev_slot = cur_slot; has_prev = 1;
                cur_nt = next_nt; cur_act = next_act; cur_slot = next_slot;
            }
            if (has_prev) {
                erhai_hmx_unpack_c_job_t ulast;
                ulast.c_croton = c_buf[prev_slot]; ulast.y_rows = y_rows;
                ulast.n_tile_base = prev_nt; ulast.active = prev_act;
                ulast.N = N; ulast.btok = btok; ulast.n_b = n_b;
                erhai_pool_dispatch(c, erhai_hmx_unpack_c_worker, &ulast, (prev_act < nth) ? prev_act : nth);
            }
            continue;
        }

        uint8_t *a_croton_base = (uint8_t *)cur;
        uint8_t *c_croton = (uint8_t *)align2048(cur + (size_t)n_par * a_one_bytes);
        for (uint32_t nt = 0u; nt < n_tiles; nt += n_par) {
            uint32_t active = (n_tiles - nt > n_par) ? n_par : (n_tiles - nt);
            erhai_hmx_deq_w_job_t djob;
            djob.W = W;
            djob.a_croton_base = a_croton_base;
            for (uint32_t i = 0u; i < ERHAI_LLM_MAX_THREADS * 2u; ++i) djob.udma_slab[i] = udma_slab[i];
            djob.udma_slab_bytes = (uint32_t)slab_bytes;
            djob.n_tile_base = nt;
            djob.active = active;
            djob.N = N; djob.K = K; djob.n_chunks = n_chunks; djob.k_tiles = k_tiles;
            djob.quant_type = quant_type; djob.weight_layout = weight_layout; djob.use_udma = use_udma;
            erhai_pool_dispatch(c, erhai_hmx_dequant_w_worker, &djob, (active < nth) ? active : nth);

            erhai_hmx_run_tiles(a_croton_base, b_croton, c_croton, active, n_b, k_tiles, a_one_bytes);

            erhai_hmx_unpack_c_job_t ujob;
            ujob.c_croton = c_croton; ujob.y_rows = y_rows;
            ujob.n_tile_base = nt; ujob.active = active;
            ujob.N = N; ujob.btok = btok; ujob.n_b = n_b;
            erhai_pool_dispatch(c, erhai_hmx_unpack_c_worker, &ujob, (active < nth) ? active : nth);
        }
    }

#ifdef __hexagon__
    compute_resource_hmx_unlock();
#endif
    return 0;
}

static int erhai_skel_gemm_hmx_q(
    erhai_llm_ctx_t *c,
    const uint8_t *W,
    float *const *x_rows,
    float *const *y_rows,
    uint32_t N, uint32_t K,
    uint32_t quant_type,
    uint32_t weight_layout,
    uint32_t btok,
    uint32_t nthreads)
{
    erhai_hmx_mat_desc_t desc = { W, y_rows, N };
    return erhai_skel_gemm_hmx_q_multi(c, &desc, 1u, x_rows, K, quant_type, weight_layout, btok, nthreads);
}

/* ---- Phase 2: HVX 128B + 6-Thread Accelerated Non-GEMV Operators ---- */

/* 1. HVX RMSNorm: out[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i] */
static void erhai_skel_rmsnorm(const float *x, const float *w, float *out,
                               uint32_t dim, float inv_dim, float eps) {
#ifdef __hexagon__
    HVX_Vector vss = Q6_V_vzero();
    for (uint32_t i = 0; i < dim; i += 32u) {
        HVX_Vector vx = *(const erhai_hvx_u_t *)(x + i);
        vss = Q6_Vqf32_vadd_Vqf32Vqf32(vss, Q6_Vqf32_vmpy_VsfVsf(vx, vx));
    }
    float ss = erhai_hvx_reduce_qf32(vss);
    float inv_rms = erhai_rsqrtf(ss * inv_dim + eps);
    HVX_Vector vinv = erhai_hvx_splat_f32(inv_rms);
    for (uint32_t i = 0; i < dim; i += 32u) {
        HVX_Vector vx = *(const erhai_hvx_u_t *)(x + i);
        HVX_Vector vw = *(const erhai_hvx_u_t *)(w + i);
        HVX_Vector vy = erhai_hvx_vmpy_sf(erhai_hvx_vmpy_sf(vx, vinv), vw);
        *(HVX_Vector *)(out + i) = vy;
    }
#else
    float ss = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) ss += x[i] * x[i];
    float inv_rms = erhai_rsqrtf(ss * inv_dim + eps);
    for (uint32_t i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * w[i];
#endif
}

/* 2. HVX Residual Add: x[i] += y[i] */
static void erhai_skel_residual_add(float *x, const float *y, uint32_t dim) {
#ifdef __hexagon__
    for (uint32_t i = 0; i < dim; i += 32u) {
        HVX_Vector vx = *(const erhai_hvx_u_t *)(x + i);
        HVX_Vector vy = *(const HVX_Vector *)(y + i);
        *(erhai_hvx_u_t *)(x + i) = erhai_hvx_vadd_sf(vx, vy);
    }
#else
    for (uint32_t i = 0; i < dim; ++i) x[i] += y[i];
#endif
}

/* 3. HVX RoPE (in-place on heads; fast paths for hd==64 and hd==128 via vdeal/vshuff) */
static void erhai_skel_rope_heads(float *buf, uint32_t n_heads, uint32_t hd,
                                  const float *rcos, const float *rsin) {
#ifdef __hexagon__
    if (hd == 64u) {
        HVX_Vector vcos = *(const erhai_hvx_u_t *)rcos;
        HVX_Vector vsin = *(const erhai_hvx_u_t *)rsin;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *ph = buf + (size_t)h * 64u;
            HVX_Vector v0 = *(const HVX_Vector *)(ph + 0u);
            HVX_Vector v1 = *(const HVX_Vector *)(ph + 32u);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(v1, v0, -4);
            HVX_Vector ve = Q6_V_lo_W(eo);
            HVX_Vector vo = Q6_V_hi_W(eo);
            HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(ve, vcos), Q6_Vqf32_vmpy_VsfVsf(vo, vsin)));
            HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(ve, vsin), Q6_Vqf32_vmpy_VsfVsf(vo, vcos)));
            HVX_VectorPair out = Q6_W_vshuff_VVR(r1, r0, -4);
            *(HVX_Vector *)(ph + 0u)  = Q6_V_lo_W(out);
            *(HVX_Vector *)(ph + 32u) = Q6_V_hi_W(out);
        }
        return;
    }
    if (hd == 128u) {
        HVX_Vector vcos0 = *(const erhai_hvx_u_t *)(rcos + 0u);
        HVX_Vector vsin0 = *(const erhai_hvx_u_t *)(rsin + 0u);
        HVX_Vector vcos1 = *(const erhai_hvx_u_t *)(rcos + 32u);
        HVX_Vector vsin1 = *(const erhai_hvx_u_t *)(rsin + 32u);
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *ph = buf + (size_t)h * 128u;
            HVX_Vector v0 = *(const HVX_Vector *)(ph + 0u);
            HVX_Vector v1 = *(const HVX_Vector *)(ph + 32u);
            HVX_VectorPair eo0 = Q6_W_vdeal_VVR(v1, v0, -4);
            HVX_Vector ve0 = Q6_V_lo_W(eo0), vo0 = Q6_V_hi_W(eo0);
            HVX_Vector r00 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(ve0, vcos0), Q6_Vqf32_vmpy_VsfVsf(vo0, vsin0)));
            HVX_Vector r01 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(ve0, vsin0), Q6_Vqf32_vmpy_VsfVsf(vo0, vcos0)));
            HVX_VectorPair out0 = Q6_W_vshuff_VVR(r01, r00, -4);
            *(HVX_Vector *)(ph + 0u)  = Q6_V_lo_W(out0);
            *(HVX_Vector *)(ph + 32u) = Q6_V_hi_W(out0);

            HVX_Vector v2 = *(const HVX_Vector *)(ph + 64u);
            HVX_Vector v3 = *(const HVX_Vector *)(ph + 96u);
            HVX_VectorPair eo1 = Q6_W_vdeal_VVR(v3, v2, -4);
            HVX_Vector ve1 = Q6_V_lo_W(eo1), vo1 = Q6_V_hi_W(eo1);
            HVX_Vector r10 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(ve1, vcos1), Q6_Vqf32_vmpy_VsfVsf(vo1, vsin1)));
            HVX_Vector r11 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(ve1, vsin1), Q6_Vqf32_vmpy_VsfVsf(vo1, vcos1)));
            HVX_VectorPair out1 = Q6_W_vshuff_VVR(r11, r10, -4);
            *(HVX_Vector *)(ph + 64u) = Q6_V_lo_W(out1);
            *(HVX_Vector *)(ph + 96u) = Q6_V_hi_W(out1);
        }
        return;
    }
#endif
    uint32_t half_hd = hd >> 1;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *ph = buf + (size_t)h * hd;
        for (uint32_t i = 0; i < half_hd; ++i) {
            float a = ph[2u * i], b = ph[2u * i + 1u];
            ph[2u * i]      = a * rcos[i] - b * rsin[i];
            ph[2u * i + 1u] = a * rsin[i] + b * rcos[i];
        }
    }
}

/* 3b. HVX NeoX Half-Split RoPE (in-place on heads; zero-shuffle fast paths for hd==64/128) */
static void erhai_skel_rope_heads_neox(float *buf, uint32_t n_heads, uint32_t hd,
                                       const float *rcos, const float *rsin) {
#ifdef __hexagon__
    if (hd == 64u) {
        HVX_Vector vcos = *(const erhai_hvx_u_t *)rcos;
        HVX_Vector vsin = *(const erhai_hvx_u_t *)rsin;
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *ph = buf + (size_t)h * 64u;
            HVX_Vector v0 = *(const HVX_Vector *)(ph + 0u);
            HVX_Vector v1 = *(const HVX_Vector *)(ph + 32u);
            HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v0, vcos), Q6_Vqf32_vmpy_VsfVsf(v1, vsin)));
            HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v0, vsin), Q6_Vqf32_vmpy_VsfVsf(v1, vcos)));
            *(HVX_Vector *)(ph + 0u)  = r0;
            *(HVX_Vector *)(ph + 32u) = r1;
        }
        return;
    }
    if (hd == 128u) {
        HVX_Vector vcos0 = *(const erhai_hvx_u_t *)(rcos + 0u);
        HVX_Vector vsin0 = *(const erhai_hvx_u_t *)(rsin + 0u);
        HVX_Vector vcos1 = *(const erhai_hvx_u_t *)(rcos + 32u);
        HVX_Vector vsin1 = *(const erhai_hvx_u_t *)(rsin + 32u);
        for (uint32_t h = 0; h < n_heads; ++h) {
            float *ph = buf + (size_t)h * 128u;
            HVX_Vector v0 = *(const HVX_Vector *)(ph + 0u);
            HVX_Vector v2 = *(const HVX_Vector *)(ph + 64u);
            *(HVX_Vector *)(ph + 0u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v0, vcos0), Q6_Vqf32_vmpy_VsfVsf(v2, vsin0)));
            *(HVX_Vector *)(ph + 64u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v0, vsin0), Q6_Vqf32_vmpy_VsfVsf(v2, vcos0)));
            HVX_Vector v1 = *(const HVX_Vector *)(ph + 32u);
            HVX_Vector v3 = *(const HVX_Vector *)(ph + 96u);
            *(HVX_Vector *)(ph + 32u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v1, vcos1), Q6_Vqf32_vmpy_VsfVsf(v3, vsin1)));
            *(HVX_Vector *)(ph + 96u) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v1, vsin1), Q6_Vqf32_vmpy_VsfVsf(v3, vcos1)));
        }
        return;
    }
#endif
    uint32_t half_hd = hd >> 1;
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *ph = buf + (size_t)h * hd;
        for (uint32_t i = 0; i < half_hd; ++i) {
            float a = ph[i], b = ph[i + half_hd];
            ph[i]           = a * rcos[i] - b * rsin[i];
            ph[i + half_hd] = a * rsin[i] + b * rcos[i];
        }
    }
}

/* 3c. HVX Bias Add (handles unaligned bias pointer in norms_and_rope) */
static void erhai_skel_bias_add(float *x, const float *b, uint32_t n) {
    uint32_t i = 0u;
#ifdef __hexagon__
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector vx = *(const erhai_hvx_u_t *)(x + i);
        HVX_Vector vb = *(const erhai_hvx_u_t *)(b + i);
        *(erhai_hvx_u_t *)(x + i) = erhai_hvx_vadd_sf(vx, vb);
    }
#endif
    for (; i < n; ++i) x[i] += b[i];
}

/* 4. 4-Thread + HVX Activation Quantization to Q8_0 (+ Q4_0 lo/hi/neg8) */
typedef struct {
    const float *src;
    float       *scales_out;
    int8_t      *qs_out;
    int8_t      *q4_lo_out;
    int8_t      *q4_hi_out;
    int32_t     *q4_neg8_out;
    uint32_t     nb;
} erhai_quant_job_t;

static void erhai_quant_range(const float *src,
                              float *scales_out, int8_t *qs_out,
                              int8_t *q4_lo_out, int8_t *q4_hi_out,
                              int32_t *q4_neg8_out,
                              uint32_t b0, uint32_t b1) {
#ifdef __hexagon__
    HVX_Vector v_abs_mask  = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector v_half      = erhai_hvx_splat_f32(0.5f);
    HVX_Vector v_min127    = Q6_V_vsplat_R(-127);
    HVX_Vector v_max127    = Q6_V_vsplat_R(127);
    HVX_Vector v_neg8_b    = Q6_V_vsplat_R((int32_t)0xF8F8F8F8u); /* -8 in every int8 lane */
    float amax_buf[32] __attribute__((aligned(128)));
    uint64_t qbuf64[16] __attribute__((aligned(128)));
    uint64_t n8buf64[16] __attribute__((aligned(128)));
    for (uint32_t b = b0; b < b1; ++b) {
        HVX_Vector vx = *(const HVX_Vector *)(src + ((size_t)b << 5));
        HVX_Vector va = Q6_V_vand_VV(vx, v_abs_mask);
        va = Q6_Vsf_vmax_VsfVsf(va, Q6_V_vror_VR(va, 64));
        va = Q6_Vsf_vmax_VsfVsf(va, Q6_V_vror_VR(va, 32));
        va = Q6_Vsf_vmax_VsfVsf(va, Q6_V_vror_VR(va, 16));
        va = Q6_Vsf_vmax_VsfVsf(va, Q6_V_vror_VR(va, 8));
        va = Q6_Vsf_vmax_VsfVsf(va, Q6_V_vror_VR(va, 4));
        *(HVX_Vector *)amax_buf = va;
        float amax = amax_buf[0];
        float d = amax * (1.0f / 127.0f);
        uint16_t dh = erhai_fp32_to_fp16(d);
        scales_out[b] = erhai_fp16_fast(dh);
        float id = (amax > 1e-30f) ? (127.0f * erhai_rcpf_pos(amax)) : 0.0f;

        HVX_Vector vs = erhai_hvx_vmpy_sf(vx, erhai_hvx_splat_f32(id));
        HVX_Vector vrnd = Q6_V_vor_VV(Q6_V_vand_VV(vs, v_sign_mask), v_half);
        HVX_Vector vq = Q6_Vw_equals_Vsf(erhai_hvx_vadd_sf(vs, vrnd));
        vq = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(vq, v_min127), v_max127);
        HVX_Vector vh = Q6_Vh_vpack_VwVw_sat(vq, vq);
        HVX_Vector vb = Q6_Vb_vpack_VhVh_sat(vh, vh);
        *(HVX_Vector *)qbuf64 = vb;

        uint64_t q0 = qbuf64[0], q1 = qbuf64[1], q2 = qbuf64[2], q3 = qbuf64[3];
        if (qs_out) {
            uint64_t *qd = (uint64_t *)(qs_out + ((size_t)b << 5));
            qd[0] = q0; qd[1] = q1; qd[2] = q2; qd[3] = q3;
        }
        uint64_t *qlo = (uint64_t *)(q4_lo_out + ((size_t)b << 4));
        uint64_t *qhi = (uint64_t *)(q4_hi_out + ((size_t)b << 4));
        qlo[0] = q0; qlo[1] = q1;
        qhi[0] = q2; qhi[1] = q3;

        if (q4_neg8_out) {
            HVX_Vector vn = Q6_Vw_vrmpy_VbVb(vb, v_neg8_b);
            vn = Q6_Vw_vadd_VwVw(vn, Q6_V_vror_VR(vn, 16));
            *(HVX_Vector *)n8buf64 = vn;
            uint64_t *n8 = (uint64_t *)(q4_neg8_out + ((size_t)b << 2));
            n8[0] = n8buf64[0];
            n8[1] = n8buf64[1];
        }
    }
#else
    for (uint32_t b = b0; b < b1; ++b) {
        const float *x = src + ((size_t)b << 5);
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            float v = x[i];
            if (v < 0.0f) v = -v;
            if (v > amax) amax = v;
        }
        float d = amax * (1.0f / 127.0f);
        uint16_t dh = erhai_fp32_to_fp16(d);
        scales_out[b] = erhai_fp16_to_fp32(dh);
        float id = (amax > 1e-30f) ? (127.0f * erhai_rcpf_pos(amax)) : 0.0f;
        int8_t *qd  = qs_out ? (qs_out + ((size_t)b << 5)) : NULL;
        int8_t *qlo = q4_lo_out + ((size_t)b << 4);
        int8_t *qhi = q4_hi_out + ((size_t)b << 4);
        int32_t *n8 = q4_neg8_out ? (q4_neg8_out + ((size_t)b << 2)) : NULL;
        for (uint32_t g4 = 0; g4 < 4u; ++g4) {
            int32_t sum8 = 0;
            for (uint32_t k = 0; k < 4u; ++k) {
                uint32_t i = (g4 << 2) + k;
                float v0 = x[i] * id;
                int32_t q0 = (int32_t)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
                if (q0 > 127) q0 = 127;
                if (q0 < -127) q0 = -127;
                if (qd) qd[i] = (int8_t)q0;
                qlo[i] = (int8_t)q0;
                float v1 = x[i + 16u] * id;
                int32_t q1 = (int32_t)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
                if (q1 > 127) q1 = 127;
                if (q1 < -127) q1 = -127;
                if (qd) qd[i + 16u] = (int8_t)q1;
                qhi[i] = (int8_t)q1;
                sum8 += q0 + q1;
            }
            if (n8) n8[g4] = -sum8 * 8;
        }
    }
#endif
}

static __attribute__((noinline)) void erhai_quant_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_quant_job_t *j = (erhai_quant_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->nb + nth - 1u, nth);
    uint32_t b0 = tid * chunk;
    uint32_t b1 = b0 + chunk;
    if (b0 >= j->nb) return;
    if (b1 > j->nb) b1 = j->nb;
    erhai_quant_range(j->src, j->scales_out, j->qs_out, j->q4_lo_out, j->q4_hi_out, j->q4_neg8_out, b0, b1);
}

static void erhai_skel_quantize_q8_0_mt(erhai_llm_ctx_t *c, const float *src,
                                        float *scales_out, int8_t *qs_out,
                                        int8_t *q4_lo_out, int8_t *q4_hi_out,
                                        int32_t *q4_neg8_out, uint32_t K,
                                        uint32_t nthreads) {
    erhai_quant_job_t job;
    job.src = src; job.scales_out = scales_out; job.qs_out = qs_out;
    job.q4_lo_out = q4_lo_out; job.q4_hi_out = q4_hi_out; job.q4_neg8_out = q4_neg8_out;
    job.nb = K >> 5;
    erhai_pool_dispatch(c, erhai_quant_worker, &job, nthreads);
}

/* 5. 6-Thread + HVX GQA Attention (linear or N6-4 2K-4K Paged KV-Cache) */
typedef struct {
    const float    *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    const uint16_t *paged_pool;
    const int32_t  *page_table;
    size_t          page_elems;
    uint32_t        is_paged;
    float          *att_out;
    float          *scores_all;
    uint32_t        n_heads;
    uint32_t        kv_group;
    uint32_t        hd;
    uint32_t        kv_dim;
    uint32_t        max_seq;
    uint32_t        pos;
    float           inv_sqrt_hd;
} erhai_attn_job_t;

static inline const uint16_t *erhai_attn_kv_ptr(const erhai_attn_job_t *j,
                                                uint32_t is_v, uint32_t t,
                                                size_t kv_off) {
    if (!j->is_paged) {
        return (is_v ? j->v_cache : j->k_cache) + (size_t)t * j->kv_dim + kv_off;
    }
    uint32_t lp = t >> 4;
    uint32_t slot = t & 15u;
    uint32_t pp = (uint32_t)j->page_table[lp];
    return j->paged_pool + (size_t)pp * 2u * j->page_elems
         + (is_v ? j->page_elems : 0u) + (size_t)slot * j->kv_dim + kv_off;
}

static __attribute__((noinline)) void erhai_attn_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_attn_job_t *j = (erhai_attn_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->n_heads + nth - 1u, nth);
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= j->n_heads) return;
    if (h1 > j->n_heads) h1 = j->n_heads;
    float *scores = j->scores_all + (size_t)tid * j->max_seq;
    uint32_t pos = j->pos;
    uint32_t seq_len = pos + 1u;
    (void)seq_len;
    uint32_t hd = j->hd;
    uint32_t kv_group = j->kv_group;
    float inv_sqrt_hd = j->inv_sqrt_hd;

    for (uint32_t h = h0; h < h1; ++h) {
        uint32_t kvh = 0;
        {
            uint32_t rem = h;
            while (rem >= kv_group) { rem -= kv_group; kvh++; }
        }
        const float *qh = j->q + (size_t)h * hd;
        float *oh = j->att_out + (size_t)h * hd;
        size_t kv_off = (size_t)kvh * hd;

#ifdef __hexagon__
        if (hd == 64u) {
            HVX_Vector vq0 = *(const HVX_Vector *)(qh + 0u);
            HVX_Vector vq1 = *(const HVX_Vector *)(qh + 32u);
            float max_s = -1e30f;
            for (uint32_t t = 0; t <= pos; ++t) {
                const uint16_t *kt = erhai_attn_kv_ptr(j, 0u, t, kv_off);
                HVX_Vector vk0, vk1;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)kt, &vk0, &vk1);
                HVX_Vector vdot = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vq0, vk0),
                    Q6_Vqf32_vmpy_VsfVsf(vq1, vk1));
                float s = erhai_hvx_reduce_qf32(vdot) * inv_sqrt_hd;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }
            erhai_hvx_softmax_inplace(scores, seq_len, max_s);
            HVX_Vector vo0 = Q6_V_vzero();
            HVX_Vector vo1 = Q6_V_vzero();
            for (uint32_t t = 0; t <= pos; ++t) {
                HVX_Vector vw = erhai_hvx_splat_f32(scores[t]);
                const uint16_t *vt = erhai_attn_kv_ptr(j, 1u, t, kv_off);
                HVX_Vector vv0, vv1;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)vt, &vv0, &vv1);
                vo0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0, Q6_Vqf32_vmpy_VsfVsf(vw, vv0));
                vo1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1, Q6_Vqf32_vmpy_VsfVsf(vw, vv1));
            }
            *(HVX_Vector *)(oh + 0u)  = Q6_Vsf_equals_Vqf32(vo0);
            *(HVX_Vector *)(oh + 32u) = Q6_Vsf_equals_Vqf32(vo1);
            continue;
        } else if (hd == 128u) {
            /* Fast 2-head shared-KV path when next head belongs to same KV head (GQA) */
            uint32_t kvh_next = 0xFFFFFFFFu;
            if (h + 1u < h1) {
                uint32_t rem = h + 1u;
                kvh_next = 0u;
                while (rem >= kv_group) { rem -= kv_group; kvh_next++; }
            }
            uint32_t sc1_stride = (seq_len + 31u) & ~31u;
            size_t sc1_need = (size_t)ERHAI_LLM_MAX_THREADS * sc1_stride * sizeof(float);
            if (kvh_next == kvh && g_llm_ctx.vtcm_dma_base && g_llm_ctx.vtcm_dma_bytes >= sc1_need) {
                float *scores1_stack = (float *)g_llm_ctx.vtcm_dma_base + (size_t)tid * sc1_stride;
                const float *qh1 = j->q + (size_t)(h + 1u) * 128u;
                float *oh1 = j->att_out + (size_t)(h + 1u) * 128u;
                HVX_Vector vq0_0 = *(const HVX_Vector *)(qh + 0u);
                HVX_Vector vq0_1 = *(const HVX_Vector *)(qh + 32u);
                HVX_Vector vq0_2 = *(const HVX_Vector *)(qh + 64u);
                HVX_Vector vq0_3 = *(const HVX_Vector *)(qh + 96u);
                HVX_Vector vq1_0 = *(const HVX_Vector *)(qh1 + 0u);
                HVX_Vector vq1_1 = *(const HVX_Vector *)(qh1 + 32u);
                HVX_Vector vq1_2 = *(const HVX_Vector *)(qh1 + 64u);
                HVX_Vector vq1_3 = *(const HVX_Vector *)(qh1 + 96u);
                if (!j->is_paged && seq_len > 0u && seq_len <= 4096u) {
                    uint64_t l2d = ((uint64_t)(j->kv_dim * 2u) << 32) | (256ull << 16) | (uint64_t)seq_len;
                    Q6_l2fetch_AP((void *)(uintptr_t)(j->k_cache + kv_off), l2d);
                }
                float max0 = -1e30f, max1 = -1e30f;
                uint32_t t = 0u;
                for (; t + 1u <= pos; t += 2u) {
                    const uint16_t *kt0 = !j->is_paged ? (j->k_cache + (size_t)t * j->kv_dim + kv_off) : erhai_attn_kv_ptr(j, 0u, t, kv_off);
                    const uint16_t *kt1 = !j->is_paged ? (kt0 + j->kv_dim) : erhai_attn_kv_ptr(j, 0u, t + 1u, kv_off);
                    HVX_Vector vk0, vk1, vk2, vk3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt0 + 0u),  &vk0, &vk1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt0 + 64u), &vk2, &vk3);
                    HVX_Vector d00 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq0_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq0_3, vk3)));
                    HVX_Vector d10 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq1_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq1_3, vk3)));

                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt1 + 0u),  &vk0, &vk1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt1 + 64u), &vk2, &vk3);
                    HVX_Vector d01 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq0_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq0_3, vk3)));
                    HVX_Vector d11 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq1_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq1_3, vk3)));
                    float r4[4];
                    erhai_hvx_reduce4_qf32_store(d00, d01, d10, d11, r4);
                    float s00 = r4[0] * inv_sqrt_hd, s01 = r4[1] * inv_sqrt_hd;
                    float s10 = r4[2] * inv_sqrt_hd, s11 = r4[3] * inv_sqrt_hd;
                    scores[t] = s00; scores[t + 1u] = s01;
                    scores1_stack[t] = s10; scores1_stack[t + 1u] = s11;
                    if (s00 > max0) max0 = s00;
                    if (s01 > max0) max0 = s01;
                    if (s10 > max1) max1 = s10;
                    if (s11 > max1) max1 = s11;
                }
                if (t <= pos) {
                    const uint16_t *kt0 = erhai_attn_kv_ptr(j, 0u, t, kv_off);
                    HVX_Vector vk0, vk1, vk2, vk3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt0 + 0u),  &vk0, &vk1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt0 + 64u), &vk2, &vk3);
                    HVX_Vector d00 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq0_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq0_3, vk3)));
                    HVX_Vector d10 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq1_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq1_3, vk3)));
                    float s00 = erhai_hvx_reduce_qf32(d00) * inv_sqrt_hd;
                    float s10 = erhai_hvx_reduce_qf32(d10) * inv_sqrt_hd;
                    scores[t] = s00; scores1_stack[t] = s10;
                    if (s00 > max0) max0 = s00;
                    if (s10 > max1) max1 = s10;
                }
                if (!j->is_paged && seq_len > 0u && seq_len <= 4096u) {
                    uint64_t l2d = ((uint64_t)(j->kv_dim * 2u) << 32) | (256ull << 16) | (uint64_t)seq_len;
                    Q6_l2fetch_AP((void *)(uintptr_t)(j->v_cache + kv_off), l2d);
                }
                erhai_hvx_softmax_inplace(scores, seq_len, max0);
                erhai_hvx_softmax_inplace(scores1_stack, seq_len, max1);
                HVX_Vector vo0_0 = Q6_V_vzero(), vo0_1 = Q6_V_vzero(), vo0_2 = Q6_V_vzero(), vo0_3 = Q6_V_vzero();
                HVX_Vector vo1_0 = Q6_V_vzero(), vo1_1 = Q6_V_vzero(), vo1_2 = Q6_V_vzero(), vo1_3 = Q6_V_vzero();
                uint32_t tt = 0u;
                for (; tt + 1u <= pos; tt += 2u) {
                    HVX_Vector vw0a = erhai_hvx_splat_f32(scores[tt]);
                    HVX_Vector vw1a = erhai_hvx_splat_f32(scores1_stack[tt]);
                    HVX_Vector vw0b = erhai_hvx_splat_f32(scores[tt + 1u]);
                    HVX_Vector vw1b = erhai_hvx_splat_f32(scores1_stack[tt + 1u]);
                    const uint16_t *vta = !j->is_paged ? (j->v_cache + (size_t)tt * j->kv_dim + kv_off) : erhai_attn_kv_ptr(j, 1u, tt, kv_off);
                    const uint16_t *vtb = !j->is_paged ? (vta + j->kv_dim) : erhai_attn_kv_ptr(j, 1u, tt + 1u, kv_off);
                    HVX_Vector vv0, vv1, vv2, vv3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vta + 0u),  &vv0, &vv1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vta + 64u), &vv2, &vv3);
                    HVX_Vector p0_0 = Q6_Vqf32_vmpy_VsfVsf(vw0a, vv0);
                    HVX_Vector p0_1 = Q6_Vqf32_vmpy_VsfVsf(vw0a, vv1);
                    HVX_Vector p0_2 = Q6_Vqf32_vmpy_VsfVsf(vw0a, vv2);
                    HVX_Vector p0_3 = Q6_Vqf32_vmpy_VsfVsf(vw0a, vv3);
                    HVX_Vector p1_0 = Q6_Vqf32_vmpy_VsfVsf(vw1a, vv0);
                    HVX_Vector p1_1 = Q6_Vqf32_vmpy_VsfVsf(vw1a, vv1);
                    HVX_Vector p1_2 = Q6_Vqf32_vmpy_VsfVsf(vw1a, vv2);
                    HVX_Vector p1_3 = Q6_Vqf32_vmpy_VsfVsf(vw1a, vv3);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vtb + 0u),  &vv0, &vv1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vtb + 64u), &vv2, &vv3);
                    vo0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_0, Q6_Vqf32_vadd_Vqf32Vqf32(p0_0, Q6_Vqf32_vmpy_VsfVsf(vw0b, vv0)));
                    vo0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_1, Q6_Vqf32_vadd_Vqf32Vqf32(p0_1, Q6_Vqf32_vmpy_VsfVsf(vw0b, vv1)));
                    vo0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_2, Q6_Vqf32_vadd_Vqf32Vqf32(p0_2, Q6_Vqf32_vmpy_VsfVsf(vw0b, vv2)));
                    vo0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_3, Q6_Vqf32_vadd_Vqf32Vqf32(p0_3, Q6_Vqf32_vmpy_VsfVsf(vw0b, vv3)));
                    vo1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_0, Q6_Vqf32_vadd_Vqf32Vqf32(p1_0, Q6_Vqf32_vmpy_VsfVsf(vw1b, vv0)));
                    vo1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_1, Q6_Vqf32_vadd_Vqf32Vqf32(p1_1, Q6_Vqf32_vmpy_VsfVsf(vw1b, vv1)));
                    vo1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_2, Q6_Vqf32_vadd_Vqf32Vqf32(p1_2, Q6_Vqf32_vmpy_VsfVsf(vw1b, vv2)));
                    vo1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_3, Q6_Vqf32_vadd_Vqf32Vqf32(p1_3, Q6_Vqf32_vmpy_VsfVsf(vw1b, vv3)));
                }
                if (tt <= pos) {
                    HVX_Vector vw0 = erhai_hvx_splat_f32(scores[tt]);
                    HVX_Vector vw1 = erhai_hvx_splat_f32(scores1_stack[tt]);
                    const uint16_t *vt = !j->is_paged ? (j->v_cache + (size_t)tt * j->kv_dim + kv_off) : erhai_attn_kv_ptr(j, 1u, tt, kv_off);
                    HVX_Vector vv0, vv1, vv2, vv3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 0u),  &vv0, &vv1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 64u), &vv2, &vv3);
                    vo0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_0, Q6_Vqf32_vmpy_VsfVsf(vw0, vv0));
                    vo0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_1, Q6_Vqf32_vmpy_VsfVsf(vw0, vv1));
                    vo0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_2, Q6_Vqf32_vmpy_VsfVsf(vw0, vv2));
                    vo0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_3, Q6_Vqf32_vmpy_VsfVsf(vw0, vv3));
                    vo1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_0, Q6_Vqf32_vmpy_VsfVsf(vw1, vv0));
                    vo1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_1, Q6_Vqf32_vmpy_VsfVsf(vw1, vv1));
                    vo1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_2, Q6_Vqf32_vmpy_VsfVsf(vw1, vv2));
                    vo1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_3, Q6_Vqf32_vmpy_VsfVsf(vw1, vv3));
                }
                *(HVX_Vector *)(oh  + 0u) = Q6_Vsf_equals_Vqf32(vo0_0);
                *(HVX_Vector *)(oh  + 32u) = Q6_Vsf_equals_Vqf32(vo0_1);
                *(HVX_Vector *)(oh  + 64u) = Q6_Vsf_equals_Vqf32(vo0_2);
                *(HVX_Vector *)(oh  + 96u) = Q6_Vsf_equals_Vqf32(vo0_3);
                *(HVX_Vector *)(oh1 + 0u) = Q6_Vsf_equals_Vqf32(vo1_0);
                *(HVX_Vector *)(oh1 + 32u) = Q6_Vsf_equals_Vqf32(vo1_1);
                *(HVX_Vector *)(oh1 + 64u) = Q6_Vsf_equals_Vqf32(vo1_2);
                *(HVX_Vector *)(oh1 + 96u) = Q6_Vsf_equals_Vqf32(vo1_3);
                h++;
                continue;
            }
            HVX_Vector vq0 = *(const HVX_Vector *)(qh + 0u);
            HVX_Vector vq1 = *(const HVX_Vector *)(qh + 32u);
            HVX_Vector vq2 = *(const HVX_Vector *)(qh + 64u);
            HVX_Vector vq3 = *(const HVX_Vector *)(qh + 96u);
            float max_s = -1e30f;
            for (uint32_t t = 0; t <= pos; ++t) {
                const uint16_t *kt = erhai_attn_kv_ptr(j, 0u, t, kv_off);
                HVX_Vector vk0, vk1, vk2, vk3;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt + 0u),  &vk0, &vk1);
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt + 64u), &vk2, &vk3);
                HVX_Vector vdot0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vq0, vk0),
                    Q6_Vqf32_vmpy_VsfVsf(vq1, vk1));
                HVX_Vector vdot1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vq2, vk2),
                    Q6_Vqf32_vmpy_VsfVsf(vq3, vk3));
                float s = erhai_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(vdot0, vdot1)) * inv_sqrt_hd;
                scores[t] = s;
                if (s > max_s) max_s = s;
            }
            erhai_hvx_softmax_inplace(scores, seq_len, max_s);
            HVX_Vector vo0 = Q6_V_vzero();
            HVX_Vector vo1 = Q6_V_vzero();
            HVX_Vector vo2 = Q6_V_vzero();
            HVX_Vector vo3 = Q6_V_vzero();
            for (uint32_t t = 0; t <= pos; ++t) {
                HVX_Vector vw = erhai_hvx_splat_f32(scores[t]);
                const uint16_t *vt = erhai_attn_kv_ptr(j, 1u, t, kv_off);
                HVX_Vector vv0, vv1, vv2, vv3;
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 0u),  &vv0, &vv1);
                erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 64u), &vv2, &vv3);
                vo0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0, Q6_Vqf32_vmpy_VsfVsf(vw, vv0));
                vo1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1, Q6_Vqf32_vmpy_VsfVsf(vw, vv1));
                vo2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2, Q6_Vqf32_vmpy_VsfVsf(vw, vv2));
                vo3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3, Q6_Vqf32_vmpy_VsfVsf(vw, vv3));
            }
            *(HVX_Vector *)(oh + 0u)  = Q6_Vsf_equals_Vqf32(vo0);
            *(HVX_Vector *)(oh + 32u) = Q6_Vsf_equals_Vqf32(vo1);
            *(HVX_Vector *)(oh + 64u) = Q6_Vsf_equals_Vqf32(vo2);
            *(HVX_Vector *)(oh + 96u) = Q6_Vsf_equals_Vqf32(vo3);
            continue;
        }
#endif
        float max_s = -1e30f;
        for (uint32_t t = 0; t <= pos; ++t) {
            const uint16_t *kt = erhai_attn_kv_ptr(j, 0u, t, kv_off);
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * erhai_fp16_fast(kt[d]);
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
        for (uint32_t d = 0; d < hd; ++d) oh[d] = 0.0f;
        for (uint32_t t = 0; t <= pos; ++t) {
            float w = scores[t] * inv_e;
            const uint16_t *vt = erhai_attn_kv_ptr(j, 1u, t, kv_off);
            for (uint32_t d = 0; d < hd; ++d) oh[d] += w * erhai_fp16_fast(vt[d]);
        }
    }
}

/* 5b. Batched 6-Thread + HVX 4-Token Q-Tiled Causal Prefill Attention (single dispatch per btok) */
typedef struct {
    float *const   *q_rows;
    float *const   *att_rows;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    const uint16_t *paged_pool;
    const int32_t  *page_table;
    size_t          page_elems;
    uint32_t        is_paged;
    float          *scores_all;
    uint32_t        n_heads;
    uint32_t        kv_group;
    uint32_t        hd;
    uint32_t        kv_dim;
    uint32_t        max_seq;
    uint32_t        pos_base;
    uint32_t        btok;
    float           inv_sqrt_hd;
} erhai_prefill_attn_job_t;

static __attribute__((noinline)) void erhai_prefill_attn_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_prefill_attn_job_t *pj = (erhai_prefill_attn_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(pj->n_heads + nth - 1u, nth);
    uint32_t h0 = tid * chunk;
    uint32_t h1 = h0 + chunk;
    if (h0 >= pj->n_heads) return;
    if (h1 > pj->n_heads) h1 = pj->n_heads;

    erhai_attn_job_t kv_view;
    kv_view.k_cache = pj->k_cache;
    kv_view.v_cache = pj->v_cache;
    kv_view.paged_pool = pj->paged_pool;
    kv_view.page_table = pj->page_table;
    kv_view.page_elems = pj->page_elems;
    kv_view.is_paged = pj->is_paged;
    kv_view.kv_dim = pj->kv_dim;

    uint32_t hd = pj->hd;
    uint32_t kv_group = pj->kv_group;
    float inv_sqrt_hd = pj->inv_sqrt_hd;
    uint32_t btok = pj->btok;
    uint32_t pos_base = pj->pos_base;
    float *scores0 = pj->scores_all + (size_t)tid * 4u * pj->max_seq;

    for (uint32_t h = h0; h < h1; ++h) {
        uint32_t kvh = 0u;
        {
            uint32_t rem = h;
            while (rem >= kv_group) { rem -= kv_group; kvh++; }
        }
        size_t kv_off = (size_t)kvh * hd;
        size_t q_off = (size_t)h * hd;

#ifdef __hexagon__
        if (hd == 128u) {
            float *sc1 = scores0 + pj->max_seq;
            float *sc2 = scores0 + 2u * pj->max_seq;
            float *sc3 = scores0 + 3u * pj->max_seq;
            uint32_t ti = 0u;
            for (; ti + 4u <= btok; ti += 4u) {
                uint32_t p0 = pos_base + ti;
                uint32_t p3 = p0 + 3u;
                const float *q0 = pj->q_rows[ti + 0u] + q_off;
                const float *q1 = pj->q_rows[ti + 1u] + q_off;
                const float *q2 = pj->q_rows[ti + 2u] + q_off;
                const float *q3 = pj->q_rows[ti + 3u] + q_off;
                HVX_Vector vq0_0 = *(const HVX_Vector *)(q0 + 0u),  vq0_1 = *(const HVX_Vector *)(q0 + 32u);
                HVX_Vector vq0_2 = *(const HVX_Vector *)(q0 + 64u), vq0_3 = *(const HVX_Vector *)(q0 + 96u);
                HVX_Vector vq1_0 = *(const HVX_Vector *)(q1 + 0u),  vq1_1 = *(const HVX_Vector *)(q1 + 32u);
                HVX_Vector vq1_2 = *(const HVX_Vector *)(q1 + 64u), vq1_3 = *(const HVX_Vector *)(q1 + 96u);
                HVX_Vector vq2_0 = *(const HVX_Vector *)(q2 + 0u),  vq2_1 = *(const HVX_Vector *)(q2 + 32u);
                HVX_Vector vq2_2 = *(const HVX_Vector *)(q2 + 64u), vq2_3 = *(const HVX_Vector *)(q2 + 96u);
                HVX_Vector vq3_0 = *(const HVX_Vector *)(q3 + 0u),  vq3_1 = *(const HVX_Vector *)(q3 + 32u);
                HVX_Vector vq3_2 = *(const HVX_Vector *)(q3 + 64u), vq3_3 = *(const HVX_Vector *)(q3 + 96u);

                float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                for (uint32_t kvt = 0u; kvt <= p3; ++kvt) {
                    const uint16_t *kt = erhai_attn_kv_ptr(&kv_view, 0u, kvt, kv_off);
                    HVX_Vector vk0, vk1, vk2, vk3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt + 0u),  &vk0, &vk1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt + 64u), &vk2, &vk3);
                    HVX_Vector d0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq0_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq0_3, vk3)));
                    HVX_Vector d1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq1_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq1_3, vk3)));
                    HVX_Vector d2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq2_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq2_3, vk3)));
                    HVX_Vector d3 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3_0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq3_1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3_2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq3_3, vk3)));
                    float r4[4];
                    erhai_hvx_reduce4_qf32_store(d0, d1, d2, d3, r4);
                    float s0 = r4[0] * inv_sqrt_hd, s1 = r4[1] * inv_sqrt_hd;
                    float s2 = r4[2] * inv_sqrt_hd, s3 = r4[3] * inv_sqrt_hd;
                    if (kvt <= p0)      { scores0[kvt] = s0; if (s0 > m0) m0 = s0; }
                    if (kvt <= p0 + 1u) { sc1[kvt]     = s1; if (s1 > m1) m1 = s1; }
                    if (kvt <= p0 + 2u) { sc2[kvt]     = s2; if (s2 > m2) m2 = s2; }
                    sc3[kvt] = s3; if (s3 > m3) m3 = s3;
                }
                erhai_hvx_softmax_inplace(scores0, p0 + 1u, m0);
                erhai_hvx_softmax_inplace(sc1,     p0 + 2u, m1);
                erhai_hvx_softmax_inplace(sc2,     p0 + 3u, m2);
                erhai_hvx_softmax_inplace(sc3,     p0 + 4u, m3);
                scores0[p0 + 1u] = 0.0f; scores0[p0 + 2u] = 0.0f; scores0[p0 + 3u] = 0.0f;
                sc1[p0 + 2u] = 0.0f;     sc1[p0 + 3u] = 0.0f;
                sc2[p0 + 3u] = 0.0f;

                HVX_Vector vo0_0 = Q6_V_vzero(), vo0_1 = Q6_V_vzero(), vo0_2 = Q6_V_vzero(), vo0_3 = Q6_V_vzero();
                HVX_Vector vo1_0 = Q6_V_vzero(), vo1_1 = Q6_V_vzero(), vo1_2 = Q6_V_vzero(), vo1_3 = Q6_V_vzero();
                HVX_Vector vo2_0 = Q6_V_vzero(), vo2_1 = Q6_V_vzero(), vo2_2 = Q6_V_vzero(), vo2_3 = Q6_V_vzero();
                HVX_Vector vo3_0 = Q6_V_vzero(), vo3_1 = Q6_V_vzero(), vo3_2 = Q6_V_vzero(), vo3_3 = Q6_V_vzero();
                for (uint32_t kvt = 0u; kvt <= p3; ++kvt) {
                    const uint16_t *vt = erhai_attn_kv_ptr(&kv_view, 1u, kvt, kv_off);
                    HVX_Vector vv0, vv1, vv2, vv3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 0u),  &vv0, &vv1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 64u), &vv2, &vv3);
                    HVX_Vector vw0 = erhai_hvx_splat_f32(scores0[kvt]);
                    HVX_Vector vw1 = erhai_hvx_splat_f32(sc1[kvt]);
                    HVX_Vector vw2 = erhai_hvx_splat_f32(sc2[kvt]);
                    HVX_Vector vw3 = erhai_hvx_splat_f32(sc3[kvt]);
                    vo0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_0, Q6_Vqf32_vmpy_VsfVsf(vw0, vv0));
                    vo0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_1, Q6_Vqf32_vmpy_VsfVsf(vw0, vv1));
                    vo0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_2, Q6_Vqf32_vmpy_VsfVsf(vw0, vv2));
                    vo0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0_3, Q6_Vqf32_vmpy_VsfVsf(vw0, vv3));
                    vo1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_0, Q6_Vqf32_vmpy_VsfVsf(vw1, vv0));
                    vo1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_1, Q6_Vqf32_vmpy_VsfVsf(vw1, vv1));
                    vo1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_2, Q6_Vqf32_vmpy_VsfVsf(vw1, vv2));
                    vo1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1_3, Q6_Vqf32_vmpy_VsfVsf(vw1, vv3));
                    vo2_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2_0, Q6_Vqf32_vmpy_VsfVsf(vw2, vv0));
                    vo2_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2_1, Q6_Vqf32_vmpy_VsfVsf(vw2, vv1));
                    vo2_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2_2, Q6_Vqf32_vmpy_VsfVsf(vw2, vv2));
                    vo2_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2_3, Q6_Vqf32_vmpy_VsfVsf(vw2, vv3));
                    vo3_0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3_0, Q6_Vqf32_vmpy_VsfVsf(vw3, vv0));
                    vo3_1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3_1, Q6_Vqf32_vmpy_VsfVsf(vw3, vv1));
                    vo3_2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3_2, Q6_Vqf32_vmpy_VsfVsf(vw3, vv2));
                    vo3_3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3_3, Q6_Vqf32_vmpy_VsfVsf(vw3, vv3));
                }
                float *o0 = pj->att_rows[ti + 0u] + q_off;
                float *o1 = pj->att_rows[ti + 1u] + q_off;
                float *o2 = pj->att_rows[ti + 2u] + q_off;
                float *o3 = pj->att_rows[ti + 3u] + q_off;
                *(HVX_Vector *)(o0 + 0u) = Q6_Vsf_equals_Vqf32(vo0_0); *(HVX_Vector *)(o0 + 32u) = Q6_Vsf_equals_Vqf32(vo0_1);
                *(HVX_Vector *)(o0 + 64u) = Q6_Vsf_equals_Vqf32(vo0_2); *(HVX_Vector *)(o0 + 96u) = Q6_Vsf_equals_Vqf32(vo0_3);
                *(HVX_Vector *)(o1 + 0u) = Q6_Vsf_equals_Vqf32(vo1_0); *(HVX_Vector *)(o1 + 32u) = Q6_Vsf_equals_Vqf32(vo1_1);
                *(HVX_Vector *)(o1 + 64u) = Q6_Vsf_equals_Vqf32(vo1_2); *(HVX_Vector *)(o1 + 96u) = Q6_Vsf_equals_Vqf32(vo1_3);
                *(HVX_Vector *)(o2 + 0u) = Q6_Vsf_equals_Vqf32(vo2_0); *(HVX_Vector *)(o2 + 32u) = Q6_Vsf_equals_Vqf32(vo2_1);
                *(HVX_Vector *)(o2 + 64u) = Q6_Vsf_equals_Vqf32(vo2_2); *(HVX_Vector *)(o2 + 96u) = Q6_Vsf_equals_Vqf32(vo2_3);
                *(HVX_Vector *)(o3 + 0u) = Q6_Vsf_equals_Vqf32(vo3_0); *(HVX_Vector *)(o3 + 32u) = Q6_Vsf_equals_Vqf32(vo3_1);
                *(HVX_Vector *)(o3 + 64u) = Q6_Vsf_equals_Vqf32(vo3_2); *(HVX_Vector *)(o3 + 96u) = Q6_Vsf_equals_Vqf32(vo3_3);
            }
            for (; ti < btok; ++ti) {
                uint32_t pos = pos_base + ti;
                const float *qh = pj->q_rows[ti] + q_off;
                float *oh = pj->att_rows[ti] + q_off;
                HVX_Vector vq0 = *(const HVX_Vector *)(qh + 0u),  vq1 = *(const HVX_Vector *)(qh + 32u);
                HVX_Vector vq2 = *(const HVX_Vector *)(qh + 64u), vq3 = *(const HVX_Vector *)(qh + 96u);
                float max_s = -1e30f;
                for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                    const uint16_t *kt = erhai_attn_kv_ptr(&kv_view, 0u, kvt, kv_off);
                    HVX_Vector vk0, vk1, vk2, vk3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt + 0u),  &vk0, &vk1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(kt + 64u), &vk2, &vk3);
                    HVX_Vector d = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq1, vk1)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2, vk2), Q6_Vqf32_vmpy_VsfVsf(vq3, vk3)));
                    float s = erhai_hvx_reduce_qf32(d) * inv_sqrt_hd;
                    scores0[kvt] = s;
                    if (s > max_s) max_s = s;
                }
                erhai_hvx_softmax_inplace(scores0, pos + 1u, max_s);
                HVX_Vector vo0 = Q6_V_vzero(), vo1 = Q6_V_vzero(), vo2 = Q6_V_vzero(), vo3 = Q6_V_vzero();
                for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                    HVX_Vector vw = erhai_hvx_splat_f32(scores0[kvt]);
                    const uint16_t *vt = erhai_attn_kv_ptr(&kv_view, 1u, kvt, kv_off);
                    HVX_Vector vv0, vv1, vv2, vv3;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 0u),  &vv0, &vv1);
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)(vt + 64u), &vv2, &vv3);
                    vo0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0, Q6_Vqf32_vmpy_VsfVsf(vw, vv0));
                    vo1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1, Q6_Vqf32_vmpy_VsfVsf(vw, vv1));
                    vo2 = Q6_Vqf32_vadd_Vqf32Vqf32(vo2, Q6_Vqf32_vmpy_VsfVsf(vw, vv2));
                    vo3 = Q6_Vqf32_vadd_Vqf32Vqf32(vo3, Q6_Vqf32_vmpy_VsfVsf(vw, vv3));
                }
                *(HVX_Vector *)(oh + 0u) = Q6_Vsf_equals_Vqf32(vo0); *(HVX_Vector *)(oh + 32u) = Q6_Vsf_equals_Vqf32(vo1);
                *(HVX_Vector *)(oh + 64u) = Q6_Vsf_equals_Vqf32(vo2); *(HVX_Vector *)(oh + 96u) = Q6_Vsf_equals_Vqf32(vo3);
            }
            continue;
        }
#endif
        for (uint32_t ti = 0u; ti < btok; ++ti) {
            uint32_t pos = pos_base + ti;
            const float *qh = pj->q_rows[ti] + q_off;
            float *oh = pj->att_rows[ti] + q_off;
#ifdef __hexagon__
            if (hd == 64u) {
                HVX_Vector vq0 = *(const HVX_Vector *)(qh + 0u), vq1 = *(const HVX_Vector *)(qh + 32u);
                float max_s = -1e30f;
                for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                    const uint16_t *kt = erhai_attn_kv_ptr(&kv_view, 0u, kvt, kv_off);
                    HVX_Vector vk0, vk1;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)kt, &vk0, &vk1);
                    HVX_Vector d = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0, vk0), Q6_Vqf32_vmpy_VsfVsf(vq1, vk1));
                    float s = erhai_hvx_reduce_qf32(d) * inv_sqrt_hd;
                    scores0[kvt] = s;
                    if (s > max_s) max_s = s;
                }
                erhai_hvx_softmax_inplace(scores0, pos + 1u, max_s);
                HVX_Vector vo0 = Q6_V_vzero(), vo1 = Q6_V_vzero();
                for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                    HVX_Vector vw = erhai_hvx_splat_f32(scores0[kvt]);
                    const uint16_t *vt = erhai_attn_kv_ptr(&kv_view, 1u, kvt, kv_off);
                    HVX_Vector vv0, vv1;
                    erhai_hvx_fp16_to_f32_pair(*(const erhai_hvx_u_t *)vt, &vv0, &vv1);
                    vo0 = Q6_Vqf32_vadd_Vqf32Vqf32(vo0, Q6_Vqf32_vmpy_VsfVsf(vw, vv0));
                    vo1 = Q6_Vqf32_vadd_Vqf32Vqf32(vo1, Q6_Vqf32_vmpy_VsfVsf(vw, vv1));
                }
                *(HVX_Vector *)(oh + 0u) = Q6_Vsf_equals_Vqf32(vo0);
                *(HVX_Vector *)(oh + 32u) = Q6_Vsf_equals_Vqf32(vo1);
                continue;
            }
#endif
            float max_s = -1e30f;
            for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                const uint16_t *kt = erhai_attn_kv_ptr(&kv_view, 0u, kvt, kv_off);
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; ++d) dot += qh[d] * erhai_fp16_fast(kt[d]);
                float s = dot * inv_sqrt_hd;
                scores0[kvt] = s;
                if (s > max_s) max_s = s;
            }
            float esum = 0.0f;
            for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                float e = erhai_expf(scores0[kvt] - max_s);
                scores0[kvt] = e;
                esum += e;
            }
            float inv_e = erhai_rcpf_pos(esum);
            for (uint32_t d = 0u; d < hd; ++d) oh[d] = 0.0f;
            for (uint32_t kvt = 0u; kvt <= pos; ++kvt) {
                float w = scores0[kvt] * inv_e;
                const uint16_t *vt = erhai_attn_kv_ptr(&kv_view, 1u, kvt, kv_off);
                for (uint32_t d = 0u; d < hd; ++d) oh[d] += w * erhai_fp16_fast(vt[d]);
            }
        }
    }
}

/* 6. 6-Thread + 2x-Unrolled HVX SwiGLU: gate[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i] */
typedef struct {
    float       *gate;
    const float *up;
    uint32_t     hidden;
} erhai_swiglu_job_t;

static void erhai_swiglu_range(float *gate, const float *up, uint32_t i0, uint32_t i1) {
#ifdef __hexagon__
    HVX_Vector v_sign    = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector v_one     = erhai_hvx_splat_f32(1.0f);
    HVX_Vector v_two     = erhai_hvx_splat_f32(2.0f);
    HVX_Vector v_rcp_mag = Q6_V_vsplat_R(0x7EF127EA);

    uint32_t i = i0;
    for (; i + 64u <= i1; i += 64u) {
        if (i + 256u < i1) {
            erhai_l2fetch_1d(gate + i + 256u, 256u);
            erhai_l2fetch_1d(up + i + 256u, 256u);
        }
        HVX_Vector vg0 = *(const HVX_Vector *)(gate + i);
        HVX_Vector vu0 = *(const HVX_Vector *)(up + i);
        HVX_Vector vg1 = *(const HVX_Vector *)(gate + i + 32u);
        HVX_Vector vu1 = *(const HVX_Vector *)(up + i + 32u);
        HVX_Vector vexp0 = erhai_hvx_expf_v(Q6_V_vxor_VV(vg0, v_sign));
        HVX_Vector vexp1 = erhai_hvx_expf_v(Q6_V_vxor_VV(vg1, v_sign));
        HVX_Vector vd0 = erhai_hvx_vadd_sf(v_one, vexp0);
        HVX_Vector vd1 = erhai_hvx_vadd_sf(v_one, vexp1);
        HVX_Vector vy0 = Q6_Vw_vsub_VwVw(v_rcp_mag, vd0);
        HVX_Vector vy1 = Q6_Vw_vsub_VwVw(v_rcp_mag, vd1);
        vy0 = erhai_hvx_vmpy_sf(vy0, erhai_hvx_vsub_sf(v_two, erhai_hvx_vmpy_sf(vd0, vy0)));
        vy1 = erhai_hvx_vmpy_sf(vy1, erhai_hvx_vsub_sf(v_two, erhai_hvx_vmpy_sf(vd1, vy1)));
        vy0 = erhai_hvx_vmpy_sf(vy0, erhai_hvx_vsub_sf(v_two, erhai_hvx_vmpy_sf(vd0, vy0)));
        vy1 = erhai_hvx_vmpy_sf(vy1, erhai_hvx_vsub_sf(v_two, erhai_hvx_vmpy_sf(vd1, vy1)));
        *(HVX_Vector *)(gate + i)       = erhai_hvx_vmpy_sf(erhai_hvx_vmpy_sf(vg0, vy0), vu0);
        *(HVX_Vector *)(gate + i + 32u) = erhai_hvx_vmpy_sf(erhai_hvx_vmpy_sf(vg1, vy1), vu1);
    }
    for (; i < i1; i += 32u) {
        HVX_Vector vg = *(const HVX_Vector *)(gate + i);
        HVX_Vector vu = *(const HVX_Vector *)(up + i);
        HVX_Vector vexp = erhai_hvx_expf_v(Q6_V_vxor_VV(vg, v_sign));
        HVX_Vector vd = erhai_hvx_vadd_sf(v_one, vexp);
        HVX_Vector vy = Q6_Vw_vsub_VwVw(v_rcp_mag, vd);
        vy = erhai_hvx_vmpy_sf(vy, erhai_hvx_vsub_sf(v_two, erhai_hvx_vmpy_sf(vd, vy)));
        vy = erhai_hvx_vmpy_sf(vy, erhai_hvx_vsub_sf(v_two, erhai_hvx_vmpy_sf(vd, vy)));
        *(HVX_Vector *)(gate + i) = erhai_hvx_vmpy_sf(erhai_hvx_vmpy_sf(vg, vy), vu);
    }
#else
    for (uint32_t i = i0; i < i1; ++i) {
        float g = gate[i];
        float silu = g * erhai_rcpf_pos(1.0f + erhai_expf(-g));
        gate[i] = silu * up[i];
    }
#endif
}

static __attribute__((noinline)) void erhai_swiglu_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_swiglu_job_t *j = (erhai_swiglu_job_t *)vctx;
    uint32_t nvec = j->hidden >> 5;
    uint32_t vchunk = erhai_div_1to6(nvec + nth - 1u, nth);
    uint32_t v0 = tid * vchunk;
    uint32_t v1 = v0 + vchunk;
    if (v0 >= nvec) return;
    if (v1 > nvec) v1 = nvec;
    erhai_swiglu_range(j->gate, j->up, v0 << 5, v1 << 5);
}

/* ---- N6-4 Helpers: LUT Activation Prep, Paged KV-Cache Binding, Dynamic LoRA ---- */
static inline uintptr_t align128(uintptr_t p) {
    return (p + 127u) & ~(uintptr_t)127u;
}

typedef struct {
    const float *src;
    uint16_t    *dst_eo;
    uint32_t     K;
} erhai_prep_hf_eo_job_t;

/* erhai_hvx_f32_to_u16w moved above near HVX fp16 helpers */

static void erhai_prep_hf_eo_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_prep_hf_eo_job_t *j = (erhai_prep_hf_eo_job_t *)vctx;
    uint32_t n128 = j->K >> 7;
    uint32_t per = erhai_div_1to4(n128 + nth - 1u, nth);
    uint32_t b0 = tid * per;
    uint32_t b1 = b0 + per;
    if (b0 >= n128) return;
    if (b1 > n128) b1 = n128;
    for (uint32_t b = b0; b < b1; ++b) {
        const float *sp = j->src + ((size_t)b << 7);
        uint16_t *dp = j->dst_eo + ((size_t)b << 7);
#ifdef __hexagon__
        HVX_Vector f0 = *(const HVX_Vector *)(sp + 0u);
        HVX_Vector f1 = *(const HVX_Vector *)(sp + 32u);
        HVX_Vector f2 = *(const HVX_Vector *)(sp + 64u);
        HVX_Vector f3 = *(const HVX_Vector *)(sp + 96u);
        HVX_VectorPair d01 = Q6_W_vdeal_VVR(f1, f0, -4);
        HVX_VectorPair d23 = Q6_W_vdeal_VVR(f3, f2, -4);
        *(HVX_Vector *)(dp + 0u)  = Q6_Vh_vpacke_VwVw(erhai_hvx_f32_to_u16w(Q6_V_lo_W(d23)), erhai_hvx_f32_to_u16w(Q6_V_lo_W(d01)));
        *(HVX_Vector *)(dp + 64u) = Q6_Vh_vpacke_VwVw(erhai_hvx_f32_to_u16w(Q6_V_hi_W(d23)), erhai_hvx_f32_to_u16w(Q6_V_hi_W(d01)));
#else
        for (uint32_t i = 0u; i < 64u; ++i) {
            dp[i]       = erhai_fp32_to_fp16(sp[i << 1]);
            dp[64u + i] = erhai_fp32_to_fp16(sp[(i << 1) + 1u]);
        }
#endif
    }
}

static void erhai_skel_prep_act_mt(erhai_llm_ctx_t *c, const float *src,
                                   float *scales_out, int8_t *qs_out,
                                   int8_t *q4_lo_out, int8_t *q4_hi_out,
                                   int32_t *q4_neg8_out, uint32_t K,
                                   uint32_t quant_type, uint32_t nthreads) {
    if (quant_type == ERHAI_QUANT_LUT4) {
        c->lut_x_f32 = src;
        if (c->lut_x_hf_eo && (K & 127u) == 0u) {
            erhai_prep_hf_eo_job_t job = { src, c->lut_x_hf_eo, K };
            erhai_pool_dispatch(c, erhai_prep_hf_eo_worker, &job, nthreads);
        }
        return;
    }
    if (quant_type == ERHAI_QUANT_LUT2) {
        c->lut_x_f32 = src;
        erhai_skel_quantize_q8_0_mt(c, src, scales_out, qs_out, q4_lo_out, q4_hi_out, NULL, K, nthreads);
        return;
    }
    erhai_skel_quantize_q8_0_mt(c, src, scales_out, qs_out, q4_lo_out, q4_hi_out, q4_neg8_out, K, nthreads);
    uint32_t nb = K >> 5;
    uint32_t nb_pad = (nb + 31u) & ~31u;
    for (uint32_t bi = nb; bi < nb_pad; ++bi) {
        scales_out[bi] = 0.0f;
    }
}

static inline void erhai_kv_store_fp16(uint16_t *dst, const float *src, uint32_t n) {
    uint32_t i = 0u;
#ifdef __hexagon__
    for (; i + 64u <= n; i += 64u) {
        HVX_Vector f0 = *(const erhai_hvx_u_t *)(src + i);
        HVX_Vector f1 = *(const erhai_hvx_u_t *)(src + i + 32u);
        HVX_Vector h0 = erhai_hvx_f32_to_u16w(f0);
        HVX_Vector h1 = erhai_hvx_f32_to_u16w(f1);
        *(erhai_hvx_u_t *)(dst + i) = Q6_Vh_vpacke_VwVw(h1, h0);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = erhai_fp32_to_fp16(src[i]);
    }
}

static int erhai_kv_store_and_bind(uint16_t *kv_buf, uint32_t is_paged,
                                   uint32_t layer, uint32_t max_seq,
                                   uint32_t kv_dim, uint32_t pos,
                                   const float *k_in, const float *v_in,
                                   erhai_attn_job_t *ajob) {
    if (!is_paged) {
        size_t kv_layer_stride = (size_t)2u * max_seq * kv_dim;
        uint16_t *k_cache = kv_buf + (size_t)layer * kv_layer_stride;
        uint16_t *v_cache = k_cache + (size_t)max_seq * kv_dim;
        uint16_t *k_dst = k_cache + (size_t)pos * kv_dim;
        uint16_t *v_dst = v_cache + (size_t)pos * kv_dim;
        erhai_kv_store_fp16(k_dst, k_in, kv_dim);
        erhai_kv_store_fp16(v_dst, v_in, kv_dim);
        ajob->is_paged = 0u;
        ajob->k_cache = k_cache;
        ajob->v_cache = v_cache;
        ajob->paged_pool = NULL;
        ajob->page_table = NULL;
        ajob->page_elems = 0u;
        return 0;
    }
    const erhai_kv_paged_hdr_t *hdr = (const erhai_kv_paged_hdr_t *)kv_buf;
    if (!hdr || hdr->magic != ERHAI_KV_PAGE_MAGIC ||
        hdr->page_tokens != ERHAI_KV_PAGE_TOKENS ||
        hdr->kv_dim != kv_dim || hdr->num_phys_pages == 0u ||
        hdr->max_logical_pages == 0u || (hdr->pool_byte_offset & 127u) != 0u) {
        return -22;
    }
    uint32_t lp_max = pos >> 4;
    if (lp_max >= hdr->max_logical_pages) return -22;
    uint32_t tbl_layer = hdr->shared_layers ? 0u : layer;
    if (tbl_layer >= hdr->n_layers) return -22;
    const int32_t *pt = (const int32_t *)((const uint8_t *)kv_buf + sizeof(erhai_kv_paged_hdr_t))
                      + (size_t)tbl_layer * hdr->max_logical_pages;
    for (uint32_t lp = 0u; lp <= lp_max; ++lp) {
        int32_t pp = pt[lp];
        if (pp < 0 || (uint32_t)pp >= hdr->num_phys_pages) return -22;
    }
    uint32_t pp_cur = (uint32_t)pt[lp_max];
    uint32_t slot = pos & 15u;
    size_t page_elems = (size_t)ERHAI_KV_PAGE_TOKENS * kv_dim;
    uint16_t *pool = (uint16_t *)((uint8_t *)kv_buf + hdr->pool_byte_offset);
    uint16_t *k_dst = pool + (size_t)pp_cur * 2u * page_elems + (size_t)slot * kv_dim;
    uint16_t *v_dst = pool + (size_t)pp_cur * 2u * page_elems + page_elems + (size_t)slot * kv_dim;
    erhai_kv_store_fp16(k_dst, k_in, kv_dim);
    erhai_kv_store_fp16(v_dst, v_in, kv_dim);
    ajob->is_paged = 1u;
    ajob->k_cache = NULL;
    ajob->v_cache = NULL;
    ajob->paged_pool = pool;
    ajob->page_table = pt;
    ajob->page_elems = page_elems;
    return 0;
}

/* ---- Parallel Prefill NonGEMM Workers (6-Thread Batched) ---- */
typedef struct {
    float *const *x_rows;
    float *const *out_rows;
    const float  *w;
    uint32_t      btok;
    uint32_t      dim;
    float         inv_dim;
    float         eps;
} erhai_prefill_rmsnorm_job_t;

static __attribute__((noinline)) void erhai_prefill_rmsnorm_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_prefill_rmsnorm_job_t *j = (erhai_prefill_rmsnorm_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->btok + nth - 1u, nth);
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= j->btok) return;
    if (t1 > j->btok) t1 = j->btok;
    for (uint32_t t = t0; t < t1; ++t) {
        erhai_skel_rmsnorm(j->x_rows[t], j->w, j->out_rows[t], j->dim, j->inv_dim, j->eps);
    }
}

typedef struct {
    float *const *q_rows;
    float *const *k_rows;
    float *const *v_rows;
    const float  *qb;
    const float  *kb;
    const float  *vb;
    uint32_t      btok;
    uint32_t      dim;
    uint32_t      kv_dim;
} erhai_prefill_bias_job_t;

static __attribute__((noinline)) void erhai_prefill_bias_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_prefill_bias_job_t *j = (erhai_prefill_bias_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->btok + nth - 1u, nth);
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= j->btok) return;
    if (t1 > j->btok) t1 = j->btok;
    for (uint32_t t = t0; t < t1; ++t) {
        erhai_skel_bias_add(j->q_rows[t], j->qb, j->dim);
        erhai_skel_bias_add(j->k_rows[t], j->kb, j->kv_dim);
        erhai_skel_bias_add(j->v_rows[t], j->vb, j->kv_dim);
    }
}

typedef struct {
    float *const   *q_rows;
    float *const   *k_rows;
    float *const   *v_rows;
    const float    *rope_cos;
    const float    *rope_sin;
    uint16_t       *k_cache;
    uint16_t       *v_cache;
    uint16_t       *paged_pool;
    const int32_t  *page_table;
    size_t          page_elems;
    uint32_t        is_paged;
    uint32_t        rope_neox;
    uint32_t        btok;
    uint32_t        pos_base;
    uint32_t        n_heads;
    uint32_t        n_kv;
    uint32_t        hd;
    uint32_t        kv_dim;
} erhai_prefill_rope_kv_job_t;

static __attribute__((noinline)) void erhai_prefill_rope_kv_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_prefill_rope_kv_job_t *j = (erhai_prefill_rope_kv_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->btok + nth - 1u, nth);
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= j->btok) return;
    if (t1 > j->btok) t1 = j->btok;
    uint32_t half_hd = j->hd >> 1;
    for (uint32_t t = t0; t < t1; ++t) {
        uint32_t pos = j->pos_base + t;
        const float *rcos = j->rope_cos + (size_t)pos * half_hd;
        const float *rsin = j->rope_sin + (size_t)pos * half_hd;
        if (j->rope_neox) {
            erhai_skel_rope_heads_neox(j->q_rows[t], j->n_heads, j->hd, rcos, rsin);
            erhai_skel_rope_heads_neox(j->k_rows[t], j->n_kv, j->hd, rcos, rsin);
        } else {
            erhai_skel_rope_heads(j->q_rows[t], j->n_heads, j->hd, rcos, rsin);
            erhai_skel_rope_heads(j->k_rows[t], j->n_kv, j->hd, rcos, rsin);
        }
        uint16_t *k_dst, *v_dst;
        if (!j->is_paged) {
            k_dst = j->k_cache + (size_t)pos * j->kv_dim;
            v_dst = j->v_cache + (size_t)pos * j->kv_dim;
        } else {
            uint32_t pp = (uint32_t)j->page_table[pos >> 4];
            uint32_t slot = pos & 15u;
            k_dst = j->paged_pool + (size_t)pp * 2u * j->page_elems + (size_t)slot * j->kv_dim;
            v_dst = j->paged_pool + (size_t)pp * 2u * j->page_elems + j->page_elems + (size_t)slot * j->kv_dim;
        }
        erhai_kv_store_fp16(k_dst, j->k_rows[t], j->kv_dim);
        erhai_kv_store_fp16(v_dst, j->v_rows[t], j->kv_dim);
    }
}

typedef struct {
    float *const *x_rows;
    float *const *add_rows;
    uint32_t      btok;
    uint32_t      dim;
} erhai_prefill_residual_job_t;

static __attribute__((noinline)) void erhai_prefill_residual_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_prefill_residual_job_t *j = (erhai_prefill_residual_job_t *)vctx;
    uint32_t chunk = erhai_div_1to6(j->btok + nth - 1u, nth);
    uint32_t t0 = tid * chunk;
    uint32_t t1 = t0 + chunk;
    if (t0 >= j->btok) return;
    if (t1 > j->btok) t1 = j->btok;
    for (uint32_t t = t0; t < t1; ++t) {
        erhai_skel_residual_add(j->x_rows[t], j->add_rows[t], j->dim);
    }
}

/* ---- Fused Decode Gate + Up + SwiGLU + Q8_0 Activation Quant (Single Dispatch) ---- */
typedef struct {
    erhai_gemv_q_job_t gate_job;
    erhai_gemv_q_job_t up_job;
    float             *out_scales;
    int8_t            *out_qs;
    int8_t            *out_q4_lo;
    int8_t            *out_q4_hi;
    int32_t           *out_q4_neg8;
    uint32_t           do_quant;
} erhai_fused_ffn_up_job_t;

static void erhai_gemv_q_run_subrange(const erhai_gemv_q_job_t *j, uint32_t tid, uint32_t nth,
                                      uint32_t r0, uint32_t r1) {
    (void)tid; (void)nth;
    uint32_t nb = j->K >> 5;
    if (j->weight_layout == ERHAI_LAYOUT_V128_4ROW &&
        erhai_llm_can_v128_4row_quant(j->N, j->K, j->quant_type) &&
        (r0 & 3u) == 0u && (r1 & 3u) == 0u) {
        uint32_t g0 = r0 >> 2;
        uint32_t g1 = r1 >> 2;
        uint32_t n_chunks = nb >> 5;
        uint32_t tail_sub = (nb & 31u) >> 3;
        if (j->quant_type == ERHAI_QUANT_Q4_0) {
#ifdef __hexagon__
            erhai_gemv_q4_v128_hvx(j, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 2304u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q4_0);
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t ci = 0u; ci < total_c; ++ci) {
                    const uint8_t *cp = gp + (size_t)ci * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = ci << 5;
                    uint32_t m_end = (ci < n_chunks) ? 4u : tail_sub;
                    for (uint32_t m = 0u; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            const uint8_t *rq = qp + (size_t)rr * 128u;
                            for (uint32_t sub = 0u; sub < 8u; ++sub) {
                                uint32_t bi = b + (m << 3) + sub;
                                const uint8_t *q = rq + ((size_t)sub << 4);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0u; i < 16u; ++i) {
                                    uint8_t byte = q[i];
                                    isum += ((int32_t)(byte & 0x0Fu) - 8) * (int32_t)xq[i]
                                          + ((int32_t)(byte >> 4) - 8) * (int32_t)xq[i + 16u];
                                }
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 32u + (m << 3) + sub]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
            return;
        }
        if (j->quant_type == ERHAI_QUANT_Q8_0) {
#ifdef __hexagon__
            erhai_gemv_q8_v128_hvx(j, tid, nth, g0, g1, n_chunks, tail_sub);
#else
            const size_t chunk_bytes = 4352u;
            const size_t group_bytes = erhai_llm_v128_group_bytes(j->K, ERHAI_QUANT_Q8_0);
            for (uint32_t g = g0; g < g1; ++g) {
                const uint8_t *gp = j->W + (size_t)g * group_bytes;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                uint32_t total_c = n_chunks + (tail_sub ? 1u : 0u);
                for (uint32_t ci = 0u; ci < total_c; ++ci) {
                    const uint8_t *cp = gp + (size_t)ci * chunk_bytes;
                    const uint16_t *dp = (const uint16_t *)cp;
                    uint32_t b = ci << 5;
                    uint32_t m_end = (ci < n_chunks) ? 8u : (tail_sub * 2u);
                    for (uint32_t m = 0u; m < m_end; ++m) {
                        const uint8_t *qp = cp + 256u + (size_t)m * 512u;
                        for (uint32_t rr = 0u; rr < 4u; ++rr) {
                            const int8_t *rq = (const int8_t *)(qp + (size_t)rr * 128u);
                            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                uint32_t bi = b + (m << 2) + sub;
                                const int8_t *wq = rq + ((size_t)sub << 5);
                                const int8_t *xq = j->x_qs + ((size_t)bi << 5);
                                int32_t isum = 0;
                                for (uint32_t i = 0u; i < 32u; ++i) isum += (int32_t)wq[i] * (int32_t)xq[i];
                                sum[rr] += (float)isum * (erhai_fp16_fast(dp[rr * 32u + (m << 2) + sub]) * j->x_scales[bi]);
                            }
                        }
                    }
                }
                uint32_t r = g << 2;
                j->y[r + 0u] = sum[0]; j->y[r + 1u] = sum[1];
                j->y[r + 2u] = sum[2]; j->y[r + 3u] = sum[3];
            }
#endif
            return;
        }
    }
    erhai_gemv_q_legacy_worker(j, r0, r1, nb);
}

static __attribute__((noinline)) void erhai_gemv_gate_up_swiglu_quant_worker(
    void *vctx, uint32_t tid, uint32_t nth)
{
    erhai_fused_ffn_up_job_t *fj = (erhai_fused_ffn_up_job_t *)vctx;
    uint32_t nb_out = fj->gate_job.N >> 5;
    uint32_t b_chunk = erhai_div_1to6(nb_out + nth - 1u, nth);
    uint32_t b0 = tid * b_chunk;
    uint32_t b1 = b0 + b_chunk;
    if (b0 >= nb_out) return;
    if (b1 > nb_out) b1 = nb_out;
    uint32_t r0 = b0 << 5;
    uint32_t r1 = b1 << 5;

    erhai_gemv_q_run_subrange(&fj->gate_job, tid, nth, r0, r1);
    erhai_gemv_q_run_subrange(&fj->up_job,   tid, nth, r0, r1);
    erhai_swiglu_range(fj->gate_job.y, fj->up_job.y, r0, r1);
    if (fj->do_quant) {
        erhai_quant_range(fj->gate_job.y, fj->out_scales, fj->out_qs,
                          fj->out_q4_lo, fj->out_q4_hi, fj->out_q4_neg8, b0, b1);
    }
}

/* ---- On-Chip Embedding Row Dequant (Autonomous Multi-Token Decode) ---- */
static int erhai_skel_dequant_embed_row(const uint8_t *emb_table, size_t emb_table_bytes,
                                        uint32_t emb_quant, uint32_t tok_id, uint32_t dim, float *dst) {
    if (!emb_table || !dst || dim == 0u || (dim & 31u) != 0u) return -22;
    uint64_t row_bytes = 0ull;
    if (emb_quant == ERHAI_QUANT_Q4_0) {
        row_bytes = (uint64_t)(dim >> 5) * sizeof(erhai_block_q4_0_t);
    } else if (emb_quant == ERHAI_QUANT_Q8_0) {
        row_bytes = (uint64_t)(dim >> 5) * sizeof(erhai_block_q8_0_t);
    } else if (emb_quant == ERHAI_QUANT_F16) {
        row_bytes = (uint64_t)dim * sizeof(uint16_t);
    } else if (emb_quant == ERHAI_QUANT_F32) {
        row_bytes = (uint64_t)dim * sizeof(float);
    } else {
        return -22;
    }
    uint64_t row_off = (uint64_t)tok_id * row_bytes;
    if (row_bytes == 0ull || row_off > (uint64_t)emb_table_bytes || row_bytes > (uint64_t)emb_table_bytes - row_off) {
        return -22;
    }
    const uint8_t *row_ptr = emb_table + (size_t)row_off;
    if (emb_quant == ERHAI_QUANT_Q4_0) {
        uint32_t nb = dim >> 5;
        const erhai_block_q4_0_t *row = (const erhai_block_q4_0_t *)row_ptr;
        for (uint32_t b = 0u; b < nb; ++b) {
            float d = erhai_fp16_fast(row[b].d);
            float *out = dst + ((size_t)b << 5);
            for (uint32_t i = 0u; i < 16u; ++i) {
                uint8_t v = row[b].qs[i];
                out[i]       = ((float)((int32_t)(v & 0x0Fu) - 8)) * d;
                out[i + 16u] = ((float)((int32_t)(v >> 4) - 8))    * d;
            }
        }
    } else if (emb_quant == ERHAI_QUANT_Q8_0) {
        uint32_t nb = dim >> 5;
        const erhai_block_q8_0_t *row = (const erhai_block_q8_0_t *)row_ptr;
        for (uint32_t b = 0u; b < nb; ++b) {
            float d = erhai_fp16_fast(row[b].d);
            float *out = dst + ((size_t)b << 5);
            for (uint32_t i = 0u; i < 32u; ++i) {
                out[i] = (float)row[b].qs[i] * d;
            }
        }
    } else if (emb_quant == ERHAI_QUANT_F16) {
        const uint16_t *row = (const uint16_t *)row_ptr;
        for (uint32_t i = 0u; i < dim; ++i) {
            dst[i] = erhai_fp16_fast(row[i]);
        }
    } else {
        memcpy(dst, row_ptr, (size_t)dim * sizeof(float));
    }
    return 0;
}

typedef struct {
    const uint16_t *B;
    const float    *h;
    float          *y;
    uint32_t        N;
    uint32_t        rank;
    float           scale;
} erhai_lora_b_job_t;

static __attribute__((noinline)) void erhai_lora_b_worker(void *vctx, uint32_t tid, uint32_t nth) {
    erhai_lora_b_job_t *j = (erhai_lora_b_job_t *)vctx;
    uint32_t chunk = erhai_div_1to4(j->N + nth - 1u, nth);
    uint32_t r0 = tid * chunk;
    uint32_t r1 = r0 + chunk;
    if (r0 >= j->N) return;
    if (r1 > j->N) r1 = j->N;
    uint32_t rank = j->rank;
    float scale = j->scale;
    for (uint32_t r = r0; r < r1; ++r) {
        const uint16_t *br = j->B + (size_t)r * rank;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < rank; ++k) {
            acc += erhai_fp16_fast(br[k]) * j->h[k];
        }
        j->y[r] += scale * acc;
    }
}

/* ---- Fused Multi-Layer Transformer Execution inside VTCM ---- */
static int erhai_skel_transformer_step(
    erhai_llm_ctx_t *c,
    const erhai_llm_step_cfg_t *cfg,
    const uint8_t *attn_w,
    const uint8_t *ffn_w,
    const uint8_t *ffn_down_w,
    const uint8_t *lm_head_w,
    const float *norms_and_rope,
    size_t norms_bytes,
    float *hidden_states,
    uint16_t *kv_cache,
    size_t kv_bytes,
    erhai_llm_step_stats_t *stats,
    void *ext_scratch,
    size_t ext_scratch_bytes,
    const uint8_t *emb_table,
    size_t emb_table_bytes,
    uint32_t *out_tokens,
    uint32_t out_tokens_cap)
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
    if (cfg->seq_pos >= max_seq || (uint64_t)cfg->seq_pos + (uint64_t)cfg->n_tokens > (uint64_t)max_seq) {
        return -1;
    }
    if ((cfg->phase_mask & (ERHAI_LLM_PHASE_LM_HEAD | ERHAI_LLM_PHASE_AUTONOMOUS_DECODE)) != 0u &&
        lm_head_w && cfg->lm_vocab_size > 0u) {
        uint64_t norm_need = ((uint64_t)cfg->lm_out_norm_off + (uint64_t)dim) * sizeof(float);
        if (norm_need > (uint64_t)norms_bytes) return -22;
    }
    if ((cfg->phase_mask & ERHAI_LLM_PHASE_PAGED_KV) != 0u) {
        if (kv_bytes < sizeof(erhai_kv_paged_hdr_t)) return -22;
        const erhai_kv_paged_hdr_t *phdr = (const erhai_kv_paged_hdr_t *)kv_cache;
        if (phdr->magic != ERHAI_KV_PAGE_MAGIC || phdr->page_tokens != ERHAI_KV_PAGE_TOKENS ||
            phdr->num_phys_pages == 0u || phdr->kv_dim != kv_dim) {
            return -22;
        }
        uint64_t page_bytes = (uint64_t)2u * (uint64_t)phdr->page_tokens * (uint64_t)kv_dim * sizeof(uint16_t);
        uint64_t pool_need = (uint64_t)phdr->num_phys_pages * page_bytes;
        if ((uint64_t)phdr->pool_byte_offset > (uint64_t)kv_bytes ||
            pool_need > (uint64_t)kv_bytes - (uint64_t)phdr->pool_byte_offset) {
            return -22;
        }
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

    int force_tok1 = (cfg->phase_mask & ERHAI_LLM_PHASE_FORCE_TOK1) ? 1 : 0;
    int use_hmx_prefill = 0;
    uint32_t hmx_batch = 0u;
    int hmx_layout_ok = 0;
    if (cfg->weight_layout == ERHAI_LAYOUT_V128_4ROW) {
        hmx_layout_ok = (erhai_llm_can_v128_4row_quant(dim, dim, cfg->weight_quant) &&
                         erhai_llm_can_v128_4row_quant(kv_dim, dim, cfg->weight_quant) &&
                         erhai_llm_can_v128_4row_quant(hidden, dim, cfg->weight_quant) &&
                         erhai_llm_can_v128_4row_quant(dim, hidden, cfg->weight_quant));
    } else if (cfg->weight_layout == ERHAI_LAYOUT_PLANAR &&
               (cfg->weight_quant == ERHAI_QUANT_Q4_0 || cfg->weight_quant == ERHAI_QUANT_Q8_0)) {
        hmx_layout_ok = ((dim & 31u) == 0u && (kv_dim & 31u) == 0u && (hidden & 31u) == 0u);
    }

    if (!force_tok1 &&
        cfg->n_tokens >= 8u &&
        c->hmx_ready &&
        !(cfg->phase_mask & ERHAI_LLM_PHASE_DISABLE_HMX) &&
        hmx_layout_ok) {
        /* Try 128 -> 64 -> 32 HMX batch sizes (FP32 activations live in DDR, full 8 MiB VTCM for HMX) */
        uint32_t try_b[3];
        uint32_t n_try = 0u;
        if (cfg->n_tokens >= 96u) try_b[n_try++] = 128u;
        if (cfg->n_tokens >= 48u) try_b[n_try++] = 64u;
        try_b[n_try++] = 32u;
        for (uint32_t ti = 0u; ti < n_try; ++ti) {
            uint32_t B = try_b[ti];
            uint32_t n_b = (B + 31u) >> 5;
            size_t hmx_min = (size_t)(n_b + 1u) * (size_t)(max_k >> 5) * 2048u
                           + (size_t)n_b * 2048u + 16384u;
            if (hmx_min <= scratch_cap) {
                use_hmx_prefill = 1;
                hmx_batch = B;
                break;
            }
        }
    }

    int use_batched4 = (!force_tok1 &&
                        !use_hmx_prefill &&
                        cfg->n_tokens > 1u &&
                        cfg->weight_quant != ERHAI_QUANT_LUT2 &&
                        cfg->weight_quant != ERHAI_QUANT_LUT4 &&
                        cfg->weight_layout == ERHAI_LAYOUT_V128_4ROW &&
                        (dim & 1023u) == 0u && (hidden & 1023u) == 0u &&
                        erhai_llm_can_v128_4row_quant(dim, dim, cfg->weight_quant) &&
                        erhai_llm_can_v128_4row_quant(kv_dim, dim, cfg->weight_quant) &&
                        erhai_llm_can_v128_4row_quant(hidden, dim, cfg->weight_quant) &&
                        erhai_llm_can_v128_4row_quant(dim, hidden, cfg->weight_quant));

    uintptr_t base = (uintptr_t)scratch;
    uintptr_t cur = align128(base);
    float   *x_norm_h[128];
    float   *q_h[128];
    float   *k_h[128];
    float   *v_h[128];
    float   *att_out_h[128];
    float   *gate_h[128];
    float   *up_h[128];
    float   *ffn_out_h[128];
    float   *x_norm_b[4];
    float   *q_b[4];
    float   *k_b[4];
    float   *v_b[4];
    float   *att_out_b[4];
    float   *gate_b[4];
    float   *up_b[4];
    float   *ffn_out_b[4];
    float   *x_scales_b[4];
    int8_t  *x_qs_b[4];
    int8_t  *x_q4_lo_b[4];
    int8_t  *x_q4_hi_b[4];
    int32_t *x_q4_neg8_b[4];
    float   *scores = NULL;
    uint32_t used_bytes = 0;

    if (use_hmx_prefill) {
        /* Keep all FP32 prefill activation buffers in L2-coherent DDR (host-mapped
         * ext_scratch when supplied, or UserPD heap fallback) so:
         * 1. Zero scalar/HVX VTCM coherence hazards;
         * 2. Full 8 MiB VTCM is dedicated to HMX Croton tiles + UserDMA ping-pong slabs;
         * 3. 4B/8B models (dim=4096, hidden=14336) fit cleanly at P=32/64/128 without
         *    exhausting the small contiguous UserPD init_mem heap. */
        size_t attn_need = (size_t)hmx_batch * (2u * dim + 2u * kv_dim) * sizeof(float) + 512u;
        size_t ffn_need  = (size_t)hmx_batch * (2u * hidden) * sizeof(float) + 512u;
        size_t union_sz  = (attn_need > ffn_need) ? attn_need : ffn_need;
        size_t act_bytes = (size_t)hmx_batch * dim * sizeof(float) + union_sz
                         + (size_t)ERHAI_LLM_MAX_THREADS * 4u * max_seq * sizeof(float) + 4096u;
        void *act_base = NULL;
        if (ext_scratch && ext_scratch_bytes >= act_bytes) {
            act_base = ext_scratch;
        } else {
            if (act_bytes > c->prefill_act_bytes) {
                if (c->prefill_act_buf) {
                    free(c->prefill_act_buf);
                    c->prefill_act_buf = NULL;
                    c->prefill_act_bytes = 0u;
                }
                void *nbuf = malloc(act_bytes);
                if (nbuf) {
                    c->prefill_act_buf = nbuf;
                    c->prefill_act_bytes = act_bytes;
                }
            }
            if (c->prefill_act_buf && c->prefill_act_bytes >= act_bytes) {
                act_base = c->prefill_act_buf;
            }
        }
        if (!act_base) {
            use_hmx_prefill = 0;
        } else {
        uintptr_t hcur = align128((uintptr_t)act_base);
        float *x_norm_blk = (float *)hcur;
        hcur = align128(hcur + (size_t)hmx_batch * dim * sizeof(float));
        uintptr_t union_base = hcur;
        /* Attention view */
        uintptr_t ac = union_base;
        float *q_blk   = (float *)ac; ac = align128(ac + (size_t)hmx_batch * dim * sizeof(float));
        float *k_blk   = (float *)ac; ac = align128(ac + (size_t)hmx_batch * kv_dim * sizeof(float));
        float *v_blk   = (float *)ac; ac = align128(ac + (size_t)hmx_batch * kv_dim * sizeof(float));
        float *ao_blk  = (float *)ac; ac = align128(ac + (size_t)hmx_batch * dim * sizeof(float));
        /* FFN view (aliased with Attention scratch; ffn_out aliases up_blk after SwiGLU) */
        uintptr_t fc = union_base;
        float *g_blk   = (float *)fc; fc = align128(fc + (size_t)hmx_batch * hidden * sizeof(float));
        float *u_blk   = (float *)fc; fc = align128(fc + (size_t)hmx_batch * hidden * sizeof(float));
        hcur = (ac > fc) ? ac : fc;
        scores = (float *)hcur;
        hcur = align128(hcur + (size_t)ERHAI_LLM_MAX_THREADS * 4u * max_seq * sizeof(float));
        for (uint32_t t = 0u; t < hmx_batch; ++t) {
            x_norm_h[t]  = x_norm_blk + (size_t)t * dim;
            q_h[t]       = q_blk      + (size_t)t * dim;
            k_h[t]       = k_blk      + (size_t)t * kv_dim;
            v_h[t]       = v_blk      + (size_t)t * kv_dim;
            att_out_h[t] = ao_blk     + (size_t)t * dim;
            gate_h[t]    = g_blk      + (size_t)t * hidden;
            up_h[t]      = u_blk      + (size_t)t * hidden;
            ffn_out_h[t] = u_blk      + (size_t)t * dim; /* valid during Down (up_blk unused) */
        }
        used_bytes = 0u; /* Reserve 100% of VTCM for HMX Croton tiles + UserDMA slabs */
        x_norm_b[0] = x_norm_h[0]; q_b[0] = q_h[0]; k_b[0] = k_h[0]; v_b[0] = v_h[0];
        att_out_b[0] = att_out_h[0]; gate_b[0] = gate_h[0]; up_b[0] = up_h[0]; ffn_out_b[0] = ffn_out_h[0];
        x_scales_b[0] = NULL; x_qs_b[0] = NULL; x_q4_lo_b[0] = NULL; x_q4_hi_b[0] = NULL; x_q4_neg8_b[0] = NULL;
        }
    }
    if (!use_hmx_prefill) {
    if (use_batched4) {
        uintptr_t bcur = cur;
        for (uint32_t t = 0; t < 4u; ++t) {
            x_norm_b[t]    = (float *)bcur;   bcur = align128(bcur + (size_t)dim * sizeof(float));
            q_b[t]         = (float *)bcur;   bcur = align128(bcur + (size_t)dim * sizeof(float));
            k_b[t]         = (float *)bcur;   bcur = align128(bcur + (size_t)kv_dim * sizeof(float));
            v_b[t]         = (float *)bcur;   bcur = align128(bcur + (size_t)kv_dim * sizeof(float));
            att_out_b[t]   = (float *)bcur;   bcur = align128(bcur + (size_t)dim * sizeof(float));
            gate_b[t]      = (float *)bcur;   bcur = align128(bcur + (size_t)hidden * sizeof(float));
            up_b[t]        = (float *)bcur;   bcur = align128(bcur + (size_t)hidden * sizeof(float));
            ffn_out_b[t]   = (float *)bcur;   bcur = align128(bcur + (size_t)dim * sizeof(float));
            x_scales_b[t]  = (float *)bcur;   bcur = align128(bcur + (size_t)max_nb * sizeof(float));
            x_qs_b[t]      = (int8_t *)bcur;  bcur = align128(bcur + (size_t)max_k);
            x_q4_lo_b[t]   = (int8_t *)bcur;  bcur = align128(bcur + ((size_t)max_k >> 1));
            x_q4_hi_b[t]   = (int8_t *)bcur;  bcur = align128(bcur + ((size_t)max_k >> 1));
            x_q4_neg8_b[t] = (int32_t *)bcur; bcur = align128(bcur + (size_t)max_nb * 4u * sizeof(int32_t));
        }
        scores = (float *)bcur; bcur = align128(bcur + (size_t)ERHAI_LLM_MAX_THREADS * max_seq * sizeof(float));
        if ((uint32_t)(bcur - base) <= scratch_cap) {
            cur = bcur;
            used_bytes = (uint32_t)(cur - base);
        } else {
            use_batched4 = 0;
        }
    }
    }

    float   *dim_scales  = NULL;
    int8_t  *dim_qs      = NULL;
    int8_t  *dim_q4_lo   = NULL;
    int8_t  *dim_q4_hi   = NULL;
    int32_t *dim_q4_neg8 = NULL;

    if (!use_hmx_prefill && !use_batched4) {
        uint32_t dim_nb = dim >> 5;
        cur = align128(base);
        x_norm_b[0]    = (float *)cur;   cur = align128(cur + (size_t)dim * sizeof(float));
        q_b[0]         = (float *)cur;
        k_b[0]         = q_b[0] + dim;
        v_b[0]         = k_b[0] + kv_dim;
        cur            = align128((uintptr_t)(v_b[0] + kv_dim));
        att_out_b[0]   = (float *)cur;   cur = align128(cur + (size_t)dim * sizeof(float));
        gate_b[0]      = (float *)cur;   cur = align128(cur + (size_t)hidden * sizeof(float));
        up_b[0]        = (float *)cur;   cur = align128(cur + (size_t)hidden * sizeof(float));
        ffn_out_b[0]   = (float *)cur;   cur = align128(cur + (size_t)dim * sizeof(float));
        scores         = (float *)cur;   cur = align128(cur + (size_t)ERHAI_LLM_MAX_THREADS * max_seq * sizeof(float));
        x_scales_b[0]  = (float *)cur;   cur = align128(cur + (size_t)max_nb * sizeof(float));
        x_qs_b[0]      = (int8_t *)cur;  cur = align128(cur + (size_t)max_k);
        x_q4_lo_b[0]   = (int8_t *)cur;  cur = align128(cur + ((size_t)max_k >> 1));
        x_q4_hi_b[0]   = (int8_t *)cur;  cur = align128(cur + ((size_t)max_k >> 1));
        x_q4_neg8_b[0] = (int32_t *)cur; cur = align128(cur + (size_t)max_nb * 4u * sizeof(int32_t));
        dim_scales     = (float *)cur;   cur = align128(cur + (size_t)dim_nb * sizeof(float));
        dim_qs         = (int8_t *)cur;  cur = align128(cur + (size_t)dim);
        dim_q4_lo      = (int8_t *)cur;  cur = align128(cur + ((size_t)dim >> 1));
        dim_q4_hi      = (int8_t *)cur;  cur = align128(cur + ((size_t)dim >> 1));
        dim_q4_neg8    = (int32_t *)cur; cur = align128(cur + (size_t)dim_nb * 4u * sizeof(int32_t));
        c->lut_x_hf_eo = (uint16_t *)cur; cur = align128(cur + (size_t)max_k * sizeof(uint16_t));
        used_bytes = (uint32_t)(cur - base);
        if (used_bytes > scratch_cap) return -3;
    }

    float   *x_norm    = x_norm_b[0];
    float   *q         = q_b[0];
    float   *k         = k_b[0];
    float   *v         = v_b[0];
    float   *att_out   = att_out_b[0];
    float   *gate      = gate_b[0];
    float   *up        = up_b[0];
    float   *ffn_out   = ffn_out_b[0];
    float   *x_scales  = x_scales_b[0];
    int8_t  *x_qs      = x_qs_b[0];
    int8_t  *x_q4_lo   = x_q4_lo_b[0];
    int8_t  *x_q4_hi   = x_q4_hi_b[0];
    int32_t *x_q4_neg8 = x_q4_neg8_b[0];

    const float *rms_att_all = norms_and_rope;
    const float *rms_ffn_all = rms_att_all + (size_t)cfg->n_layers * dim;
    const float *rope_cos = rms_ffn_all + (size_t)cfg->n_layers * dim;
    const float *rope_sin = rope_cos + (size_t)max_seq * half_hd;
    const int has_qkv_bias = (cfg->phase_mask & ERHAI_LLM_PHASE_QKV_BIAS) ? 1 : 0;
    const int rope_neox    = (cfg->phase_mask & ERHAI_LLM_PHASE_ROPE_NEOX) ? 1 : 0;
    const float *q_bias_all = has_qkv_bias ? (rope_sin + (size_t)max_seq * half_hd) : NULL;
    const float *k_bias_all = has_qkv_bias ? (q_bias_all + (size_t)cfg->n_layers * dim) : NULL;
    const float *v_bias_all = has_qkv_bias ? (k_bias_all + (size_t)cfg->n_layers * kv_dim) : NULL;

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
    c->vtcm_dma_base = NULL;
    c->vtcm_dma_bytes = 0u;
    if (scratch_cap > used_bytes + 4096u) {
        uintptr_t dma_start = (base + used_bytes + 4095u) & ~(uintptr_t)4095u;
        if (dma_start < base + scratch_cap) {
            c->vtcm_dma_base = (uint8_t *)dma_start;
            c->vtcm_dma_bytes = (uint32_t)(base + scratch_cap - dma_start);
        }
    }
    erhai_pool_enter_busy(c, nth);

    uint64_t prof[ERHAI_PROF_COUNT];
    memset(prof, 0, sizeof(prof));
    c->sync_ticks_acc = 0;

    uint64_t t0 = erhai_read_hw_ticks();
    uint64_t c0 = erhai_read_upcycle();
    uint64_t weight_bytes = 0;
    uint32_t layers_done = 0;
    uint32_t tokens_done = 0;

    size_t row_dim = erhai_llm_matrix_bytes(4u, dim, cfg->weight_quant, cfg->weight_layout) >> 2;
    size_t row_hid = erhai_llm_matrix_bytes(4u, hidden, cfg->weight_quant, cfg->weight_layout) >> 2;
    size_t ffn_down_stride = erhai_llm_matrix_bytes(dim, hidden, cfg->weight_quant, cfg->weight_layout);

    if (use_hmx_prefill) {
        for (uint32_t tok_base = 0u; tok_base < cfg->n_tokens; tok_base += hmx_batch) {
            uint32_t btok = 0u;
            while (btok < hmx_batch && (tok_base + btok) < cfg->n_tokens &&
                   (cfg->seq_pos + tok_base + btok) < max_seq) {
                btok++;
            }
            if (btok == 0u) break;

            float *x_h[128];
            for (uint32_t t = 0u; t < btok; ++t) {
                x_h[t] = hidden_states + (size_t)(tok_base + t) * dim;
            }

            for (uint32_t li = 0u; li < cfg->layer_count; ++li) {
                uint32_t layer = cfg->layer_start + li;
                size_t a_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->attn_layer_stride;
                size_t f_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->ffn_layer_stride;

                if (cfg->phase_mask & ERHAI_LLM_PHASE_ATTN) {
                    uint64_t p0 = erhai_read_hw_ticks();
                    {
                        erhai_prefill_rmsnorm_job_t rjob = {
                            x_h, x_norm_h, rms_att_all + (size_t)layer * dim,
                            btok, dim, inv_dim, cfg->rms_eps
                        };
                        erhai_pool_dispatch(c, erhai_prefill_rmsnorm_worker, &rjob, nth);
                    }
                    uint64_t p1 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RMSNORM] += (p1 - p0);

                    {
                        erhai_hmx_mat_desc_t qkv_mats[3] = {
                            { attn_w + a_base + cfg->off_wq, q_h, dim    },
                            { attn_w + a_base + cfg->off_wk, k_h, kv_dim },
                            { attn_w + a_base + cfg->off_wv, v_h, kv_dim },
                        };
                        if (erhai_skel_gemm_hmx_q_multi(c, qkv_mats, 3u, x_norm_h, dim,
                                                        cfg->weight_quant, cfg->weight_layout,
                                                        btok, nth) != 0) {
                            erhai_pool_leave_busy(c);
#ifdef __hexagon__
                            if (hvx_locked) qurt_hvx_unlock();
#endif
                            return -10;
                        }
                    }
                    if (has_qkv_bias) {
                        erhai_prefill_bias_job_t bjob = {
                            q_h, k_h, v_h,
                            q_bias_all + (size_t)layer * dim,
                            k_bias_all + (size_t)layer * kv_dim,
                            v_bias_all + (size_t)layer * kv_dim,
                            btok, dim, kv_dim
                        };
                        erhai_pool_dispatch(c, erhai_prefill_bias_worker, &bjob, nth);
                    }
                    weight_bytes += (uint64_t)(dim + 2u * kv_dim) * row_dim;
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QKV] += (p2 - p1);

                    uint32_t is_paged_kv = (cfg->phase_mask & ERHAI_LLM_PHASE_PAGED_KV) ? 1u : 0u;
                    uint32_t pos_base = cfg->seq_pos + tok_base;
                    uint32_t pos_last = pos_base + btok - 1u;
                    uint16_t *k_cache_lin = NULL;
                    uint16_t *v_cache_lin = NULL;
                    uint16_t *paged_pool = NULL;
                    const int32_t *page_table = NULL;
                    size_t page_elems = 0u;
                    if (!is_paged_kv) {
                        size_t kv_layer_stride = (size_t)2u * max_seq * kv_dim;
                        k_cache_lin = kv_cache + (size_t)layer * kv_layer_stride;
                        v_cache_lin = k_cache_lin + (size_t)max_seq * kv_dim;
                    } else {
                        const erhai_kv_paged_hdr_t *hdr = (const erhai_kv_paged_hdr_t *)kv_cache;
                        if (!hdr || hdr->magic != ERHAI_KV_PAGE_MAGIC ||
                            hdr->page_tokens != ERHAI_KV_PAGE_TOKENS ||
                            hdr->kv_dim != kv_dim || hdr->num_phys_pages == 0u ||
                            hdr->max_logical_pages == 0u || (hdr->pool_byte_offset & 127u) != 0u) {
                            erhai_pool_leave_busy(c);
#ifdef __hexagon__
                            if (hvx_locked) qurt_hvx_unlock();
#endif
                            return -22;
                        }
                        uint32_t lp_max = pos_last >> 4;
                        uint32_t tbl_layer = hdr->shared_layers ? 0u : layer;
                        if (lp_max >= hdr->max_logical_pages || tbl_layer >= hdr->n_layers) {
                            erhai_pool_leave_busy(c);
#ifdef __hexagon__
                            if (hvx_locked) qurt_hvx_unlock();
#endif
                            return -22;
                        }
                        page_table = (const int32_t *)((const uint8_t *)kv_cache + sizeof(erhai_kv_paged_hdr_t))
                                   + (size_t)tbl_layer * hdr->max_logical_pages;
                        for (uint32_t lp = 0u; lp <= lp_max; ++lp) {
                            int32_t pp = page_table[lp];
                            if (pp < 0 || (uint32_t)pp >= hdr->num_phys_pages) {
                                erhai_pool_leave_busy(c);
#ifdef __hexagon__
                                if (hvx_locked) qurt_hvx_unlock();
#endif
                                return -22;
                            }
                        }
                        page_elems = (size_t)ERHAI_KV_PAGE_TOKENS * kv_dim;
                        paged_pool = (uint16_t *)((uint8_t *)kv_cache + hdr->pool_byte_offset);
                    }

                    uint64_t pr0 = erhai_read_hw_ticks();
                    {
                        erhai_prefill_rope_kv_job_t rkjob = {
                            q_h, k_h, v_h, rope_cos, rope_sin,
                            k_cache_lin, v_cache_lin, paged_pool, page_table,
                            page_elems, is_paged_kv, (uint32_t)rope_neox,
                            btok, pos_base, n_heads, n_kv, hd, kv_dim
                        };
                        erhai_pool_dispatch(c, erhai_prefill_rope_kv_worker, &rkjob, nth);
                    }
                    uint64_t pr1 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_ROPE_KV] += (pr1 - pr0);

                    {
                        erhai_prefill_attn_job_t pajob = {
                            q_h, att_out_h,
                            k_cache_lin, v_cache_lin, paged_pool, page_table,
                            page_elems, is_paged_kv, scores,
                            n_heads, kv_group, hd, kv_dim, max_seq,
                            pos_base, btok, inv_sqrt_hd
                        };
                        erhai_pool_dispatch(c, erhai_prefill_attn_worker, &pajob, nth);
                    }
                    uint64_t pr2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_ATTN] += (pr2 - pr1);

                    /* O-proj writes into q_h (no longer needed) */
                    uint64_t p6 = erhai_read_hw_ticks();
                    if (erhai_skel_gemm_hmx_q(c, attn_w + a_base + cfg->off_wo, att_out_h, q_h, dim, dim, cfg->weight_quant, cfg->weight_layout, btok, nth) != 0) {
                        erhai_pool_leave_busy(c);
#ifdef __hexagon__
                        if (hvx_locked) qurt_hvx_unlock();
#endif
                        return -11;
                    }
                    weight_bytes += (uint64_t)dim * row_dim;
                    uint64_t p7 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_OPROJ] += (p7 - p6);

                    {
                        erhai_prefill_residual_job_t resjob = { x_h, q_h, btok, dim };
                        erhai_pool_dispatch(c, erhai_prefill_residual_worker, &resjob, nth);
                    }
                    uint64_t p8 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RESIDUAL] += (p8 - p7);
                }

                if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_UP) {
                    uint64_t p0 = erhai_read_hw_ticks();
                    {
                        erhai_prefill_rmsnorm_job_t rjob = {
                            x_h, x_norm_h, rms_ffn_all + (size_t)layer * dim,
                            btok, dim, inv_dim, cfg->rms_eps
                        };
                        erhai_pool_dispatch(c, erhai_prefill_rmsnorm_worker, &rjob, nth);
                    }
                    uint64_t p1 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RMSNORM] += (p1 - p0);

                    {
                        erhai_hmx_mat_desc_t gu_mats[2] = {
                            { ffn_w + f_base + cfg->off_wgate, gate_h, hidden },
                            { ffn_w + f_base + cfg->off_wup,   up_h,   hidden },
                        };
                        if (erhai_skel_gemm_hmx_q_multi(c, gu_mats, 2u, x_norm_h, dim,
                                                        cfg->weight_quant, cfg->weight_layout,
                                                        btok, nth) != 0) {
                            erhai_pool_leave_busy(c);
#ifdef __hexagon__
                            if (hvx_locked) qurt_hvx_unlock();
#endif
                            return -12;
                        }
                    }
                    weight_bytes += (uint64_t)(2u * hidden) * row_dim;
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_GATE_UP] += (p2 - p1);

                    {
                        erhai_swiglu_job_t sjob;
                        sjob.gate = gate_h[0];
                        sjob.up = up_h[0];
                        sjob.hidden = btok * hidden;
                        erhai_pool_dispatch(c, erhai_swiglu_worker, &sjob, nth);
                    }
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_SWIGLU] += (p3 - p2);
                }

                if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_DOWN) {
                    uint64_t p1 = erhai_read_hw_ticks();
                    size_t fd_base = cfg->shared_layer_weights ? 0u : (size_t)li * ffn_down_stride;
                    const uint8_t *wdown_ptr = ffn_down_w ? (ffn_down_w + fd_base + cfg->off_wdown)
                                                          : (ffn_w + f_base + cfg->off_wdown);
                    if (erhai_skel_gemm_hmx_q(c, wdown_ptr, gate_h, ffn_out_h, dim, hidden, cfg->weight_quant, cfg->weight_layout, btok, nth) != 0) {
                        erhai_pool_leave_busy(c);
#ifdef __hexagon__
                        if (hvx_locked) qurt_hvx_unlock();
#endif
                        return -13;
                    }
                    weight_bytes += (uint64_t)dim * row_hid;
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_DOWN] += (p2 - p1);

                    {
                        erhai_prefill_residual_job_t resjob = { x_h, ffn_out_h, btok, dim };
                        erhai_pool_dispatch(c, erhai_prefill_residual_worker, &resjob, nth);
                    }
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RESIDUAL] += (p3 - p2);
                }
                layers_done += btok;
            }
            tokens_done += btok;
        }
    } else if (use_batched4) {
        for (uint32_t tok_base = 0; tok_base < cfg->n_tokens; tok_base += 4u) {
            uint32_t btok = 0;
            while (btok < 4u && (tok_base + btok) < cfg->n_tokens &&
                   (cfg->seq_pos + tok_base + btok) < max_seq) {
                btok++;
            }
            if (btok == 0u) break;

            float *x_b[4];
            for (uint32_t t = 0; t < btok; ++t) {
                x_b[t] = hidden_states + (size_t)(tok_base + t) * dim;
            }

            for (uint32_t li = 0; li < cfg->layer_count; ++li) {
                uint32_t layer = cfg->layer_start + li;
                size_t a_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->attn_layer_stride;
                size_t f_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->ffn_layer_stride;

                if (cfg->phase_mask & ERHAI_LLM_PHASE_ATTN) {
                    uint64_t p0 = erhai_read_hw_ticks();
                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_rmsnorm(x_b[t], rms_att_all + (size_t)layer * dim, x_norm_b[t], dim, inv_dim, cfg->rms_eps);
                    }
                    uint64_t p1 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RMSNORM] += (p1 - p0);

                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_quantize_q8_0_mt(c, x_norm_b[t], x_scales_b[t], x_qs_b[t], x_q4_lo_b[t], x_q4_hi_b[t], x_q4_neg8_b[t], dim, nth);
                    }
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QUANT] += (p2 - p1);

                    erhai_skel_gemm4_q(c, attn_w + a_base + cfg->off_wq, x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, q_b, dim,    dim, cfg->weight_quant, btok, nth);
                    erhai_skel_gemm4_q(c, attn_w + a_base + cfg->off_wk, x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, k_b, kv_dim, dim, cfg->weight_quant, btok, nth);
                    erhai_skel_gemm4_q(c, attn_w + a_base + cfg->off_wv, x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, v_b, kv_dim, dim, cfg->weight_quant, btok, nth);
                    if (has_qkv_bias) {
                        const float *qb = q_bias_all + (size_t)layer * dim;
                        const float *kb = k_bias_all + (size_t)layer * kv_dim;
                        const float *vb = v_bias_all + (size_t)layer * kv_dim;
                        for (uint32_t t = 0u; t < btok; ++t) {
                            erhai_skel_bias_add(q_b[t], qb, dim);
                            erhai_skel_bias_add(k_b[t], kb, kv_dim);
                            erhai_skel_bias_add(v_b[t], vb, kv_dim);
                        }
                    }
                    weight_bytes += (uint64_t)(dim + 2u * kv_dim) * row_dim;
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QKV] += (p3 - p2);

                    uint32_t is_paged_kv = (cfg->phase_mask & ERHAI_LLM_PHASE_PAGED_KV) ? 1u : 0u;
                    for (uint32_t t = 0; t < btok; ++t) {
                        uint32_t pos = cfg->seq_pos + tok_base + t;
                        const float *rcos = rope_cos + (size_t)pos * half_hd;
                        const float *rsin = rope_sin + (size_t)pos * half_hd;
                        uint64_t pr0 = erhai_read_hw_ticks();
                        if (rope_neox) {
                            erhai_skel_rope_heads_neox(q_b[t], n_heads, hd, rcos, rsin);
                            erhai_skel_rope_heads_neox(k_b[t], n_kv, hd, rcos, rsin);
                        } else {
                            erhai_skel_rope_heads(q_b[t], n_heads, hd, rcos, rsin);
                            erhai_skel_rope_heads(k_b[t], n_kv, hd, rcos, rsin);
                        }
                        erhai_attn_job_t ajob;
                        memset(&ajob, 0, sizeof(ajob));
                        int kv_rc = erhai_kv_store_and_bind(kv_cache, is_paged_kv, layer, max_seq,
                                                            kv_dim, pos, k_b[t], v_b[t], &ajob);
                        if (kv_rc != 0) {
                            erhai_pool_leave_busy(c);
#ifdef __hexagon__
                            if (hvx_locked) qurt_hvx_unlock();
#endif
                            return kv_rc;
                        }
                        uint64_t pr1 = erhai_read_hw_ticks();
                        prof[ERHAI_PROF_ROPE_KV] += (pr1 - pr0);

                        ajob.q = q_b[t];
                        ajob.att_out = att_out_b[t]; ajob.scores_all = scores;
                        ajob.n_heads = n_heads; ajob.kv_group = kv_group;
                        ajob.hd = hd; ajob.kv_dim = kv_dim; ajob.max_seq = max_seq;
                        ajob.pos = pos; ajob.inv_sqrt_hd = inv_sqrt_hd;
                        erhai_pool_dispatch(c, erhai_attn_worker, &ajob, nth);
                        uint64_t pr2 = erhai_read_hw_ticks();
                        prof[ERHAI_PROF_ATTN] += (pr2 - pr1);
                    }

                    uint64_t p5 = erhai_read_hw_ticks();
                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_quantize_q8_0_mt(c, att_out_b[t], x_scales_b[t], x_qs_b[t], x_q4_lo_b[t], x_q4_hi_b[t], x_q4_neg8_b[t], dim, nth);
                    }
                    uint64_t p6 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QUANT] += (p6 - p5);

                    erhai_skel_gemm4_q(c, attn_w + a_base + cfg->off_wo, x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, ffn_out_b, dim, dim, cfg->weight_quant, btok, nth);
                    weight_bytes += (uint64_t)dim * row_dim;
                    uint64_t p7 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_OPROJ] += (p7 - p6);

                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_residual_add(x_b[t], ffn_out_b[t], dim);
                    }
                    uint64_t p8 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RESIDUAL] += (p8 - p7);
                }

                if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_UP) {
                    uint64_t p0 = erhai_read_hw_ticks();
                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_rmsnorm(x_b[t], rms_ffn_all + (size_t)layer * dim, x_norm_b[t], dim, inv_dim, cfg->rms_eps);
                    }
                    uint64_t p1 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RMSNORM] += (p1 - p0);

                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_quantize_q8_0_mt(c, x_norm_b[t], x_scales_b[t], x_qs_b[t], x_q4_lo_b[t], x_q4_hi_b[t], x_q4_neg8_b[t], dim, nth);
                    }
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QUANT] += (p2 - p1);

                    erhai_skel_gemm4_q(c, ffn_w + f_base + cfg->off_wgate, x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, gate_b, hidden, dim, cfg->weight_quant, btok, nth);
                    erhai_skel_gemm4_q(c, ffn_w + f_base + cfg->off_wup,   x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, up_b,   hidden, dim, cfg->weight_quant, btok, nth);
                    weight_bytes += (uint64_t)(2u * hidden) * row_dim;
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_GATE_UP] += (p3 - p2);

                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_swiglu_job_t sjob;
                        sjob.gate = gate_b[t]; sjob.up = up_b[t]; sjob.hidden = hidden;
                        erhai_pool_dispatch(c, erhai_swiglu_worker, &sjob, nth);
                    }
                    uint64_t p4 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_SWIGLU] += (p4 - p3);
                }

                if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_DOWN) {
                    uint64_t p0 = erhai_read_hw_ticks();
                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_quantize_q8_0_mt(c, gate_b[t], x_scales_b[t], x_qs_b[t], x_q4_lo_b[t], x_q4_hi_b[t], x_q4_neg8_b[t], hidden, nth);
                    }
                    uint64_t p1 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QUANT] += (p1 - p0);

                    size_t fd_base = cfg->shared_layer_weights ? 0u : (size_t)li * ffn_down_stride;
                    const uint8_t *wdown_ptr = ffn_down_w ? (ffn_down_w + fd_base + cfg->off_wdown)
                                                          : (ffn_w + f_base + cfg->off_wdown);
                    erhai_skel_gemm4_q(c, wdown_ptr, x_scales_b, x_qs_b, x_q4_lo_b, x_q4_hi_b, x_q4_neg8_b, ffn_out_b, dim, hidden, cfg->weight_quant, btok, nth);
                    weight_bytes += (uint64_t)dim * row_hid;
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_DOWN] += (p2 - p1);

                    for (uint32_t t = 0; t < btok; ++t) {
                        erhai_skel_residual_add(x_b[t], ffn_out_b[t], dim);
                    }
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_RESIDUAL] += (p3 - p2);
                }
                layers_done += btok;
            }
            tokens_done += btok;
        }
    }

    uint32_t lm_best_id = 0u;
    float    lm_best_val = 0.0f;
    uint64_t lm_head_ticks = 0u;
    int      autonomous_ran = 0;

    if (!use_hmx_prefill && !use_batched4) {
    uint32_t total_steps = (cfg->n_tokens == 1u && cfg->decode_steps > 1u)
                         ? cfg->decode_steps : cfg->n_tokens;
    int multi_decode = (cfg->n_tokens == 1u && cfg->decode_steps > 1u);
    int autonomous_decode = ((cfg->phase_mask & ERHAI_LLM_PHASE_AUTONOMOUS_DECODE) &&
                             (cfg->phase_mask & ERHAI_LLM_PHASE_LM_HEAD) &&
                             cfg->n_tokens == 1u && lm_head_w && cfg->lm_vocab_size > 0u &&
                             emb_table && out_tokens && out_tokens_cap > 0u) ? 1 : 0;
    if (autonomous_decode && total_steps > out_tokens_cap) {
        total_steps = out_tokens_cap;
    }
    size_t wq_bytes_chk = erhai_llm_matrix_bytes(dim, dim, cfg->weight_quant, cfg->weight_layout);
    size_t wk_bytes_chk = erhai_llm_matrix_bytes(kv_dim, dim, cfg->weight_quant, cfg->weight_layout);
    int qkv_contiguous = (cfg->off_wk == cfg->off_wq + (uint32_t)wq_bytes_chk &&
                          cfg->off_wv == cfg->off_wk + (uint32_t)wk_bytes_chk &&
                          k == q + dim && v == k + kv_dim &&
                          (cfg->weight_quant == ERHAI_QUANT_Q4_0 || cfg->weight_quant == ERHAI_QUANT_Q8_0)) ? 1 : 0;
    int can_fuse_ffn_up = (dim_scales != NULL &&
                           (cfg->weight_quant == ERHAI_QUANT_Q4_0 || cfg->weight_quant == ERHAI_QUANT_Q8_0) &&
                           (hidden & 31u) == 0u) ? 1 : 0;
    uint32_t lm_vpad = (cfg->lm_vocab_padded >= cfg->lm_vocab_size) ? cfg->lm_vocab_padded : cfg->lm_vocab_size;

    for (uint32_t tok = 0; tok < total_steps; ++tok) {
        uint32_t pos = cfg->seq_pos + tok;
        if (pos >= max_seq) break;
        float *x = (multi_decode || autonomous_decode) ? hidden_states : (hidden_states + (size_t)tok * dim);
        const float *rcos = rope_cos + (size_t)pos * half_hd;
        const float *rsin = rope_sin + (size_t)pos * half_hd;

        for (uint32_t li = 0; li < cfg->layer_count; ++li) {
            uint32_t layer = cfg->layer_start + li;
            size_t a_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->attn_layer_stride;
            size_t f_base = cfg->shared_layer_weights ? 0u : (size_t)li * cfg->ffn_layer_stride;

            if (cfg->phase_mask & ERHAI_LLM_PHASE_ATTN) {
                /* 1. HVX RMSNorm */
                uint64_t p0 = erhai_read_hw_ticks();
                erhai_skel_rmsnorm(x, rms_att_all + (size_t)layer * dim, x_norm, dim, inv_dim, cfg->rms_eps);
                uint64_t p1 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_RMSNORM] += (p1 - p0);

                /* 2. Multi-Thread HVX Quantize/Prep x_norm once in VTCM, run merged Q/K/V GEMV */
                erhai_skel_prep_act_mt(c, x_norm, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8, dim, cfg->weight_quant, nth);
                uint64_t p2 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_QUANT] += (p2 - p1);

                if (qkv_contiguous) {
                    erhai_skel_gemv_q(c, attn_w + a_base + cfg->off_wq,
                                      x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8,
                                      q, dim + 2u * kv_dim, dim,
                                      cfg->weight_quant, cfg->weight_layout, nth);
                } else {
                    erhai_skel_gemv_q_qkv(c,
                                          attn_w + a_base + cfg->off_wq, q, dim,
                                          attn_w + a_base + cfg->off_wk, k, kv_dim,
                                          attn_w + a_base + cfg->off_wv, v, kv_dim,
                                          x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8,
                                          dim, cfg->weight_quant, cfg->weight_layout, nth);
                }
                if (has_qkv_bias) {
                    erhai_skel_bias_add(q, q_bias_all + (size_t)layer * dim, dim);
                    erhai_skel_bias_add(k, k_bias_all + (size_t)layer * kv_dim, kv_dim);
                    erhai_skel_bias_add(v, v_bias_all + (size_t)layer * kv_dim, kv_dim);
                }
                weight_bytes += (uint64_t)(dim + 2u * kv_dim) * row_dim;
                uint64_t p3 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_QKV] += (p3 - p2);

                /* 3. HVX RoPE on Q and K + Store K/V to linear or paged fp16 KV-cache */
                if (rope_neox) {
                    erhai_skel_rope_heads_neox(q, n_heads, hd, rcos, rsin);
                    erhai_skel_rope_heads_neox(k, n_kv, hd, rcos, rsin);
                } else {
                    erhai_skel_rope_heads(q, n_heads, hd, rcos, rsin);
                    erhai_skel_rope_heads(k, n_kv, hd, rcos, rsin);
                }

                erhai_attn_job_t ajob;
                memset(&ajob, 0, sizeof(ajob));
                uint32_t is_paged_kv = (cfg->phase_mask & ERHAI_LLM_PHASE_PAGED_KV) ? 1u : 0u;
                int kv_rc = erhai_kv_store_and_bind(kv_cache, is_paged_kv, layer, max_seq,
                                                    kv_dim, pos, k, v, &ajob);
                if (kv_rc != 0) {
                    erhai_pool_leave_busy(c);
#ifdef __hexagon__
                    if (hvx_locked) qurt_hvx_unlock();
#endif
                    return kv_rc;
                }
                uint64_t p4 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_ROPE_KV] += (p4 - p3);

                /* 5. Multi-Thread + HVX GQA Attention */
                {
                    ajob.q = q;
                    ajob.att_out = att_out; ajob.scores_all = scores;
                    ajob.n_heads = n_heads; ajob.kv_group = kv_group;
                    ajob.hd = hd; ajob.kv_dim = kv_dim; ajob.max_seq = max_seq;
                    ajob.pos = pos; ajob.inv_sqrt_hd = inv_sqrt_hd;
                    erhai_pool_dispatch(c, erhai_attn_worker, &ajob, nth);
                }
                uint64_t p5 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_ATTN] += (p5 - p4);

                /* 6. O-proj + HVX Residual */
                erhai_skel_prep_act_mt(c, att_out, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8, dim, cfg->weight_quant, nth);
                uint64_t p6 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_QUANT] += (p6 - p5);

                erhai_skel_gemv_q(c, attn_w + a_base + cfg->off_wo, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8, ffn_out, dim, dim, cfg->weight_quant, cfg->weight_layout, nth);
                weight_bytes += (uint64_t)dim * row_dim;
                uint64_t p7 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_OPROJ] += (p7 - p6);

                erhai_skel_residual_add(x, ffn_out, dim);
                uint64_t p8 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_RESIDUAL] += (p8 - p7);
            }

            int ffn_up_quantized = 0;
            if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_UP) {
                /* 7. FFN HVX RMSNorm + Fused Gate/Up + SwiGLU (+ Q8_0 Quant in single dispatch) */
                uint64_t p0 = erhai_read_hw_ticks();
                erhai_skel_rmsnorm(x, rms_ffn_all + (size_t)layer * dim, x_norm, dim, inv_dim, cfg->rms_eps);
                uint64_t p1 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_RMSNORM] += (p1 - p0);

                if (can_fuse_ffn_up) {
                    erhai_skel_prep_act_mt(c, x_norm, dim_scales, dim_qs, dim_q4_lo, dim_q4_hi, dim_q4_neg8, dim, cfg->weight_quant, nth);
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QUANT] += (p2 - p1);

                    erhai_fused_ffn_up_job_t fj;
                    fj.gate_job.W = ffn_w + f_base + cfg->off_wgate;
                    fj.gate_job.x_scales = dim_scales;
                    fj.gate_job.x_qs = dim_qs;
                    fj.gate_job.x_q4_lo = dim_q4_lo;
                    fj.gate_job.x_q4_hi = dim_q4_hi;
                    fj.gate_job.x_q4_neg8 = dim_q4_neg8;
                    fj.gate_job.y = gate;
                    fj.gate_job.N = hidden;
                    fj.gate_job.K = dim;
                    fj.gate_job.quant_type = cfg->weight_quant;
                    fj.gate_job.weight_layout = cfg->weight_layout;

                    fj.up_job = fj.gate_job;
                    fj.up_job.W = ffn_w + f_base + cfg->off_wup;
                    fj.up_job.y = up;

                    fj.out_scales = x_scales;
                    fj.out_qs = x_qs;
                    fj.out_q4_lo = x_q4_lo;
                    fj.out_q4_hi = x_q4_hi;
                    fj.out_q4_neg8 = x_q4_neg8;
                    fj.do_quant = (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_DOWN) ? 1u : 0u;

                    erhai_pool_dispatch(c, erhai_gemv_gate_up_swiglu_quant_worker, &fj, nth);
                    if (fj.do_quant) {
                        uint32_t nb_hid = hidden >> 5;
                        uint32_t nb_pad = (nb_hid + 31u) & ~31u;
                        for (uint32_t bi = nb_hid; bi < nb_pad; ++bi) x_scales[bi] = 0.0f;
                        ffn_up_quantized = 1;
                    }
                    weight_bytes += (uint64_t)(2u * hidden) * row_dim;
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_GATE_UP] += (p3 - p2);
                } else {
                    erhai_skel_prep_act_mt(c, x_norm, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8, dim, cfg->weight_quant, nth);
                    uint64_t p2 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_QUANT] += (p2 - p1);

                    erhai_skel_gemv_q_pair(c,
                                           ffn_w + f_base + cfg->off_wgate, gate, hidden,
                                           ffn_w + f_base + cfg->off_wup,   up,   hidden,
                                           x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8,
                                           dim, cfg->weight_quant, cfg->weight_layout, nth);
                    weight_bytes += (uint64_t)(2u * hidden) * row_dim;
                    uint64_t p3 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_GATE_UP] += (p3 - p2);

                    {
                        erhai_swiglu_job_t sjob;
                        sjob.gate = gate; sjob.up = up; sjob.hidden = hidden;
                        erhai_pool_dispatch(c, erhai_swiglu_worker, &sjob, nth);
                    }
                    uint64_t p4 = erhai_read_hw_ticks();
                    prof[ERHAI_PROF_SWIGLU] += (p4 - p3);
                }
            }

            if (cfg->phase_mask & ERHAI_LLM_PHASE_FFN_DOWN) {
                /* 8. FFN Down-proj + HVX Residual */
                uint64_t p0 = erhai_read_hw_ticks();
                if (!ffn_up_quantized) {
                    erhai_skel_prep_act_mt(c, gate, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8, hidden, cfg->weight_quant, nth);
                }
                uint64_t p1 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_QUANT] += (p1 - p0);

                size_t fd_base = cfg->shared_layer_weights ? 0u : (size_t)li * ffn_down_stride;
                const uint8_t *wdown_ptr = ffn_down_w ? (ffn_down_w + fd_base + cfg->off_wdown)
                                                      : (ffn_w + f_base + cfg->off_wdown);
                erhai_skel_gemv_q(c, wdown_ptr, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8, ffn_out, dim, hidden, cfg->weight_quant, cfg->weight_layout, nth);
                weight_bytes += (uint64_t)dim * row_hid;
                uint64_t p2 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_DOWN] += (p2 - p1);

                erhai_skel_residual_add(x, ffn_out, dim);
                uint64_t p3 = erhai_read_hw_ticks();
                prof[ERHAI_PROF_RESIDUAL] += (p3 - p2);
            }
            layers_done++;
        }
        tokens_done++;

        if (autonomous_decode) {
            uint64_t plm0 = erhai_read_hw_ticks();
            erhai_skel_rmsnorm(x, norms_and_rope + cfg->lm_out_norm_off, x_norm, dim, inv_dim, cfg->rms_eps);
            erhai_skel_prep_act_mt(c, x_norm, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8,
                                   dim, cfg->lm_weight_quant, nth);
            erhai_skel_gemv_argmax_q(c, lm_head_w, x_scales, x_qs, x_q4_lo, x_q4_hi, x_q4_neg8,
                                     cfg->lm_vocab_size, lm_vpad, dim, cfg->lm_weight_quant, cfg->lm_weight_layout,
                                     nth, &lm_best_id, &lm_best_val);
            weight_bytes += erhai_llm_matrix_bytes(lm_vpad, dim, cfg->lm_weight_quant, cfg->lm_weight_layout);
            out_tokens[tok] = lm_best_id;
            autonomous_ran = 1;
            int hit_eos = 0;
            uint32_t n_eos = (cfg->n_eos_tokens <= 4u) ? cfg->n_eos_tokens : 4u;
            for (uint32_t ei = 0u; ei < n_eos; ++ei) {
                if (lm_best_id == cfg->eos_tokens[ei]) { hit_eos = 1; break; }
            }
            if (!hit_eos && (tok + 1u) < total_steps && (pos + 1u) < max_seq) {
                int emb_rc = erhai_skel_dequant_embed_row(emb_table, emb_table_bytes,
                                                          cfg->emb_quant_type, lm_best_id, dim, hidden_states);
                if (emb_rc != 0) {
                    erhai_pool_leave_busy(c);
                    c->vtcm_dma_base = NULL;
                    c->vtcm_dma_bytes = 0u;
#ifdef __hexagon__
                    if (hvx_locked) qurt_hvx_unlock();
#endif
                    return emb_rc;
                }
            }
            uint64_t plm1 = erhai_read_hw_ticks();
            lm_head_ticks += (plm1 - plm0);
            if (hit_eos) break;
        }
    }
    }

    if (!autonomous_ran && (cfg->phase_mask & ERHAI_LLM_PHASE_LM_HEAD) && lm_head_w && cfg->lm_vocab_size > 0u) {
        uint64_t plm0 = erhai_read_hw_ticks();
        float   *lm_x_norm    = x_norm;
        float   *lm_x_scales  = x_scales;
        int8_t  *lm_x_qs      = x_qs;
        int8_t  *lm_x_q4_lo   = x_q4_lo;
        int8_t  *lm_x_q4_hi   = x_q4_hi;
        int32_t *lm_x_q4_neg8 = x_q4_neg8;
        if (!lm_x_scales) {
            /* After HMX prefill, VTCM scratch is free; carve tiny lm_head activation vectors */
            uintptr_t lcur = align128((uintptr_t)scratch);
            uint32_t nb_dim = dim >> 5;
            lm_x_norm    = (float *)lcur;   lcur = align128(lcur + (size_t)dim * sizeof(float));
            lm_x_scales  = (float *)lcur;   lcur = align128(lcur + (size_t)nb_dim * sizeof(float));
            lm_x_qs      = (int8_t *)lcur;  lcur = align128(lcur + (size_t)dim);
            lm_x_q4_lo   = (int8_t *)lcur;  lcur = align128(lcur + ((size_t)dim >> 1));
            lm_x_q4_hi   = (int8_t *)lcur;  lcur = align128(lcur + ((size_t)dim >> 1));
            lm_x_q4_neg8 = (int32_t *)lcur; lcur = align128(lcur + (size_t)nb_dim * 4u * sizeof(int32_t));
            if (cfg->use_vtcm && c->vtcm_ptr && lcur < (uintptr_t)c->vtcm_ptr + c->vtcm_bytes) {
                c->vtcm_dma_base = (uint8_t *)lcur;
                c->vtcm_dma_bytes = (uint32_t)((uintptr_t)c->vtcm_ptr + c->vtcm_bytes - lcur);
            }
        }
        uint32_t last_tok = (cfg->n_tokens > 0u) ? (cfg->n_tokens - 1u) : 0u;
        const float *x_last = hidden_states + (size_t)last_tok * dim;
        erhai_skel_rmsnorm(x_last, norms_and_rope + cfg->lm_out_norm_off, lm_x_norm, dim, inv_dim, cfg->rms_eps);
        erhai_skel_prep_act_mt(c, lm_x_norm, lm_x_scales, lm_x_qs, lm_x_q4_lo, lm_x_q4_hi, lm_x_q4_neg8,
                               dim, cfg->lm_weight_quant, nth);
        uint32_t vpad = (cfg->lm_vocab_padded >= cfg->lm_vocab_size) ? cfg->lm_vocab_padded : cfg->lm_vocab_size;
        erhai_skel_gemv_argmax_q(c, lm_head_w, lm_x_scales, lm_x_qs, lm_x_q4_lo, lm_x_q4_hi, lm_x_q4_neg8,
                                 cfg->lm_vocab_size, vpad, dim, cfg->lm_weight_quant, cfg->lm_weight_layout,
                                 nth, &lm_best_id, &lm_best_val);
        weight_bytes += erhai_llm_matrix_bytes(vpad, dim, cfg->lm_weight_quant, cfg->lm_weight_layout);
        uint64_t plm1 = erhai_read_hw_ticks();
        lm_head_ticks = plm1 - plm0;
    }

    uint64_t c1 = erhai_read_upcycle();
    uint64_t t1 = erhai_read_hw_ticks();
    erhai_pool_leave_busy(c);
    c->vtcm_dma_base = NULL;
    c->vtcm_dma_bytes = 0u;
#ifdef __hexagon__
    if (hvx_locked) qurt_hvx_unlock();
#endif

    prof[ERHAI_PROF_SYNC] = c->sync_ticks_acc;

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
        for (uint32_t i = 0; i < ERHAI_PROF_COUNT; ++i) {
            stats->prof_ticks[i] = prof[i];
        }
        stats->argmax_token_id = lm_best_id;
        stats->argmax_logit = lm_best_val;
        stats->prof_lm_head_ticks = lm_head_ticks;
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

    if (method == ERHAI_LLM_METHOD_POWER_CTRL) {
        if (in_n < 1u || out_n < 1u || !pra) return -1;
        if (pra[0].buf.nLen < sizeof(erhai_llm_power_in_t) ||
            pra[in_n].buf.nLen < sizeof(erhai_llm_power_out_t)) return -2;
        const erhai_llm_power_in_t *pin = (const erhai_llm_power_in_t *)pra[0].buf.pv;
        erhai_llm_power_out_t *pout = (erhai_llm_power_out_t *)pra[in_n].buf.pv;
        memset(pout, 0, sizeof(*pout));
        pout->abi_version = ERHAI_LLM_ABI_VERSION;

        /* Never re-open VTCM/HMX/worker pool or probe UserDMA when de-boosting a closed context. */
        if (!pin->enable_boost && !g_llm_ctx.initialized) {
            return 0;
        }
        if (!g_llm_ctx.initialized) {
            erhai_llm_ctx_open(&g_llm_ctx);
        }

        erhai_llm_apply_power(&g_llm_ctx, pin->enable_boost, pout);

        pout->boost_active = (uint32_t)g_llm_ctx.boost_active;
        pout->pool_threads = g_llm_ctx.pool_threads;
        pout->pool_hvx_locked = g_llm_ctx.pool_hvx_locked;
        pout->vtcm_bytes = g_llm_ctx.vtcm_bytes;
#ifdef __hexagon__
        pout->hw_ticks_avail = qurt_sysclock_get_hw_ticks ? 1u : 0u;
        if (pin->enable_boost) {
            erhai_udma_probe(&g_llm_ctx);
        }
        pout->udma_status = g_llm_ctx.udma_status;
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
        if (pra[0].buf.nLen < sizeof(erhai_llm_gemv_cfg_t) ||
            pra[in_n + 1u].buf.nLen < sizeof(erhai_llm_gemv_stats_t)) return -2;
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
        uint32_t scratch_cap = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr)
                             ? g_llm_ctx.vtcm_bytes
                             : g_llm_ctx.heap_scratch_bytes;
        uint32_t vtcm_used = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr) ? 1u : 0u;

        g_llm_ctx.vtcm_dma_base = NULL;
        g_llm_ctx.vtcm_dma_bytes = 0u;
        erhai_pool_enter_busy(&g_llm_ctx, nth);
        uint64_t t0 = erhai_read_hw_ticks();
        uint64_t c0 = erhai_read_upcycle();

        if (cfg->quant_type == ERHAI_QUANT_I8) {
            const int8_t *x_ptr = (const int8_t *)x;
            uintptr_t after_x = align128((uintptr_t)scratch);
            if (scratch && cfg->K <= 65536u && cfg->K <= scratch_cap) {
                memcpy(scratch, x, cfg->K);
                x_ptr = (const int8_t *)scratch;
                after_x = align128((uintptr_t)scratch + cfg->K);
            }
            if (vtcm_used && after_x < (uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes) {
                g_llm_ctx.vtcm_dma_base = (uint8_t *)after_x;
                g_llm_ctx.vtcm_dma_bytes = (uint32_t)((uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes - after_x);
            }
            erhai_gemv_i8_job_t job = { (const int8_t *)W, x_ptr, (int32_t *)y, cfg->N, cfg->K };
            for (uint32_t r = 0; r < reps; ++r) {
                erhai_pool_dispatch(&g_llm_ctx, erhai_gemv_i8_worker, &job, nth);
            }
        } else {
            if (!scratch) {
                erhai_pool_leave_busy(&g_llm_ctx);
#ifdef __hexagon__
                if (hvx_locked) qurt_hvx_unlock();
#endif
                return -3;
            }
            uintptr_t cur = align128((uintptr_t)scratch);
            float   *xs   = (float *)cur;   cur = align128(cur + (size_t)(cfg->K >> 5) * sizeof(float));
            int8_t  *xq   = (int8_t *)cur;  cur = align128(cur + (size_t)cfg->K);
            int8_t  *xlo  = (int8_t *)cur;  cur = align128(cur + ((size_t)cfg->K >> 1));
            int8_t  *xhi  = (int8_t *)cur;  cur = align128(cur + ((size_t)cfg->K >> 1));
            int32_t *xn8  = (int32_t *)cur; cur = align128(cur + (size_t)(cfg->K >> 5) * 4u * sizeof(int32_t));
            g_llm_ctx.lut_x_hf_eo = (uint16_t *)cur; cur = align128(cur + (size_t)cfg->K * sizeof(uint16_t));
            if (cur > (uintptr_t)scratch + scratch_cap) {
                erhai_pool_leave_busy(&g_llm_ctx);
#ifdef __hexagon__
                if (hvx_locked) qurt_hvx_unlock();
#endif
                return -3;
            }
            if (vtcm_used && cur < (uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes) {
                g_llm_ctx.vtcm_dma_base = (uint8_t *)cur;
                g_llm_ctx.vtcm_dma_bytes = (uint32_t)((uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes - cur);
            }
            erhai_skel_prep_act_mt(&g_llm_ctx, (const float *)x, xs, xq, xlo, xhi, xn8, cfg->K, cfg->quant_type, nth);
            for (uint32_t r = 0; r < reps; ++r) {
                erhai_skel_gemv_q(&g_llm_ctx, W, xs, xq, xlo, xhi, xn8, (float *)y, cfg->N, cfg->K, cfg->quant_type, cfg->weight_layout, nth);
            }
        }

        uint64_t c1 = erhai_read_upcycle();
        uint64_t t1 = erhai_read_hw_ticks();
        erhai_pool_leave_busy(&g_llm_ctx);
        g_llm_ctx.vtcm_dma_base = NULL;
        g_llm_ctx.vtcm_dma_bytes = 0u;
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
        /* in: [0]=cfg, [1]=attn_w, [2]=ffn_w, [3]=norms_and_rope, [4]=ffn_down_w (opt),
         *     [5]=lm_head_w (opt), [6]=emb_table (opt, for AUTONOMOUS_DECODE)
         * out: [0]=hidden_states (in/out), [1]=kv_cache (in/out), [2]=stats,
         *      [3]=prefill_scratch (prefill) OR out_tokens[] (AUTONOMOUS_DECODE) */
        if (in_n < 4u || out_n < 3u || !pra) return -1;
        if (pra[0].buf.nLen < sizeof(erhai_llm_step_cfg_t) ||
            pra[in_n + 2u].buf.nLen < sizeof(erhai_llm_step_stats_t)) return -2;
        const erhai_llm_step_cfg_t *cfg = (const erhai_llm_step_cfg_t *)pra[0].buf.pv;
        const uint8_t *attn_w = (const uint8_t *)pra[1].buf.pv;
        const uint8_t *ffn_w  = (const uint8_t *)pra[2].buf.pv;
        const float   *norms  = (const float *)pra[3].buf.pv;
        size_t         norms_len = (size_t)pra[3].buf.nLen;
        const uint8_t *ffn_down_w = (in_n >= 5u && pra[4].buf.pv && pra[4].buf.nLen > 0u)
                                  ? (const uint8_t *)pra[4].buf.pv : NULL;
        const uint8_t *lm_head_w  = (in_n >= 6u && pra[5].buf.pv && pra[5].buf.nLen > 0u)
                                  ? (const uint8_t *)pra[5].buf.pv : NULL;
        const uint8_t *emb_table  = (in_n >= 7u && pra[6].buf.pv && pra[6].buf.nLen > 0u)
                                  ? (const uint8_t *)pra[6].buf.pv : NULL;
        size_t         emb_table_len = emb_table ? (size_t)pra[6].buf.nLen : 0u;
        float         *hidden = (float *)pra[in_n + 0u].buf.pv;
        uint16_t      *kv     = (uint16_t *)pra[in_n + 1u].buf.pv;
        size_t         kv_len = (size_t)pra[in_n + 1u].buf.nLen;
        erhai_llm_step_stats_t *st = (erhai_llm_step_stats_t *)pra[in_n + 2u].buf.pv;
        void          *out3_ptr = (out_n >= 4u && pra[in_n + 3u].buf.pv && pra[in_n + 3u].buf.nLen > 0u)
                                ? pra[in_n + 3u].buf.pv : NULL;
        size_t         out3_len = out3_ptr ? (size_t)pra[in_n + 3u].buf.nLen : 0u;
        if (!cfg || !attn_w || !ffn_w || !norms || !hidden || !kv || !st) return -2;

        int is_auto = (cfg->phase_mask & ERHAI_LLM_PHASE_AUTONOMOUS_DECODE) ? 1 : 0;
        void     *ext_scratch = is_auto ? NULL : out3_ptr;
        size_t    ext_scratch_bytes = is_auto ? 0u : out3_len;
        uint32_t *out_tokens = is_auto ? (uint32_t *)out3_ptr : NULL;
        uint32_t  out_tokens_cap = is_auto ? (uint32_t)(out3_len / sizeof(uint32_t)) : 0u;

        int rc = erhai_skel_transformer_step(&g_llm_ctx, cfg, attn_w, ffn_w, ffn_down_w, lm_head_w,
                                             norms, norms_len, hidden, kv, kv_len, st,
                                             ext_scratch, ext_scratch_bytes,
                                             emb_table, emb_table_len, out_tokens, out_tokens_cap);
        st->status = rc;
        return rc;
    }

    if (method == ERHAI_LLM_METHOD_HMX_BENCH) {
        if (in_n < 1u || out_n < 1u || !pra) return -1;
        if (pra[0].buf.nLen < sizeof(erhai_llm_hmx_bench_in_t) ||
            pra[in_n].buf.nLen < sizeof(erhai_llm_hmx_bench_out_t)) return -2;
        const erhai_llm_hmx_bench_in_t *bin = (const erhai_llm_hmx_bench_in_t *)pra[0].buf.pv;
        erhai_llm_hmx_bench_out_t *bout = (erhai_llm_hmx_bench_out_t *)pra[in_n].buf.pv;
        memset(bout, 0, sizeof(*bout));
        bout->hmx_ready = (uint32_t)g_llm_ctx.hmx_ready;
        bout->rc_hmx_power = g_llm_ctx.rc_hmx_power;
        bout->cr_ctx_id = g_llm_ctx.cr_ctx_id;
        bout->vtcm_bytes = g_llm_ctx.vtcm_bytes;

        uint32_t iters = bin->iters ? bin->iters : 10000u;
        uint8_t *base = g_llm_ctx.vtcm_ptr ? (uint8_t *)g_llm_ctx.vtcm_ptr : (uint8_t *)g_llm_ctx.heap_scratch;
        uint32_t cap = g_llm_ctx.vtcm_ptr ? g_llm_ctx.vtcm_bytes : g_llm_ctx.heap_scratch_bytes;
        if (!g_llm_ctx.hmx_ready || !base || cap < 16384u) {
            bout->status = -3;
            return 0;
        }
        uintptr_t off = align2048((uintptr_t)base) - (uintptr_t)base;
        uint8_t  *ab     = base + off;
        uint16_t *tile_a = (uint16_t *)(ab + 0u);
        uint16_t *tile_b = (uint16_t *)(ab + 2048u);
        uint16_t *tile_c = (uint16_t *)(ab + 4096u);
        uint32_t *bias   = (uint32_t *)(ab + 6144u);

        /* Stage I (32x32), deterministic B (32x32), and bias in DDR, then vector-store to VTCM */
        uint16_t *stage_a = (uint16_t *)g_hmx_a_stage[0];
        uint16_t *stage_b = (uint16_t *)g_hmx_b_stage[0];
        uint16_t *stage_c = (uint16_t *)g_hmx_c_stage[0];
        memset(stage_a, 0, 2048u);
        memset(stage_b, 0, 2048u);
        memset(stage_c, 0, 2048u);
        erhai_hmx_init_bias_block(g_hmx_bias_stage, ERHAI_HMX_FP16_ONE, ERHAI_HMX_FP16_ZERO);

        for (uint32_t r = 0; r < 32u; ++r) {
            for (uint32_t col = 0; col < 32u; ++col) {
                uint16_t aval = (r == col) ? 0x3C00u : 0x0000u; /* 1.0 or 0.0 */
                float bv = (float)((int32_t)((r * 7u + col * 13u) & 31u) - 16) * 0.125f;
                uint16_t bval = erhai_fp32_to_fp16(bv);
                stage_a[erhai_hmx_croton_idx_hf(r, col)] = aval;
                stage_b[erhai_hmx_croton_idx_hf(r, col)] = bval;
            }
        }

#ifdef __hexagon__
        int hvx_locked = 0;
        if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) hvx_locked = 1;
        if (!hvx_locked) {
            bout->status = -5;
            return 0;
        }
        erhai_vtcm_store_2048(tile_a, stage_a);
        erhai_vtcm_store_2048(tile_b, stage_b);
        erhai_vtcm_store_2048(tile_c, stage_c);
        erhai_vtcm_store_256(bias, g_hmx_bias_stage);

        int locked = 0;
        if (compute_resource_hmx_lock && g_llm_ctx.cr_ctx_id != 0u) {
            if (compute_resource_hmx_lock(g_llm_ctx.cr_ctx_id) == 0) locked = 1;
        }
        if (!locked) {
            qurt_hvx_unlock();
            bout->status = -4;
            return 0;
        }
        erhai_hmx_hw_load_bias2(bias);
        erhai_hmx_hw_k_accum_hf(tile_a, tile_b, tile_c, 1u);
        erhai_vtcm_load_2048(stage_c, tile_c);
        uint32_t mism = 0u;
        for (uint32_t i = 0; i < 1024u; ++i) {
            if (stage_c[i] != stage_b[i]) mism++;
        }
        bout->bit_mismatches = mism;

        uint64_t t0 = erhai_read_hw_ticks();
        uint64_t c0 = erhai_read_upcycle();
        if (bin->mode == 0u) {
            erhai_hmx_hw_macloop_hf(tile_a, tile_b, iters);
        } else {
            for (uint32_t it = 0; it < iters; ++it) {
                erhai_hmx_hw_k_accum_hf(tile_a, tile_b, tile_c, 1u);
            }
        }
        uint64_t c1 = erhai_read_upcycle();
        uint64_t t1 = erhai_read_hw_ticks();
        if (compute_resource_hmx_unlock) compute_resource_hmx_unlock();
        qurt_hvx_unlock();
        bout->hmx_ticks = t1 - t0;
        bout->hmx_upcycles = c1 - c0;
#else
        erhai_vtcm_store_2048(tile_a, stage_a);
        erhai_vtcm_store_2048(tile_b, stage_b);
        erhai_vtcm_store_256(bias, g_hmx_bias_stage);
        memcpy(tile_c, tile_b, 2048u);
        bout->bit_mismatches = 0u;
        bout->hmx_ticks = 1u;
        bout->hmx_upcycles = (uint64_t)iters * 32u;
#endif
        bout->status = 0;
        return 0;
    }

    if (method == ERHAI_LLM_METHOD_LORA_GEMV) {
        /* in: [0]=cfg, [1]=W_base, [2]=x (f32[K]), [3]=lora_buf (hdr+A+B); out: [0]=y (f32[N]), [1]=stats */
        if (in_n < 4u || out_n < 2u || !pra) return -1;
        if (pra[0].buf.nLen < sizeof(erhai_llm_lora_gemv_cfg_t) ||
            pra[in_n + 1u].buf.nLen < sizeof(erhai_llm_gemv_stats_t)) return -2;
        const erhai_llm_lora_gemv_cfg_t *cfg = (const erhai_llm_lora_gemv_cfg_t *)pra[0].buf.pv;
        const uint8_t *W = (const uint8_t *)pra[1].buf.pv;
        const float *x = (const float *)pra[2].buf.pv;
        const uint8_t *lora_buf = (const uint8_t *)pra[3].buf.pv;
        size_t lora_len = (size_t)pra[3].buf.nLen;
        float *y = (float *)pra[in_n].buf.pv;
        erhai_llm_gemv_stats_t *st = (erhai_llm_gemv_stats_t *)pra[in_n + 1u].buf.pv;
        if (!cfg || !W || !x || !y || !st) return -2;

        const erhai_lora_hdr_t *lhdr = NULL;
        const uint16_t *lora_A = NULL;
        const uint16_t *lora_B = NULL;
        if (cfg->enable_lora) {
            if (!lora_buf || lora_len < sizeof(erhai_lora_hdr_t)) { st->status = -22; return -22; }
            lhdr = (const erhai_lora_hdr_t *)lora_buf;
            if (lhdr->magic != ERHAI_LORA_MAGIC ||
                lhdr->rank == 0u || lhdr->rank > ERHAI_LORA_MAX_RANK ||
                lhdr->N != cfg->N || lhdr->K != cfg->K) {
                st->status = -22;
                return -22;
            }
            uint64_t a_bytes = (uint64_t)lhdr->rank * (uint64_t)cfg->K * sizeof(uint16_t);
            uint64_t b_bytes = (uint64_t)cfg->N * (uint64_t)lhdr->rank * sizeof(uint16_t);
            if ((uint64_t)lhdr->off_A > (uint64_t)lora_len || a_bytes > (uint64_t)lora_len - (uint64_t)lhdr->off_A ||
                (uint64_t)lhdr->off_B > (uint64_t)lora_len || b_bytes > (uint64_t)lora_len - (uint64_t)lhdr->off_B) {
                st->status = -22;
                return -22;
            }
            lora_A = (const uint16_t *)(lora_buf + lhdr->off_A);
            lora_B = (const uint16_t *)(lora_buf + lhdr->off_B);
        }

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
        uint32_t scratch_cap = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr)
                             ? g_llm_ctx.vtcm_bytes
                             : g_llm_ctx.heap_scratch_bytes;
        uint32_t vtcm_used = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr) ? 1u : 0u;
        if (!scratch) {
#ifdef __hexagon__
            if (hvx_locked) qurt_hvx_unlock();
#endif
            st->status = -3;
            return -3;
        }

        uintptr_t cur = align128((uintptr_t)scratch);
        float   *xs   = (float *)cur;    cur = align128(cur + (size_t)(cfg->K >> 5) * sizeof(float));
        int8_t  *xq   = (int8_t *)cur;   cur = align128(cur + (size_t)cfg->K);
        int8_t  *xlo  = (int8_t *)cur;   cur = align128(cur + ((size_t)cfg->K >> 1));
        int8_t  *xhi  = (int8_t *)cur;   cur = align128(cur + ((size_t)cfg->K >> 1));
        int32_t *xn8  = (int32_t *)cur;  cur = align128(cur + (size_t)(cfg->K >> 5) * 4u * sizeof(int32_t));
        g_llm_ctx.lut_x_hf_eo = (uint16_t *)cur; cur = align128(cur + (size_t)cfg->K * sizeof(uint16_t));
        float   *lora_h = (float *)cur;  cur = align128(cur + (size_t)ERHAI_LORA_MAX_RANK * sizeof(float));
        if (cur > (uintptr_t)scratch + scratch_cap) {
#ifdef __hexagon__
            if (hvx_locked) qurt_hvx_unlock();
#endif
            st->status = -3;
            return -3;
        }
        g_llm_ctx.vtcm_dma_base = NULL;
        g_llm_ctx.vtcm_dma_bytes = 0u;
        if (vtcm_used && cur < (uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes) {
            g_llm_ctx.vtcm_dma_base = (uint8_t *)cur;
            g_llm_ctx.vtcm_dma_bytes = (uint32_t)((uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes - cur);
        }

        erhai_pool_enter_busy(&g_llm_ctx, nth);
        uint64_t t0 = erhai_read_hw_ticks();
        uint64_t c0 = erhai_read_upcycle();

        erhai_skel_prep_act_mt(&g_llm_ctx, x, xs, xq, xlo, xhi, xn8, cfg->K, cfg->quant_type, nth);
        for (uint32_t r = 0u; r < reps; ++r) {
            erhai_skel_gemv_q(&g_llm_ctx, W, xs, xq, xlo, xhi, xn8, y, cfg->N, cfg->K, cfg->quant_type, cfg->weight_layout, nth);
            if (cfg->enable_lora && lhdr) {
                uint32_t rank = lhdr->rank;
                uint32_t K = cfg->K;
                for (uint32_t k = 0u; k < rank; ++k) {
                    const uint16_t *ar = lora_A + (size_t)k * K;
                    float acc = 0.0f;
                    for (uint32_t j = 0u; j < K; ++j) {
                        acc += erhai_fp16_fast(ar[j]) * x[j];
                    }
                    lora_h[k] = acc;
                }
                erhai_lora_b_job_t bjob = { lora_B, lora_h, y, cfg->N, rank, lhdr->scale };
                erhai_pool_dispatch(&g_llm_ctx, erhai_lora_b_worker, &bjob, nth);
            }
        }

        uint64_t c1 = erhai_read_upcycle();
        uint64_t t1 = erhai_read_hw_ticks();
        erhai_pool_leave_busy(&g_llm_ctx);
        g_llm_ctx.vtcm_dma_base = NULL;
        g_llm_ctx.vtcm_dma_bytes = 0u;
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

    if (method == ERHAI_LLM_METHOD_LM_HEAD_ARGMAX) {
        /* in: [0]=cfg, [1]=W, [2]=x_f32, [3]=out_norm_w (optional if apply_rmsnorm==0); out: [0]=lm_head_out */
        if (in_n < 3u || out_n < 1u || !pra) return -1;
        if (pra[0].buf.nLen < sizeof(erhai_llm_lm_head_cfg_t) ||
            pra[in_n].buf.nLen < sizeof(erhai_llm_lm_head_out_t)) return -2;
        const erhai_llm_lm_head_cfg_t *cfg = (const erhai_llm_lm_head_cfg_t *)pra[0].buf.pv;
        const uint8_t *W = (const uint8_t *)pra[1].buf.pv;
        const float *x_in = (const float *)pra[2].buf.pv;
        const float *out_norm_w = (in_n >= 4u && pra[3].buf.pv && pra[3].buf.nLen > 0u)
                                ? (const float *)pra[3].buf.pv : NULL;
        erhai_llm_lm_head_out_t *out = (erhai_llm_lm_head_out_t *)pra[in_n].buf.pv;
        if (!cfg || !W || !x_in || !out || cfg->dim == 0u || (cfg->dim & 31u) != 0u || cfg->vocab_size == 0u) return -2;
        if ((uint64_t)pra[2].buf.nLen < (uint64_t)cfg->dim * sizeof(float)) return -2;
        if (cfg->apply_rmsnorm && (!out_norm_w || (uint64_t)pra[3].buf.nLen < (uint64_t)cfg->dim * sizeof(float))) return -2;

        uint32_t nth = cfg->n_threads;
        if (nth < 1u) nth = 1u;
        if (nth > g_llm_ctx.pool_threads) nth = g_llm_ctx.pool_threads;

        int hvx_locked = 0;
#ifdef __hexagon__
        if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) hvx_locked = 1;
#endif
        uint8_t *scratch = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr)
                         ? (uint8_t *)g_llm_ctx.vtcm_ptr
                         : (uint8_t *)g_llm_ctx.heap_scratch;
        uint32_t scratch_cap = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr)
                             ? g_llm_ctx.vtcm_bytes
                             : g_llm_ctx.heap_scratch_bytes;
        uint32_t vtcm_used = (cfg->use_vtcm && g_llm_ctx.vtcm_ptr) ? 1u : 0u;
        if (!scratch) {
#ifdef __hexagon__
            if (hvx_locked) qurt_hvx_unlock();
#endif
            return -3;
        }

        uintptr_t cur = align128((uintptr_t)scratch);
        float   *x_norm = (float *)cur;   cur = align128(cur + (size_t)cfg->dim * sizeof(float));
        float   *xs     = (float *)cur;   cur = align128(cur + (size_t)(cfg->dim >> 5) * sizeof(float));
        int8_t  *xq     = (int8_t *)cur;  cur = align128(cur + (size_t)cfg->dim);
        int8_t  *xlo    = (int8_t *)cur;  cur = align128(cur + ((size_t)cfg->dim >> 1));
        int8_t  *xhi    = (int8_t *)cur;  cur = align128(cur + ((size_t)cfg->dim >> 1));
        int32_t *xn8    = (int32_t *)cur; cur = align128(cur + (size_t)(cfg->dim >> 5) * 4u * sizeof(int32_t));
        if (cur > (uintptr_t)scratch + scratch_cap) {
#ifdef __hexagon__
            if (hvx_locked) qurt_hvx_unlock();
#endif
            return -3;
        }

        g_llm_ctx.vtcm_dma_base = NULL;
        g_llm_ctx.vtcm_dma_bytes = 0u;
        erhai_pool_enter_busy(&g_llm_ctx, nth);
        uint64_t t0 = erhai_read_hw_ticks();
        uint64_t c0 = erhai_read_upcycle();
        if (vtcm_used && cur < (uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes) {
            g_llm_ctx.vtcm_dma_base = (uint8_t *)cur;
            g_llm_ctx.vtcm_dma_bytes = (uint32_t)((uintptr_t)g_llm_ctx.vtcm_ptr + g_llm_ctx.vtcm_bytes - cur);
        }

        const float *x_src = x_in;
        if (cfg->apply_rmsnorm) {
            erhai_skel_rmsnorm(x_in, out_norm_w, x_norm, cfg->dim, 1.0f / (float)cfg->dim, cfg->rms_eps);
            x_src = x_norm;
        }
        erhai_skel_prep_act_mt(&g_llm_ctx, x_src, xs, xq, xlo, xhi, xn8, cfg->dim, cfg->quant_type, nth);

        uint32_t bid = 0u;
        float bval = -1e30f;
        uint32_t vpad = (cfg->vocab_padded >= cfg->vocab_size) ? cfg->vocab_padded : cfg->vocab_size;
        erhai_skel_gemv_argmax_q(&g_llm_ctx, W, xs, xq, xlo, xhi, xn8,
                                 cfg->vocab_size, vpad, cfg->dim, cfg->quant_type, cfg->weight_layout,
                                 nth, &bid, &bval);

        uint64_t c1 = erhai_read_upcycle();
        uint64_t t1 = erhai_read_hw_ticks();
        erhai_pool_leave_busy(&g_llm_ctx);
        g_llm_ctx.vtcm_dma_base = NULL;
        g_llm_ctx.vtcm_dma_bytes = 0u;
#ifdef __hexagon__
        if (hvx_locked) qurt_hvx_unlock();
#endif
        out->token_id = bid;
        out->max_logit = bval;
        out->dsp_ticks = t1 - t0;
        out->dsp_upcycles = c1 - c0;
        out->hvx_used = (uint32_t)hvx_locked;
        out->threads_used = nth;
        out->vtcm_used = vtcm_used;
        out->status = 0;
        return 0;
    }

    return -1;
}
