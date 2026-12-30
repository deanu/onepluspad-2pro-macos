/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Clean-room SM8750 Hexagon v79 + HVX 128B ML/vision operator skeleton
 * (zero closed-source SDK).
 *
 * Build for SM8750 Hexagon v79 CDSP with upstream LLVM/Clang 21 + LLD 21:
 *   clang --target=hexagon-unknown-none-elf -mv79 -mhvx -mhvx-length=128b \
 *         -fPIC -O2 -Wall -Wextra -Werror -ffreestanding -fno-builtin \
 *         -c userland/fastrpc/erhai_ml_skel.c -o /tmp/erhai_ml_skel.o
 *   ld.lld -shared -soname liberhai_ml_skel.so --hash-style=sysv \
 *          -z max-page-size=0x1000 -Bsymbolic -T userland/fastrpc/hexagon_skel.ld \
 *          /tmp/erhai_ml_skel.o -o /tmp/liberhai_ml_skel.so
 *
 * Also compiles cleanly as standard host C11 (scalar fallback) for ASan/UBSan
 * host unit testing of ABI dispatch, bounds checking, and bit-exact math.
 */

#include "erhai_ml_abi.h"

#ifdef __hexagon__
/* Weak QuRT / POSIX / HAP symbols exported by fastrpc_shell_unsigned_3 on SM8750. */
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern erhai_u64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

extern int pthread_create(erhai_u32_t *tid, const void *attr,
                          void *(*start_routine)(void *), void *arg) __attribute__((weak));
extern int pthread_join(erhai_u32_t tid, void **retval) __attribute__((weak));

extern void *HAP_request_VTCM(unsigned int size, unsigned int single_page_flag) __attribute__((weak));
extern int HAP_release_VTCM(void *pVA) __attribute__((weak));

static inline erhai_u64_t skel_read_cycles(void)
{
    erhai_u64_t c;
    __asm__ volatile("%0 = upcycle" : "=r"(c));
    return c;
}

static inline erhai_u64_t skel_read_hw_ticks(void)
{
    return qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0ull;
}

static inline int skel_hvx_lock(erhai_u32_t flags)
{
    if (flags & ERHAI_ML_FLAG_DISABLE_HVX) return 0;
    if (qurt_hvx_lock && qurt_hvx_unlock && qurt_hvx_lock(1) == 0) return 1;
    return 0;
}

static inline void skel_hvx_unlock(int locked)
{
    if (locked && qurt_hvx_unlock) (void)qurt_hvx_unlock();
}

static int skel_threads_available(void)
{
    return (pthread_create && pthread_join);
}
#else
static inline erhai_u64_t skel_read_cycles(void) { return 0ull; }
static inline erhai_u64_t skel_read_hw_ticks(void) { return 0ull; }
static inline int skel_hvx_lock(erhai_u32_t flags) { (void)flags; return 0; }
static inline void skel_hvx_unlock(int locked) { (void)locked; }
#endif

static inline void skel_zero(void *dst, erhai_u32_t bytes)
{
    erhai_u8_t *p = (erhai_u8_t *)dst;
    for (erhai_u32_t i = 0; i < bytes; ++i) p[i] = 0u;
}

static inline void skel_copy(void *dst, const void *src, erhai_u32_t bytes)
{
    erhai_u8_t *d = (erhai_u8_t *)dst;
    const erhai_u8_t *s = (const erhai_u8_t *)src;
    for (erhai_u32_t i = 0; i < bytes; ++i) d[i] = s[i];
}

/* ============================================================================
 * Hexagon v79 HVX 128B Native Compute Kernels
 * ============================================================================ */
#ifdef __hexagon__

static erhai_i32_t hvx_dot_i8_128b(const erhai_i8_t *a, const erhai_i8_t *b, erhai_u32_t K)
{
    erhai_i32_t acc = 0;
    erhai_u32_t blocks = K >> 7;
    if (blocks > 0u) {
        erhai_i32_t tmp[32];
        __asm__ volatile(
            "v2 = vxor(v2, v2)\n"
            "1:\n"
            "v0 = vmemu(%0 + #0)\n"
            "v1 = vmemu(%1 + #0)\n"
            "v2.w += vrmpy(v0.b, v1.b)\n"
            "%0 = add(%0, #128)\n"
            "%1 = add(%1, #128)\n"
            "%2 = add(%2, #-1)\n"
            "p0 = cmp.gtu(%2, #0)\n"
            "if (p0) jump 1b\n"
            "r6 = #64\n"
            "v3 = vror(v2, r6)\n"
            "v2.w = vadd(v2.w, v3.w)\n"
            "r6 = #32\n"
            "v3 = vror(v2, r6)\n"
            "v2.w = vadd(v2.w, v3.w)\n"
            "r6 = #16\n"
            "v3 = vror(v2, r6)\n"
            "v2.w = vadd(v2.w, v3.w)\n"
            "r6 = #8\n"
            "v3 = vror(v2, r6)\n"
            "v2.w = vadd(v2.w, v3.w)\n"
            "r6 = #4\n"
            "v3 = vror(v2, r6)\n"
            "v2.w = vadd(v2.w, v3.w)\n"
            "vmemu(%3 + #0) = v2\n"
            : "+r"(a), "+r"(b), "+r"(blocks)
            : "r"(tmp)
            : "r6", "p0", "v0", "v1", "v2", "v3", "memory"
        );
        acc = tmp[0];
    }
    const erhai_u32_t tail = K & 127u;
    for (erhai_u32_t k = 0; k < tail; ++k) {
        acc += (erhai_i32_t)a[k] * (erhai_i32_t)b[k];
    }
    return acc;
}

/* 1x4 unrolled HVX 128B dot product: loads A once, computes 4 rows of B^T (512 MACs/iter). */
static void hvx_dot4_i8_128b(const erhai_i8_t *a,
                             const erhai_i8_t *b0, const erhai_i8_t *b1,
                             const erhai_i8_t *b2, const erhai_i8_t *b3,
                             erhai_u32_t K, erhai_i32_t out4[4])
{
    erhai_i32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    erhai_u32_t blocks = K >> 7;
    if (blocks > 0u) {
        erhai_i32_t tmp[4][32];
        __asm__ volatile(
            "v5 = vxor(v5, v5)\n"
            "v6 = vxor(v6, v6)\n"
            "v7 = vxor(v7, v7)\n"
            "v8 = vxor(v8, v8)\n"
            "1:\n"
            "v0 = vmemu(%0 + #0)\n"
            "v1 = vmemu(%1 + #0)\n"
            "v2 = vmemu(%2 + #0)\n"
            "v3 = vmemu(%3 + #0)\n"
            "v4 = vmemu(%4 + #0)\n"
            "v5.w += vrmpy(v0.b, v1.b)\n"
            "v6.w += vrmpy(v0.b, v2.b)\n"
            "v7.w += vrmpy(v0.b, v3.b)\n"
            "v8.w += vrmpy(v0.b, v4.b)\n"
            "%0 = add(%0, #128)\n"
            "%1 = add(%1, #128)\n"
            "%2 = add(%2, #128)\n"
            "%3 = add(%3, #128)\n"
            "%4 = add(%4, #128)\n"
            "%5 = add(%5, #-1)\n"
            "p0 = cmp.gtu(%5, #0)\n"
            "if (p0) jump 1b\n"
            "vmemu(%6 + #0) = v5\n"
            "vmemu(%6 + #1) = v6\n"
            "vmemu(%6 + #2) = v7\n"
            "vmemu(%6 + #3) = v8\n"
            : "+r"(a), "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3), "+r"(blocks)
            : "r"(tmp)
            : "p0", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "memory"
        );
        for (erhai_u32_t i = 0; i < 32u; ++i) {
            s0 += tmp[0][i];
            s1 += tmp[1][i];
            s2 += tmp[2][i];
            s3 += tmp[3][i];
        }
    }
    const erhai_u32_t tail = K & 127u;
    for (erhai_u32_t k = 0; k < tail; ++k) {
        const erhai_i32_t av = (erhai_i32_t)a[k];
        s0 += av * (erhai_i32_t)b0[k];
        s1 += av * (erhai_i32_t)b1[k];
        s2 += av * (erhai_i32_t)b2[k];
        s3 += av * (erhai_i32_t)b3[k];
    }
    out4[0] = s0;
    out4[1] = s1;
    out4[2] = s2;
    out4[3] = s3;
}

/* 2x4 tiled HVX 128B GEMM microkernel: 6 loads -> 8 vrmpy (1,024 MACs/iter). */
static void hvx_gemm_2x4_i8_128b(const erhai_i8_t *a0, const erhai_i8_t *a1,
                                 const erhai_i8_t *b0, const erhai_i8_t *b1,
                                 const erhai_i8_t *b2, const erhai_i8_t *b3,
                                 erhai_u32_t K, erhai_i32_t out8[8])
{
    erhai_i32_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    erhai_u32_t blocks = K >> 7;
    if (blocks > 0u) {
        erhai_i32_t tmp[8][32];
        __asm__ volatile(
            "v8  = vxor(v8, v8)\n"
            "v9  = vxor(v9, v9)\n"
            "v10 = vxor(v10, v10)\n"
            "v11 = vxor(v11, v11)\n"
            "v12 = vxor(v12, v12)\n"
            "v13 = vxor(v13, v13)\n"
            "v14 = vxor(v14, v14)\n"
            "v15 = vxor(v15, v15)\n"
            "1:\n"
            "v0 = vmemu(%0 + #0)\n"
            "v1 = vmemu(%1 + #0)\n"
            "v2 = vmemu(%2 + #0)\n"
            "v3 = vmemu(%3 + #0)\n"
            "v4 = vmemu(%4 + #0)\n"
            "v5 = vmemu(%5 + #0)\n"
            "v8.w  += vrmpy(v0.b, v2.b)\n"
            "v9.w  += vrmpy(v0.b, v3.b)\n"
            "v10.w += vrmpy(v0.b, v4.b)\n"
            "v11.w += vrmpy(v0.b, v5.b)\n"
            "v12.w += vrmpy(v1.b, v2.b)\n"
            "v13.w += vrmpy(v1.b, v3.b)\n"
            "v14.w += vrmpy(v1.b, v4.b)\n"
            "v15.w += vrmpy(v1.b, v5.b)\n"
            "%0 = add(%0, #128)\n"
            "%1 = add(%1, #128)\n"
            "%2 = add(%2, #128)\n"
            "%3 = add(%3, #128)\n"
            "%4 = add(%4, #128)\n"
            "%5 = add(%5, #128)\n"
            "%6 = add(%6, #-1)\n"
            "p0 = cmp.gtu(%6, #0)\n"
            "if (p0) jump 1b\n"
            "vmemu(%7 + #0) = v8\n"
            "vmemu(%7 + #1) = v9\n"
            "vmemu(%7 + #2) = v10\n"
            "vmemu(%7 + #3) = v11\n"
            "vmemu(%7 + #4) = v12\n"
            "vmemu(%7 + #5) = v13\n"
            "vmemu(%7 + #6) = v14\n"
            "vmemu(%7 + #7) = v15\n"
            : "+r"(a0), "+r"(a1), "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3), "+r"(blocks)
            : "r"(tmp)
            : "p0", "v0", "v1", "v2", "v3", "v4", "v5",
              "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "memory"
        );
        for (erhai_u32_t j = 0; j < 8u; ++j) {
            erhai_i32_t acc = 0;
            for (erhai_u32_t i = 0; i < 32u; ++i) acc += tmp[j][i];
            s[j] = acc;
        }
    }
    const erhai_u32_t tail = K & 127u;
    for (erhai_u32_t k = 0; k < tail; ++k) {
        const erhai_i32_t va0 = (erhai_i32_t)a0[k];
        const erhai_i32_t va1 = (erhai_i32_t)a1[k];
        const erhai_i32_t vb0 = (erhai_i32_t)b0[k];
        const erhai_i32_t vb1 = (erhai_i32_t)b1[k];
        const erhai_i32_t vb2 = (erhai_i32_t)b2[k];
        const erhai_i32_t vb3 = (erhai_i32_t)b3[k];
        s[0] += va0 * vb0; s[1] += va0 * vb1; s[2] += va0 * vb2; s[3] += va0 * vb3;
        s[4] += va1 * vb0; s[5] += va1 * vb1; s[6] += va1 * vb2; s[7] += va1 * vb3;
    }
    for (erhai_u32_t j = 0; j < 8u; ++j) out8[j] = s[j];
}

/* Single 128B vrmpy returning 32 int32 partial sums (for Cin=64 2px or Cin=32 4px). */
static void hvx_vrmpy_128b_raw(const erhai_i8_t *a128, const erhai_i8_t *b128, erhai_i32_t out32[32])
{
    __asm__ volatile(
        "v0 = vmemu(%0 + #0)\n"
        "v1 = vmemu(%1 + #0)\n"
        "v2 = vxor(v2, v2)\n"
        "v2.w += vrmpy(v0.b, v1.b)\n"
        "vmemu(%2 + #0) = v2\n"
        :
        : "r"(a128), "r"(b128), "r"(out32)
        : "v0", "v1", "v2", "memory"
    );
}

/*
 * Accumulate 9 depthwise 3x3 taps over 128 contiguous bytes (e.g., 128 channels,
 * or 2 pixels x 64 channels, or 4 pixels x 32 channels) into 4 interleaved int32
 * vectors:
 *   acc[0][i] = lane 4*i + 0
 *   acc[1][i] = lane 4*i + 2
 *   acc[2][i] = lane 4*i + 1
 *   acc[3][i] = lane 4*i + 3
 */
static void hvx_dw3x3_9tap_128b(const erhai_i8_t *const in_ptrs[9],
                                const erhai_i8_t w128[9][128],
                                erhai_i32_t acc[4][32])
{
    __asm__ volatile(
        "v16 = vxor(v16, v16)\n"
        "v17 = vxor(v17, v17)\n"
        "v18 = vxor(v18, v18)\n"
        "v19 = vxor(v19, v19)\n"
        :
        :
        : "v16", "v17", "v18", "v19"
    );
    for (erhai_u32_t t = 0; t < 9u; ++t) {
        const erhai_i8_t *ip = in_ptrs[t];
        if (!ip) continue;
        const erhai_i8_t *wp = w128[t];
        __asm__ volatile(
            "v0 = vmemu(%0 + #0)\n"
            "v1 = vmemu(%1 + #0)\n"
            "v3:2.h = vmpy(v0.b, v1.b)\n"
            "v5:4.w = vunpack(v2.h)\n"
            "v7:6.w = vunpack(v3.h)\n"
            "v16.w = vadd(v16.w, v4.w)\n"
            "v17.w = vadd(v17.w, v5.w)\n"
            "v18.w = vadd(v18.w, v6.w)\n"
            "v19.w = vadd(v19.w, v7.w)\n"
            :
            : "r"(ip), "r"(wp)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
              "v16", "v17", "v18", "v19"
        );
    }
    __asm__ volatile(
        "vmemu(%0 + #0) = v16\n"
        "vmemu(%0 + #1) = v17\n"
        "vmemu(%0 + #2) = v18\n"
        "vmemu(%0 + #3) = v19\n"
        :
        : "r"(acc)
        : "v16", "v17", "v18", "v19", "memory"
    );
}
#endif

/* ============================================================================
 * Worker Dispatch (1..4 HVX Threads via Weak QuRT Thread API)
 * ============================================================================ */

typedef struct {
    erhai_u32_t begin;
    erhai_u32_t end;
    erhai_u32_t flags;
    erhai_u32_t used_hvx;
    const void *params;
    const void *in0;
    const void *in1;
    const void *in2;
    void *out0;
    void (*fn)(void *);
} worker_slice_t;

#ifdef __hexagon__
static void *worker_trampoline(void *arg)
{
    worker_slice_t *s = (worker_slice_t *)arg;
    if (s && s->fn) s->fn(s);
    return (void *)0;
}
#endif

static void run_slices(erhai_u32_t req_threads, erhai_u32_t total_work,
                       erhai_u32_t flags, const void *params,
                       const void *in0, const void *in1, const void *in2, void *out0,
                       void (*fn)(void *),
                       erhai_u32_t *out_used_hvx, erhai_u32_t *out_threads_used)
{
    erhai_u32_t nthreads = req_threads;
    if (nthreads < 1u) nthreads = 1u;
    if (nthreads > ERHAI_ML_MAX_THREADS) nthreads = ERHAI_ML_MAX_THREADS;
    if (total_work < nthreads) nthreads = total_work ? total_work : 1u;

#ifdef __hexagon__
    if (nthreads > 1u && !skel_threads_available()) nthreads = 1u;
#else
    nthreads = 1u;
#endif

    worker_slice_t slices[ERHAI_ML_MAX_THREADS];
    skel_zero(slices, (erhai_u32_t)sizeof(slices));

    erhai_u32_t base = total_work;
    erhai_u32_t rem = 0u;
    if (nthreads == 2u) {
        base = total_work >> 1;
        rem = total_work & 1u;
    } else if (nthreads == 3u) {
        base = (erhai_u32_t)(((erhai_u64_t)total_work * 0xAAAAAAABull) >> 33);
        rem = total_work - base * 3u;
    } else if (nthreads == 4u) {
        base = total_work >> 2;
        rem = total_work & 3u;
    }
    erhai_u32_t cur = 0u;
    for (erhai_u32_t t = 0; t < nthreads; ++t) {
        const erhai_u32_t len = base + (t < rem ? 1u : 0u);
        slices[t].begin = cur;
        slices[t].end = cur + len;
        slices[t].flags = flags;
        slices[t].params = params;
        slices[t].in0 = in0;
        slices[t].in1 = in1;
        slices[t].in2 = in2;
        slices[t].out0 = out0;
        slices[t].fn = fn;
        cur += len;
    }

    erhai_u32_t spawned = 0u;
#ifdef __hexagon__
    erhai_u32_t tids[ERHAI_ML_MAX_THREADS];
    int spawned_ok[ERHAI_ML_MAX_THREADS];
    for (erhai_u32_t t = 0; t < ERHAI_ML_MAX_THREADS; ++t) {
        tids[t] = 0u;
        spawned_ok[t] = 0;
    }
    for (erhai_u32_t t = 1u; t < nthreads; ++t) {
        if (pthread_create(&tids[t], (const void *)0, worker_trampoline, &slices[t]) == 0) {
            spawned_ok[t] = 1;
            ++spawned;
        }
    }
#endif

    /* Run slice 0 on calling thread. */
    fn(&slices[0]);

#ifdef __hexagon__
    for (erhai_u32_t t = 1u; t < nthreads; ++t) {
        if (spawned_ok[t]) {
            void *rv = (void *)0;
            (void)pthread_join(tids[t], &rv);
        } else {
            fn(&slices[t]);
        }
    }
#endif

    erhai_u32_t all_hvx = 1u;
    for (erhai_u32_t t = 0; t < nthreads; ++t) {
        if (slices[t].end > slices[t].begin && !slices[t].used_hvx) all_hvx = 0u;
    }
    *out_used_hvx = all_hvx;
    *out_threads_used = 1u + spawned;
}

/* ============================================================================
 * Operator 1: GEMM_I8_I32  C[M,N] = A[M,K] x B^T[N,K]
 * ============================================================================ */

static void gemm_worker(void *arg)
{
    worker_slice_t *s = (worker_slice_t *)arg;
    const erhai_ml_gemm_params_t *p = (const erhai_ml_gemm_params_t *)s->params;
    const erhai_i8_t *A = (const erhai_i8_t *)s->in0;
    const erhai_i8_t *B_T = (const erhai_i8_t *)s->in1;
    erhai_i32_t *C = (erhai_i32_t *)s->out0;
    const erhai_u32_t N = p->N, K = p->K;

    const int hvx = skel_hvx_lock(s->flags);
    s->used_hvx = (erhai_u32_t)hvx;

#ifdef __hexagon__
    if (hvx && K >= 128u) {
        erhai_u32_t m = s->begin;
        for (; m + 2u <= s->end; m += 2u) {
            const erhai_i8_t *a0 = A + (erhai_uptr_t)m * K;
            const erhai_i8_t *a1 = A + (erhai_uptr_t)(m + 1u) * K;
            erhai_i32_t *c0 = C + (erhai_uptr_t)m * N;
            erhai_i32_t *c1 = C + (erhai_uptr_t)(m + 1u) * N;
            erhai_u32_t n = 0u;
            for (; n + 4u <= N; n += 4u) {
                erhai_i32_t out8[8];
                hvx_gemm_2x4_i8_128b(a0, a1,
                                     B_T + (erhai_uptr_t)(n + 0u) * K,
                                     B_T + (erhai_uptr_t)(n + 1u) * K,
                                     B_T + (erhai_uptr_t)(n + 2u) * K,
                                     B_T + (erhai_uptr_t)(n + 3u) * K,
                                     K, out8);
                c0[n + 0u] = out8[0]; c0[n + 1u] = out8[1]; c0[n + 2u] = out8[2]; c0[n + 3u] = out8[3];
                c1[n + 0u] = out8[4]; c1[n + 1u] = out8[5]; c1[n + 2u] = out8[6]; c1[n + 3u] = out8[7];
            }
            for (; n < N; ++n) {
                const erhai_i8_t *bn = B_T + (erhai_uptr_t)n * K;
                c0[n] = hvx_dot_i8_128b(a0, bn, K);
                c1[n] = hvx_dot_i8_128b(a1, bn, K);
            }
        }
        for (; m < s->end; ++m) {
            const erhai_i8_t *am = A + (erhai_uptr_t)m * K;
            erhai_i32_t *cm = C + (erhai_uptr_t)m * N;
            erhai_u32_t n = 0u;
            for (; n + 4u <= N; n += 4u) {
                erhai_i32_t out4[4];
                hvx_dot4_i8_128b(am,
                                 B_T + (erhai_uptr_t)(n + 0u) * K,
                                 B_T + (erhai_uptr_t)(n + 1u) * K,
                                 B_T + (erhai_uptr_t)(n + 2u) * K,
                                 B_T + (erhai_uptr_t)(n + 3u) * K,
                                 K, out4);
                cm[n + 0u] = out4[0]; cm[n + 1u] = out4[1]; cm[n + 2u] = out4[2]; cm[n + 3u] = out4[3];
            }
            for (; n < N; ++n) {
                cm[n] = hvx_dot_i8_128b(am, B_T + (erhai_uptr_t)n * K, K);
            }
        }
        skel_hvx_unlock(hvx);
        return;
    }
#endif

    for (erhai_u32_t m = s->begin; m < s->end; ++m) {
        const erhai_i8_t *am = A + (erhai_uptr_t)m * K;
        erhai_i32_t *cm = C + (erhai_uptr_t)m * N;
        for (erhai_u32_t n = 0; n < N; ++n) {
            const erhai_i8_t *bn = B_T + (erhai_uptr_t)n * K;
            erhai_i32_t acc = 0;
            for (erhai_u32_t k = 0; k < K; ++k) acc += (erhai_i32_t)am[k] * (erhai_i32_t)bn[k];
            cm[n] = acc;
        }
    }
    skel_hvx_unlock(hvx);
}

/* ============================================================================
 * Operator 2: GEMV_I8_I32  y[N] = x[1,K] x W[N,K]^T
 * ============================================================================ */

static void gemv_worker(void *arg)
{
    worker_slice_t *s = (worker_slice_t *)arg;
    const erhai_ml_gemm_params_t *p = (const erhai_ml_gemm_params_t *)s->params;
    const erhai_i8_t *x = (const erhai_i8_t *)s->in0;
    const erhai_i8_t *W = (const erhai_i8_t *)s->in1;
    erhai_i32_t *y = (erhai_i32_t *)s->out0;
    const erhai_u32_t K = p->K;

    const int hvx = skel_hvx_lock(s->flags);
    s->used_hvx = (erhai_u32_t)hvx;

#ifdef __hexagon__
    if (hvx && K >= 128u) {
        erhai_u32_t n = s->begin;
        for (; n + 4u <= s->end; n += 4u) {
            erhai_i32_t out4[4];
            hvx_dot4_i8_128b(x,
                             W + (erhai_uptr_t)(n + 0u) * K,
                             W + (erhai_uptr_t)(n + 1u) * K,
                             W + (erhai_uptr_t)(n + 2u) * K,
                             W + (erhai_uptr_t)(n + 3u) * K,
                             K, out4);
            y[n + 0u] = out4[0]; y[n + 1u] = out4[1]; y[n + 2u] = out4[2]; y[n + 3u] = out4[3];
        }
        for (; n < s->end; ++n) {
            y[n] = hvx_dot_i8_128b(x, W + (erhai_uptr_t)n * K, K);
        }
        skel_hvx_unlock(hvx);
        return;
    }
#endif

    for (erhai_u32_t n = s->begin; n < s->end; ++n) {
        const erhai_i8_t *wn = W + (erhai_uptr_t)n * K;
        erhai_i32_t acc = 0;
        for (erhai_u32_t k = 0; k < K; ++k) acc += (erhai_i32_t)x[k] * (erhai_i32_t)wn[k];
        y[n] = acc;
    }
    skel_hvx_unlock(hvx);
}

/* ============================================================================
 * Operator 3: CONV2D_DW3X3_I8  NHWC [H,W,C] stride 1 pad 1 + requant/ReLU6
 * ============================================================================ */

static void dw3x3_scalar_pixel(const erhai_i8_t *in, const erhai_i8_t *w,
                               const erhai_i32_t *bias, erhai_i8_t *out,
                               const erhai_ml_conv_dw3x3_params_t *p,
                               erhai_u32_t y, erhai_u32_t x)
{
    const erhai_u32_t H = p->H, W = p->W, C = p->C;
    erhai_i8_t *dst = out + ((erhai_uptr_t)y * W + x) * C;
    for (erhai_u32_t c = 0; c < C; ++c) {
        erhai_i32_t acc = bias ? bias[c] : 0;
        for (int ky = -1; ky <= 1; ++ky) {
            int iy = (int)y + ky;
            if (iy < 0 || iy >= (int)H) continue;
            for (int kx = -1; kx <= 1; ++kx) {
                int ix = (int)x + kx;
                if (ix < 0 || ix >= (int)W) continue;
                const erhai_uptr_t in_idx = ((erhai_uptr_t)iy * W + (erhai_uptr_t)ix) * C + c;
                const erhai_uptr_t w_idx = (erhai_uptr_t)((ky + 1) * 3 + (kx + 1)) * C + c;
                acc += (erhai_i32_t)in[in_idx] * (erhai_i32_t)w[w_idx];
            }
        }
        dst[c] = erhai_ml_requant_i32_to_i8(acc, p->mult, p->shift, p->out_min, p->out_max);
    }
}

static void dw3x3_worker(void *arg)
{
    worker_slice_t *s = (worker_slice_t *)arg;
    const erhai_ml_conv_dw3x3_params_t *p = (const erhai_ml_conv_dw3x3_params_t *)s->params;
    const erhai_i8_t *in = (const erhai_i8_t *)s->in0;
    const erhai_i8_t *w = (const erhai_i8_t *)s->in1;
    const erhai_i32_t *bias = (const erhai_i32_t *)s->in2;
    erhai_i8_t *out = (erhai_i8_t *)s->out0;
    const erhai_u32_t W = p->W;
#ifdef __hexagon__
    const erhai_u32_t H = p->H, C = p->C;
#endif

    const int hvx = skel_hvx_lock(s->flags);
    s->used_hvx = (erhai_u32_t)hvx;

#ifdef __hexagon__
    /* Fast HVX 128B packed-pixel path for C=32 (4 px/vec), C=64 (2 px/vec), or C multiple of 128. */
    if (hvx && W >= 3u && (C == 32u || C == 64u || (C >= 128u && (C & 127u) == 0u))) {
        const erhai_u32_t px_per_vec = (C == 32u) ? 4u : (C == 64u) ? 2u : 1u;
        erhai_i8_t w128[9][128];
        if (C == 32u || C == 64u) {
            for (erhai_u32_t t = 0; t < 9u; ++t) {
                for (erhai_u32_t rep = 0; rep < px_per_vec; ++rep) {
                    skel_copy(&w128[t][rep * C], w + t * C, C);
                }
            }
        }
        erhai_i32_t acc[4][32];

        for (erhai_u32_t y = s->begin; y < s->end; ++y) {
            /* Left border pixel x = 0 */
            dw3x3_scalar_pixel(in, w, bias, out, p, y, 0u);
            erhai_u32_t x = 1u;
            for (; x + px_per_vec <= W - 1u; x += px_per_vec) {
                if (C == 32u || C == 64u) {
                    const erhai_i8_t *ptrs[9];
                    for (int ky = -1; ky <= 1; ++ky) {
                        int iy = (int)y + ky;
                        for (int kx = -1; kx <= 1; ++kx) {
                            erhai_u32_t t = (erhai_u32_t)((ky + 1) * 3 + (kx + 1));
                            ptrs[t] = (iy < 0 || iy >= (int)H)
                                ? (const erhai_i8_t *)0
                                : in + ((erhai_uptr_t)iy * W + (erhai_uptr_t)((int)x + kx)) * C;
                        }
                    }
                    hvx_dw3x3_9tap_128b(ptrs, w128, acc);
                    erhai_i8_t *dst = out + ((erhai_uptr_t)y * W + x) * C;
                    for (erhai_u32_t i = 0; i < 32u; ++i) {
                        const erhai_u32_t idx0 = 2u * i;
                        const erhai_u32_t idx1 = 2u * i + 1u;
                        const erhai_u32_t idx2 = 64u + 2u * i;
                        const erhai_u32_t idx3 = 64u + 2u * i + 1u;
                        const erhai_i32_t b0 = bias ? bias[idx0 & (C - 1u)] : 0;
                        const erhai_i32_t b1 = bias ? bias[idx1 & (C - 1u)] : 0;
                        const erhai_i32_t b2 = bias ? bias[idx2 & (C - 1u)] : 0;
                        const erhai_i32_t b3 = bias ? bias[idx3 & (C - 1u)] : 0;
                        dst[idx0] = erhai_ml_requant_i32_to_i8(acc[0][i] + b0, p->mult, p->shift, p->out_min, p->out_max);
                        dst[idx1] = erhai_ml_requant_i32_to_i8(acc[2][i] + b1, p->mult, p->shift, p->out_min, p->out_max);
                        dst[idx2] = erhai_ml_requant_i32_to_i8(acc[1][i] + b2, p->mult, p->shift, p->out_min, p->out_max);
                        dst[idx3] = erhai_ml_requant_i32_to_i8(acc[3][i] + b3, p->mult, p->shift, p->out_min, p->out_max);
                    }
                } else {
                    for (erhai_u32_t cb = 0; cb < C; cb += 128u) {
                        const erhai_i8_t *ptrs[9];
                        for (int ky = -1; ky <= 1; ++ky) {
                            int iy = (int)y + ky;
                            for (int kx = -1; kx <= 1; ++kx) {
                                erhai_u32_t t = (erhai_u32_t)((ky + 1) * 3 + (kx + 1));
                                skel_copy(w128[t], w + t * C + cb, 128u);
                                ptrs[t] = (iy < 0 || iy >= (int)H)
                                    ? (const erhai_i8_t *)0
                                    : in + ((erhai_uptr_t)iy * W + (erhai_uptr_t)((int)x + kx)) * C + cb;
                            }
                        }
                        hvx_dw3x3_9tap_128b(ptrs, w128, acc);
                        erhai_i8_t *dst = out + ((erhai_uptr_t)y * W + x) * C + cb;
                        for (erhai_u32_t i = 0; i < 32u; ++i) {
                            const erhai_u32_t idx0 = 2u * i;
                            const erhai_u32_t idx1 = 2u * i + 1u;
                            const erhai_u32_t idx2 = 64u + 2u * i;
                            const erhai_u32_t idx3 = 64u + 2u * i + 1u;
                            const erhai_i32_t b0 = bias ? bias[cb + idx0] : 0;
                            const erhai_i32_t b1 = bias ? bias[cb + idx1] : 0;
                            const erhai_i32_t b2 = bias ? bias[cb + idx2] : 0;
                            const erhai_i32_t b3 = bias ? bias[cb + idx3] : 0;
                            dst[idx0] = erhai_ml_requant_i32_to_i8(acc[0][i] + b0, p->mult, p->shift, p->out_min, p->out_max);
                            dst[idx1] = erhai_ml_requant_i32_to_i8(acc[2][i] + b1, p->mult, p->shift, p->out_min, p->out_max);
                            dst[idx2] = erhai_ml_requant_i32_to_i8(acc[1][i] + b2, p->mult, p->shift, p->out_min, p->out_max);
                            dst[idx3] = erhai_ml_requant_i32_to_i8(acc[3][i] + b3, p->mult, p->shift, p->out_min, p->out_max);
                        }
                    }
                }
            }
            /* Remaining right border pixels */
            for (; x < W; ++x) dw3x3_scalar_pixel(in, w, bias, out, p, y, x);
        }
        skel_hvx_unlock(hvx);
        return;
    }
#endif

    for (erhai_u32_t y = s->begin; y < s->end; ++y) {
        for (erhai_u32_t x = 0; x < W; ++x) {
            dw3x3_scalar_pixel(in, w, bias, out, p, y, x);
        }
    }
    skel_hvx_unlock(hvx);
}

/* ============================================================================
 * Operator 4: CONV2D_PW1X1_I8_RELU6  NHWC [H,W,Cin] -> [H,W,Cout]
 * ============================================================================ */

static void pw1x1_worker(void *arg)
{
    worker_slice_t *s = (worker_slice_t *)arg;
    const erhai_ml_conv_pw1x1_params_t *p = (const erhai_ml_conv_pw1x1_params_t *)s->params;
    const erhai_i8_t *in = (const erhai_i8_t *)s->in0;
    const erhai_i8_t *w = (const erhai_i8_t *)s->in1;
    const erhai_i32_t *bias = (const erhai_i32_t *)s->in2;
    erhai_i8_t *out = (erhai_i8_t *)s->out0;
    const erhai_u32_t Cin = p->Cin, Cout = p->Cout;

    const int hvx = skel_hvx_lock(s->flags);
    s->used_hvx = (erhai_u32_t)hvx;

#ifdef __hexagon__
    if (hvx && Cin >= 128u) {
        erhai_u32_t px = s->begin;
        for (; px + 2u <= s->end; px += 2u) {
            const erhai_i8_t *a0 = in + (erhai_uptr_t)px * Cin;
            const erhai_i8_t *a1 = in + (erhai_uptr_t)(px + 1u) * Cin;
            erhai_i8_t *d0 = out + (erhai_uptr_t)px * Cout;
            erhai_i8_t *d1 = out + (erhai_uptr_t)(px + 1u) * Cout;
            erhai_u32_t co = 0u;
            for (; co + 4u <= Cout; co += 4u) {
                erhai_i32_t out8[8];
                hvx_gemm_2x4_i8_128b(a0, a1,
                                     w + (erhai_uptr_t)(co + 0u) * Cin,
                                     w + (erhai_uptr_t)(co + 1u) * Cin,
                                     w + (erhai_uptr_t)(co + 2u) * Cin,
                                     w + (erhai_uptr_t)(co + 3u) * Cin,
                                     Cin, out8);
                for (erhai_u32_t j = 0; j < 4u; ++j) {
                    const erhai_i32_t b = bias ? bias[co + j] : 0;
                    d0[co + j] = erhai_ml_requant_i32_to_i8(out8[j] + b, p->mult, p->shift, p->out_min, p->out_max);
                    d1[co + j] = erhai_ml_requant_i32_to_i8(out8[4u + j] + b, p->mult, p->shift, p->out_min, p->out_max);
                }
            }
            for (; co < Cout; ++co) {
                const erhai_i8_t *wc = w + (erhai_uptr_t)co * Cin;
                const erhai_i32_t b = bias ? bias[co] : 0;
                d0[co] = erhai_ml_requant_i32_to_i8(hvx_dot_i8_128b(a0, wc, Cin) + b, p->mult, p->shift, p->out_min, p->out_max);
                d1[co] = erhai_ml_requant_i32_to_i8(hvx_dot_i8_128b(a1, wc, Cin) + b, p->mult, p->shift, p->out_min, p->out_max);
            }
        }
        for (; px < s->end; ++px) {
            const erhai_i8_t *a0 = in + (erhai_uptr_t)px * Cin;
            erhai_i8_t *d0 = out + (erhai_uptr_t)px * Cout;
            for (erhai_u32_t co = 0; co < Cout; ++co) {
                const erhai_i32_t b = bias ? bias[co] : 0;
                d0[co] = erhai_ml_requant_i32_to_i8(hvx_dot_i8_128b(a0, w + (erhai_uptr_t)co * Cin, Cin) + b,
                                                   p->mult, p->shift, p->out_min, p->out_max);
            }
        }
        skel_hvx_unlock(hvx);
        return;
    } else if (hvx && (Cin == 64u || Cin == 32u)) {
        const erhai_u32_t px_per_vec = (Cin == 64u) ? 2u : 4u;
        const erhai_u32_t lanes_per_px = (Cin == 64u) ? 16u : 8u;
        erhai_i8_t w128[128];
        erhai_i32_t tmp[32];
        for (erhai_u32_t co = 0; co < Cout; ++co) {
            for (erhai_u32_t rep = 0; rep < px_per_vec; ++rep) {
                skel_copy(&w128[rep * Cin], w + (erhai_uptr_t)co * Cin, Cin);
            }
            const erhai_i32_t b = bias ? bias[co] : 0;
            erhai_u32_t px = s->begin;
            for (; px + px_per_vec <= s->end; px += px_per_vec) {
                hvx_vrmpy_128b_raw(in + (erhai_uptr_t)px * Cin, w128, tmp);
                for (erhai_u32_t k = 0; k < px_per_vec; ++k) {
                    erhai_i32_t acc = b;
                    const erhai_u32_t off = k * lanes_per_px;
                    for (erhai_u32_t l = 0; l < lanes_per_px; ++l) acc += tmp[off + l];
                    out[(erhai_uptr_t)(px + k) * Cout + co] =
                        erhai_ml_requant_i32_to_i8(acc, p->mult, p->shift, p->out_min, p->out_max);
                }
            }
            for (; px < s->end; ++px) {
                const erhai_i8_t *src = in + (erhai_uptr_t)px * Cin;
                const erhai_i8_t *wc = w + (erhai_uptr_t)co * Cin;
                erhai_i32_t acc = b;
                for (erhai_u32_t ci = 0; ci < Cin; ++ci) acc += (erhai_i32_t)src[ci] * (erhai_i32_t)wc[ci];
                out[(erhai_uptr_t)px * Cout + co] =
                    erhai_ml_requant_i32_to_i8(acc, p->mult, p->shift, p->out_min, p->out_max);
            }
        }
        skel_hvx_unlock(hvx);
        return;
    }
#endif

    for (erhai_u32_t px = s->begin; px < s->end; ++px) {
        const erhai_i8_t *src = in + (erhai_uptr_t)px * Cin;
        erhai_i8_t *dst = out + (erhai_uptr_t)px * Cout;
        for (erhai_u32_t co = 0; co < Cout; ++co) {
            const erhai_i8_t *wc = w + (erhai_uptr_t)co * Cin;
            erhai_i32_t acc = bias ? bias[co] : 0;
            for (erhai_u32_t ci = 0; ci < Cin; ++ci) acc += (erhai_i32_t)src[ci] * (erhai_i32_t)wc[ci];
            dst[co] = erhai_ml_requant_i32_to_i8(acc, p->mult, p->shift, p->out_min, p->out_max);
        }
    }
    skel_hvx_unlock(hvx);
}

/* ============================================================================
 * Capability Probe (HVX lock, QuRT multi-threading, VTCM, upcycle/sysclock)
 * ============================================================================ */

#ifdef __hexagon__
static void *probe_thread_entry(void *arg)
{
    volatile erhai_u32_t *flag = (volatile erhai_u32_t *)arg;
    int hvx = skel_hvx_lock(0u);
    if (flag) *flag = hvx ? 2u : 1u;
    skel_hvx_unlock(hvx);
    return (void *)0;
}
#endif

static int handle_cap_probe(erhai_ml_cap_probe_t *out)
{
    skel_zero(out, (erhai_u32_t)sizeof(*out));
    out->abi_version = ERHAI_ML_ABI_VERSION;

#ifdef __hexagon__
    /* 1. Probe HVX 128B lock. */
    int hvx = skel_hvx_lock(0u);
    out->hvx_lock_ok = (erhai_u32_t)hvx;
    skel_hvx_unlock(hvx);

    /* 2. Probe POSIX thread creation + HVX lock inside spawned thread. */
    if (skel_threads_available()) {
        volatile erhai_u32_t flag = 0u;
        erhai_u32_t tid = 0u;
        if (pthread_create(&tid, (const void *)0, probe_thread_entry, (void *)&flag) == 0) {
            void *rv = (void *)0;
            (void)pthread_join(tid, &rv);
            out->qurt_thread_ok = (erhai_u32_t)flag; /* 2 = thread + HVX lock ok, 1 = thread ok */
        }
    }

    /* 3. Probe VTCM availability (try 8 MiB, 4 MiB, 2 MiB, 1 MiB, 256 KiB). */
    if (HAP_request_VTCM && HAP_release_VTCM) {
        static const erhai_u32_t sizes[5] = {
            8u * 1024u * 1024u,
            4u * 1024u * 1024u,
            2u * 1024u * 1024u,
            1u * 1024u * 1024u,
            256u * 1024u,
        };
        out->vtcm_probe_rc = 1u; /* symbol present */
        for (erhai_u32_t i = 0; i < 5u; ++i) {
            void *p = HAP_request_VTCM(sizes[i], 0u);
            if (p) {
                out->vtcm_avail_bytes = sizes[i];
                out->vtcm_probe_rc = 2u; /* acquired and released */
                (void)HAP_release_VTCM(p);
                break;
            }
        }
    }

    /* 4. Probe upcycle and 19.2 MHz hardware sysclock ticks. */
    out->hw_ticks_ok = qurt_sysclock_get_hw_ticks ? 1u : 0u;
    erhai_u64_t c0 = skel_read_cycles();
    erhai_u64_t t0 = skel_read_hw_ticks();
    volatile erhai_u32_t sink = 0u;
    for (erhai_u32_t i = 0; i < 4096u; ++i) sink += i;
    (void)sink;
    erhai_u64_t c1 = skel_read_cycles();
    erhai_u64_t t1 = skel_read_hw_ticks();
    out->upcycle_delta = c1 - c0;
    out->hw_ticks_delta = t1 - t0;
#endif
    return 0;
}

/* ============================================================================
 * FastRPC 64-bit remote_handle64 Entrypoint
 * ============================================================================ */

int erhai_ml_skel_handle_invoke(erhai_u64_t h, erhai_u32_t sc, erhai_ml_remote_arg_t *pra)
{
    (void)h;
    const erhai_u32_t method  = (sc >> 24) & 0xffu;
    const erhai_u32_t inbufs  = (sc >> 16) & 0xffu;
    const erhai_u32_t outbufs = (sc >> 8) & 0xffu;

    if (method == ERHAI_ML_METHOD_OPEN) {
        if (pra && outbufs >= 1u && pra[inbufs].buf.pv && pra[inbufs].buf.nLen >= 8u) {
            *(erhai_u64_t *)pra[inbufs].buf.pv = 1ull;
        }
        return 0;
    }
    if (method == ERHAI_ML_METHOD_CLOSE) {
        return 0;
    }
    if (!pra) return -1;

    switch (method) {
    case ERHAI_ML_METHOD_CAP_PROBE: {
        if (outbufs < 1u || !pra[inbufs].buf.pv ||
            pra[inbufs].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_cap_probe_t)) {
            return -2;
        }
        return handle_cap_probe((erhai_ml_cap_probe_t *)pra[inbufs].buf.pv);
    }

    case ERHAI_ML_METHOD_GEMM_I8_I32: {
        if (inbufs < 3u || outbufs < 2u ||
            !pra[0].buf.pv || pra[0].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_gemm_params_t) ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[3].buf.pv ||
            !pra[4].buf.pv || pra[4].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_stats_t)) {
            return -2;
        }
        const erhai_ml_gemm_params_t *p = (const erhai_ml_gemm_params_t *)pra[0].buf.pv;
        if (!p->M || !p->N || !p->K) return -2;
        if ((erhai_u64_t)p->M * p->K > pra[1].buf.nLen ||
            (erhai_u64_t)p->N * p->K > pra[2].buf.nLen ||
            (erhai_u64_t)p->M * p->N * 4ull > pra[3].buf.nLen) {
            return -2;
        }
        erhai_ml_stats_t *st = (erhai_ml_stats_t *)pra[4].buf.pv;
        skel_zero(st, (erhai_u32_t)sizeof(*st));
        erhai_u64_t c0 = skel_read_cycles();
        erhai_u64_t t0 = skel_read_hw_ticks();
        run_slices(p->num_threads, p->M, p->flags, p,
                   pra[1].buf.pv, pra[2].buf.pv, (const void *)0, pra[3].buf.pv,
                   gemm_worker, &st->used_hvx, &st->threads_used);
        st->dsp_cycles = skel_read_cycles() - c0;
        st->dsp_hw_ticks = skel_read_hw_ticks() - t0;
        return 0;
    }

    case ERHAI_ML_METHOD_GEMV_I8_I32: {
        if (inbufs < 3u || outbufs < 2u ||
            !pra[0].buf.pv || pra[0].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_gemm_params_t) ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[3].buf.pv ||
            !pra[4].buf.pv || pra[4].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_stats_t)) {
            return -2;
        }
        const erhai_ml_gemm_params_t *p = (const erhai_ml_gemm_params_t *)pra[0].buf.pv;
        if (!p->N || !p->K) return -2;
        if ((erhai_u64_t)p->K > pra[1].buf.nLen ||
            (erhai_u64_t)p->N * p->K > pra[2].buf.nLen ||
            (erhai_u64_t)p->N * 4ull > pra[3].buf.nLen) {
            return -2;
        }
        erhai_ml_stats_t *st = (erhai_ml_stats_t *)pra[4].buf.pv;
        skel_zero(st, (erhai_u32_t)sizeof(*st));
        erhai_u64_t c0 = skel_read_cycles();
        erhai_u64_t t0 = skel_read_hw_ticks();
        run_slices(p->num_threads, p->N, p->flags, p,
                   pra[1].buf.pv, pra[2].buf.pv, (const void *)0, pra[3].buf.pv,
                   gemv_worker, &st->used_hvx, &st->threads_used);
        st->dsp_cycles = skel_read_cycles() - c0;
        st->dsp_hw_ticks = skel_read_hw_ticks() - t0;
        return 0;
    }

    case ERHAI_ML_METHOD_CONV2D_DW3X3_I8: {
        if (inbufs < 4u || outbufs < 2u ||
            !pra[0].buf.pv || pra[0].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_conv_dw3x3_params_t) ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[4].buf.pv ||
            !pra[5].buf.pv || pra[5].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_stats_t)) {
            return -2;
        }
        const erhai_ml_conv_dw3x3_params_t *p = (const erhai_ml_conv_dw3x3_params_t *)pra[0].buf.pv;
        if (!p->H || !p->W || !p->C) return -2;
        const erhai_u64_t img_bytes = (erhai_u64_t)p->H * p->W * p->C;
        if (img_bytes > pra[1].buf.nLen ||
            9ull * p->C > pra[2].buf.nLen ||
            (pra[3].buf.pv && pra[3].buf.nLen < (erhai_u64_t)p->C * 4ull) ||
            img_bytes > pra[4].buf.nLen) {
            return -2;
        }
        erhai_ml_stats_t *st = (erhai_ml_stats_t *)pra[5].buf.pv;
        skel_zero(st, (erhai_u32_t)sizeof(*st));
        erhai_u64_t c0 = skel_read_cycles();
        erhai_u64_t t0 = skel_read_hw_ticks();
        run_slices(p->num_threads, p->H, p->flags, p,
                   pra[1].buf.pv, pra[2].buf.pv, pra[3].buf.pv, pra[4].buf.pv,
                   dw3x3_worker, &st->used_hvx, &st->threads_used);
        st->dsp_cycles = skel_read_cycles() - c0;
        st->dsp_hw_ticks = skel_read_hw_ticks() - t0;
        return 0;
    }

    case ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6: {
        if (inbufs < 4u || outbufs < 2u ||
            !pra[0].buf.pv || pra[0].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_conv_pw1x1_params_t) ||
            !pra[1].buf.pv || !pra[2].buf.pv || !pra[4].buf.pv ||
            !pra[5].buf.pv || pra[5].buf.nLen < (erhai_u32_t)sizeof(erhai_ml_stats_t)) {
            return -2;
        }
        const erhai_ml_conv_pw1x1_params_t *p = (const erhai_ml_conv_pw1x1_params_t *)pra[0].buf.pv;
        if (!p->H || !p->W || !p->Cin || !p->Cout) return -2;
        const erhai_u64_t pixels = (erhai_u64_t)p->H * p->W;
        if (pixels * p->Cin > pra[1].buf.nLen ||
            (erhai_u64_t)p->Cout * p->Cin > pra[2].buf.nLen ||
            (pra[3].buf.pv && pra[3].buf.nLen < (erhai_u64_t)p->Cout * 4ull) ||
            pixels * p->Cout > pra[4].buf.nLen) {
            return -2;
        }
        erhai_ml_stats_t *st = (erhai_ml_stats_t *)pra[5].buf.pv;
        skel_zero(st, (erhai_u32_t)sizeof(*st));
        erhai_u64_t c0 = skel_read_cycles();
        erhai_u64_t t0 = skel_read_hw_ticks();
        run_slices(p->num_threads, (erhai_u32_t)pixels, p->flags, p,
                   pra[1].buf.pv, pra[2].buf.pv, pra[3].buf.pv, pra[4].buf.pv,
                   pw1x1_worker, &st->used_hvx, &st->threads_used);
        st->dsp_cycles = skel_read_cycles() - c0;
        st->dsp_hw_ticks = skel_read_hw_ticks() - t0;
        return 0;
    }

    default:
        return -3;
    }
}
