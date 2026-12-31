/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * erhai-npud: Persistent single-UserPD SM8750 Hexagon CDSP daemon with
 * Unix domain socket IPC, macOS IOSurface zero-copy mapping, multi-client
 * isolation + disconnect cleanup, and idle power downclocking (N4-2).
 */
#ifndef __APPLE__
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOSurface/IOSurface.h>
#endif
#include "../../drivers/common/ane/VirtualAneAbi.h"

#include "cdsprpc.h"
#include "erhai_llm_abi.h"
#include "erhai_ml_abi.h"
#include "erhai_npud_proto.h"

#ifndef ERHAI_NPUD_MOCK_BUILD
#define ERHAI_NPUD_MOCK_BUILD 0
#endif

#if ERHAI_NPUD_MOCK_BUILD
extern int erhai_llm_skel_handle_invoke(uint64_t handle, uint32_t sc, void *pra);
extern int erhai_ml_skel_handle_invoke(erhai_u64_t h, erhai_u32_t sc, erhai_ml_remote_arg_t *pra);
#endif

#define NPUD_MAX_CLIENTS       32u
#define NPUD_MAX_CLIENT_MODELS 4u
#define NPUD_MAX_CLIENT_GRAPHS 8u
#define NPUD_IDLE_POLL_MS      100u /* 100 ms tick for idle downclock checks */
#define NPUD_ACCEPT_POLL_MS    200u /* 200 ms poll so SIGTERM exits promptly */
#define NPUD_INVOKE_TIMEOUT_MS 15000u /* matches N1-6e/N2-3 multi-layer invoke cap */

static volatile sig_atomic_t g_stop = 0;

static void npud_on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static uint64_t npud_now_us(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0u;
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}

static void *npud_alloc_page_aligned(size_t bytes) {
    size_t aligned = (bytes + 4095u) & ~(size_t)4095u;
    if (aligned == 0u) aligned = 4096u;
    void *p = NULL;
    if (posix_memalign(&p, 4096u, aligned) != 0) return NULL;
    memset(p, 0, aligned);
    return p;
}

static uint32_t npud_make_sc(uint32_t method, uint32_t in_n, uint32_t out_n) {
    return ((method & 0xffu) << 24) | ((in_n & 0xffu) << 16) | ((out_n & 0xffu) << 8);
}

typedef struct {
    void    *buf;
    size_t   len;
    uint32_t offset;
    uint32_t map_id;
    int      mapped;
    int      owned_mem;
} npud_dma_t;

typedef struct {
    int        used;
    uint32_t   model_id;
    npud_dma_t cfg;
    npud_dma_t attn;
    npud_dma_t ffn;
    npud_dma_t norms;
    npud_dma_t hidden;
    npud_dma_t kv;
    npud_dma_t stats;
    uint64_t   mapped_bytes;
} npud_model_slot_t;

typedef struct {
    int                used;
    uint32_t           graph_id;
    erhai_mil_graph_t *graph;
    npud_dma_t         weights;
    npud_dma_t         inter[ERHAI_MIL_MAX_TENSORS];
    npud_dma_t         ml_params;
    npud_dma_t         ml_stats;
    npud_dma_t         llm_cfg;
    npud_dma_t         llm_stats;
    uint32_t           mapped_buffers;
    uint64_t           mapped_bytes;
} npud_graph_slot_t;

typedef struct npud_daemon npud_daemon_t;

typedef struct {
    int               used;
    int               fd;
    pthread_t         thr;
    npud_daemon_t    *daemon;
    npud_model_slot_t models[NPUD_MAX_CLIENT_MODELS];
    npud_graph_slot_t graphs[NPUD_MAX_CLIENT_GRAPHS];
} npud_client_t;

struct npud_daemon {
    int               mock;
    int               verbose;
    char              sock_path[256];
    char              skel_dir[256];
    char              shell_path[512];
    uint32_t          idle_ms;

    cdsprpc_session_t sess;
    cdsprpc_listener_t *listener;
    void             *shell_buf;
    uint32_t          shell_map_id;
    uint32_t          userpd_client_id;
    uint32_t          compute_cb;
    uint32_t          llm_handle;
    uint32_t          ml_handle;
    uint64_t          mock_llm_handle;
    uint64_t          mock_ml_handle;
    int               llm_loaded;
    int               ml_loaded;
    int               cdsp_online;
    uint32_t          vtcm_bytes;
    double            est_mhz;
    uint64_t          userpd_boot_us;
    uint64_t          start_us;

    pthread_mutex_t   dsp_lock;
    int               boost_active;
    uint32_t          perf_level;
    uint32_t          active_dsp_ops;
    uint64_t          last_active_us;
    uint32_t          active_mappings;
    uint32_t          active_graphs;
    uint32_t          next_model_id;
    uint32_t          next_graph_id;
    uint64_t          total_requests;
    uint64_t          failed_requests;
    uint64_t          client_disconnects;
    uint64_t          idle_downclock_count;

    pthread_mutex_t   clients_lock;
    uint32_t          active_clients;
    npud_client_t     clients[NPUD_MAX_CLIENTS];

    pthread_t         idle_thr;
    int               idle_thr_started;
    pthread_mutex_t   idle_lock;
    pthread_cond_t    idle_cond;
    int               idle_stop;

    int               ane_bridge;
    pthread_t         ane_thr;
    int               ane_thr_started;
    uint64_t          ane_jobs_completed;
    uint64_t          ane_jobs_failed;
    npud_graph_slot_t ane_graphs[64];
};

static int npud_dma_alloc_locked(npud_daemon_t *d, npud_dma_t *m, size_t len, uint32_t flags) {
    memset(m, 0, sizeof(*m));
    m->buf = npud_alloc_page_aligned(len);
    if (!m->buf) return ENOMEM;
    m->len = len;
    m->owned_mem = 1;
    if (!d->mock) {
        struct Sm8750FastRpcMemMapOut mo;
        memset(&mo, 0, sizeof(mo));
        size_t aligned = (len + 4095u) & ~(size_t)4095u;
        if (aligned == 0u) aligned = 4096u;
        int rc = cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)m->buf, aligned, flags, &mo);
        if (rc != 0) {
            free(m->buf);
            memset(m, 0, sizeof(*m));
            return rc;
        }
        m->map_id = mo.mapId;
    } else {
        m->map_id = 1u;
    }
    m->mapped = 1;
    d->active_mappings++;
    return 0;
}

static void npud_dma_free_locked(npud_daemon_t *d, npud_dma_t *m) {
    if (!m) return;
    if (m->mapped) {
        if (!d->mock) {
            cdsprpc_mem_unmap(&d->sess, m->map_id);
        }
        if (d->active_mappings > 0u) d->active_mappings--;
    }
    if (m->owned_mem) {
        free(m->buf);
    }
    memset(m, 0, sizeof(*m));
}

static int npud_invoke_llm_locked(npud_daemon_t *d, uint32_t method,
                                  npud_dma_t *ins, uint32_t in_n,
                                  npud_dma_t *outs, uint32_t out_n) {
    uint32_t sc = npud_make_sc(method, in_n, out_n);
#if ERHAI_NPUD_MOCK_BUILD
    if (d->mock) {
        typedef struct { void *pv; uint32_t nLen; } rbuf_t;
        typedef union { rbuf_t buf; uint32_t h; } rarg_t;
        rarg_t args[SM8750_FASTRPC_MAX_ARGS];
        memset(args, 0, sizeof(args));
        for (uint32_t i = 0; i < in_n; ++i) {
            args[i].buf.pv = (uint8_t *)ins[i].buf + ins[i].offset;
            args[i].buf.nLen = (uint32_t)ins[i].len;
        }
        for (uint32_t i = 0; i < out_n; ++i) {
            args[in_n + i].buf.pv = (uint8_t *)outs[i].buf + outs[i].offset;
            args[in_n + i].buf.nLen = (uint32_t)outs[i].len;
        }
        return erhai_llm_skel_handle_invoke(d->mock_llm_handle, sc, args);
    }
#endif
    struct Sm8750FastRpcInvokeIn inv;
    struct Sm8750FastRpcInvokeOut out;
    memset(&inv, 0, sizeof(inv));
    memset(&out, 0, sizeof(out));
    inv.handle = d->llm_handle;
    inv.sc = sc;
    inv.argCount = in_n + out_n;
    inv.timeoutMs = NPUD_INVOKE_TIMEOUT_MS;
    for (uint32_t i = 0; i < in_n; ++i) {
        inv.args[i].mapId = ins[i].map_id;
        inv.args[i].offset = ins[i].offset;
        inv.args[i].length = (uint32_t)ins[i].len;
        inv.args[i].flags = SM8750_FASTRPC_MAP_READ;
    }
    for (uint32_t i = 0; i < out_n; ++i) {
        inv.args[in_n + i].mapId = outs[i].map_id;
        inv.args[in_n + i].offset = outs[i].offset;
        inv.args[in_n + i].length = (uint32_t)outs[i].len;
        inv.args[in_n + i].flags = SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE;
    }
    int rc = cdsprpc_invoke(&d->sess, &inv, &out);
    if (rc != 0) return rc;
    return out.dspRet;
}

static int npud_invoke_ml_locked(npud_daemon_t *d, uint32_t method,
                                 npud_dma_t *ins, uint32_t in_n,
                                 npud_dma_t *outs, uint32_t out_n) {
    uint32_t sc = npud_make_sc(method, in_n, out_n);
#if ERHAI_NPUD_MOCK_BUILD
    if (d->mock) {
        erhai_ml_remote_arg_t args[SM8750_FASTRPC_MAX_ARGS];
        memset(args, 0, sizeof(args));
        for (uint32_t i = 0; i < in_n; ++i) {
            args[i].buf.pv = (uint8_t *)ins[i].buf + ins[i].offset;
            args[i].buf.nLen = (erhai_u32_t)ins[i].len;
        }
        for (uint32_t i = 0; i < out_n; ++i) {
            args[in_n + i].buf.pv = (uint8_t *)outs[i].buf + outs[i].offset;
            args[in_n + i].buf.nLen = (erhai_u32_t)outs[i].len;
        }
        return erhai_ml_skel_handle_invoke(d->mock_ml_handle, sc, args);
    }
#endif
    struct Sm8750FastRpcInvokeIn inv;
    struct Sm8750FastRpcInvokeOut out;
    memset(&inv, 0, sizeof(inv));
    memset(&out, 0, sizeof(out));
    inv.handle = d->ml_handle;
    inv.sc = sc;
    inv.argCount = in_n + out_n;
    inv.timeoutMs = NPUD_INVOKE_TIMEOUT_MS;
    for (uint32_t i = 0; i < in_n; ++i) {
        inv.args[i].mapId = ins[i].map_id;
        inv.args[i].offset = ins[i].offset;
        inv.args[i].length = (uint32_t)ins[i].len;
        inv.args[i].flags = SM8750_FASTRPC_MAP_READ;
    }
    for (uint32_t i = 0; i < out_n; ++i) {
        inv.args[in_n + i].mapId = outs[i].map_id;
        inv.args[in_n + i].offset = outs[i].offset;
        inv.args[in_n + i].length = (uint32_t)outs[i].len;
        inv.args[in_n + i].flags = SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE;
    }
    int rc = cdsprpc_invoke(&d->sess, &inv, &out);
    if (rc != 0) return rc;
    return out.dspRet;
}

static void npud_set_power_locked(npud_daemon_t *d, int boost, uint32_t probe_iters) {
    uint32_t target_perf = boost ? Sm8750FastRpcPerfTurbo : Sm8750FastRpcPerfIdle;
    if (!d->mock) {
        struct Sm8750FastRpcControlIn cin;
        struct Sm8750FastRpcControlOut cout;
        memset(&cin, 0, sizeof(cin));
        memset(&cout, 0, sizeof(cout));
        cin.request = Sm8750FastRpcControlSetPerf;
        cin.perfLevel = target_perf;
        (void)cdsprpc_control(&d->sess, &cin, &cout);
    }
    if (d->llm_loaded) {
        npud_dma_t pin_b, pout_b;
        if (npud_dma_alloc_locked(d, &pin_b, sizeof(erhai_llm_power_in_t),
                                  SM8750_FASTRPC_MAP_READ) == 0) {
            if (npud_dma_alloc_locked(d, &pout_b, sizeof(erhai_llm_power_out_t),
                                      SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE) == 0) {
                erhai_llm_power_in_t *pin = (erhai_llm_power_in_t *)pin_b.buf;
                pin->enable_boost = boost ? 1u : 0u;
                pin->probe_iters = probe_iters;
                if (npud_invoke_llm_locked(d, ERHAI_LLM_METHOD_POWER_CTRL, &pin_b, 1u, &pout_b, 1u) == 0) {
                    const erhai_llm_power_out_t *po = (const erhai_llm_power_out_t *)pout_b.buf;
                    if (po->vtcm_bytes > 0u) d->vtcm_bytes = po->vtcm_bytes;
                    if (po->ticks_delta > 0u && probe_iters > 0u) {
                        d->est_mhz = (double)po->upcycle_delta * 19.2 / (double)po->ticks_delta;
                    }
                }
                npud_dma_free_locked(d, &pout_b);
            }
            npud_dma_free_locked(d, &pin_b);
        }
    }
    d->boost_active = boost ? 1 : 0;
    d->perf_level = target_perf;
}

static void npud_ensure_awake_locked(npud_daemon_t *d) {
    d->last_active_us = npud_now_us();
    if (!d->boost_active) {
        npud_set_power_locked(d, 1, 0u);
        if (d->verbose) {
            fprintf(stderr, "[erhai-npud] woke CDSP to Turbo on demand\n");
        }
    }
}

static void *npud_idle_thread(void *arg) {
    npud_daemon_t *d = (npud_daemon_t *)arg;
    pthread_mutex_lock(&d->idle_lock);
    while (!d->idle_stop && !g_stop) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += (long)NPUD_IDLE_POLL_MS * 1000000L;
        if (ts.tv_nsec >= 1000000000L) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000L;
        }
        (void)pthread_cond_timedwait(&d->idle_cond, &d->idle_lock, &ts);
        if (d->idle_stop || g_stop) break;
        pthread_mutex_unlock(&d->idle_lock);

        if (d->idle_ms > 0u) {
            pthread_mutex_lock(&d->dsp_lock);
            uint64_t now = npud_now_us();
            if (d->active_dsp_ops == 0u && d->boost_active &&
                now > d->last_active_us &&
                (now - d->last_active_us) >= (uint64_t)d->idle_ms * 1000ull) {
                npud_set_power_locked(d, 0, 0u);
                d->idle_downclock_count++;
                if (d->verbose) {
                    fprintf(stderr, "[erhai-npud] idle >= %u ms: downclocked CDSP (count=%llu)\n",
                            d->idle_ms, (unsigned long long)d->idle_downclock_count);
                }
            }
            pthread_mutex_unlock(&d->dsp_lock);
        }

        pthread_mutex_lock(&d->idle_lock);
    }
    pthread_mutex_unlock(&d->idle_lock);
    return NULL;
}

static void npud_model_slot_free_locked(npud_daemon_t *d, npud_model_slot_t *s) {
    if (!s || !s->used) return;
    npud_dma_free_locked(d, &s->cfg);
    npud_dma_free_locked(d, &s->attn);
    npud_dma_free_locked(d, &s->ffn);
    npud_dma_free_locked(d, &s->norms);
    npud_dma_free_locked(d, &s->hidden);
    npud_dma_free_locked(d, &s->kv);
    npud_dma_free_locked(d, &s->stats);
    memset(s, 0, sizeof(*s));
}

static npud_model_slot_t *npud_find_model(npud_client_t *c, uint32_t model_id) {
    if (model_id == 0u) return NULL;
    for (uint32_t i = 0; i < NPUD_MAX_CLIENT_MODELS; ++i) {
        if (c->models[i].used && c->models[i].model_id == model_id) {
            return &c->models[i];
        }
    }
    return NULL;
}

static int npud_open_userpd(npud_daemon_t *d) {
    uint64_t t0 = npud_now_us();
    d->start_us = t0;
    d->last_active_us = t0;

#if ERHAI_NPUD_MOCK_BUILD
    if (d->mock) {
        typedef struct { void *pv; uint32_t nLen; } rbuf_t;
        typedef union { rbuf_t buf; uint32_t h; } rarg_t;
        rarg_t la[1] = { {.buf = {&d->mock_llm_handle, sizeof(d->mock_llm_handle)}} };
        int rc = erhai_llm_skel_handle_invoke(0, npud_make_sc(ERHAI_LLM_METHOD_OPEN, 0u, 1u), la);
        if (rc != 0) return rc;
        d->llm_loaded = 1;

        erhai_ml_remote_arg_t ma[1];
        memset(ma, 0, sizeof(ma));
        ma[0].buf.pv = &d->mock_ml_handle;
        ma[0].buf.nLen = sizeof(d->mock_ml_handle);
        rc = erhai_ml_skel_handle_invoke(0, erhai_ml_make_sc(ERHAI_ML_METHOD_OPEN, 0u, 1u), ma);
        if (rc != 0) return rc;
        d->ml_loaded = 1;
        d->cdsp_online = 1;
        d->userpd_client_id = 0x4d4f434bu;
        d->compute_cb = 2u;
        d->vtcm_bytes = 8u * 1024u * 1024u;
        d->est_mhz = 2112.0;
        d->userpd_boot_us = npud_now_us() - t0;
        npud_set_power_locked(d, 1, 0u);
        return 0;
    }
#endif

#ifdef __APPLE__
    int rc = cdsprpc_open_iokit(&d->sess);
    if (rc != 0) {
        fprintf(stderr, "[erhai-npud] cdsprpc_open_iokit failed rc=%d\n", rc);
        return rc;
    }

    struct Sm8750FastRpcDspInfo info;
    memset(&info, 0, sizeof(info));
    if (cdsprpc_get_dsp_info(&d->sess, &info) == 0) {
        d->cdsp_online = (int)info.cdspOnline;
        d->vtcm_bytes = info.vtcmBytes;
    }

    FILE *fp = fopen(d->shell_path, "rb");
    if (!fp) {
        fprintf(stderr, "[erhai-npud] cannot open shell %s: %s\n", d->shell_path, strerror(errno));
        cdsprpc_close(&d->sess);
        return errno ? errno : ENOENT;
    }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0 || fsz > 16L * 1024L * 1024L) {
        fclose(fp);
        cdsprpc_close(&d->sess);
        return EINVAL;
    }
    d->shell_buf = npud_alloc_page_aligned((size_t)fsz);
    if (!d->shell_buf || fread(d->shell_buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
        fclose(fp);
        free(d->shell_buf);
        d->shell_buf = NULL;
        cdsprpc_close(&d->sess);
        return EIO;
    }
    fclose(fp);

    struct Sm8750FastRpcMemMapOut smo;
    memset(&smo, 0, sizeof(smo));
    rc = cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)d->shell_buf,
                         ((size_t)fsz + 4095u) & ~(size_t)4095u,
                         SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_EXEC_SHELL, &smo);
    if (rc != 0) {
        fprintf(stderr, "[erhai-npud] shell mem_map failed rc=%d\n", rc);
        free(d->shell_buf);
        d->shell_buf = NULL;
        cdsprpc_close(&d->sess);
        return rc;
    }
    d->shell_map_id = smo.mapId;

    static const uint32_t init_mem_candidates[] = {
        8u * 1024u * 1024u,
        4u * 1024u * 1024u,
        3u * 1024u * 1024u,
    };
    struct Sm8750FastRpcInitCreateUnsignedOut uo;
    uint32_t init_mem_used = init_mem_candidates[0];
    rc = ENOMEM;
    for (size_t i = 0; i < sizeof(init_mem_candidates) / sizeof(init_mem_candidates[0]); ++i) {
        memset(&uo, 0, sizeof(uo));
        init_mem_used = init_mem_candidates[i];
        rc = cdsprpc_init_create_unsigned(&d->sess, Sm8750FastRpcDomainCompute, 2u,
                                          d->shell_map_id, (uint32_t)fsz,
                                          init_mem_used, &uo);
        if (rc == 0 && uo.dspRet == 0) break;
        if (rc != ENOMEM) break;
    }
    if (rc != 0 || uo.dspRet != 0) {
        fprintf(stderr, "[erhai-npud] INIT_CREATE_UNSIGNED failed rc=%d dspRet=0x%x\n",
                rc, (unsigned)uo.dspRet);
        cdsprpc_mem_unmap(&d->sess, d->shell_map_id);
        d->shell_map_id = 0u;
        free(d->shell_buf);
        d->shell_buf = NULL;
        cdsprpc_close(&d->sess);
        return rc ? rc : EIO;
    }
    d->userpd_client_id = uo.clientId;
    d->compute_cb = uo.computeCb;
    d->cdsp_online = 1;

    const char *dirs[1] = { d->skel_dir };
    rc = cdsprpc_listener_start(&d->sess, dirs, 1u, &d->listener);
    if (rc != 0) {
        fprintf(stderr, "[erhai-npud] cdsprpc_listener_start failed rc=%d\n", rc);
        cdsprpc_mem_unmap(&d->sess, d->shell_map_id);
        d->shell_map_id = 0u;
        free(d->shell_buf);
        d->shell_buf = NULL;
        cdsprpc_close(&d->sess);
        return rc;
    }

    char errbuf[256];
    memset(errbuf, 0, sizeof(errbuf));
    rc = cdsprpc_remotectl_open(&d->sess,
                                "file:///liberhai_llm_skel.so?erhai_llm_skel_handle_invoke&_modver=1.0",
                                &d->llm_handle, errbuf, sizeof(errbuf));
    if (rc == 0) {
        d->llm_loaded = 1;
    } else {
        fprintf(stderr, "[erhai-npud] warn: liberhai_llm_skel.so load failed rc=%d err=%s\n", rc, errbuf);
    }

    memset(errbuf, 0, sizeof(errbuf));
    rc = cdsprpc_remotectl_open(&d->sess, ERHAI_ML_SKEL_URI,
                                &d->ml_handle, errbuf, sizeof(errbuf));
    if (rc == 0) {
        d->ml_loaded = 1;
    } else {
        fprintf(stderr, "[erhai-npud] warn: liberhai_ml_skel.so load failed rc=%d err=%s\n", rc, errbuf);
    }

    if (!d->llm_loaded && !d->ml_loaded) {
        fprintf(stderr, "[erhai-npud] fatal: neither llm nor ml skel loaded from %s\n", d->skel_dir);
        cdsprpc_listener_stop(d->listener);
        d->listener = NULL;
        cdsprpc_mem_unmap(&d->sess, d->shell_map_id);
        d->shell_map_id = 0u;
        free(d->shell_buf);
        d->shell_buf = NULL;
        cdsprpc_close(&d->sess);
        return ENOENT;
    }

    d->userpd_boot_us = npud_now_us() - t0;
    npud_set_power_locked(d, 1, 16384u);

    printf("[erhai-npud] persistent UserPD ready: client_id=0x%x cb=%u init_mem=%u KiB "
           "boot=%.2f ms llm=%d(0x%x) ml=%d(0x%x) vtcm=%u B est_mhz=%.1f\n",
           d->userpd_client_id, d->compute_cb, init_mem_used / 1024u,
           (double)d->userpd_boot_us / 1000.0,
           d->llm_loaded, d->llm_handle, d->ml_loaded, d->ml_handle,
           d->vtcm_bytes, d->est_mhz);
    fflush(stdout);
    return 0;
#else
    fprintf(stderr, "[erhai-npud] non-Apple host requires --mock\n");
    return ENOTSUP;
#endif
}

static void npud_close_userpd(npud_daemon_t *d) {
    pthread_mutex_lock(&d->dsp_lock);
    if (d->boost_active) {
        npud_set_power_locked(d, 0, 0u);
    }
#if ERHAI_NPUD_MOCK_BUILD
    if (d->mock) {
        if (d->llm_loaded) {
            erhai_llm_skel_handle_invoke(d->mock_llm_handle,
                                         npud_make_sc(ERHAI_LLM_METHOD_CLOSE, 0u, 0u), NULL);
            d->llm_loaded = 0;
        }
        if (d->ml_loaded) {
            erhai_ml_skel_handle_invoke(d->mock_ml_handle,
                                        erhai_ml_make_sc(ERHAI_ML_METHOD_CLOSE, 0u, 0u), NULL);
            d->ml_loaded = 0;
        }
        pthread_mutex_unlock(&d->dsp_lock);
        return;
    }
#endif
    if (d->ml_loaded && d->ml_handle) {
        cdsprpc_remotectl_close(&d->sess, d->ml_handle);
        d->ml_handle = 0u;
        d->ml_loaded = 0;
    }
    if (d->llm_loaded && d->llm_handle) {
        cdsprpc_remotectl_close(&d->sess, d->llm_handle);
        d->llm_handle = 0u;
        d->llm_loaded = 0;
    }
    if (d->listener) {
        cdsprpc_listener_stop(d->listener);
        d->listener = NULL;
    }
    if (d->shell_map_id) {
        cdsprpc_mem_unmap(&d->sess, d->shell_map_id);
        d->shell_map_id = 0u;
    }
    free(d->shell_buf);
    d->shell_buf = NULL;
    cdsprpc_close(&d->sess);
    pthread_mutex_unlock(&d->dsp_lock);
}

/* ---- Opcode Handlers ---- */

static int npud_handle_vision(npud_daemon_t *d, int fd, uint32_t req_id,
                              const uint8_t *payload, uint32_t payload_len) {
    if (payload_len < sizeof(erhai_npud_vision_req_t)) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_VISION_OP, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_vision_req_t req;
    memcpy(&req, payload, sizeof(req));
    uint64_t expected = (uint64_t)sizeof(req) + req.in0_len + req.in1_len + req.in2_len;
    if (expected != payload_len || req.out_len > ERHAI_NPUD_MAX_PAYLOAD - sizeof(erhai_npud_vision_resp_t)) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_VISION_OP, req_id, EINVAL, NULL, 0u);
    }

    const uint8_t *in0_src = payload + sizeof(req);
    const uint8_t *in1_src = in0_src + req.in0_len;
    const uint8_t *in2_src = in1_src + req.in1_len;

    pthread_mutex_lock(&d->dsp_lock);
    if (!d->ml_loaded) {
        d->failed_requests++;
        pthread_mutex_unlock(&d->dsp_lock);
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_VISION_OP, req_id, ENODEV, NULL, 0u);
    }
    d->active_dsp_ops++;
    npud_ensure_awake_locked(d);

    int rc = 0;
    uint64_t t0 = npud_now_us();
    erhai_npud_vision_resp_t resp;
    memset(&resp, 0, sizeof(resp));
    uint8_t *resp_buf = NULL;
    uint32_t resp_total = 0u;

    if (req.ml_method == ERHAI_ML_METHOD_CAP_PROBE) {
        npud_dma_t cap_b;
        rc = npud_dma_alloc_locked(d, &cap_b, sizeof(erhai_ml_cap_probe_t),
                                   SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE);
        if (rc == 0) {
            rc = npud_invoke_ml_locked(d, ERHAI_ML_METHOD_CAP_PROBE, NULL, 0u, &cap_b, 1u);
            if (rc == 0) {
                resp.wall_us = npud_now_us() - t0;
                resp.out_len = (uint32_t)sizeof(erhai_ml_cap_probe_t);
                resp_total = (uint32_t)(sizeof(resp) + resp.out_len);
                resp_buf = (uint8_t *)malloc(resp_total);
                if (resp_buf) {
                    memcpy(resp_buf, &resp, sizeof(resp));
                    memcpy(resp_buf + sizeof(resp), cap_b.buf, resp.out_len);
                } else {
                    rc = ENOMEM;
                }
            }
            npud_dma_free_locked(d, &cap_b);
        }
    } else if (req.ml_method == ERHAI_ML_METHOD_GEMM_I8_I32 ||
               req.ml_method == ERHAI_ML_METHOD_GEMV_I8_I32 ||
               req.ml_method == ERHAI_ML_METHOD_CONV2D_DW3X3_I8 ||
               req.ml_method == ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6) {
        if (req.in0_len == 0u || req.in1_len == 0u || req.out_len == 0u) {
            rc = EINVAL;
        } else {
            size_t psize = (req.ml_method == ERHAI_ML_METHOD_CONV2D_DW3X3_I8)
                               ? sizeof(erhai_ml_conv_dw3x3_params_t)
                               : (req.ml_method == ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6)
                                     ? sizeof(erhai_ml_conv_pw1x1_params_t)
                                     : sizeof(erhai_ml_gemm_params_t);
            int has_bias = (req.ml_method == ERHAI_ML_METHOD_CONV2D_DW3X3_I8 ||
                            req.ml_method == ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6);
            if (has_bias && req.in2_len == 0u) {
                rc = EINVAL;
            } else {
                npud_dma_t p_b, i0_b, i1_b, i2_b, o_b, st_b;
                memset(&p_b, 0, sizeof(p_b));
                memset(&i0_b, 0, sizeof(i0_b));
                memset(&i1_b, 0, sizeof(i1_b));
                memset(&i2_b, 0, sizeof(i2_b));
                memset(&o_b, 0, sizeof(o_b));
                memset(&st_b, 0, sizeof(st_b));
                if ((rc = npud_dma_alloc_locked(d, &p_b, psize, SM8750_FASTRPC_MAP_READ)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &i0_b, req.in0_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &i1_b, req.in1_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
                    (!has_bias || (rc = npud_dma_alloc_locked(d, &i2_b, req.in2_len, SM8750_FASTRPC_MAP_READ)) == 0) &&
                    (rc = npud_dma_alloc_locked(d, &o_b, req.out_len, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &st_b, sizeof(erhai_ml_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
                    memcpy(p_b.buf, &req.params, psize);
                    memcpy(i0_b.buf, in0_src, req.in0_len);
                    memcpy(i1_b.buf, in1_src, req.in1_len);
                    if (has_bias) memcpy(i2_b.buf, in2_src, req.in2_len);

                    npud_dma_t ins[4] = { p_b, i0_b, i1_b, i2_b };
                    npud_dma_t outs[2] = { o_b, st_b };
                    rc = npud_invoke_ml_locked(d, req.ml_method, ins, has_bias ? 4u : 3u, outs, 2u);
                    if (rc == 0) {
                        memcpy(&resp.stats, st_b.buf, sizeof(resp.stats));
                        resp.wall_us = npud_now_us() - t0;
                        resp.out_len = req.out_len;
                        resp_total = (uint32_t)(sizeof(resp) + req.out_len);
                        resp_buf = (uint8_t *)malloc(resp_total);
                        if (resp_buf) {
                            memcpy(resp_buf, &resp, sizeof(resp));
                            memcpy(resp_buf + sizeof(resp), o_b.buf, req.out_len);
                        } else {
                            rc = ENOMEM;
                        }
                    }
                }
                npud_dma_free_locked(d, &st_b);
                npud_dma_free_locked(d, &o_b);
                npud_dma_free_locked(d, &i2_b);
                npud_dma_free_locked(d, &i1_b);
                npud_dma_free_locked(d, &i0_b);
                npud_dma_free_locked(d, &p_b);
            }
        }
    } else {
        rc = EINVAL;
    }

    if (rc != 0) d->failed_requests++;
    d->active_dsp_ops--;
    d->last_active_us = npud_now_us();
    pthread_mutex_unlock(&d->dsp_lock);

    int wrc = erhai_npud_send_resp(fd, ERHAI_NPUD_OP_VISION_OP, req_id, rc,
                                   rc == 0 ? resp_buf : NULL, rc == 0 ? resp_total : 0u);
    free(resp_buf);
    return wrc;
}

static int npud_handle_llm_gemv(npud_daemon_t *d, int fd, uint32_t req_id,
                                const uint8_t *payload, uint32_t payload_len) {
    if (payload_len < sizeof(erhai_npud_llm_gemv_req_t)) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_LLM_GEMV, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_llm_gemv_req_t req;
    memcpy(&req, payload, sizeof(req));
    uint64_t expected = (uint64_t)sizeof(req) + req.w_len + req.x_len;
    if (expected != payload_len || req.cfg.N == 0u || req.cfg.K == 0u ||
        req.w_len == 0u || req.x_len == 0u) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_LLM_GEMV, req_id, EINVAL, NULL, 0u);
    }
    uint64_t y_bytes64 = (uint64_t)req.cfg.N * 4ull;
    if (y_bytes64 > ERHAI_NPUD_MAX_PAYLOAD - sizeof(erhai_npud_llm_gemv_resp_t)) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_LLM_GEMV, req_id, EMSGSIZE, NULL, 0u);
    }
    uint32_t y_len = (uint32_t)y_bytes64;

    pthread_mutex_lock(&d->dsp_lock);
    if (!d->llm_loaded) {
        d->failed_requests++;
        pthread_mutex_unlock(&d->dsp_lock);
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_LLM_GEMV, req_id, ENODEV, NULL, 0u);
    }
    d->active_dsp_ops++;
    npud_ensure_awake_locked(d);

    int rc = 0;
    uint64_t t0 = npud_now_us();
    uint8_t *resp_buf = NULL;
    uint32_t resp_total = 0u;
    npud_dma_t cfg_b, w_b, x_b, y_b, st_b;
    memset(&cfg_b, 0, sizeof(cfg_b));
    memset(&w_b, 0, sizeof(w_b));
    memset(&x_b, 0, sizeof(x_b));
    memset(&y_b, 0, sizeof(y_b));
    memset(&st_b, 0, sizeof(st_b));

    if ((rc = npud_dma_alloc_locked(d, &cfg_b, sizeof(erhai_llm_gemv_cfg_t), SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &w_b, req.w_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &x_b, req.x_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &y_b, y_len, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &st_b, sizeof(erhai_llm_gemv_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
        memcpy(cfg_b.buf, &req.cfg, sizeof(req.cfg));
        memcpy(w_b.buf, payload + sizeof(req), req.w_len);
        memcpy(x_b.buf, payload + sizeof(req) + req.w_len, req.x_len);
        npud_dma_t ins[3] = { cfg_b, w_b, x_b };
        npud_dma_t outs[2] = { y_b, st_b };
        rc = npud_invoke_llm_locked(d, ERHAI_LLM_METHOD_GEMV_BENCH, ins, 3u, outs, 2u);
        if (rc == 0) {
            erhai_npud_llm_gemv_resp_t resp;
            memset(&resp, 0, sizeof(resp));
            memcpy(&resp.stats, st_b.buf, sizeof(resp.stats));
            resp.wall_us = npud_now_us() - t0;
            resp.y_len = y_len;
            resp_total = (uint32_t)(sizeof(resp) + y_len);
            resp_buf = (uint8_t *)malloc(resp_total);
            if (resp_buf) {
                memcpy(resp_buf, &resp, sizeof(resp));
                memcpy(resp_buf + sizeof(resp), y_b.buf, y_len);
            } else {
                rc = ENOMEM;
            }
        }
    }
    npud_dma_free_locked(d, &st_b);
    npud_dma_free_locked(d, &y_b);
    npud_dma_free_locked(d, &x_b);
    npud_dma_free_locked(d, &w_b);
    npud_dma_free_locked(d, &cfg_b);

    if (rc != 0) d->failed_requests++;
    d->active_dsp_ops--;
    d->last_active_us = npud_now_us();
    pthread_mutex_unlock(&d->dsp_lock);

    int wrc = erhai_npud_send_resp(fd, ERHAI_NPUD_OP_LLM_GEMV, req_id, rc,
                                   rc == 0 ? resp_buf : NULL, rc == 0 ? resp_total : 0u);
    free(resp_buf);
    return wrc;
}

static int npud_handle_llm_load_model(npud_client_t *c, uint32_t req_id,
                                      const uint8_t *payload, uint32_t payload_len) {
    npud_daemon_t *d = c->daemon;
    if (payload_len < sizeof(erhai_npud_llm_load_req_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_LOAD_MODEL, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_llm_load_req_t req;
    memcpy(&req, payload, sizeof(req));
    uint64_t expected = (uint64_t)sizeof(req) + req.attn_len + req.ffn_len + req.norms_len;
    if (expected != payload_len || req.attn_len == 0u || req.ffn_len == 0u ||
        req.norms_len == 0u || req.kv_bytes == 0u || req.max_hidden_bytes == 0u) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_LOAD_MODEL, req_id, EINVAL, NULL, 0u);
    }

    npud_model_slot_t *slot = NULL;
    for (uint32_t i = 0; i < NPUD_MAX_CLIENT_MODELS; ++i) {
        if (!c->models[i].used) {
            slot = &c->models[i];
            break;
        }
    }
    if (!slot) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_LOAD_MODEL, req_id, ENOSPC, NULL, 0u);
    }

    pthread_mutex_lock(&d->dsp_lock);
    if (!d->llm_loaded) {
        d->failed_requests++;
        pthread_mutex_unlock(&d->dsp_lock);
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_LOAD_MODEL, req_id, ENODEV, NULL, 0u);
    }
    int rc = 0;
    memset(slot, 0, sizeof(*slot));
    if ((rc = npud_dma_alloc_locked(d, &slot->cfg, sizeof(erhai_llm_step_cfg_t), SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &slot->attn, req.attn_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &slot->ffn, req.ffn_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &slot->norms, req.norms_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &slot->hidden, req.max_hidden_bytes, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &slot->kv, req.kv_bytes, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
        (rc = npud_dma_alloc_locked(d, &slot->stats, sizeof(erhai_llm_step_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
        const uint8_t *p = payload + sizeof(req);
        memcpy(slot->attn.buf, p, req.attn_len);
        p += req.attn_len;
        memcpy(slot->ffn.buf, p, req.ffn_len);
        p += req.ffn_len;
        memcpy(slot->norms.buf, p, req.norms_len);
        slot->used = 1;
        slot->model_id = ++d->next_model_id;
        slot->mapped_bytes = (uint64_t)req.attn_len + req.ffn_len + req.norms_len +
                             req.kv_bytes + req.max_hidden_bytes;
    } else {
        slot->used = 1;
        npud_model_slot_free_locked(d, slot);
        d->failed_requests++;
    }
    erhai_npud_llm_load_resp_t resp;
    memset(&resp, 0, sizeof(resp));
    if (rc == 0) {
        resp.model_id = slot->model_id;
        resp.mapped_buffers = 7u;
        resp.mapped_bytes = slot->mapped_bytes;
    }
    pthread_mutex_unlock(&d->dsp_lock);

    return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_LOAD_MODEL, req_id, rc,
                                rc == 0 ? &resp : NULL, rc == 0 ? (uint32_t)sizeof(resp) : 0u);
}

static int npud_handle_llm_unload_model(npud_client_t *c, uint32_t req_id,
                                        const uint8_t *payload, uint32_t payload_len) {
    npud_daemon_t *d = c->daemon;
    if (payload_len != sizeof(erhai_npud_llm_unload_req_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_UNLOAD_MODEL, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_llm_unload_req_t req;
    memcpy(&req, payload, sizeof(req));
    npud_model_slot_t *slot = npud_find_model(c, req.model_id);
    if (!slot) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_UNLOAD_MODEL, req_id, ENOENT, NULL, 0u);
    }
    pthread_mutex_lock(&d->dsp_lock);
    npud_model_slot_free_locked(d, slot);
    pthread_mutex_unlock(&d->dsp_lock);
    return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_UNLOAD_MODEL, req_id, 0, NULL, 0u);
}

static int npud_handle_llm_step(npud_client_t *c, uint32_t req_id,
                                const uint8_t *payload, uint32_t payload_len) {
    npud_daemon_t *d = c->daemon;
    if (payload_len < sizeof(erhai_npud_llm_step_req_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_llm_step_req_t req;
    memcpy(&req, payload, sizeof(req));
    if (req.hidden_len == 0u || req.hidden_len > ERHAI_NPUD_MAX_PAYLOAD - sizeof(erhai_npud_llm_step_resp_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id, EINVAL, NULL, 0u);
    }

    int rc = 0;
    uint8_t *resp_buf = NULL;
    uint32_t resp_total = 0u;

    if (req.model_id != 0u) {
        if ((uint64_t)sizeof(req) + req.hidden_len != payload_len) {
            return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id, EINVAL, NULL, 0u);
        }
        npud_model_slot_t *slot = npud_find_model(c, req.model_id);
        if (!slot || req.hidden_len > slot->hidden.len) {
            return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id,
                                        slot ? EINVAL : ENOENT, NULL, 0u);
        }
        pthread_mutex_lock(&d->dsp_lock);
        d->active_dsp_ops++;
        npud_ensure_awake_locked(d);
        uint64_t t0 = npud_now_us();

        memcpy(slot->cfg.buf, &req.cfg, sizeof(req.cfg));
        memcpy(slot->hidden.buf, payload + sizeof(req), req.hidden_len);
        if (req.reset_kv) {
            memset(slot->kv.buf, 0, slot->kv.len);
        }
        npud_dma_t hidden_view = slot->hidden;
        hidden_view.len = req.hidden_len;
        npud_dma_t ins[4] = { slot->cfg, slot->attn, slot->ffn, slot->norms };
        npud_dma_t outs[3] = { hidden_view, slot->kv, slot->stats };
        rc = npud_invoke_llm_locked(d, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, 4u, outs, 3u);
        if (rc == 0) {
            erhai_npud_llm_step_resp_t resp;
            memset(&resp, 0, sizeof(resp));
            memcpy(&resp.stats, slot->stats.buf, sizeof(resp.stats));
            resp.wall_us = npud_now_us() - t0;
            resp.hidden_len = req.hidden_len;
            resp_total = (uint32_t)(sizeof(resp) + req.hidden_len);
            resp_buf = (uint8_t *)malloc(resp_total);
            if (resp_buf) {
                memcpy(resp_buf, &resp, sizeof(resp));
                memcpy(resp_buf + sizeof(resp), slot->hidden.buf, req.hidden_len);
            } else {
                rc = ENOMEM;
            }
        }
        if (rc != 0) d->failed_requests++;
        d->active_dsp_ops--;
        d->last_active_us = npud_now_us();
        pthread_mutex_unlock(&d->dsp_lock);
    } else {
        uint64_t expected = (uint64_t)sizeof(req) + req.attn_len + req.ffn_len +
                            req.norms_len + req.hidden_len + req.kv_len;
        if (expected != payload_len || req.attn_len == 0u || req.ffn_len == 0u ||
            req.norms_len == 0u || req.kv_len == 0u) {
            return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id, EINVAL, NULL, 0u);
        }
        pthread_mutex_lock(&d->dsp_lock);
        if (!d->llm_loaded) {
            d->failed_requests++;
            pthread_mutex_unlock(&d->dsp_lock);
            return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id, ENODEV, NULL, 0u);
        }
        d->active_dsp_ops++;
        npud_ensure_awake_locked(d);
        uint64_t t0 = npud_now_us();

        npud_dma_t cfg_b, attn_b, ffn_b, norms_b, hid_b, kv_b, st_b;
        memset(&cfg_b, 0, sizeof(cfg_b));
        memset(&attn_b, 0, sizeof(attn_b));
        memset(&ffn_b, 0, sizeof(ffn_b));
        memset(&norms_b, 0, sizeof(norms_b));
        memset(&hid_b, 0, sizeof(hid_b));
        memset(&kv_b, 0, sizeof(kv_b));
        memset(&st_b, 0, sizeof(st_b));
        if ((rc = npud_dma_alloc_locked(d, &cfg_b, sizeof(erhai_llm_step_cfg_t), SM8750_FASTRPC_MAP_READ)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &attn_b, req.attn_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &ffn_b, req.ffn_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &norms_b, req.norms_len, SM8750_FASTRPC_MAP_READ)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &hid_b, req.hidden_len, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &kv_b, req.kv_len, SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &st_b, sizeof(erhai_llm_step_stats_t), SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
            const uint8_t *p = payload + sizeof(req);
            memcpy(cfg_b.buf, &req.cfg, sizeof(req.cfg));
            memcpy(attn_b.buf, p, req.attn_len); p += req.attn_len;
            memcpy(ffn_b.buf, p, req.ffn_len); p += req.ffn_len;
            memcpy(norms_b.buf, p, req.norms_len); p += req.norms_len;
            memcpy(hid_b.buf, p, req.hidden_len); p += req.hidden_len;
            memcpy(kv_b.buf, p, req.kv_len);

            npud_dma_t ins[4] = { cfg_b, attn_b, ffn_b, norms_b };
            npud_dma_t outs[3] = { hid_b, kv_b, st_b };
            rc = npud_invoke_llm_locked(d, ERHAI_LLM_METHOD_TRANSFORMER_STEP, ins, 4u, outs, 3u);
            if (rc == 0) {
                erhai_npud_llm_step_resp_t resp;
                memset(&resp, 0, sizeof(resp));
                memcpy(&resp.stats, st_b.buf, sizeof(resp.stats));
                resp.wall_us = npud_now_us() - t0;
                resp.hidden_len = req.hidden_len;
                resp_total = (uint32_t)(sizeof(resp) + req.hidden_len);
                resp_buf = (uint8_t *)malloc(resp_total);
                if (resp_buf) {
                    memcpy(resp_buf, &resp, sizeof(resp));
                    memcpy(resp_buf + sizeof(resp), hid_b.buf, req.hidden_len);
                } else {
                    rc = ENOMEM;
                }
            }
        }
        npud_dma_free_locked(d, &st_b);
        npud_dma_free_locked(d, &kv_b);
        npud_dma_free_locked(d, &hid_b);
        npud_dma_free_locked(d, &norms_b);
        npud_dma_free_locked(d, &ffn_b);
        npud_dma_free_locked(d, &attn_b);
        npud_dma_free_locked(d, &cfg_b);

        if (rc != 0) d->failed_requests++;
        d->active_dsp_ops--;
        d->last_active_us = npud_now_us();
        pthread_mutex_unlock(&d->dsp_lock);
    }

    int wrc = erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_LLM_PREFILL_DECODE, req_id, rc,
                                   rc == 0 ? resp_buf : NULL, rc == 0 ? resp_total : 0u);
    free(resp_buf);
    return wrc;
}

static int npud_handle_iosurface(npud_daemon_t *d, int fd, uint32_t req_id,
                                 const uint8_t *payload, uint32_t payload_len) {
    if (payload_len < sizeof(erhai_npud_iosurface_req_t)) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_iosurface_req_t req;
    memcpy(&req, payload, sizeof(req));
    uint64_t inline_w = (req.weight_surface_id == 0u) ? (uint64_t)req.weight_len : 0ull;
    uint64_t expected = (uint64_t)sizeof(req) + inline_w + req.bias_len;
    if (expected != payload_len || req.in_surface_id == 0u || req.out_surface_id == 0u ||
        req.in_len == 0u || req.weight_len == 0u || req.out_len == 0u) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, EINVAL, NULL, 0u);
    }
    if (req.ml_method != ERHAI_ML_METHOD_GEMM_I8_I32 &&
        req.ml_method != ERHAI_ML_METHOD_GEMV_I8_I32 &&
        req.ml_method != ERHAI_ML_METHOD_CONV2D_DW3X3_I8 &&
        req.ml_method != ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, EINVAL, NULL, 0u);
    }

#ifndef __APPLE__
    (void)d;
    return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, ENOTSUP, NULL, 0u);
#else
    int has_bias = (req.ml_method == ERHAI_ML_METHOD_CONV2D_DW3X3_I8 ||
                    req.ml_method == ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6);
    if (has_bias && req.bias_len == 0u) {
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, EINVAL, NULL, 0u);
    }

    int in_place = (req.in_surface_id == req.out_surface_id);
    IOSurfaceRef in_surf = IOSurfaceLookup(req.in_surface_id);
    IOSurfaceRef out_surf = in_place ? in_surf : IOSurfaceLookup(req.out_surface_id);
    IOSurfaceRef w_surf = (req.weight_surface_id != 0u) ? IOSurfaceLookup(req.weight_surface_id) : NULL;
    if (!in_surf || !out_surf || (req.weight_surface_id != 0u && !w_surf)) {
        if (w_surf) CFRelease(w_surf);
        if (!in_place && out_surf) CFRelease(out_surf);
        if (in_surf) CFRelease(in_surf);
        return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, ENOENT, NULL, 0u);
    }

    IOSurfaceLockOptions in_lock_opts = in_place ? 0 : kIOSurfaceLockReadOnly;
    int in_locked = (IOSurfaceLock(in_surf, in_lock_opts, NULL) == kIOReturnSuccess);
    int out_locked = in_place ? in_locked : (IOSurfaceLock(out_surf, 0, NULL) == kIOReturnSuccess);
    int w_locked = (w_surf == NULL) ? 1 : (IOSurfaceLock(w_surf, kIOSurfaceLockReadOnly, NULL) == kIOReturnSuccess);

    int rc = 0;
    erhai_npud_iosurface_resp_t resp;
    memset(&resp, 0, sizeof(resp));

    if (!in_locked || !out_locked || !w_locked) {
        rc = EACCES;
    } else {
        void *in_base = IOSurfaceGetBaseAddress(in_surf);
        size_t in_alloc = IOSurfaceGetAllocSize(in_surf);
        void *out_base = IOSurfaceGetBaseAddress(out_surf);
        size_t out_alloc = IOSurfaceGetAllocSize(out_surf);
        void *w_base = w_surf ? IOSurfaceGetBaseAddress(w_surf) : NULL;
        size_t w_alloc = w_surf ? IOSurfaceGetAllocSize(w_surf) : 0u;

        if (!in_base || !out_base || in_alloc < req.in_len || out_alloc < req.out_len ||
            (((uintptr_t)in_base & 4095u) != 0u) || (((uintptr_t)out_base & 4095u) != 0u) ||
            (w_surf && (!w_base || w_alloc < req.weight_len || (((uintptr_t)w_base & 4095u) != 0u)))) {
            rc = EINVAL;
        } else {
            pthread_mutex_lock(&d->dsp_lock);
            if (!d->ml_loaded) {
                rc = ENODEV;
            } else {
                d->active_dsp_ops++;
                npud_ensure_awake_locked(d);
                uint64_t t0 = npud_now_us();

                size_t psize = (req.ml_method == ERHAI_ML_METHOD_CONV2D_DW3X3_I8)
                                   ? sizeof(erhai_ml_conv_dw3x3_params_t)
                                   : (req.ml_method == ERHAI_ML_METHOD_CONV2D_PW1X1_I8_RELU6)
                                         ? sizeof(erhai_ml_conv_pw1x1_params_t)
                                         : sizeof(erhai_ml_gemm_params_t);

                npud_dma_t p_b, in_b, w_b, bias_b, out_b, st_b;
                memset(&p_b, 0, sizeof(p_b));
                memset(&in_b, 0, sizeof(in_b));
                memset(&w_b, 0, sizeof(w_b));
                memset(&bias_b, 0, sizeof(bias_b));
                memset(&out_b, 0, sizeof(out_b));
                memset(&st_b, 0, sizeof(st_b));

                /* Map IOSurface backing addresses directly into CDSP SMMU (zero-copy). */
                uint32_t in_flags = in_place ? (SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)
                                             : SM8750_FASTRPC_MAP_READ;
                struct Sm8750FastRpcMemMapOut mo;
                memset(&mo, 0, sizeof(mo));
                size_t in_map_len = (in_alloc + 4095u) & ~(size_t)4095u;
                rc = d->mock ? 0 : cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)in_base,
                                                   in_map_len, in_flags, &mo);
                if (rc == 0) {
                    in_b.buf = in_base;
                    in_b.len = req.in_len;
                    in_b.map_id = d->mock ? 1u : mo.mapId;
                    in_b.mapped = 1;
                    d->active_mappings++;
                }

                if (rc == 0) {
                    if (in_place) {
                        out_b = in_b;
                        out_b.len = req.out_len;
                        out_b.mapped = 0; /* shared with in_b, unmap once */
                    } else {
                        memset(&mo, 0, sizeof(mo));
                        size_t out_map_len = (out_alloc + 4095u) & ~(size_t)4095u;
                        rc = d->mock ? 0 : cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)out_base,
                                                           out_map_len,
                                                           SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE, &mo);
                        if (rc == 0) {
                            out_b.buf = out_base;
                            out_b.len = req.out_len;
                            out_b.map_id = d->mock ? 1u : mo.mapId;
                            out_b.mapped = 1;
                            d->active_mappings++;
                        }
                    }
                }

                if (rc == 0) {
                    if (w_surf) {
                        memset(&mo, 0, sizeof(mo));
                        size_t w_map_len = (w_alloc + 4095u) & ~(size_t)4095u;
                        rc = d->mock ? 0 : cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)w_base,
                                                           w_map_len, SM8750_FASTRPC_MAP_READ, &mo);
                        if (rc == 0) {
                            w_b.buf = w_base;
                            w_b.len = req.weight_len;
                            w_b.map_id = d->mock ? 1u : mo.mapId;
                            w_b.mapped = 1;
                            d->active_mappings++;
                        }
                    } else {
                        rc = npud_dma_alloc_locked(d, &w_b, req.weight_len, SM8750_FASTRPC_MAP_READ);
                        if (rc == 0) memcpy(w_b.buf, payload + sizeof(req), req.weight_len);
                    }
                }

                if (rc == 0 && has_bias) {
                    rc = npud_dma_alloc_locked(d, &bias_b, req.bias_len, SM8750_FASTRPC_MAP_READ);
                    if (rc == 0) {
                        memcpy(bias_b.buf, payload + sizeof(req) + (w_surf ? 0u : req.weight_len), req.bias_len);
                    }
                }

                if (rc == 0 &&
                    (rc = npud_dma_alloc_locked(d, &p_b, psize, SM8750_FASTRPC_MAP_READ)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &st_b, sizeof(erhai_ml_stats_t),
                                                SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
                    memcpy(p_b.buf, &req.params, psize);
                    npud_dma_t ins[4] = { p_b, in_b, w_b, bias_b };
                    npud_dma_t outs[2] = { out_b, st_b };
                    rc = npud_invoke_ml_locked(d, req.ml_method, ins, has_bias ? 4u : 3u, outs, 2u);
                    if (rc == 0) {
                        memcpy(&resp.stats, st_b.buf, sizeof(resp.stats));
                        resp.wall_us = npud_now_us() - t0;
                        resp.zero_copy_mapped = 1u;
                        resp.in_surf_bytes = (uint32_t)in_alloc;
                        resp.out_surf_bytes = (uint32_t)out_alloc;
                    }
                }

                npud_dma_free_locked(d, &st_b);
                npud_dma_free_locked(d, &p_b);
                npud_dma_free_locked(d, &bias_b);
                npud_dma_free_locked(d, &w_b);
                npud_dma_free_locked(d, &out_b);
                npud_dma_free_locked(d, &in_b);

                if (rc != 0) d->failed_requests++;
                d->active_dsp_ops--;
                d->last_active_us = npud_now_us();
            }
            pthread_mutex_unlock(&d->dsp_lock);
        }
    }

    if (w_surf) {
        if (w_locked) IOSurfaceUnlock(w_surf, kIOSurfaceLockReadOnly, NULL);
        CFRelease(w_surf);
    }
    if (!in_place) {
        if (out_locked) IOSurfaceUnlock(out_surf, 0, NULL);
        CFRelease(out_surf);
    }
    if (in_locked) IOSurfaceUnlock(in_surf, in_lock_opts, NULL);
    CFRelease(in_surf);

    return erhai_npud_send_resp(fd, ERHAI_NPUD_OP_IOSURFACE_OP, req_id, rc,
                                rc == 0 ? &resp : NULL, rc == 0 ? (uint32_t)sizeof(resp) : 0u);
#endif
}

/* ---- N6-2 MIL/Espresso Graph Execution & Multi-IOSurface Zero-Copy ---- */

static void npud_graph_slot_free_locked(npud_daemon_t *d, npud_graph_slot_t *s) {
    if (!s || !s->used) return;
    npud_dma_free_locked(d, &s->llm_stats);
    npud_dma_free_locked(d, &s->llm_cfg);
    npud_dma_free_locked(d, &s->ml_stats);
    npud_dma_free_locked(d, &s->ml_params);
    for (uint32_t i = 0; i < ERHAI_MIL_MAX_TENSORS; ++i) {
        npud_dma_free_locked(d, &s->inter[i]);
    }
    npud_dma_free_locked(d, &s->weights);
    erhai_mil_destroy(s->graph);
    if (d->active_graphs > 0u) d->active_graphs--;
    memset(s, 0, sizeof(*s));
}

static npud_graph_slot_t *npud_find_graph(npud_client_t *c, uint32_t graph_id) {
    if (graph_id == 0u) return NULL;
    for (uint32_t i = 0; i < NPUD_MAX_CLIENT_GRAPHS; ++i) {
        if (c->graphs[i].used && c->graphs[i].graph_id == graph_id) {
            return &c->graphs[i];
        }
    }
    return NULL;
}

typedef struct {
    npud_daemon_t     *daemon;
    npud_graph_slot_t *slot;
} npud_graph_ctx_t;

static int npud_graph_run_ml_op(void *vctx, uint32_t ml_method,
                                const void *params, size_t params_len,
                                const erhai_mil_tensor_view_t *in_t,
                                uint32_t w_off, uint32_t w_len,
                                uint32_t b_off, uint32_t b_len,
                                const erhai_mil_tensor_view_t *out_t,
                                uint64_t *out_dsp_us) {
    npud_graph_ctx_t *gctx = (npud_graph_ctx_t *)vctx;
    npud_daemon_t *d = gctx->daemon;
    npud_graph_slot_t *s = gctx->slot;
    if (!d->ml_loaded || !in_t->backend_dma || !out_t->backend_dma ||
        params_len > s->ml_params.len) {
        return ENODEV;
    }
    memcpy(s->ml_params.buf, params, params_len);
    npud_dma_t p_view = s->ml_params;
    p_view.len = params_len;

    npud_dma_t in_view = *(const npud_dma_t *)in_t->backend_dma;
    in_view.len = in_t->len;
    npud_dma_t out_view = *(const npud_dma_t *)out_t->backend_dma;
    out_view.len = out_t->len;

    npud_dma_t w_view = s->weights;
    w_view.offset = w_off;
    w_view.len = w_len;

    npud_dma_t b_view = s->weights;
    b_view.offset = b_off;
    b_view.len = b_len;

    int has_bias = (b_len > 0u);
    npud_dma_t ins[4] = { p_view, in_view, w_view, b_view };
    npud_dma_t outs[2] = { out_view, s->ml_stats };
    int rc = npud_invoke_ml_locked(d, ml_method, ins, has_bias ? 4u : 3u, outs, 2u);
    if (rc == 0 && out_dsp_us) {
        const erhai_ml_stats_t *ms = (const erhai_ml_stats_t *)s->ml_stats.buf;
        *out_dsp_us = (uint64_t)((double)ms->dsp_hw_ticks / 19.2);
    }
    return rc;
}

static int npud_graph_run_llm_gemv(void *vctx, const erhai_llm_gemv_cfg_t *cfg,
                                   uint32_t w_off, uint32_t w_len,
                                   const erhai_mil_tensor_view_t *x_t,
                                   const erhai_mil_tensor_view_t *y_t,
                                   uint64_t *out_dsp_us) {
    npud_graph_ctx_t *gctx = (npud_graph_ctx_t *)vctx;
    npud_daemon_t *d = gctx->daemon;
    npud_graph_slot_t *s = gctx->slot;
    if (!d->llm_loaded || !x_t->backend_dma || !y_t->backend_dma) {
        return ENODEV;
    }
    memcpy(s->llm_cfg.buf, cfg, sizeof(*cfg));
    npud_dma_t w_view = s->weights;
    w_view.offset = w_off;
    w_view.len = w_len;
    npud_dma_t x_view = *(const npud_dma_t *)x_t->backend_dma;
    x_view.len = x_t->len;
    npud_dma_t y_view = *(const npud_dma_t *)y_t->backend_dma;
    y_view.len = y_t->len;

    npud_dma_t ins[3] = { s->llm_cfg, w_view, x_view };
    npud_dma_t outs[2] = { y_view, s->llm_stats };
    int rc = npud_invoke_llm_locked(d, ERHAI_LLM_METHOD_GEMV_BENCH, ins, 3u, outs, 2u);
    if (rc == 0 && out_dsp_us) {
        const erhai_llm_gemv_stats_t *ls = (const erhai_llm_gemv_stats_t *)s->llm_stats.buf;
        *out_dsp_us = (uint64_t)((double)ls->dsp_ticks / 19.2);
    }
    return rc;
}

static int npud_graph_run_llm_lora_gemv(void *vctx, const erhai_llm_lora_gemv_cfg_t *cfg,
                                        uint32_t w_off, uint32_t w_len,
                                        const erhai_mil_tensor_view_t *x_t,
                                        const erhai_mil_tensor_view_t *lora_t,
                                        const erhai_mil_tensor_view_t *y_t,
                                        uint64_t *out_dsp_us) {
    npud_graph_ctx_t *gctx = (npud_graph_ctx_t *)vctx;
    npud_daemon_t *d = gctx->daemon;
    npud_graph_slot_t *s = gctx->slot;
    if (!d->llm_loaded || !x_t->backend_dma || !lora_t || !lora_t->backend_dma || !y_t->backend_dma) {
        return ENODEV;
    }
    memcpy(s->llm_cfg.buf, cfg, sizeof(*cfg));
    npud_dma_t w_view = s->weights;
    w_view.offset = w_off;
    w_view.len = w_len;
    npud_dma_t x_view = *(const npud_dma_t *)x_t->backend_dma;
    x_view.len = x_t->len;
    npud_dma_t lora_view = *(const npud_dma_t *)lora_t->backend_dma;
    lora_view.len = lora_t->len;
    npud_dma_t y_view = *(const npud_dma_t *)y_t->backend_dma;
    y_view.len = y_t->len;

    npud_dma_t ins[4] = { s->llm_cfg, w_view, x_view, lora_view };
    npud_dma_t outs[2] = { y_view, s->llm_stats };
    int rc = npud_invoke_llm_locked(d, ERHAI_LLM_METHOD_LORA_GEMV, ins, 4u, outs, 2u);
    if (rc == 0 && out_dsp_us) {
        const erhai_llm_gemv_stats_t *ls = (const erhai_llm_gemv_stats_t *)s->llm_stats.buf;
        *out_dsp_us = (uint64_t)((double)ls->dsp_ticks / 19.2);
    }
    return rc;
}

static int npud_handle_graph_compile(npud_client_t *c, uint32_t req_id,
                                     const uint8_t *payload, uint32_t payload_len) {
    npud_daemon_t *d = c->daemon;
    if (payload_len < sizeof(erhai_npud_graph_compile_req_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_COMPILE, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_graph_compile_req_t req;
    memcpy(&req, payload, sizeof(req));
    uint64_t expected = (uint64_t)sizeof(req) + req.ir_len + req.weights_len;
    if (expected != payload_len || req.ir_len == 0u || req.ir_len > ERHAI_MIL_MAX_IR_BYTES) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_COMPILE, req_id, EINVAL, NULL, 0u);
    }

    npud_graph_slot_t *slot = NULL;
    for (uint32_t i = 0; i < NPUD_MAX_CLIENT_GRAPHS; ++i) {
        if (!c->graphs[i].used) {
            slot = &c->graphs[i];
            break;
        }
    }
    if (!slot) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_COMPILE, req_id, ENOSPC, NULL, 0u);
    }

    const uint8_t *ir_ptr = payload + sizeof(req);
    const uint8_t *w_ptr = (req.weights_len > 0u) ? (ir_ptr + req.ir_len) : NULL;

    erhai_mil_compile_desc_t cdesc;
    memset(&cdesc, 0, sizeof(cdesc));
    cdesc.ir_data = ir_ptr;
    cdesc.ir_len = req.ir_len;
    cdesc.ir_format = req.ir_format;
    cdesc.weights_data = w_ptr;
    cdesc.weights_len = req.weights_len;
    cdesc.flags = req.flags;
    cdesc.gate = req.gate;

    erhai_mil_graph_t *graph = NULL;
    erhai_mil_compile_report_t report;
    int rc = erhai_mil_compile(&cdesc, &graph, &report);
    if (rc != 0) {
        pthread_mutex_lock(&d->dsp_lock);
        d->failed_requests++;
        pthread_mutex_unlock(&d->dsp_lock);
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_COMPILE, req_id, rc, NULL, 0u);
    }

    pthread_mutex_lock(&d->dsp_lock);
    memset(slot, 0, sizeof(*slot));
    slot->used = 1;
    slot->graph = graph;
    d->active_graphs++;
    uint32_t mapped_bufs = 0u;
    uint64_t mapped_bytes = 0u;

    if (req.weights_len > 0u) {
        rc = npud_dma_alloc_locked(d, &slot->weights, req.weights_len, SM8750_FASTRPC_MAP_READ);
        if (rc == 0) {
            memcpy(slot->weights.buf, w_ptr, req.weights_len);
            mapped_bufs++;
            mapped_bytes += req.weights_len;
        }
    }
    if (rc == 0) {
        uint32_t nt = erhai_mil_graph_num_tensors(graph);
        for (uint32_t tid = 0; tid < nt; ++tid) {
            if (erhai_mil_graph_is_io_tensor(graph, tid)) continue;
            size_t tbytes = erhai_mil_graph_tensor_bytes(graph, tid);
            rc = npud_dma_alloc_locked(d, &slot->inter[tid], tbytes,
                                       SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE);
            if (rc != 0) break;
            mapped_bufs++;
            mapped_bytes += tbytes;
        }
    }
    if (rc == 0) {
        if ((rc = npud_dma_alloc_locked(d, &slot->ml_params, 128u, SM8750_FASTRPC_MAP_READ)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &slot->ml_stats, sizeof(erhai_ml_stats_t),
                                        SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &slot->llm_cfg, sizeof(erhai_llm_gemv_cfg_t),
                                        SM8750_FASTRPC_MAP_READ)) == 0 &&
            (rc = npud_dma_alloc_locked(d, &slot->llm_stats, sizeof(erhai_llm_gemv_stats_t),
                                        SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
            mapped_bufs += 4u;
        }
    }

    erhai_npud_graph_compile_resp_t resp;
    memset(&resp, 0, sizeof(resp));
    if (rc == 0) {
        slot->graph_id = ++d->next_graph_id;
        slot->mapped_buffers = mapped_bufs;
        slot->mapped_bytes = mapped_bytes;
        resp.graph_id = slot->graph_id;
        resp.mapped_buffers = mapped_bufs;
        resp.mapped_bytes = mapped_bytes;
        resp.report = report;
    } else {
        npud_graph_slot_free_locked(d, slot);
        d->failed_requests++;
    }
    pthread_mutex_unlock(&d->dsp_lock);

    return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_COMPILE, req_id, rc,
                                rc == 0 ? &resp : NULL, rc == 0 ? (uint32_t)sizeof(resp) : 0u);
}

static int npud_handle_graph_unload(npud_client_t *c, uint32_t req_id,
                                    const uint8_t *payload, uint32_t payload_len) {
    npud_daemon_t *d = c->daemon;
    if (payload_len != sizeof(erhai_npud_graph_unload_req_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_UNLOAD, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_graph_unload_req_t req;
    memcpy(&req, payload, sizeof(req));
    npud_graph_slot_t *slot = npud_find_graph(c, req.graph_id);
    if (!slot) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_UNLOAD, req_id, ENOENT, NULL, 0u);
    }
    pthread_mutex_lock(&d->dsp_lock);
    npud_graph_slot_free_locked(d, slot);
    pthread_mutex_unlock(&d->dsp_lock);
    return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_UNLOAD, req_id, 0, NULL, 0u);
}

#ifdef __APPLE__
typedef struct {
    uint32_t     surf_id;
    IOSurfaceRef surf;
    int          locked;
    int          read_only;
    void        *base;
    size_t       alloc_sz;
    npud_dma_t   dma;
} npud_surf_bind_t;
#endif

static int npud_handle_graph_eval_iosurface(npud_client_t *c, uint32_t req_id,
                                            const uint8_t *payload, uint32_t payload_len) {
    npud_daemon_t *d = c->daemon;
    if (payload_len < sizeof(erhai_npud_graph_eval_req_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, EINVAL, NULL, 0u);
    }
    erhai_npud_graph_eval_req_t req;
    memcpy(&req, payload, sizeof(req));
    if (req.num_inputs == 0u || req.num_inputs > ERHAI_MIL_MAX_IO ||
        req.num_outputs == 0u || req.num_outputs > ERHAI_MIL_MAX_IO) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, EINVAL, NULL, 0u);
    }
    npud_graph_slot_t *slot = npud_find_graph(c, req.graph_id);
    if (!slot) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, ENOENT, NULL, 0u);
    }

    uint64_t inline_in_total = 0u;
    uint64_t inline_out_total = 0u;
    int any_surface = 0;
    for (uint32_t i = 0; i < req.num_inputs; ++i) {
        if (req.in_lens[i] == 0u) {
            return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, EINVAL, NULL, 0u);
        }
        if (req.in_surface_ids[i] != 0u) any_surface = 1;
        else inline_in_total += req.in_lens[i];
    }
    for (uint32_t i = 0; i < req.num_outputs; ++i) {
        if (req.out_lens[i] == 0u) {
            return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, EINVAL, NULL, 0u);
        }
        if (req.out_surface_ids[i] != 0u) any_surface = 1;
        else inline_out_total += req.out_lens[i];
    }
    if ((uint64_t)sizeof(req) + inline_in_total != payload_len ||
        inline_out_total > ERHAI_NPUD_MAX_PAYLOAD - sizeof(erhai_npud_graph_eval_resp_t)) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, EINVAL, NULL, 0u);
    }
#ifndef __APPLE__
    if (any_surface) {
        return erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, ENOTSUP, NULL, 0u);
    }
#else
    (void)any_surface;
#endif

    int rc = 0;
    uint32_t zc_count = 0u;
    npud_dma_t inline_in_dma[ERHAI_MIL_MAX_IO];
    npud_dma_t inline_out_dma[ERHAI_MIL_MAX_IO];
    memset(inline_in_dma, 0, sizeof(inline_in_dma));
    memset(inline_out_dma, 0, sizeof(inline_out_dma));

#ifdef __APPLE__
    npud_surf_bind_t binds[ERHAI_MIL_MAX_IO * 2u];
    uint32_t num_binds = 0u;
    memset(binds, 0, sizeof(binds));

    /* Look up and lock all unique non-zero IOSurfaceIDs (inputs + outputs). */
    for (uint32_t pass = 0; pass < 2u && rc == 0; ++pass) {
        uint32_t cnt = (pass == 0u) ? req.num_inputs : req.num_outputs;
        for (uint32_t i = 0; i < cnt && rc == 0; ++i) {
            uint32_t sid = (pass == 0u) ? req.in_surface_ids[i] : req.out_surface_ids[i];
            uint32_t req_len = (pass == 0u) ? req.in_lens[i] : req.out_lens[i];
            if (sid == 0u) continue;
            int existing = -1;
            for (uint32_t b = 0; b < num_binds; ++b) {
                if (binds[b].surf_id == sid) { existing = (int)b; break; }
            }
            if (existing >= 0) {
                if (pass == 1u) binds[existing].read_only = 0;
                if (binds[existing].alloc_sz < req_len) rc = EINVAL;
                continue;
            }
            IOSurfaceRef sf = IOSurfaceLookup(sid);
            if (!sf) { rc = ENOENT; break; }
            binds[num_binds].surf_id = sid;
            binds[num_binds].surf = sf;
            binds[num_binds].read_only = (pass == 0u) ? 1 : 0;
            binds[num_binds].alloc_sz = IOSurfaceGetAllocSize(sf);
            if (binds[num_binds].alloc_sz < req_len) { rc = EINVAL; num_binds++; break; }
            num_binds++;
        }
    }
    for (uint32_t b = 0; b < num_binds && rc == 0; ++b) {
        IOSurfaceLockOptions lopt = binds[b].read_only ? kIOSurfaceLockReadOnly : 0;
        if (IOSurfaceLock(binds[b].surf, lopt, NULL) != kIOReturnSuccess) {
            rc = EACCES;
            break;
        }
        binds[b].locked = 1;
        binds[b].base = IOSurfaceGetBaseAddress(binds[b].surf);
        if (!binds[b].base || (((uintptr_t)binds[b].base & 4095u) != 0u)) {
            rc = EINVAL;
            break;
        }
    }
#endif

    erhai_npud_graph_eval_resp_t resp;
    memset(&resp, 0, sizeof(resp));
    uint8_t *resp_buf = NULL;
    uint32_t resp_total = 0u;

    if (rc == 0) {
        pthread_mutex_lock(&d->dsp_lock);
        d->active_dsp_ops++;
        npud_ensure_awake_locked(d);

#ifdef __APPLE__
        /* Zero-copy map every locked IOSurface into CDSP SMMU. */
        for (uint32_t b = 0; b < num_binds && rc == 0; ++b) {
            uint32_t mflags = binds[b].read_only
                                  ? SM8750_FASTRPC_MAP_READ
                                  : (SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE);
            size_t map_len = (binds[b].alloc_sz + 4095u) & ~(size_t)4095u;
            struct Sm8750FastRpcMemMapOut mo;
            memset(&mo, 0, sizeof(mo));
            rc = d->mock ? 0 : cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)binds[b].base,
                                               map_len, mflags, &mo);
            if (rc == 0) {
                binds[b].dma.buf = binds[b].base;
                binds[b].dma.len = binds[b].alloc_sz;
                binds[b].dma.map_id = d->mock ? 1u : mo.mapId;
                binds[b].dma.mapped = 1;
                binds[b].dma.owned_mem = 0;
                d->active_mappings++;
                zc_count++;
            }
        }
#endif

        erhai_mil_eval_desc_t edesc;
        memset(&edesc, 0, sizeof(edesc));
        edesc.num_inputs = req.num_inputs;
        edesc.num_outputs = req.num_outputs;
        edesc.flags = req.flags;
        const uint8_t *in_cursor = payload + sizeof(req);

        for (uint32_t i = 0; i < req.num_inputs && rc == 0; ++i) {
            edesc.in_surface_ids[i] = req.in_surface_ids[i];
            if (req.in_surface_ids[i] != 0u) {
#ifdef __APPLE__
                for (uint32_t b = 0; b < num_binds; ++b) {
                    if (binds[b].surf_id == req.in_surface_ids[i]) {
                        edesc.inputs[i].host_ptr = binds[b].base;
                        edesc.inputs[i].len = req.in_lens[i];
                        edesc.inputs[i].backend_dma = &binds[b].dma;
                        break;
                    }
                }
#endif
            } else {
                rc = npud_dma_alloc_locked(d, &inline_in_dma[i], req.in_lens[i], SM8750_FASTRPC_MAP_READ);
                if (rc == 0) {
                    memcpy(inline_in_dma[i].buf, in_cursor, req.in_lens[i]);
                    in_cursor += req.in_lens[i];
                    edesc.inputs[i].host_ptr = inline_in_dma[i].buf;
                    edesc.inputs[i].len = req.in_lens[i];
                    edesc.inputs[i].backend_dma = &inline_in_dma[i];
                }
            }
        }
        for (uint32_t i = 0; i < req.num_outputs && rc == 0; ++i) {
            edesc.out_surface_ids[i] = req.out_surface_ids[i];
            if (req.out_surface_ids[i] != 0u) {
#ifdef __APPLE__
                for (uint32_t b = 0; b < num_binds; ++b) {
                    if (binds[b].surf_id == req.out_surface_ids[i]) {
                        edesc.outputs[i].host_ptr = binds[b].base;
                        edesc.outputs[i].len = req.out_lens[i];
                        edesc.outputs[i].backend_dma = &binds[b].dma;
                        break;
                    }
                }
#endif
            } else {
                rc = npud_dma_alloc_locked(d, &inline_out_dma[i], req.out_lens[i],
                                           SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE);
                if (rc == 0) {
                    edesc.outputs[i].host_ptr = inline_out_dma[i].buf;
                    edesc.outputs[i].len = req.out_lens[i];
                    edesc.outputs[i].backend_dma = &inline_out_dma[i];
                }
            }
        }

        erhai_mil_tensor_view_t inter_views[ERHAI_MIL_MAX_TENSORS];
        memset(inter_views, 0, sizeof(inter_views));
        uint32_t nt = erhai_mil_graph_num_tensors(slot->graph);
        for (uint32_t tid = 0; tid < nt; ++tid) {
            if (slot->inter[tid].mapped) {
                inter_views[tid].host_ptr = slot->inter[tid].buf;
                inter_views[tid].len = slot->inter[tid].len;
                inter_views[tid].backend_dma = &slot->inter[tid];
            }
        }
        edesc.intermediate_views = inter_views;
        edesc.num_intermediate_views = nt;

        if (rc == 0) {
            npud_graph_ctx_t gctx = { d, slot };
            erhai_mil_backend_t backend;
            backend.ctx = &gctx;
            backend.run_ml_op = npud_graph_run_ml_op;
            backend.run_llm_gemv = npud_graph_run_llm_gemv;
            backend.run_llm_lora_gemv = npud_graph_run_llm_lora_gemv;
            rc = erhai_mil_eval(slot->graph, &edesc, &backend, &resp.stats);
        }

        if (rc == 0) {
            resp.zero_copy_surfaces = zc_count;
            resp.inline_out_bytes = (uint32_t)inline_out_total;
            resp_total = (uint32_t)(sizeof(resp) + inline_out_total);
            resp_buf = (uint8_t *)malloc(resp_total);
            if (resp_buf) {
                memcpy(resp_buf, &resp, sizeof(resp));
                uint8_t *out_cursor = resp_buf + sizeof(resp);
                for (uint32_t i = 0; i < req.num_outputs; ++i) {
                    if (req.out_surface_ids[i] == 0u) {
                        memcpy(out_cursor, inline_out_dma[i].buf, req.out_lens[i]);
                        out_cursor += req.out_lens[i];
                    }
                }
            } else {
                rc = ENOMEM;
            }
        }

        for (uint32_t i = 0; i < ERHAI_MIL_MAX_IO; ++i) {
            npud_dma_free_locked(d, &inline_out_dma[i]);
            npud_dma_free_locked(d, &inline_in_dma[i]);
        }
#ifdef __APPLE__
        for (uint32_t b = 0; b < num_binds; ++b) {
            npud_dma_free_locked(d, &binds[b].dma);
        }
#endif
        if (rc != 0) d->failed_requests++;
        d->active_dsp_ops--;
        d->last_active_us = npud_now_us();
        pthread_mutex_unlock(&d->dsp_lock);
    }

#ifdef __APPLE__
    for (uint32_t b = 0; b < num_binds; ++b) {
        if (binds[b].locked) {
            IOSurfaceUnlock(binds[b].surf, binds[b].read_only ? kIOSurfaceLockReadOnly : 0, NULL);
        }
        if (binds[b].surf) CFRelease(binds[b].surf);
    }
#endif

    int wrc = erhai_npud_send_resp(c->fd, ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE, req_id, rc,
                                   rc == 0 ? resp_buf : NULL, rc == 0 ? resp_total : 0u);
    free(resp_buf);
    return wrc;
}

static void *npud_client_thread(void *arg) {
    npud_client_t *c = (npud_client_t *)arg;
    npud_daemon_t *d = c->daemon;
    int abrupt_disconnect = 0;

    for (;;) {
        erhai_npud_req_hdr_t hdr;
        if (erhai_npud_read_full(c->fd, &hdr, sizeof(hdr)) != 0) {
            break;
        }
        int vrc = erhai_npud_validate_req_hdr(&hdr);
        if (vrc != 0) {
            pthread_mutex_lock(&d->dsp_lock);
            d->failed_requests++;
            pthread_mutex_unlock(&d->dsp_lock);
            (void)erhai_npud_send_resp(c->fd, hdr.opcode, hdr.req_id, vrc, NULL, 0u);
            abrupt_disconnect = 1;
            break;
        }

        uint8_t *payload = NULL;
        if (hdr.payload_len > 0u) {
            payload = (uint8_t *)malloc(hdr.payload_len);
            if (!payload) {
                (void)erhai_npud_send_resp(c->fd, hdr.opcode, hdr.req_id, ENOMEM, NULL, 0u);
                abrupt_disconnect = 1;
                break;
            }
            if (erhai_npud_read_full(c->fd, payload, hdr.payload_len) != 0) {
                free(payload);
                abrupt_disconnect = 1;
                break;
            }
        }

        pthread_mutex_lock(&d->dsp_lock);
        d->total_requests++;
        pthread_mutex_unlock(&d->dsp_lock);

        int wrc = 0;
        switch (hdr.opcode) {
        case ERHAI_NPUD_OP_PING: {
            erhai_npud_ping_resp_t pr;
            memset(&pr, 0, sizeof(pr));
            pr.abi_version = ERHAI_NPUD_PROTO_VERSION;
            pr.mock_mode = (uint32_t)d->mock;
            pr.userpd_boot_us = d->userpd_boot_us;
            pr.uptime_ms = (npud_now_us() - d->start_us) / 1000ull;
            wrc = erhai_npud_send_resp(c->fd, hdr.opcode, hdr.req_id, 0, &pr, (uint32_t)sizeof(pr));
            break;
        }
        case ERHAI_NPUD_OP_STATUS: {
            erhai_npud_status_t st;
            memset(&st, 0, sizeof(st));
            pthread_mutex_lock(&d->dsp_lock);
            st.abi_version = ERHAI_NPUD_PROTO_VERSION;
            st.mock_mode = (uint32_t)d->mock;
            st.cdsp_online = (uint32_t)d->cdsp_online;
            st.userpd_client_id = d->userpd_client_id;
            st.compute_cb = d->compute_cb;
            st.llm_loaded = (uint32_t)d->llm_loaded;
            st.ml_loaded = (uint32_t)d->ml_loaded;
            st.boost_active = (uint32_t)d->boost_active;
            st.perf_level = d->perf_level;
            st.active_mappings = d->active_mappings;
            st.active_graphs = d->active_graphs;
            st.vtcm_bytes = d->vtcm_bytes;
            st.userpd_boot_us = d->userpd_boot_us;
            st.uptime_ms = (npud_now_us() - d->start_us) / 1000ull;
            st.total_requests = d->total_requests;
            st.failed_requests = d->failed_requests;
            st.client_disconnects = d->client_disconnects;
            st.idle_downclock_count = d->idle_downclock_count;
            st.est_mhz = d->est_mhz;
            pthread_mutex_unlock(&d->dsp_lock);
            pthread_mutex_lock(&d->clients_lock);
            st.active_clients = d->active_clients;
            pthread_mutex_unlock(&d->clients_lock);
            wrc = erhai_npud_send_resp(c->fd, hdr.opcode, hdr.req_id, 0, &st, (uint32_t)sizeof(st));
            break;
        }
        case ERHAI_NPUD_OP_VISION_OP:
            wrc = npud_handle_vision(d, c->fd, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_LLM_GEMV:
            wrc = npud_handle_llm_gemv(d, c->fd, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_LLM_LOAD_MODEL:
            wrc = npud_handle_llm_load_model(c, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_LLM_UNLOAD_MODEL:
            wrc = npud_handle_llm_unload_model(c, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_LLM_PREFILL_DECODE:
            wrc = npud_handle_llm_step(c, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_IOSURFACE_OP:
            wrc = npud_handle_iosurface(d, c->fd, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_GRAPH_COMPILE:
            wrc = npud_handle_graph_compile(c, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_GRAPH_EVAL_IOSURFACE:
            wrc = npud_handle_graph_eval_iosurface(c, hdr.req_id, payload, hdr.payload_len);
            break;
        case ERHAI_NPUD_OP_GRAPH_UNLOAD:
            wrc = npud_handle_graph_unload(c, hdr.req_id, payload, hdr.payload_len);
            break;
        default:
            pthread_mutex_lock(&d->dsp_lock);
            d->failed_requests++;
            pthread_mutex_unlock(&d->dsp_lock);
            wrc = erhai_npud_send_resp(c->fd, hdr.opcode, hdr.req_id, ENOTSUP, NULL, 0u);
            break;
        }

        free(payload);
        if (wrc != 0) {
            abrupt_disconnect = 1;
            break;
        }
    }

    /* Reclaim any DMA mappings/models/graphs still held by this client (e.g. kill -9). */
    int leaked_models = 0;
    int leaked_graphs = 0;
    pthread_mutex_lock(&d->dsp_lock);
    for (uint32_t i = 0; i < NPUD_MAX_CLIENT_MODELS; ++i) {
        if (c->models[i].used) {
            npud_model_slot_free_locked(d, &c->models[i]);
            leaked_models++;
        }
    }
    for (uint32_t i = 0; i < NPUD_MAX_CLIENT_GRAPHS; ++i) {
        if (c->graphs[i].used) {
            npud_graph_slot_free_locked(d, &c->graphs[i]);
            leaked_graphs++;
        }
    }
    if (abrupt_disconnect || leaked_models > 0 || leaked_graphs > 0) {
        d->client_disconnects++;
    }
    pthread_mutex_unlock(&d->dsp_lock);

    if (d->verbose && leaked_models > 0) {
        fprintf(stderr, "[erhai-npud] client disconnected: reclaimed %d mapped model(s)\n", leaked_models);
    }

    pthread_mutex_lock(&d->clients_lock);
    if (c->fd >= 0) {
        close(c->fd);
        c->fd = -1;
    }
    if (d->active_clients > 0u) d->active_clients--;
    c->used = 0;
    pthread_mutex_unlock(&d->clients_lock);
    return NULL;
}

#ifdef __APPLE__
static npud_graph_slot_t *npud_ane_find_graph(npud_daemon_t *d, uint32_t graph_id) {
    if (graph_id == 0u) return NULL;
    for (uint32_t i = 0; i < 64u; ++i) {
        if (d->ane_graphs[i].used && d->ane_graphs[i].graph_id == graph_id) {
            return &d->ane_graphs[i];
        }
    }
    return NULL;
}

static void npud_ane_handle_compile(npud_daemon_t *d, const ErhaiAneBrokerJobOut *job,
                                    ErhaiAneBrokerCompleteIn *comp) {
    const ErhaiAneCompileIn *cin = &job->payload.compile;
    IOSurfaceRef ir_sf = NULL, w_sf = NULL;
    int ir_locked = 0, w_locked = 0;
    const void *ir_ptr = NULL;
    const void *w_ptr = NULL;
    int rc = 0;

    if (cin->ir_surface_id != 0u) {
        ir_sf = IOSurfaceLookup(cin->ir_surface_id);
        if (!ir_sf || IOSurfaceGetAllocSize(ir_sf) < cin->ir_len) {
            rc = ENOENT;
        } else if (IOSurfaceLock(ir_sf, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
            rc = EACCES;
        } else {
            ir_locked = 1;
            ir_ptr = IOSurfaceGetBaseAddress(ir_sf);
        }
    } else if (cin->ir_len <= ERHAI_ANE_MAX_INLINE_IR) {
        ir_ptr = cin->inline_ir;
    } else {
        rc = EINVAL;
    }

    if (rc == 0 && cin->weights_len > 0u) {
        w_sf = IOSurfaceLookup(cin->weights_surface_id);
        if (!w_sf || IOSurfaceGetAllocSize(w_sf) < cin->weights_len) {
            rc = ENOENT;
        } else if (IOSurfaceLock(w_sf, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
            rc = EACCES;
        } else {
            w_locked = 1;
            w_ptr = IOSurfaceGetBaseAddress(w_sf);
        }
    }

    erhai_mil_graph_t *graph = NULL;
    erhai_mil_compile_report_t report;
    memset(&report, 0, sizeof(report));
    if (rc == 0) {
        erhai_mil_compile_desc_t cdesc;
        memset(&cdesc, 0, sizeof(cdesc));
        cdesc.ir_data = ir_ptr;
        cdesc.ir_len = cin->ir_len;
        cdesc.ir_format = cin->ir_format;
        cdesc.weights_data = w_ptr;
        cdesc.weights_len = cin->weights_len;
        cdesc.flags = cin->flags;
        cdesc.gate.enable_gate = cin->enable_gate;
        cdesc.gate.verify_first_run = cin->verify_first_run;
        cdesc.gate.min_cosine = (cin->min_cosine_x1e6 > 0u) ? ((float)cin->min_cosine_x1e6 / 1e6f) : 0.999f;
        cdesc.gate.max_abs_err = (cin->max_abs_err_x1e6 > 0u) ? ((float)cin->max_abs_err_x1e6 / 1e6f) : 1e-2f;
        cdesc.gate.max_int_err = cin->max_int_err;
        rc = erhai_mil_compile(&cdesc, &graph, &report);
    }

    if (rc == 0) {
        pthread_mutex_lock(&d->dsp_lock);
        npud_graph_slot_t *slot = NULL;
        for (uint32_t i = 0; i < 64u; ++i) {
            if (!d->ane_graphs[i].used) { slot = &d->ane_graphs[i]; break; }
        }
        if (!slot) {
            erhai_mil_destroy(graph);
            rc = ENOSPC;
        } else {
            memset(slot, 0, sizeof(*slot));
            slot->used = 1;
            slot->graph = graph;
            d->active_graphs++;
            uint32_t mapped_bufs = 0u;
            uint64_t mapped_bytes = 0u;
            if (cin->weights_len > 0u && w_ptr) {
                rc = npud_dma_alloc_locked(d, &slot->weights, cin->weights_len, SM8750_FASTRPC_MAP_READ);
                if (rc == 0) {
                    memcpy(slot->weights.buf, w_ptr, cin->weights_len);
                    mapped_bufs++;
                    mapped_bytes += cin->weights_len;
                }
            }
            if (rc == 0) {
                uint32_t nt = erhai_mil_graph_num_tensors(graph);
                for (uint32_t tid = 0; tid < nt; ++tid) {
                    if (erhai_mil_graph_is_io_tensor(graph, tid)) continue;
                    size_t tbytes = erhai_mil_graph_tensor_bytes(graph, tid);
                    rc = npud_dma_alloc_locked(d, &slot->inter[tid], tbytes,
                                               SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE);
                    if (rc != 0) break;
                    mapped_bufs++;
                    mapped_bytes += tbytes;
                }
            }
            if (rc == 0) {
                if ((rc = npud_dma_alloc_locked(d, &slot->ml_params, 128u, SM8750_FASTRPC_MAP_READ)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &slot->ml_stats, sizeof(erhai_ml_stats_t),
                                                SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &slot->llm_cfg, sizeof(erhai_llm_gemv_cfg_t),
                                                SM8750_FASTRPC_MAP_READ)) == 0 &&
                    (rc = npud_dma_alloc_locked(d, &slot->llm_stats, sizeof(erhai_llm_gemv_stats_t),
                                                SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE)) == 0) {
                    mapped_bufs += 4u;
                }
            }
            if (rc == 0) {
                slot->graph_id = ++d->next_graph_id;
                slot->mapped_buffers = mapped_bufs;
                slot->mapped_bytes = mapped_bytes;
                comp->broker_graph_id = slot->graph_id;
                comp->result.compile.num_tensors = report.num_tensors;
                comp->result.compile.num_nodes = report.num_nodes;
                comp->result.compile.cdsp_ml_nodes = report.cdsp_ml_nodes;
                comp->result.compile.cdsp_llm_nodes = report.cdsp_llm_nodes;
                comp->result.compile.cpu_nodes = report.cpu_nodes;
                comp->result.compile.unsupported_nodes = report.unsupported_nodes;
                comp->result.compile.num_inputs = report.num_inputs;
                comp->result.compile.num_outputs = report.num_outputs;
                for (uint32_t i = 0; i < ERHAI_ANE_MAX_IO; ++i) {
                    comp->result.compile.in_bytes[i] = report.in_bytes[i];
                    comp->result.compile.out_bytes[i] = report.out_bytes[i];
                }
            } else {
                npud_graph_slot_free_locked(d, slot);
            }
        }
        pthread_mutex_unlock(&d->dsp_lock);
    }

    if (w_locked) IOSurfaceUnlock(w_sf, kIOSurfaceLockReadOnly, NULL);
    if (w_sf) CFRelease(w_sf);
    if (ir_locked) IOSurfaceUnlock(ir_sf, kIOSurfaceLockReadOnly, NULL);
    if (ir_sf) CFRelease(ir_sf);
    comp->status = rc;
}

static void npud_ane_handle_eval(npud_daemon_t *d, const ErhaiAneBrokerJobOut *job,
                                 ErhaiAneBrokerCompleteIn *comp) {
    const ErhaiAneEvalIn *ein = &job->payload.eval;
    npud_surf_bind_t binds[ERHAI_MIL_MAX_IO * 2u];
    uint32_t num_binds = 0u;
    memset(binds, 0, sizeof(binds));
    int rc = 0;

    for (uint32_t pass = 0; pass < 2u && rc == 0; ++pass) {
        uint32_t cnt = (pass == 0u) ? ein->num_inputs : ein->num_outputs;
        for (uint32_t i = 0; i < cnt && rc == 0; ++i) {
            uint32_t sid = (pass == 0u) ? ein->in_surface_ids[i] : ein->out_surface_ids[i];
            uint32_t req_len = (pass == 0u) ? ein->in_lens[i] : ein->out_lens[i];
            int existing = -1;
            for (uint32_t b = 0; b < num_binds; ++b) {
                if (binds[b].surf_id == sid) { existing = (int)b; break; }
            }
            if (existing >= 0) {
                if (pass == 1u) binds[existing].read_only = 0;
                if (binds[existing].alloc_sz < req_len) rc = EINVAL;
                continue;
            }
            IOSurfaceRef sf = IOSurfaceLookup(sid);
            if (!sf) { rc = ENOENT; break; }
            binds[num_binds].surf_id = sid;
            binds[num_binds].surf = sf;
            binds[num_binds].read_only = (pass == 0u) ? 1 : 0;
            binds[num_binds].alloc_sz = IOSurfaceGetAllocSize(sf);
            if (binds[num_binds].alloc_sz < req_len) { rc = EINVAL; num_binds++; break; }
            num_binds++;
        }
    }
    for (uint32_t b = 0; b < num_binds && rc == 0; ++b) {
        IOSurfaceLockOptions lopt = binds[b].read_only ? kIOSurfaceLockReadOnly : 0;
        if (IOSurfaceLock(binds[b].surf, lopt, NULL) != kIOReturnSuccess) { rc = EACCES; break; }
        binds[b].locked = 1;
        binds[b].base = IOSurfaceGetBaseAddress(binds[b].surf);
        if (!binds[b].base || (((uintptr_t)binds[b].base & 4095u) != 0u)) { rc = EINVAL; break; }
    }

    if (rc == 0) {
        pthread_mutex_lock(&d->dsp_lock);
        npud_graph_slot_t *slot = npud_ane_find_graph(d, job->broker_graph_id);
        if (!slot) {
            rc = ENOENT;
        } else {
            d->active_dsp_ops++;
            npud_ensure_awake_locked(d);
            uint32_t zc_count = 0u;
            for (uint32_t b = 0; b < num_binds && rc == 0; ++b) {
                uint32_t mflags = binds[b].read_only
                                      ? SM8750_FASTRPC_MAP_READ
                                      : (SM8750_FASTRPC_MAP_READ | SM8750_FASTRPC_MAP_WRITE);
                size_t map_len = (binds[b].alloc_sz + 4095u) & ~(size_t)4095u;
                struct Sm8750FastRpcMemMapOut mo;
                memset(&mo, 0, sizeof(mo));
                rc = d->mock ? 0 : cdsprpc_mem_map(&d->sess, (uint64_t)(uintptr_t)binds[b].base,
                                                   map_len, mflags, &mo);
                if (rc == 0) {
                    binds[b].dma.buf = binds[b].base;
                    binds[b].dma.len = binds[b].alloc_sz;
                    binds[b].dma.map_id = d->mock ? 1u : mo.mapId;
                    binds[b].dma.mapped = 1;
                    binds[b].dma.owned_mem = 0;
                    d->active_mappings++;
                    zc_count++;
                }
            }
            if (rc == 0) {
                erhai_mil_eval_desc_t edesc;
                memset(&edesc, 0, sizeof(edesc));
                edesc.num_inputs = ein->num_inputs;
                edesc.num_outputs = ein->num_outputs;
                edesc.flags = ein->flags;
                for (uint32_t i = 0; i < ein->num_inputs; ++i) {
                    edesc.in_surface_ids[i] = ein->in_surface_ids[i];
                    for (uint32_t b = 0; b < num_binds; ++b) {
                        if (binds[b].surf_id == ein->in_surface_ids[i]) {
                            edesc.inputs[i].host_ptr = binds[b].base;
                            edesc.inputs[i].len = ein->in_lens[i];
                            edesc.inputs[i].backend_dma = &binds[b].dma;
                            break;
                        }
                    }
                }
                for (uint32_t i = 0; i < ein->num_outputs; ++i) {
                    edesc.out_surface_ids[i] = ein->out_surface_ids[i];
                    for (uint32_t b = 0; b < num_binds; ++b) {
                        if (binds[b].surf_id == ein->out_surface_ids[i]) {
                            edesc.outputs[i].host_ptr = binds[b].base;
                            edesc.outputs[i].len = ein->out_lens[i];
                            edesc.outputs[i].backend_dma = &binds[b].dma;
                            break;
                        }
                    }
                }
                erhai_mil_tensor_view_t inter_views[ERHAI_MIL_MAX_TENSORS];
                memset(inter_views, 0, sizeof(inter_views));
                uint32_t nt = erhai_mil_graph_num_tensors(slot->graph);
                for (uint32_t tid = 0; tid < nt; ++tid) {
                    if (slot->inter[tid].mapped) {
                        inter_views[tid].host_ptr = slot->inter[tid].buf;
                        inter_views[tid].len = slot->inter[tid].len;
                        inter_views[tid].backend_dma = &slot->inter[tid];
                    }
                }
                edesc.intermediate_views = inter_views;
                edesc.num_intermediate_views = nt;

                erhai_mil_eval_stats_t estats;
                memset(&estats, 0, sizeof(estats));
                npud_graph_ctx_t gctx = { d, slot };
                erhai_mil_backend_t backend;
                backend.ctx = &gctx;
                backend.run_ml_op = npud_graph_run_ml_op;
                backend.run_llm_gemv = npud_graph_run_llm_gemv;
                backend.run_llm_lora_gemv = npud_graph_run_llm_lora_gemv;
                rc = erhai_mil_eval(slot->graph, &edesc, &backend, &estats);
                if (rc == 0) {
                    comp->result.eval.cdsp_nodes_run = estats.cdsp_nodes_run;
                    comp->result.eval.cpu_nodes_run = estats.cpu_nodes_run;
                    comp->result.eval.gate_fallbacks = estats.gate_fallbacks;
                    comp->result.eval.unsupported_fallbacks = estats.unsupported_fallbacks;
                    comp->result.eval.backend_fallbacks = estats.backend_fallbacks;
                    comp->result.eval.last_fallback_reason = estats.last_fallback_reason;
                    comp->result.eval.zero_copy_surfaces = zc_count;
                    comp->result.eval.wall_us = estats.wall_us;
                    comp->result.eval.dsp_us = estats.dsp_us;
                    float wc = estats.worst_cos;
                    if (wc < 0.0f) wc = 0.0f;
                    if (wc > 1.0f) wc = 1.0f;
                    comp->result.eval.worst_cos_x1e6 = (uint32_t)(wc * 1e6f + 0.5f);
                    float me = estats.max_abs_err;
                    if (me < 0.0f) me = 0.0f;
                    if (me > 1000.0f) me = 1000.0f;
                    comp->result.eval.max_abs_err_x1e6 = (uint32_t)(me * 1e6f + 0.5f);
                }
            }
            for (uint32_t b = 0; b < num_binds; ++b) {
                npud_dma_free_locked(d, &binds[b].dma);
            }
            d->active_dsp_ops--;
            d->last_active_us = npud_now_us();
        }
        pthread_mutex_unlock(&d->dsp_lock);
    }

    for (uint32_t b = 0; b < num_binds; ++b) {
        if (binds[b].locked) {
            IOSurfaceUnlock(binds[b].surf, binds[b].read_only ? kIOSurfaceLockReadOnly : 0, NULL);
        }
        if (binds[b].surf) CFRelease(binds[b].surf);
    }
    comp->status = rc;
}

static void *npud_ane_broker_thread(void *arg) {
    npud_daemon_t *d = (npud_daemon_t *)arg;
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault,
                                                   IOServiceMatching(ERHAI_ANE_SERVICE_VIRTIO));
    if (!svc) {
        fprintf(stderr, "[erhai-npud] --ane-bridge: %s service not found\n", ERHAI_ANE_SERVICE_VIRTIO);
        return NULL;
    }
    io_connect_t conn = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), ErhaiAneClientTypeBroker, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) {
        fprintf(stderr, "[erhai-npud] --ane-bridge: IOServiceOpen(broker) failed kr=0x%x\n", kr);
        return NULL;
    }
    printf("[erhai-npud] --ane-bridge: connected to %s as privileged broker\n", ERHAI_ANE_SERVICE_VIRTIO);
    fflush(stdout);

    while (!g_stop) {
        ErhaiAneBrokerDequeueIn deq_in;
        deq_in.timeout_ms = 500u;
        deq_in.reserved = 0u;
        ErhaiAneBrokerJobOut job;
        memset(&job, 0, sizeof(job));
        size_t out_sz = sizeof(job);
        kr = IOConnectCallStructMethod(conn, ErhaiAneSelBrokerDequeue,
                                       &deq_in, sizeof(deq_in), &job, &out_sz);
        if (kr == kIOReturnTimeout || kr == kIOReturnAborted) continue;
        if (kr != KERN_SUCCESS) {
            fprintf(stderr, "[erhai-npud] --ane-bridge: dequeue failed kr=0x%x\n", kr);
            break;
        }

        ErhaiAneBrokerCompleteIn comp;
        memset(&comp, 0, sizeof(comp));
        comp.job_id = job.job_id;

        if (job.op == ErhaiAneOpCompile) {
            npud_ane_handle_compile(d, &job, &comp);
        } else if (job.op == ErhaiAneOpEvaluate) {
            npud_ane_handle_eval(d, &job, &comp);
        } else if (job.op == ErhaiAneOpUnload) {
            pthread_mutex_lock(&d->dsp_lock);
            npud_graph_slot_t *slot = npud_ane_find_graph(d, job.broker_graph_id);
            if (slot) npud_graph_slot_free_locked(d, slot);
            pthread_mutex_unlock(&d->dsp_lock);
            comp.status = 0;
        } else {
            comp.status = ENOTSUP;
        }

        pthread_mutex_lock(&d->dsp_lock);
        d->total_requests++;
        if (comp.status == 0) d->ane_jobs_completed++;
        else { d->ane_jobs_failed++; d->failed_requests++; }
        pthread_mutex_unlock(&d->dsp_lock);

        size_t zero = 0;
        (void)IOConnectCallStructMethod(conn, ErhaiAneSelBrokerComplete,
                                        &comp, sizeof(comp), NULL, &zero);
    }

    IOServiceClose(conn);
    pthread_mutex_lock(&d->dsp_lock);
    for (uint32_t i = 0; i < 64u; ++i) {
        if (d->ane_graphs[i].used) npud_graph_slot_free_locked(d, &d->ane_graphs[i]);
    }
    pthread_mutex_unlock(&d->dsp_lock);
    printf("[erhai-npud] --ane-bridge: broker stopped (completed=%llu failed=%llu)\n",
           (unsigned long long)d->ane_jobs_completed, (unsigned long long)d->ane_jobs_failed);
    fflush(stdout);
    return NULL;
}
#endif

static void npud_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [--socket <path>] [--dir <skel_dir>] [--shell <shell_path>]\n"
            "          [--idle-ms <ms>] [--ane-bridge] [--mock] [--verbose]\n",
            prog);
}

int main(int argc, char **argv) {
    npud_daemon_t d;
    memset(&d, 0, sizeof(d));
    snprintf(d.sock_path, sizeof(d.sock_path), "%s", ERHAI_NPUD_DEFAULT_SOCK);
    snprintf(d.skel_dir, sizeof(d.skel_dir), "/var/tmp/npu-n4-2");
    d.idle_ms = 3000u; /* 3 s idle downclock threshold */

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) {
            snprintf(d.sock_path, sizeof(d.sock_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) {
            snprintf(d.skel_dir, sizeof(d.skel_dir), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--shell") == 0 && i + 1 < argc) {
            snprintf(d.shell_path, sizeof(d.shell_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--idle-ms") == 0 && i + 1 < argc) {
            d.idle_ms = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--ane-bridge") == 0) {
            d.ane_bridge = 1;
        } else if (strcmp(argv[i], "--mock") == 0) {
            d.mock = 1;
        } else if (strcmp(argv[i], "--verbose") == 0 || strcmp(argv[i], "-v") == 0) {
            d.verbose = 1;
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            npud_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            npud_usage(argv[0]);
            return 2;
        }
    }

    if (d.shell_path[0] == '\0') {
        snprintf(d.shell_path, sizeof(d.shell_path), "%s/fastrpc_shell_unsigned_3", d.skel_dir);
    }

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = npud_on_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    pthread_mutex_init(&d.dsp_lock, NULL);
    pthread_mutex_init(&d.clients_lock, NULL);
    pthread_mutex_init(&d.idle_lock, NULL);
    pthread_cond_init(&d.idle_cond, NULL);
    for (uint32_t i = 0; i < NPUD_MAX_CLIENTS; ++i) d.clients[i].fd = -1;

    int rc = npud_open_userpd(&d);
    if (rc != 0) {
        fprintf(stderr, "[erhai-npud] startup failed rc=%d\n", rc);
        return 1;
    }

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    if (strlen(d.sock_path) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "[erhai-npud] socket path too long: %s\n", d.sock_path);
        npud_close_userpd(&d);
        return 1;
    }

    unlink(d.sock_path);
    int listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        perror("socket");
        npud_close_userpd(&d);
        return 1;
    }
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, d.sock_path, strlen(d.sock_path) + 1u);
    if (bind(listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(listen_fd);
        npud_close_userpd(&d);
        return 1;
    }
    chmod(d.sock_path, 0666);
    if (listen(listen_fd, 32) != 0) {
        perror("listen");
        close(listen_fd);
        unlink(d.sock_path);
        npud_close_userpd(&d);
        return 1;
    }

    if (pthread_create(&d.idle_thr, NULL, npud_idle_thread, &d) == 0) {
        d.idle_thr_started = 1;
    }
#ifdef __APPLE__
    if (d.ane_bridge) {
        if (pthread_create(&d.ane_thr, NULL, npud_ane_broker_thread, &d) == 0) {
            d.ane_thr_started = 1;
        }
    }
#endif

    printf("[erhai-npud] listening on %s (mock=%d idle_ms=%u ane_bridge=%d)\n",
           d.sock_path, d.mock, d.idle_ms, d.ane_bridge);
    fflush(stdout);

    while (!g_stop) {
        struct pollfd pfd;
        pfd.fd = listen_fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, (int)NPUD_ACCEPT_POLL_MS);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = accept(listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            continue;
        }

        pthread_mutex_lock(&d.clients_lock);
        npud_client_t *slot = NULL;
        for (uint32_t i = 0; i < NPUD_MAX_CLIENTS; ++i) {
            if (!d.clients[i].used) {
                slot = &d.clients[i];
                slot->used = 1;
                slot->fd = cfd;
                slot->daemon = &d;
                memset(slot->models, 0, sizeof(slot->models));
                memset(slot->graphs, 0, sizeof(slot->graphs));
                d.active_clients++;
                break;
            }
        }
        pthread_mutex_unlock(&d.clients_lock);

        if (!slot) {
            close(cfd);
            continue;
        }

        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&slot->thr, &attr, npud_client_thread, slot) != 0) {
            pthread_mutex_lock(&d.clients_lock);
            close(cfd);
            slot->fd = -1;
            slot->used = 0;
            if (d.active_clients > 0u) d.active_clients--;
            pthread_mutex_unlock(&d.clients_lock);
        }
        pthread_attr_destroy(&attr);
    }

    close(listen_fd);
    unlink(d.sock_path);

    /* Wake idle thread and wait for it to exit. */
    pthread_mutex_lock(&d.idle_lock);
    d.idle_stop = 1;
    pthread_cond_signal(&d.idle_cond);
    pthread_mutex_unlock(&d.idle_lock);
    if (d.idle_thr_started) {
        pthread_join(d.idle_thr, NULL);
    }
    if (d.ane_thr_started) {
        pthread_join(d.ane_thr, NULL);
    }

    /* Shut down any remaining client sockets and wait for client threads to drain. */
    pthread_mutex_lock(&d.clients_lock);
    for (uint32_t i = 0; i < NPUD_MAX_CLIENTS; ++i) {
        if (d.clients[i].used && d.clients[i].fd >= 0) {
            shutdown(d.clients[i].fd, SHUT_RDWR);
        }
    }
    pthread_mutex_unlock(&d.clients_lock);

    /* Bounded 2 s drain wait for detached client threads to clean up and exit. */
    for (int wait_iter = 0; wait_iter < 200; ++wait_iter) {
        pthread_mutex_lock(&d.clients_lock);
        uint32_t rem = d.active_clients;
        pthread_mutex_unlock(&d.clients_lock);
        if (rem == 0u) break;
        struct timespec ts = { 0, 10000000L }; /* 10 ms poll step */
        nanosleep(&ts, NULL);
    }

    npud_close_userpd(&d);
    pthread_cond_destroy(&d.idle_cond);
    pthread_mutex_destroy(&d.idle_lock);
    pthread_mutex_destroy(&d.clients_lock);
    pthread_mutex_destroy(&d.dsp_lock);

    printf("[erhai-npud] graceful shutdown complete (remaining_mappings=%u total_reqs=%llu)\n",
           d.active_mappings, (unsigned long long)d.total_requests);
    fflush(stdout);
    return 0;
}
