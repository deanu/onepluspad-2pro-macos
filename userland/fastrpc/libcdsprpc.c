/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "cdsprpc.h"
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>

#ifdef __APPLE__
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

static int iokit_ior_to_errno(kern_return_t kr)
{
    switch (kr) {
    case KERN_SUCCESS:           return 0;
    case kIOReturnBadArgument:   return EINVAL;
    case kIOReturnNoMemory:      return ENOMEM;
    case kIOReturnNoResources:   return ENOSPC;
    case kIOReturnNotFound:      return ENOENT;
    case kIOReturnBusy:          return EBUSY;
    case kIOReturnTimeout:       return ETIMEDOUT;
    case kIOReturnNotPrivileged: return EPERM;
    case kIOReturnNotReady:      return EAGAIN;
    default:                     return EIO;
    }
}

static int iokit_call_struct(void *ctx, uint32_t selector,
                             const void *in_buf, size_t in_len,
                             void *out_buf, size_t *out_len)
{
    io_connect_t conn = (io_connect_t)(uintptr_t)ctx;
    size_t sz = out_len ? *out_len : 0u;
    kern_return_t kr = IOConnectCallStructMethod(conn, selector, in_buf, in_len,
                                                 out_buf, out_len ? &sz : NULL);
    if (out_len) *out_len = sz;
    return iokit_ior_to_errno(kr);
}

static void iokit_close_conn(void *ctx)
{
    io_connect_t conn = (io_connect_t)(uintptr_t)ctx;
    if (conn) IOServiceClose(conn);
}

int cdsprpc_open_iokit(cdsprpc_session_t *sess)
{
    if (!sess) return EINVAL;
    CFMutableDictionaryRef match = IOServiceMatching(SM8750_FASTRPC_SERVICE_NAME);
    if (!match) return ENOMEM;
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, match);
    if (!svc) return ENODEV;
    io_connect_t conn = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0u, &conn);
    IOObjectRelease(svc);
    if (kr != KERN_SUCCESS || !conn) return EIO;
    cdsprpc_transport_t tr = { (void *)(uintptr_t)conn, iokit_call_struct, iokit_close_conn };
    int rc = cdsprpc_open_with_transport(sess, &tr);
    if (rc != 0) IOServiceClose(conn);
    return rc;
}
#endif

int cdsprpc_open_with_transport(cdsprpc_session_t *sess, const cdsprpc_transport_t *transport)
{
    if (!sess || !transport || !transport->call) return EINVAL;
    memset(sess, 0, sizeof(*sess));
    sess->transport = *transport;
    sess->open = 1;
    struct Sm8750FastRpcDspInfo info;
    int rc = cdsprpc_get_dsp_info(sess, &info);
    if (rc != 0 || info.abiVersion != SM8750_FASTRPC_ABI_VERSION) {
        sess->open = 0;
        return rc != 0 ? rc : EPROTO;
    }
    sess->compute_cb = info.computeCb;
    return 0;
}

void cdsprpc_close(cdsprpc_session_t *sess)
{
    if (!sess || !sess->open) return;
    if (sess->transport.close) sess->transport.close(sess->transport.ctx);
    memset(sess, 0, sizeof(*sess));
}

int cdsprpc_get_dsp_info(cdsprpc_session_t *sess, struct Sm8750FastRpcDspInfo *out)
{
    if (!sess || !sess->open || !out) return EINVAL;
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodGetDspInfo,
                                  NULL, 0u, out, &out_len);
    if (rc != 0) return rc;
    return (out_len == sizeof(*out)) ? 0 : EPROTO;
}

int cdsprpc_init_attach(cdsprpc_session_t *sess, uint32_t domain, uint32_t compute_cb,
                        struct Sm8750FastRpcInitAttachOut *out)
{
    if (!sess || !sess->open || !out || domain > 15u) return EINVAL;
    struct Sm8750FastRpcInitAttachIn in = { domain, compute_cb, 0u, 0u };
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodInitAttach,
                                  &in, sizeof(in), out, &out_len);
    if (rc != 0) return rc;
    if (out_len != sizeof(*out)) return EPROTO;
    sess->client_id = out->clientId;
    sess->compute_cb = out->computeCb;
    return 0;
}

int cdsprpc_init_create_unsigned(cdsprpc_session_t *sess, uint32_t domain, uint32_t compute_cb,
                                 uint32_t shell_map_id, uint32_t shell_bytes, uint32_t init_mem_bytes,
                                 struct Sm8750FastRpcInitCreateUnsignedOut *out)
{
    if (!sess || !sess->open || !out || domain > 15u || !shell_map_id || !shell_bytes) return EINVAL;
    struct Sm8750FastRpcInitCreateUnsignedIn in = {
        domain, compute_cb, shell_map_id, shell_bytes, init_mem_bytes,
        SM8750_FASTRPC_ATTR_UNSIGNED_MODULE
    };
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodInitCreateUnsigned,
                                  &in, sizeof(in), out, &out_len);
    if (rc != 0) return rc;
    if (out_len != sizeof(*out)) return EPROTO;
    sess->client_id = out->clientId;
    sess->compute_cb = out->computeCb;
    return 0;
}

int cdsprpc_mem_map(cdsprpc_session_t *sess, uint64_t user_va, uint64_t length, uint32_t flags,
                    struct Sm8750FastRpcMemMapOut *out)
{
    if (!sess || !sess->open || !out || !user_va || !length ||
        !flags || (flags & ~SM8750_FASTRPC_MAP_VALID_MASK) != 0u) return EINVAL;
    struct Sm8750FastRpcMemMapIn in = { user_va, length, flags, 0u };
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodMemMap,
                                  &in, sizeof(in), out, &out_len);
    if (rc != 0) return rc;
    return (out_len == sizeof(*out)) ? 0 : EPROTO;
}

int cdsprpc_mem_unmap(cdsprpc_session_t *sess, uint32_t map_id)
{
    if (!sess || !sess->open || !map_id) return EINVAL;
    struct Sm8750FastRpcMemUnmapIn in = { map_id, 0u };
    return sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodMemUnmap,
                                &in, sizeof(in), NULL, NULL);
}

int cdsprpc_invoke(cdsprpc_session_t *sess, const struct Sm8750FastRpcInvokeIn *in,
                   struct Sm8750FastRpcInvokeOut *out)
{
    if (!sess || !sess->open || !in || !out || in->argCount > SM8750_FASTRPC_MAX_ARGS) return EINVAL;
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodInvoke,
                                  in, sizeof(*in), out, &out_len);
    if (rc != 0) return rc;
    return (out_len == sizeof(*out)) ? 0 : EPROTO;
}

int cdsprpc_async_submit(cdsprpc_session_t *sess, const struct Sm8750FastRpcAsyncSubmitIn *in,
                         struct Sm8750FastRpcAsyncSubmitOut *out)
{
    if (!sess || !sess->open || !in || !out || !in->jobId ||
        in->invoke.argCount > SM8750_FASTRPC_MAX_ARGS) return EINVAL;
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodAsyncSubmit,
                                  in, sizeof(*in), out, &out_len);
    if (rc != 0) return rc;
    return (out_len == sizeof(*out)) ? 0 : EPROTO;
}

int cdsprpc_async_poll(cdsprpc_session_t *sess, uint32_t max_events, uint32_t timeout_ms,
                       struct Sm8750FastRpcAsyncPollOut *out)
{
    if (!sess || !sess->open || !out) return EINVAL;
    uint32_t want = max_events ? max_events : SM8750_FASTRPC_ASYNC_MAX_BATCH;
    if (want > SM8750_FASTRPC_ASYNC_MAX_BATCH) want = SM8750_FASTRPC_ASYNC_MAX_BATCH;
    struct Sm8750FastRpcAsyncPollIn in = { want, timeout_ms };
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodAsyncPoll,
                                  &in, sizeof(in), out, &out_len);
    if (rc != 0) return rc;
    if (out_len != sizeof(*out) || out->count > want) return EPROTO;
    return 0;
}

int cdsprpc_async_cancel(cdsprpc_session_t *sess, uint64_t ticket, uint64_t job_id,
                         struct Sm8750FastRpcAsyncCancelOut *out)
{
    if (!sess || !sess->open || !ticket || !out) return EINVAL;
    struct Sm8750FastRpcAsyncCancelIn in = { ticket, job_id };
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodAsyncCancel,
                                  &in, sizeof(in), out, &out_len);
    if (rc != 0) return rc;
    return (out_len == sizeof(*out)) ? 0 : EPROTO;
}

int cdsprpc_control(cdsprpc_session_t *sess, const struct Sm8750FastRpcControlIn *in,
                    struct Sm8750FastRpcControlOut *out)
{
    if (!sess || !sess->open || !in || !out || in->reserved != 0u ||
        in->perfLevel > Sm8750FastRpcPerfTurbo ||
        (in->request != Sm8750FastRpcControlSetPerf &&
         in->request != Sm8750FastRpcControlQueryPerf)) return EINVAL;
    size_t out_len = sizeof(*out);
    int rc = sess->transport.call(sess->transport.ctx, Sm8750FastRpcMethodControl,
                                  in, sizeof(*in), out, &out_len);
    if (rc != 0) return rc;
    return (out_len == sizeof(*out)) ? 0 : EPROTO;
}

/* ==================== Userspace dspqueue Wrapper ==================== */

int cdsprpc_dspqueue_init(cdsprpc_dspqueue_t *q, cdsprpc_session_t *sess, uint32_t max_inflight)
{
    if (!q || !sess || !sess->open || !max_inflight || max_inflight > CDSPRPC_DSPQUEUE_MAX_INFLIGHT) {
        return EINVAL;
    }
    memset(q, 0, sizeof(*q));
    q->sess = sess;
    q->max_inflight = max_inflight;
    return 0;
}

int cdsprpc_dspqueue_submit(cdsprpc_dspqueue_t *q, uint64_t job_id,
                            const struct Sm8750FastRpcInvokeIn *inv,
                            cdsprpc_async_cb_t cb, void *user, uint64_t *out_ticket)
{
    if (!q || !q->sess || !job_id || !inv) return EINVAL;
    if (q->disconnected || !q->sess->open) return ENOTCONN;
    if (q->inflight_count >= q->max_inflight) return EAGAIN;

    uint32_t free_idx = q->max_inflight;
    for (uint32_t i = 0u; i < q->max_inflight; ++i) {
        if (q->slots[i].active) {
            if (q->slots[i].job_id == job_id) return EEXIST;
        } else if (free_idx == q->max_inflight) {
            free_idx = i;
        }
    }
    if (free_idx == q->max_inflight) return EAGAIN;

    struct Sm8750FastRpcAsyncSubmitIn sub;
    sub.jobId = job_id;
    sub.invoke = *inv;
    struct Sm8750FastRpcAsyncSubmitOut out;
    memset(&out, 0, sizeof(out));
    int rc = cdsprpc_async_submit(q->sess, &sub, &out);
    if (rc != 0) return rc;
    if (out.ticket == 0u) return EPROTO;

    /* Reject transport echoing an already-active ticket. */
    for (uint32_t i = 0u; i < q->max_inflight; ++i) {
        if (q->slots[i].active && q->slots[i].ticket == out.ticket) return EPROTO;
    }

    q->slots[free_idx].active = 1;
    q->slots[free_idx].ticket = out.ticket;
    q->slots[free_idx].job_id = job_id;
    q->slots[free_idx].cb = cb;
    q->slots[free_idx].user = user;
    ++q->inflight_count;
    ++q->submitted;
    if (out_ticket) *out_ticket = out.ticket;
    return 0;
}

int cdsprpc_dspqueue_drain(cdsprpc_dspqueue_t *q, uint32_t timeout_ms, uint32_t *out_dispatched)
{
    if (!q || !q->sess) return EINVAL;
    if (out_dispatched) *out_dispatched = 0u;
    if (q->disconnected || !q->sess->open) return ENOTCONN;

    struct Sm8750FastRpcAsyncPollOut poll_out;
    memset(&poll_out, 0, sizeof(poll_out));
    int rc = cdsprpc_async_poll(q->sess, SM8750_FASTRPC_ASYNC_MAX_BATCH, timeout_ms, &poll_out);
    if (rc != 0) return rc;

    uint32_t dispatched = 0u;
    for (uint32_t e = 0u; e < poll_out.count; ++e) {
        const struct Sm8750FastRpcAsyncEvent *ev = &poll_out.events[e];
        for (uint32_t i = 0u; i < q->max_inflight; ++i) {
            if (q->slots[i].active && q->slots[i].ticket == ev->ticket &&
                q->slots[i].job_id == ev->jobId) {
                cdsprpc_async_cb_t cb = q->slots[i].cb;
                void *user = q->slots[i].user;
                memset(&q->slots[i], 0, sizeof(q->slots[i]));
                if (q->inflight_count > 0u) --q->inflight_count;
                ++q->completed;
                ++dispatched;
                if (cb) cb(user, ev);
                break;
            }
        }
    }
    if (out_dispatched) *out_dispatched = dispatched;
    return 0;
}

int cdsprpc_dspqueue_cancel(cdsprpc_dspqueue_t *q, uint64_t ticket)
{
    if (!q || !q->sess || !ticket) return EINVAL;
    if (q->disconnected || !q->sess->open) return ENOTCONN;
    uint32_t found = q->max_inflight;
    for (uint32_t i = 0u; i < q->max_inflight; ++i) {
        if (q->slots[i].active && q->slots[i].ticket == ticket) {
            found = i;
            break;
        }
    }
    if (found == q->max_inflight) return ENOENT;
    struct Sm8750FastRpcAsyncCancelOut out = { 0u, 0u };
    int rc = cdsprpc_async_cancel(q->sess, ticket, q->slots[found].job_id, &out);
    if (rc != 0) return rc;
    return out.cancelled ? 0 : ENOENT;
}

uint32_t cdsprpc_dspqueue_disconnect(cdsprpc_dspqueue_t *q, uint32_t status)
{
    if (!q) return 0u;
    q->disconnected = 1;
    uint32_t flushed = 0u;
    int32_t rc = (status == Sm8750FastRpcAsyncSsrAborted) ? -ESHUTDOWN : -ECONNRESET;
    for (uint32_t i = 0u; i < q->max_inflight; ++i) {
        if (!q->slots[i].active) continue;
        struct Sm8750FastRpcAsyncEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.jobId = q->slots[i].job_id;
        ev.ticket = q->slots[i].ticket;
        ev.dspRet = rc;
        ev.status = status;
        cdsprpc_async_cb_t cb = q->slots[i].cb;
        void *user = q->slots[i].user;
        memset(&q->slots[i], 0, sizeof(q->slots[i]));
        if (q->inflight_count > 0u) --q->inflight_count;
        ++q->completed;
        ++flushed;
        if (cb) cb(user, &ev);
    }
    return flushed;
}

void cdsprpc_dspqueue_destroy(cdsprpc_dspqueue_t *q)
{
    if (!q) return;
    cdsprpc_dspqueue_disconnect(q, Sm8750FastRpcAsyncDisconnected);
    memset(q, 0, sizeof(*q));
}

/* ==================== apps_std Whitelisted Read-Only File Service ==================== */

static int has_traversal_or_bad_chars(const char *s)
{
    if (!s || !*s) return 1;
    for (const char *p = s; *p; ++p) {
        if (*p == '\\' || (unsigned char)*p < 0x20u) return 1;
        if (p[0] == '.' && p[1] == '.') {
            int start_ok = (p == s || p[-1] == '/');
            int end_ok = (p[2] == '\0' || p[2] == '/');
            if (start_ok && end_ok) return 1;
        }
    }
    return 0;
}

int cdsprpc_apps_std_init(cdsprpc_apps_std_t *svc, const char *const *dirs, uint32_t dir_count)
{
    if (!svc || !dirs || !dir_count || dir_count > CDSPRPC_APPS_STD_MAX_DIRS) return EINVAL;
    memset(svc, 0, sizeof(*svc));
    for (uint32_t i = 0; i < dir_count; ++i) {
        if (!dirs[i] || dirs[i][0] != '/' || has_traversal_or_bad_chars(dirs[i])) return EINVAL;
        svc->dirs[i] = dirs[i];
    }
    svc->dir_count = dir_count;
    return 0;
}

void cdsprpc_apps_std_destroy(cdsprpc_apps_std_t *svc)
{
    if (!svc) return;
    for (uint32_t i = 0; i < CDSPRPC_APPS_STD_MAX_FDS; ++i) {
        if (svc->fds[i].used && svc->fds[i].fp) {
            fclose((FILE *)svc->fds[i].fp);
        }
    }
    memset(svc, 0, sizeof(*svc));
}

int cdsprpc_apps_std_resolve_path(const cdsprpc_apps_std_t *svc, const char *req,
                                  char *out_path, size_t out_cap)
{
    if (!svc || !svc->dir_count || !req || !*req || !out_path || out_cap < 4u) return EINVAL;
    const char *p = req;
    if (strncmp(p, "file:///", 8u) == 0) p += 8u;

    char clean[CDSPRPC_APPS_STD_PATH_CAP];
    size_t len = 0u;
    while (p[len] && p[len] != '?' && p[len] != ';') {
        if (len + 1u >= sizeof(clean)) return ENAMETOOLONG;
        clean[len] = p[len];
        ++len;
    }
    clean[len] = '\0';
    if (len == 0u || has_traversal_or_bad_chars(clean)) return EACCES;

    /* Reject absolute paths unless they fall strictly inside a whitelisted root. */
    if (clean[0] == '/') {
        for (uint32_t i = 0; i < svc->dir_count; ++i) {
            size_t dlen = strlen(svc->dirs[i]);
            if (strncmp(clean, svc->dirs[i], dlen) == 0 && clean[dlen] == '/') {
                struct stat st;
                if (stat(clean, &st) == 0 && S_ISREG(st.st_mode)) {
                    if (len + 1u > out_cap) return ENAMETOOLONG;
                    memcpy(out_path, clean, len + 1u);
                    return 0;
                }
                return ENOENT;
            }
        }
        return EACCES;
    }

    /* Relative names must be plain filenames (no directory separators) resolved in whitelist order. */
    if (strchr(clean, '/') != NULL) return EACCES;

    for (uint32_t i = 0; i < svc->dir_count; ++i) {
        int n = snprintf(out_path, out_cap, "%s/%s", svc->dirs[i], clean);
        if (n <= 0 || (size_t)n >= out_cap) continue;
        struct stat st;
        if (stat(out_path, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    }
    return ENOENT;
}

int cdsprpc_apps_std_fopen_ro(cdsprpc_apps_std_t *svc, const char *req, uint32_t *out_fd)
{
    if (!svc || !req || !out_fd) return EINVAL;
    char resolved[CDSPRPC_APPS_STD_PATH_CAP];
    int rc = cdsprpc_apps_std_resolve_path(svc, req, resolved, sizeof(resolved));
    if (rc != 0) return rc;

    uint32_t slot = CDSPRPC_APPS_STD_MAX_FDS;
    for (uint32_t i = 0; i < CDSPRPC_APPS_STD_MAX_FDS; ++i) {
        if (!svc->fds[i].used) { slot = i; break; }
    }
    if (slot == CDSPRPC_APPS_STD_MAX_FDS) return EMFILE;

    FILE *fp = fopen(resolved, "rb");
    if (!fp) return errno ? errno : EIO;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        fclose(fp);
        return EACCES;
    }
    svc->fds[slot].used = 1;
    svc->fds[slot].fp = fp;
    svc->fds[slot].size = (uint64_t)st.st_size;
    svc->fds[slot].pos = 0u;
    *out_fd = slot + 1u;
    return 0;
}

static cdsprpc_apps_std_fd_t *lookup_fd(cdsprpc_apps_std_t *svc, uint32_t fd)
{
    if (!svc || fd == 0u || fd > CDSPRPC_APPS_STD_MAX_FDS) return NULL;
    cdsprpc_apps_std_fd_t *f = &svc->fds[fd - 1u];
    return f->used ? f : NULL;
}

int cdsprpc_apps_std_flen(const cdsprpc_apps_std_t *svc, uint32_t fd, uint64_t *out_len)
{
    if (!svc || !out_len || fd == 0u || fd > CDSPRPC_APPS_STD_MAX_FDS) return EINVAL;
    const cdsprpc_apps_std_fd_t *f = &svc->fds[fd - 1u];
    if (!f->used) return EBADF;
    *out_len = f->size;
    return 0;
}

int cdsprpc_apps_std_fseek(cdsprpc_apps_std_t *svc, uint32_t fd, int64_t offset, int whence)
{
    cdsprpc_apps_std_fd_t *f = lookup_fd(svc, fd);
    if (!f) return EBADF;
    int64_t base = 0;
    if (whence == SEEK_SET) base = 0;
    else if (whence == SEEK_CUR) base = (int64_t)f->pos;
    else if (whence == SEEK_END) base = (int64_t)f->size;
    else return EINVAL;
    if ((offset > 0 && base > INT64_MAX - offset) || (offset < 0 && base < INT64_MIN - offset))
        return EINVAL;
    int64_t target = base + offset;
    if (target < 0 || (uint64_t)target > f->size) return EINVAL;
    if (fseek((FILE *)f->fp, (long)target, SEEK_SET) != 0) return EIO;
    f->pos = (uint64_t)target;
    return 0;
}

int cdsprpc_apps_std_fread(cdsprpc_apps_std_t *svc, uint32_t fd, void *buf, size_t len, size_t *out_read)
{
    if (!buf || !out_read) return EINVAL;
    cdsprpc_apps_std_fd_t *f = lookup_fd(svc, fd);
    if (!f) return EBADF;
    size_t got = fread(buf, 1u, len, (FILE *)f->fp);
    f->pos += got;
    *out_read = got;
    return ferror((FILE *)f->fp) ? EIO : 0;
}

int cdsprpc_apps_std_fclose(cdsprpc_apps_std_t *svc, uint32_t fd)
{
    cdsprpc_apps_std_fd_t *f = lookup_fd(svc, fd);
    if (!f) return EBADF;
    fclose((FILE *)f->fp);
    memset(f, 0, sizeof(*f));
    return 0;
}
