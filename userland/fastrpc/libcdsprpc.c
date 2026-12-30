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

static int iokit_call_struct(void *ctx, uint32_t selector,
                             const void *in_buf, size_t in_len,
                             void *out_buf, size_t *out_len)
{
    io_connect_t conn = (io_connect_t)(uintptr_t)ctx;
    size_t sz = out_len ? *out_len : 0u;
    kern_return_t kr = IOConnectCallStructMethod(conn, selector, in_buf, in_len,
                                                 out_buf, out_len ? &sz : NULL);
    if (out_len) *out_len = sz;
    return (kr == KERN_SUCCESS) ? 0 : EIO;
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
