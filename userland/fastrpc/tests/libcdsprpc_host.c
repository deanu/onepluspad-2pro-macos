/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "../cdsprpc.h"

typedef struct {
    uint32_t abi_ver;
    uint32_t last_selector;
    int closed;
} mock_ctx_t;

static int mock_call(void *vctx, uint32_t selector,
                     const void *in_buf, size_t in_len,
                     void *out_buf, size_t *out_len)
{
    mock_ctx_t *ctx = (mock_ctx_t *)vctx;
    ctx->last_selector = selector;
    switch (selector) {
    case Sm8750FastRpcMethodGetDspInfo: {
        assert(out_buf && out_len && *out_len == sizeof(struct Sm8750FastRpcDspInfo));
        struct Sm8750FastRpcDspInfo info = {0};
        info.abiVersion = ctx->abi_ver;
        info.cdspOnline = 1u;
        info.computeCb = 2u;
        info.dspArch = SM8750_FASTRPC_DSP_ARCH_V79;
        memcpy(out_buf, &info, sizeof(info));
        return 0;
    }
    case Sm8750FastRpcMethodInitAttach: {
        assert(in_len == sizeof(struct Sm8750FastRpcInitAttachIn));
        const struct Sm8750FastRpcInitAttachIn *in = (const struct Sm8750FastRpcInitAttachIn *)in_buf;
        struct Sm8750FastRpcInitAttachOut out = { 101u, in->computeCb ? in->computeCb : 2u, 0, 0 };
        memcpy(out_buf, &out, sizeof(out));
        return 0;
    }
    case Sm8750FastRpcMethodInitCreateUnsigned: {
        assert(in_len == sizeof(struct Sm8750FastRpcInitCreateUnsignedIn));
        const struct Sm8750FastRpcInitCreateUnsignedIn *in = (const struct Sm8750FastRpcInitCreateUnsignedIn *)in_buf;
        assert(in->attrs == SM8750_FASTRPC_ATTR_UNSIGNED_MODULE);
        struct Sm8750FastRpcInitCreateUnsignedOut out = { 102u, 2u, 0, 0 };
        memcpy(out_buf, &out, sizeof(out));
        return 0;
    }
    case Sm8750FastRpcMethodMemMap: {
        assert(in_len == sizeof(struct Sm8750FastRpcMemMapIn));
        const struct Sm8750FastRpcMemMapIn *in = (const struct Sm8750FastRpcMemMapIn *)in_buf;
        struct Sm8750FastRpcMemMapOut out = { 7u, 0x10000000u, (2ull << 32) | 0x10000000u, (in->length + 4095ull) & ~4095ull };
        memcpy(out_buf, &out, sizeof(out));
        return 0;
    }
    case Sm8750FastRpcMethodMemUnmap:
        assert(in_len == sizeof(struct Sm8750FastRpcMemUnmapIn));
        return 0;
    case Sm8750FastRpcMethodInvoke: {
        assert(in_len == sizeof(struct Sm8750FastRpcInvokeIn));
        struct Sm8750FastRpcInvokeOut out = { -3, 0 };
        memcpy(out_buf, &out, sizeof(out));
        return 0;
    }
    default:
        return EINVAL;
    }
}

static void mock_close(void *vctx)
{
    ((mock_ctx_t *)vctx)->closed = 1;
}

int main(void)
{
    /* 1. Transport ABI checks */
    mock_ctx_t bad_ctx = { 99u, 0u, 0 };
    cdsprpc_transport_t bad_tr = { &bad_ctx, mock_call, mock_close };
    cdsprpc_session_t sess;
    assert(cdsprpc_open_with_transport(&sess, &bad_tr) == EPROTO);

    mock_ctx_t ctx = { SM8750_FASTRPC_ABI_VERSION, 0u, 0 };
    cdsprpc_transport_t tr = { &ctx, mock_call, mock_close };
    assert(cdsprpc_open_with_transport(&sess, &tr) == 0);
    assert(sess.compute_cb == 2u);

    struct Sm8750FastRpcMemMapOut map_out;
    assert(cdsprpc_mem_map(&sess, 0u, 4096u, SM8750_FASTRPC_MAP_READ, &map_out) == EINVAL);
    assert(cdsprpc_mem_map(&sess, 0x10000u, 4096u, SM8750_FASTRPC_MAP_EXEC_SHELL, &map_out) == 0);
    assert(map_out.mapId == 7u && map_out.dspAddr64 == ((2ull << 32) | 0x10000000u));

    struct Sm8750FastRpcInitCreateUnsignedOut cu_out;
    assert(cdsprpc_init_create_unsigned(&sess, 3u, 2u, 0u, 4096u, 0u, &cu_out) == EINVAL);
    assert(cdsprpc_init_create_unsigned(&sess, 3u, 2u, map_out.mapId, 4096u, 0u, &cu_out) == 0);
    assert(sess.client_id == 102u);

    struct Sm8750FastRpcInvokeIn inv = {0};
    struct Sm8750FastRpcInvokeOut inv_out = {0};
    inv.argCount = SM8750_FASTRPC_MAX_ARGS + 1u;
    assert(cdsprpc_invoke(&sess, &inv, &inv_out) == EINVAL);
    inv.argCount = 1u;
    inv.handle = 5u;
    inv.ctrlMapId = map_out.mapId;
    assert(cdsprpc_invoke(&sess, &inv, &inv_out) == 0 && inv_out.dspRet == -3);
    assert(cdsprpc_mem_unmap(&sess, map_out.mapId) == 0);
    cdsprpc_close(&sess);
    assert(ctx.closed == 1);

    /* 2. apps_std whitelist & read-only file service checks */
    char dir_tmpl[] = "/tmp/cdsprpc-apps-std-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    assert(dir != NULL);

    char skel_path[256];
    snprintf(skel_path, sizeof(skel_path), "%s/libcalc_skel.so", dir);
    FILE *fp = fopen(skel_path, "wb");
    assert(fp != NULL);
    const char payload[] = "HEXAGON_V79_SKEL";
    assert(fwrite(payload, 1u, sizeof(payload) - 1u, fp) == sizeof(payload) - 1u);
    fclose(fp);

    const char *dirs[1] = { dir };
    cdsprpc_apps_std_t svc;
    assert(cdsprpc_apps_std_init(&svc, dirs, 1u) == 0);

    char out_path[CDSPRPC_APPS_STD_PATH_CAP];
    assert(cdsprpc_apps_std_resolve_path(&svc, "../etc/passwd", out_path, sizeof(out_path)) == EACCES);
    assert(cdsprpc_apps_std_resolve_path(&svc, "/etc/passwd", out_path, sizeof(out_path)) == EACCES);
    assert(cdsprpc_apps_std_resolve_path(&svc, "sub/libcalc_skel.so", out_path, sizeof(out_path)) == EACCES);
    assert(cdsprpc_apps_std_resolve_path(&svc, "file:///libcalc_skel.so?sym&_modver=1.0", out_path, sizeof(out_path)) == 0);
    assert(strcmp(out_path, skel_path) == 0);

    uint32_t fd = 0u;
    assert(cdsprpc_apps_std_fopen_ro(&svc, "libcalc_skel.so;dom=cdsp", &fd) == 0 && fd == 1u);
    uint64_t flen = 0u;
    assert(cdsprpc_apps_std_flen(&svc, fd, &flen) == 0 && flen == sizeof(payload) - 1u);
    assert(cdsprpc_apps_std_fseek(&svc, fd, 8, SEEK_SET) == 0);
    assert(cdsprpc_apps_std_fseek(&svc, fd, 999, SEEK_SET) == EINVAL);

    char buf[16] = {0};
    size_t got = 0u;
    assert(cdsprpc_apps_std_fread(&svc, fd, buf, 8u, &got) == 0 && got == 8u);
    assert(memcmp(buf, "V79_SKEL", 8u) == 0);
    assert(cdsprpc_apps_std_fclose(&svc, fd) == 0);
    assert(cdsprpc_apps_std_fclose(&svc, fd) == EBADF);

    cdsprpc_apps_std_destroy(&svc);
    unlink(skel_path);
    rmdir(dir);
    return 0;
}
