/* SPDX-License-Identifier: BSD-2-Clause-Patent */
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "../../drivers/common/fastrpc/FastRpcAbi.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*cdsprpc_call_fn)(void *ctx, uint32_t selector,
                               const void *in_buf, size_t in_len,
                               void *out_buf, size_t *out_len);

typedef struct {
    void *ctx;
    cdsprpc_call_fn call;
    void (*close)(void *ctx);
} cdsprpc_transport_t;

typedef struct {
    cdsprpc_transport_t transport;
    int open;
    uint32_t client_id;
    uint32_t compute_cb;
} cdsprpc_session_t;

int cdsprpc_open_with_transport(cdsprpc_session_t *sess, const cdsprpc_transport_t *transport);
void cdsprpc_close(cdsprpc_session_t *sess);
int cdsprpc_get_dsp_info(cdsprpc_session_t *sess, struct Sm8750FastRpcDspInfo *out);
int cdsprpc_init_attach(cdsprpc_session_t *sess, uint32_t domain, uint32_t compute_cb,
                        struct Sm8750FastRpcInitAttachOut *out);
int cdsprpc_init_create_unsigned(cdsprpc_session_t *sess, uint32_t domain, uint32_t compute_cb,
                                 uint32_t shell_map_id, uint32_t shell_bytes, uint32_t init_mem_bytes,
                                 struct Sm8750FastRpcInitCreateUnsignedOut *out);
int cdsprpc_mem_map(cdsprpc_session_t *sess, uint64_t user_va, uint64_t length, uint32_t flags,
                    struct Sm8750FastRpcMemMapOut *out);
int cdsprpc_mem_unmap(cdsprpc_session_t *sess, uint32_t map_id);
int cdsprpc_invoke(cdsprpc_session_t *sess, const struct Sm8750FastRpcInvokeIn *in,
                   struct Sm8750FastRpcInvokeOut *out);

#ifdef __APPLE__
int cdsprpc_open_iokit(cdsprpc_session_t *sess);
#endif

/* Whitelisted read-only apps_std reverse file service skeleton. */
#define CDSPRPC_APPS_STD_MAX_FDS  32u
#define CDSPRPC_APPS_STD_MAX_DIRS 8u
#define CDSPRPC_APPS_STD_PATH_CAP 256u

typedef struct {
    int used;
    void *fp;
    uint64_t size;
    uint64_t pos;
} cdsprpc_apps_std_fd_t;

typedef struct {
    const char *dirs[CDSPRPC_APPS_STD_MAX_DIRS];
    uint32_t dir_count;
    cdsprpc_apps_std_fd_t fds[CDSPRPC_APPS_STD_MAX_FDS];
} cdsprpc_apps_std_t;

int cdsprpc_apps_std_init(cdsprpc_apps_std_t *svc, const char *const *dirs, uint32_t dir_count);
void cdsprpc_apps_std_destroy(cdsprpc_apps_std_t *svc);
int cdsprpc_apps_std_resolve_path(const cdsprpc_apps_std_t *svc, const char *req,
                                  char *out_path, size_t out_cap);
int cdsprpc_apps_std_fopen_ro(cdsprpc_apps_std_t *svc, const char *req, uint32_t *out_fd);
int cdsprpc_apps_std_flen(const cdsprpc_apps_std_t *svc, uint32_t fd, uint64_t *out_len);
int cdsprpc_apps_std_fseek(cdsprpc_apps_std_t *svc, uint32_t fd, int64_t offset, int whence);
int cdsprpc_apps_std_fread(cdsprpc_apps_std_t *svc, uint32_t fd, void *buf, size_t len, size_t *out_read);
int cdsprpc_apps_std_fclose(cdsprpc_apps_std_t *svc, uint32_t fd);

#ifdef __cplusplus
}
#endif
