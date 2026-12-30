/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/*
 * Host ASan/UBSan test for erhai-npud (--mock) & erhai-npu-ctl:
 * protocol validation, malformed packet rejection, truncated stream handling,
 * multi-client concurrency, kill -9 disconnect reclaim, GGUF load/decode,
 * idle downclock + wake-on-demand, and SIGTERM graceful exit.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../erhai_npud_proto.h"

static void sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
}

static int query_status(const char *sock, erhai_npud_status_t *out) {
    int fd = erhai_npud_connect(sock);
    if (fd < 0) return -1;
    erhai_npud_resp_hdr_t rh;
    uint8_t *pl = NULL;
    int rc = -1;
    if (erhai_npud_send_req(fd, ERHAI_NPUD_OP_STATUS, 1u, NULL, 0u) == 0 &&
        erhai_npud_recv_resp(fd, &rh, &pl) == 0 && rh.status == 0 &&
        rh.payload_len == sizeof(*out)) {
        memcpy(out, pl, sizeof(*out));
        rc = 0;
    }
    free(pl);
    close(fd);
    return rc;
}

static void test_header_validation(void) {
    erhai_npud_req_hdr_t h;
    memset(&h, 0, sizeof(h));
    assert(erhai_npud_validate_req_hdr(NULL) == EINVAL);

    h.magic = 0x12345678u;
    h.version = ERHAI_NPUD_PROTO_VERSION;
    assert(erhai_npud_validate_req_hdr(&h) == EPROTO);

    h.magic = ERHAI_NPUD_MAGIC;
    h.version = 99u;
    assert(erhai_npud_validate_req_hdr(&h) == EPROTONOSUPPORT);

    h.version = ERHAI_NPUD_PROTO_VERSION;
    h.payload_len = ERHAI_NPUD_MAX_PAYLOAD + 1u;
    assert(erhai_npud_validate_req_hdr(&h) == EMSGSIZE);

    h.payload_len = 64u;
    assert(erhai_npud_validate_req_hdr(&h) == 0);
}

static void test_malformed_packets(const char *sock) {
    /* 1. Bad magic */
    {
        int fd = erhai_npud_connect(sock);
        assert(fd >= 0);
        erhai_npud_req_hdr_t h = { 0xdeadbeefu, ERHAI_NPUD_PROTO_VERSION, ERHAI_NPUD_OP_PING, 0u, 1u, 0u };
        assert(erhai_npud_write_full(fd, &h, sizeof(h)) == 0);
        erhai_npud_resp_hdr_t rh;
        uint8_t *pl = NULL;
        assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
        assert(rh.status == EPROTO);
        free(pl);
        close(fd);
    }
    /* 2. Bad version */
    {
        int fd = erhai_npud_connect(sock);
        assert(fd >= 0);
        erhai_npud_req_hdr_t h = { ERHAI_NPUD_MAGIC, 42u, ERHAI_NPUD_OP_PING, 0u, 2u, 0u };
        assert(erhai_npud_write_full(fd, &h, sizeof(h)) == 0);
        erhai_npud_resp_hdr_t rh;
        uint8_t *pl = NULL;
        assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
        assert(rh.status == EPROTONOSUPPORT);
        free(pl);
        close(fd);
    }
    /* 3. Oversized payload */
    {
        int fd = erhai_npud_connect(sock);
        assert(fd >= 0);
        erhai_npud_req_hdr_t h = { ERHAI_NPUD_MAGIC, ERHAI_NPUD_PROTO_VERSION, ERHAI_NPUD_OP_PING, 0u, 3u,
                                   ERHAI_NPUD_MAX_PAYLOAD + 1u };
        assert(erhai_npud_write_full(fd, &h, sizeof(h)) == 0);
        erhai_npud_resp_hdr_t rh;
        uint8_t *pl = NULL;
        assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
        assert(rh.status == EMSGSIZE);
        free(pl);
        close(fd);
    }
    /* 4. Unknown opcode + truncated VISION_OP on same persistent connection */
    {
        int fd = erhai_npud_connect(sock);
        assert(fd >= 0);
        erhai_npud_resp_hdr_t rh;
        uint8_t *pl = NULL;
        assert(erhai_npud_send_req(fd, 999u, 4u, NULL, 0u) == 0);
        assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
        assert(rh.status == ENOTSUP);
        free(pl);

        uint8_t tiny[4] = { 1, 2, 3, 4 };
        assert(erhai_npud_send_req(fd, ERHAI_NPUD_OP_VISION_OP, 5u, tiny, sizeof(tiny)) == 0);
        assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
        assert(rh.status == EINVAL);
        free(pl);

        erhai_npud_iosurface_req_t ireq;
        memset(&ireq, 0, sizeof(ireq));
        assert(erhai_npud_send_req(fd, ERHAI_NPUD_OP_IOSURFACE_OP, 6u, &ireq, (uint32_t)sizeof(ireq)) == 0);
        assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
        assert(rh.status == EINVAL);
        free(pl);
        close(fd);
    }
    /* 5. Truncated stream mid-payload (abrupt EOF) */
    {
        int fd = erhai_npud_connect(sock);
        assert(fd >= 0);
        erhai_npud_req_hdr_t h = { ERHAI_NPUD_MAGIC, ERHAI_NPUD_PROTO_VERSION, ERHAI_NPUD_OP_VISION_OP, 0u, 7u, 1024u };
        assert(erhai_npud_write_full(fd, &h, sizeof(h)) == 0);
        uint8_t partial[8] = { 0 };
        assert(erhai_npud_write_full(fd, partial, sizeof(partial)) == 0);
        close(fd);
    }
}

static void test_idle_downclock_and_wake(const char *sock) {
    /* Wait > 250 ms idle threshold so idle monitor downclocks CDSP. */
    erhai_npud_status_t st;
    int downclocked = 0;
    for (int i = 0; i < 20; ++i) {
        sleep_ms(50u); /* 50 ms poll for 250 ms idle downclock */
        assert(query_status(sock, &st) == 0);
        if (st.idle_downclock_count >= 1u && st.boost_active == 0u) {
            downclocked = 1;
            break;
        }
    }
    assert(downclocked == 1);

    /* Send a VISION_OP CAP_PROBE to trigger on-demand wake back to Turbo. */
    int fd = erhai_npud_connect(sock);
    assert(fd >= 0);
    erhai_npud_vision_req_t vreq;
    memset(&vreq, 0, sizeof(vreq));
    vreq.ml_method = ERHAI_ML_METHOD_CAP_PROBE;
    erhai_npud_resp_hdr_t rh;
    uint8_t *pl = NULL;
    assert(erhai_npud_send_req(fd, ERHAI_NPUD_OP_VISION_OP, 700u, &vreq, (uint32_t)sizeof(vreq)) == 0);
    assert(erhai_npud_recv_resp(fd, &rh, &pl) == 0);
    assert(rh.status == 0);
    free(pl);
    close(fd);

    assert(query_status(sock, &st) == 0);
    assert(st.boost_active == 1u);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <erhai-npud> <erhai-npu-ctl> <sock_path>\n", argv[0]);
        return 2;
    }
    const char *npud_bin = argv[1];
    const char *ctl_bin = argv[2];
    const char *sock = argv[3];

    test_header_validation();

    unlink(sock);
    pid_t daemon_pid = fork();
    assert(daemon_pid >= 0);
    if (daemon_pid == 0) {
        execl(npud_bin, npud_bin, "--mock", "--socket", sock, "--idle-ms", "250", (char *)NULL);
        _exit(127);
    }

    int ready = 0;
    for (int i = 0; i < 60; ++i) {
        int fd = erhai_npud_connect(sock);
        if (fd >= 0) {
            close(fd);
            ready = 1;
            break;
        }
        sleep_ms(50u); /* 50 ms wait for mock daemon listen socket */
    }
    assert(ready == 1);

    test_malformed_packets(sock);

    /* Run erhai-npu-ctl end-to-end suite (status, vision, concurrency, kill-9, GGUF). */
    pid_t ctl_pid = fork();
    assert(ctl_pid >= 0);
    if (ctl_pid == 0) {
        execl(ctl_bin, ctl_bin,
              "--socket", sock,
              "--status",
              "--vision",
              "--concurrency", "4",
              "--iters", "3",
              "--kill-test",
              "--gguf-synth", "tiny",
              "--prefill", "4",
              "--decode", "2",
              (char *)NULL);
        _exit(127);
    }
    int ctl_status = 0;
    assert(waitpid(ctl_pid, &ctl_status, 0) == ctl_pid);
    assert(WIFEXITED(ctl_status) && WEXITSTATUS(ctl_status) == 0);

    test_idle_downclock_and_wake(sock);

    /* Graceful SIGTERM shutdown and socket cleanup verification. */
    assert(kill(daemon_pid, SIGTERM) == 0);
    int d_status = 0;
    assert(waitpid(daemon_pid, &d_status, 0) == daemon_pid);
    assert(WIFEXITED(d_status) && WEXITSTATUS(d_status) == 0);

    struct stat sb;
    assert(stat(sock, &sb) != 0);

    printf("erhai_npud_host: ALL PASS\n");
    return 0;
}
