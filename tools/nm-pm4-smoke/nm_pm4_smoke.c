// SPDX-License-Identifier: BSD-2-Clause-Patent
// D2: standalone minimal A830 PM4 submit smoke test.
// It allocates a command BO and a framebuffer BO, patches the generated A830
// clear IB with the framebuffer VA, submits it through NativeAdrenoABI v2
// direct selectors, waits for the fence and reads back pixels. It never loads
// a Metal plugin and never touches WindowServer.

#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_error.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "a830_clear_ib.h"

#define NM_MAX_BUFFERS 128u

enum {
    kNmQuery = 1,
    kNmBoAlloc = 2,
    kNmBoMap = 3,
    kNmBoFree = 4,
    kNmSubmit = 5,
    kNmWaitFence = 6,
    kNmGetStatus = 8,
    kNmCreateQueue = 11,
    kNmCloseQueue = 12,
    kNmBoCpuMap = 13,
    kNmBoCpuUnmap = 14,
    kNmGetDeviceInfo = 15
};

struct nm_params {
    uint32_t abi_version, input_bits, output_bits, flags;
    uint64_t max_bo_bytes;
};
struct nm_device_info {
    uint32_t chip_id, gmem_bytes;
    uint64_t gmem_base, uche_trap_base, va_start, va_size;
    uint32_t highest_bank_bit, ubwc_swizzle, macrotile_mode, ubwc_version, flags, reserved;
};
struct nm_bo_alloc { uint64_t bytes; uint32_t align_log2, contiguous; };
struct nm_bo_alloc_reply { uint64_t handle; };
struct nm_bo_map { uint64_t handle, iova; uint32_t perms, writeback, shareability, reserved; };
struct nm_bo_map_reply { uint64_t iova; };
struct nm_bo_free { uint64_t handle; };
struct nm_submit_buffer { uint64_t handle, iova, bytes; };
struct nm_submit {
    uint32_t buffer_count, reserved;
    uint64_t queue, wait_fence, wait_timeout_ns;
    struct nm_submit_buffer buffers[NM_MAX_BUFFERS];
};
_Static_assert(sizeof(struct nm_submit) == 3104, "NativeAdrenoAbiSubmit must be 3104 bytes");
struct nm_submit_reply { uint64_t fence; };
struct nm_wait_fence { uint64_t fence, timeout_ns; };
struct nm_status { uint64_t faults, suspends; };
struct nm_queue { uint64_t queue; };
struct nm_queue_reply { uint64_t queue; };
struct nm_cpu_map { uint64_t handle; };
struct nm_cpu_map_reply { uint32_t token, reserved; uint64_t bytes; };
struct nm_cpu_unmap { uint64_t handle; uint32_t token, reserved; };

static const char *kr_name(kern_return_t kr)
{
    return mach_error_string(kr) ? mach_error_string(kr) : "unknown";
}

static int call(io_connect_t conn, uint32_t method, const void *in, size_t in_size,
                void *out, size_t out_size)
{
    size_t n = out_size;
    return IOConnectCallStructMethod(conn, method, in, in_size,
                                     out_size ? out : NULL,
                                     out_size ? &n : NULL);
}

static int alloc_bo(io_connect_t conn, uint64_t bytes, uint64_t *handle)
{
    struct nm_bo_alloc a;
    struct nm_bo_alloc_reply r;
    kern_return_t kr;

    memset(&a, 0, sizeof(a));
    memset(&r, 0, sizeof(r));
    a.bytes = bytes;
    a.align_log2 = 12;
    a.contiguous = 0;
    kr = call(conn, kNmBoAlloc, &a, sizeof(a), &r, sizeof(r));
    if (kr != KERN_SUCCESS || r.handle == 0) {
        printf("FAIL: BoAlloc(%llu) kr=%#x (%s)\n",
               (unsigned long long)bytes, kr, kr_name(kr));
        return -1;
    }
    *handle = r.handle;
    return 0;
}

static int map_bo(io_connect_t conn, uint64_t handle, uint64_t want, uint64_t *iova)
{
    struct nm_bo_map m;
    struct nm_bo_map_reply r;
    kern_return_t kr;

    memset(&m, 0, sizeof(m));
    memset(&r, 0, sizeof(r));
    m.handle = handle;
    m.iova = want;
    m.perms = 3;
    m.writeback = 0;
    m.shareability = 3;
    kr = call(conn, kNmBoMap, &m, sizeof(m), &r, sizeof(r));
    if (kr != KERN_SUCCESS || r.iova != want) {
        printf("FAIL: BoMap(handle=%llu want=%#llx) kr=%#x (%s) got=%#llx\n",
               (unsigned long long)handle, (unsigned long long)want, kr,
               kr_name(kr), (unsigned long long)r.iova);
        return -1;
    }
    *iova = r.iova;
    return 0;
}

int main(void)
{
    io_service_t service = IO_OBJECT_NULL;
    io_connect_t conn = IO_OBJECT_NULL;
    struct nm_params params;
    struct nm_device_info dev;
    struct nm_queue q;
    struct nm_queue_reply qreply;
    struct nm_bo_alloc_reply ib_alloc, fb_alloc;
    uint64_t ib_iova = 0, fb_iova = 0;
    struct nm_cpu_map ib_cpu_req, fb_cpu_req;
    struct nm_cpu_map_reply ib_lease, fb_lease;
    mach_vm_address_t ib_addr = 0, fb_addr = 0;
    mach_vm_size_t ib_map_bytes = 0, fb_map_bytes = 0;
    struct nm_submit submit;
    struct nm_submit_reply fence_reply;
    struct nm_wait_fence wait;
    struct nm_status status;
    const unsigned char *px;
    kern_return_t kr;
    int patched = 0, nonzero = 0, pass = 0;
    size_t i;
    int j;

    memset(&params, 0, sizeof(params));
    memset(&dev, 0, sizeof(dev));
    memset(&q, 0, sizeof(q));
    memset(&qreply, 0, sizeof(qreply));
    memset(&ib_alloc, 0, sizeof(ib_alloc));
    memset(&fb_alloc, 0, sizeof(fb_alloc));
    memset(&ib_cpu_req, 0, sizeof(ib_cpu_req));
    memset(&fb_cpu_req, 0, sizeof(fb_cpu_req));
    memset(&ib_lease, 0, sizeof(ib_lease));
    memset(&fb_lease, 0, sizeof(fb_lease));
    memset(&submit, 0, sizeof(submit));
    memset(&fence_reply, 0, sizeof(fence_reply));
    memset(&wait, 0, sizeof(wait));
    memset(&status, 0, sizeof(status));

    service = IOServiceGetMatchingService(kIOMainPortDefault,
                                          IOServiceMatching("AGXAccelerator"));
    if (service == IO_OBJECT_NULL) {
        printf("FAIL: AGXAccelerator not found\n");
        return 2;
    }
    kr = IOServiceOpen(service, mach_task_self(), 0x4147u, &conn);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) {
        printf("FAIL: IOServiceOpen(0x4147) kr=%#x (%s)\n", kr, kr_name(kr));
        return 2;
    }
    printf("SERVICE: AGXAccelerator OPEN 0x4147 OK\n");

    kr = call(conn, kNmQuery, NULL, 0, &params, sizeof(params));
    printf("QUERY: kr=%#x abi=%u input_bits=%u output_bits=%u flags=0x%x\n",
           kr, params.abi_version, params.input_bits, params.output_bits, params.flags);
    kr = call(conn, kNmGetDeviceInfo, NULL, 0, &dev, sizeof(dev));
    printf("DEVICE: kr=%#x chip_id=0x%08x gmem=%u KiB va=%#llx+%#llx flags=0x%x\n",
           kr, dev.chip_id, dev.gmem_bytes >> 10,
           (unsigned long long)dev.va_start, (unsigned long long)dev.va_size, dev.flags);

    kr = call(conn, kNmCreateQueue, &q, sizeof(q), &qreply, sizeof(qreply));
    if (kr != KERN_SUCCESS || qreply.queue == 0) {
        printf("FAIL: CreateQueue kr=%#x (%s)\n", kr, kr_name(kr));
        goto out;
    }

    if (alloc_bo(conn, 4096, &ib_alloc.handle) ||
        alloc_bo(conn, 16384, &fb_alloc.handle))
        goto out;
    printf("BO_ALLOC: ib=%llu fb=%llu\n",
           (unsigned long long)ib_alloc.handle, (unsigned long long)fb_alloc.handle);

    if (map_bo(conn, ib_alloc.handle, dev.va_start + 0x100000ULL, &ib_iova) ||
        map_bo(conn, fb_alloc.handle, dev.va_start + 0x200000ULL, &fb_iova))
        goto out;
    printf("BO_MAP: ib=%#llx fb=%#llx\n",
           (unsigned long long)ib_iova, (unsigned long long)fb_iova);

    ib_cpu_req.handle = ib_alloc.handle;
    fb_cpu_req.handle = fb_alloc.handle;
    kr = call(conn, kNmBoCpuMap, &ib_cpu_req, sizeof(ib_cpu_req), &ib_lease, sizeof(ib_lease));
    if (kr != KERN_SUCCESS) { printf("FAIL: BoCpuMap(ib) kr=%#x\n", kr); goto out; }
    kr = call(conn, kNmBoCpuMap, &fb_cpu_req, sizeof(fb_cpu_req), &fb_lease, sizeof(fb_lease));
    if (kr != KERN_SUCCESS) { printf("FAIL: BoCpuMap(fb) kr=%#x\n", kr); goto out; }

    kr = IOConnectMapMemory64(conn, ib_lease.token, mach_task_self(), &ib_addr, &ib_map_bytes, kIOMapAnywhere);
    if (kr != KERN_SUCCESS) { printf("FAIL: MapMemory(ib) kr=%#x\n", kr); goto out; }
    kr = IOConnectMapMemory64(conn, fb_lease.token, mach_task_self(), &fb_addr, &fb_map_bytes, kIOMapAnywhere);
    if (kr != KERN_SUCCESS) { printf("FAIL: MapMemory(fb) kr=%#x\n", kr); goto out; }

    for (i = 0; i < g_a830_clear_ib_count; ++i) {
        uint32_t w = g_a830_clear_ib[i];
        if (w == 0x55667700u) { w = (uint32_t)fb_iova; ++patched; }
        if (w == 0x11223344u) { w = (uint32_t)(fb_iova >> 32); ++patched; }
        ((uint32_t *)(uintptr_t)ib_addr)[i] = w;
    }
    if (patched != 2) {
        printf("FAIL: patched %d VA words, expected 2\n", patched);
        goto out;
    }
    memset((void *)(uintptr_t)fb_addr, 0xAA, (size_t)fb_lease.bytes);
    printf("IB: %zu dwords (%zu bytes), patched fb VA\n",
           (size_t)g_a830_clear_ib_count, (size_t)g_a830_clear_ib_count * 4);

    submit.buffer_count = 1;
    submit.queue = qreply.queue;
    submit.buffers[0].handle = ib_alloc.handle;
    submit.buffers[0].iova = ib_iova;
    submit.buffers[0].bytes = g_a830_clear_ib_count * 4;
    kr = call(conn, kNmSubmit, &submit, sizeof(submit), &fence_reply, sizeof(fence_reply));
    if (kr != KERN_SUCCESS || fence_reply.fence == 0) {
        printf("FAIL: Submit kr=%#x (%s) fence=%llu\n", kr, kr_name(kr),
               (unsigned long long)fence_reply.fence);
        goto out;
    }
    printf("SUBMIT: fence=%llu\n", (unsigned long long)fence_reply.fence);

    wait.fence = fence_reply.fence;
    wait.timeout_ns = 1000000000ULL;
    kr = call(conn, kNmWaitFence, &wait, sizeof(wait), NULL, 0);
    printf("WAIT_FENCE: kr=%#x (%s)\n", kr, kr_name(kr));

    kr = call(conn, kNmGetStatus, NULL, 0, &status, sizeof(status));
    printf("STATUS: kr=%#x faults=%llu suspends=%llu\n", kr,
           (unsigned long long)status.faults, (unsigned long long)status.suspends);

    px = (const unsigned char *)(uintptr_t)fb_addr;
    printf("PIXELS:");
    for (j = 0; j < 16; ++j) printf(" %02x", px[j]);
    printf("\n");
    for (j = 0; j < 16; ++j) if (px[j] != 0xAA) ++nonzero;
    pass = (kr == KERN_SUCCESS && status.faults == 0 && nonzero > 0);
    printf("%s: clear wrote %d/16 bytes, faults=%llu\n",
           pass ? "PASS" : "FAIL", nonzero, (unsigned long long)status.faults);

out:
    if (fb_addr) IOConnectUnmapMemory64(conn, fb_lease.token, mach_task_self(), fb_addr);
    if (ib_addr) IOConnectUnmapMemory64(conn, ib_lease.token, mach_task_self(), ib_addr);
    if (fb_lease.token) {
        struct nm_cpu_unmap u;
        memset(&u, 0, sizeof(u));
        u.handle = fb_alloc.handle;
        u.token = fb_lease.token;
        call(conn, kNmBoCpuUnmap, &u, sizeof(u), NULL, 0);
    }
    if (ib_lease.token) {
        struct nm_cpu_unmap u;
        memset(&u, 0, sizeof(u));
        u.handle = ib_alloc.handle;
        u.token = ib_lease.token;
        call(conn, kNmBoCpuUnmap, &u, sizeof(u), NULL, 0);
    }
    if (fb_alloc.handle) {
        struct nm_bo_free f;
        memset(&f, 0, sizeof(f));
        f.handle = fb_alloc.handle;
        call(conn, kNmBoFree, &f, sizeof(f), NULL, 0);
    }
    if (ib_alloc.handle) {
        struct nm_bo_free f;
        memset(&f, 0, sizeof(f));
        f.handle = ib_alloc.handle;
        call(conn, kNmBoFree, &f, sizeof(f), NULL, 0);
    }
    if (qreply.queue) call(conn, kNmCloseQueue, &qreply, sizeof(qreply), NULL, 0);
    if (conn != IO_OBJECT_NULL) IOServiceClose(conn);
    return pass ? 0 : 1;
}
