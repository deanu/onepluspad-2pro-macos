// SPDX-License-Identifier: BSD-2-Clause-Patent
// Standalone feasibility probe for the NativeMetal A830 port.
//
// It never loads a Metal plugin and never submits PM4. It only asks the
// already-running PianoA830 kernel whether NativeAdrenoABI v2 is reachable
// from an ordinary root process, first through direct IOKit external methods
// and then through the NTNL tunnel. This is a go/no-go test for the transport
// choice before any PM4 or WindowServer work.

#include <IOKit/IOKitLib.h>
#include <mach/mach_error.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NM_ABI_VERSION 2u
#define NM_MAX_BUFFERS 128u

enum {
    kNmQuery = 1,
    kNmBoAlloc = 2,
    kNmBoFree = 4,
    kNmGetDeviceInfo = 15,
};

enum { kNmTunnelMagic = 0x4e544e4cu }; /* 'NTNL' */

struct nm_params {
    uint32_t abi_version;
    uint32_t input_bits;
    uint32_t output_bits;
    uint32_t flags;
    uint64_t max_bo_bytes;
};

struct nm_bo_alloc {
    uint64_t bytes;
    uint32_t align_log2;
    uint32_t contiguous;
};

struct nm_bo_alloc_reply {
    uint64_t handle;
};

struct nm_bo_free {
    uint64_t handle;
};

struct nm_device_info {
    uint32_t chip_id;
    uint32_t gmem_bytes;
    uint64_t gmem_base;
    uint64_t uche_trap_base;
    uint64_t va_start;
    uint64_t va_size;
    uint32_t highest_bank_bit;
    uint32_t ubwc_swizzle;
    uint32_t macrotile_mode;
    uint32_t ubwc_version;
    uint32_t flags;
    uint32_t reserved;
};

static const char *kr_name(kern_return_t kr)
{
    return mach_error_string(kr) ? mach_error_string(kr) : "unknown";
}

static int call_direct(io_connect_t conn, uint32_t method, const void *in,
                       size_t in_size, void *out, size_t out_size)
{
    size_t out_bytes = out_size;
    return IOConnectCallStructMethod(conn, method, in, in_size,
                                     out_size ? out : NULL,
                                     out_size ? &out_bytes : NULL);
}

static int call_tunnel(io_connect_t conn, uint32_t selector, uint32_t method,
                       const void *in, size_t in_size, void *out, size_t out_size)
{
    uint8_t buf[8 + 64];
    size_t out_bytes = out_size;
    uint32_t header[2] = {kNmTunnelMagic, method};

    if (in_size > sizeof(buf) - 8)
        return KERN_INVALID_ARGUMENT;
    memcpy(buf, header, sizeof(header));
    if (in_size)
        memcpy(buf + 8, in, in_size);
    return IOConnectCallStructMethod(conn, selector, buf, 8 + in_size,
                                     out_size ? out : NULL,
                                     out_size ? &out_bytes : NULL);
}

static void print_params(const char *via, const struct nm_params *p)
{
    printf("QUERY %s: abi=%u input_bits=%u output_bits=%u flags=0x%x max_bo_bytes=%llu\n",
           via, p->abi_version, p->input_bits, p->output_bits, p->flags,
           (unsigned long long)p->max_bo_bytes);
}

static void print_device(const char *via, const struct nm_device_info *d)
{
    printf("DEVICE %s: chip_id=0x%08x gmem_bytes=%u (%.2f MiB) gmem_base=0x%llx "
           "va_start=0x%llx va_size=0x%llx ubwc_ver=%u swizzle=%u macrotile=%u flags=0x%x\n",
           via, d->chip_id, d->gmem_bytes, (double)d->gmem_bytes / 1048576.0,
           (unsigned long long)d->gmem_base, (unsigned long long)d->va_start,
           (unsigned long long)d->va_size, d->ubwc_version, d->ubwc_swizzle,
           d->macrotile_mode, d->flags);
}

static int try_bo(io_connect_t conn, int tunneled, uint32_t selector,
                  const struct nm_device_info *d)
{
    struct nm_bo_alloc alloc = {4096, 12, 0};
    struct nm_bo_alloc_reply reply = {0};
    struct nm_bo_free free_req;
    kern_return_t kr;
    int ok = 1;

    if (tunneled)
        kr = call_tunnel(conn, selector, kNmBoAlloc, &alloc, sizeof(alloc),
                         &reply, sizeof(reply));
    else
        kr = call_direct(conn, kNmBoAlloc, &alloc, sizeof(alloc),
                         &reply, sizeof(reply));
    if (kr != KERN_SUCCESS || reply.handle == 0) {
        printf("BO_ALLOC %s: FAIL kr=%#x (%s) handle=%llu\n",
               tunneled ? "tunnel" : "direct", kr, kr_name(kr),
               (unsigned long long)reply.handle);
        return 0;
    }
    printf("BO_ALLOC %s: OK handle=%llu\n", tunneled ? "tunnel" : "direct",
           (unsigned long long)reply.handle);

    free_req.handle = reply.handle;
    if (tunneled)
        kr = call_tunnel(conn, selector, kNmBoFree, &free_req, sizeof(free_req), NULL, 0);
    else
        kr = call_direct(conn, kNmBoFree, &free_req, sizeof(free_req), NULL, 0);
    if (kr != KERN_SUCCESS) {
        printf("BO_FREE %s: FAIL kr=%#x (%s) leaked handle=%llu\n",
               tunneled ? "tunnel" : "direct", kr, kr_name(kr),
               (unsigned long long)reply.handle);
        ok = 0;
    } else {
        printf("BO_FREE %s: OK\n", tunneled ? "tunnel" : "direct");
    }
    (void)d;
    return ok;
}

int main(void)
{
    io_service_t service = IO_OBJECT_NULL;
    io_connect_t conn = IO_OBJECT_NULL;
    struct nm_params params;
    struct nm_device_info dev;
    kern_return_t kr;
    int direct_ok = 0, tunnel_ok = 0;
    int tunnel_selector = -1;
    int bo_ok = 0;
    uint32_t s;

    service = IOServiceGetMatchingService(kIOMainPortDefault,
                                          IOServiceMatching("AGXAccelerator"));
    if (service == IO_OBJECT_NULL) {
        printf("FAIL: AGXAccelerator service not found\n");
        return 2;
    }
    printf("SERVICE: AGXAccelerator present\n");

    kr = IOServiceOpen(service, mach_task_self(), 0x4147u, &conn);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) {
        printf("FAIL: IOServiceOpen(0x4147) kr=%#x (%s)\n", kr, kr_name(kr));
        return 2;
    }
    printf("OPEN: type 0x4147 OK\n");

    /* Direct selectors: the kernel's published ABI methods. */
    memset(&params, 0, sizeof(params));
    kr = call_direct(conn, kNmQuery, NULL, 0, &params, sizeof(params));
    if (kr == KERN_SUCCESS && params.abi_version == NM_ABI_VERSION) {
        print_params("direct", &params);
        memset(&dev, 0, sizeof(dev));
        kr = call_direct(conn, kNmGetDeviceInfo, NULL, 0, &dev, sizeof(dev));
        if (kr == KERN_SUCCESS) {
            print_device("direct", &dev);
            direct_ok = 1;
            bo_ok = try_bo(conn, 0, 0, &dev);
        } else {
            printf("DEVICE direct: FAIL kr=%#x (%s)\n", kr, kr_name(kr));
        }
    } else {
        printf("QUERY direct: FAIL kr=%#x (%s) abi=%u\n", kr, kr_name(kr), params.abi_version);
    }

    /* NTNL tunnel: the transport NativeMetal currently uses. */
    for (s = 0; s < 256; s++) {
        if (call_tunnel(conn, s, 0xffffffffu, NULL, 0, NULL, 0) == KERN_SUCCESS) {
            tunnel_selector = (int)s;
            break;
        }
    }
    if (tunnel_selector < 0) {
        printf("TUNNEL: no admitted selector answered the NTNL probe\n");
    } else {
        printf("TUNNEL: selector %d admitted\n", tunnel_selector);
        memset(&params, 0, sizeof(params));
        kr = call_tunnel(conn, (uint32_t)tunnel_selector, kNmQuery, NULL, 0,
                         &params, sizeof(params));
        if (kr == KERN_SUCCESS && params.abi_version == NM_ABI_VERSION) {
            print_params("tunnel", &params);
            memset(&dev, 0, sizeof(dev));
            kr = call_tunnel(conn, (uint32_t)tunnel_selector, kNmGetDeviceInfo,
                             NULL, 0, &dev, sizeof(dev));
            if (kr == KERN_SUCCESS) {
                print_device("tunnel", &dev);
                tunnel_ok = 1;
                bo_ok = bo_ok || try_bo(conn, 1, (uint32_t)tunnel_selector, &dev);
            } else {
                printf("DEVICE tunnel: FAIL kr=%#x (%s)\n", kr, kr_name(kr));
            }
        } else {
            printf("QUERY tunnel: FAIL kr=%#x (%s) abi=%u\n", kr, kr_name(kr),
                   params.abi_version);
        }
    }

    IOServiceClose(conn);

    if (direct_ok || tunnel_ok) {
        printf("PASS: NativeAdreno ABI v2 reachable (%s%s%s); BO round-trip %s\n",
               direct_ok ? "direct" : "", direct_ok && tunnel_ok ? "+" : "",
               tunnel_ok ? "tunnel" : "", bo_ok ? "OK" : "FAIL");
        return 0;
    }
    printf("FAIL: neither direct nor tunnel ABI v2 Query succeeded\n");
    return 1;
}
