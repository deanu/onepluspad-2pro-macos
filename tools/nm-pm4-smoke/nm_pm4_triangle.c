// SPDX-License-Identifier: BSD-2-Clause-Patent
// D4: A830-native 3D triangle smoke test.
// Submits a real IR3 VS/FS pair compiled from GLSL by spirv2ir3_a830 (no
// metallib / no cross-gen assets) to draw one triangle into a sysmem RT, then
// reads back pixels via the direct NativeAdrenoABI v2 transport.
//   VS: vec4 position attribute -> gl_Position
//   FS: constant green (0,1,0,1)
// Expected: inside-triangle pixels BGRA ~ (0,255,0,255) over blue background.

#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_error.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "a830_triangle_ib.h"
#include "tri2_vs_ir3.h"
#include "tri_fs_ir3.h"

#define NM_MAX_BUFFERS 128u

enum {
    kNmQuery = 1, kNmBoAlloc = 2, kNmBoMap = 3, kNmBoFree = 4,
    kNmSubmit = 5, kNmWaitFence = 6, kNmGetStatus = 8,
    kNmCreateQueue = 11, kNmCloseQueue = 12,
    kNmBoCpuMap = 13, kNmBoCpuUnmap = 14, kNmGetDeviceInfo = 15
};

struct nm_params { uint32_t abi_version, input_bits, output_bits, flags; uint64_t max_bo_bytes; };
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

static const char *kr_name(kern_return_t kr) { return mach_error_string(kr) ? mach_error_string(kr) : "unknown"; }
static int call(io_connect_t c, uint32_t m, const void *in, size_t is, void *out, size_t os)
{
    size_t n = os;
    return IOConnectCallStructMethod(c, m, in, is, os ? out : NULL, os ? &n : NULL);
}
static int alloc_bo(io_connect_t c, uint64_t bytes, uint64_t *h)
{
    struct nm_bo_alloc a; struct nm_bo_alloc_reply r; kern_return_t kr;
    memset(&a, 0, sizeof(a)); memset(&r, 0, sizeof(r));
    a.bytes = bytes; a.align_log2 = 12; a.contiguous = 0;
    kr = call(c, kNmBoAlloc, &a, sizeof(a), &r, sizeof(r));
    if (kr != KERN_SUCCESS || r.handle == 0) { printf("  FAIL BoAlloc(%llu) kr=%#x (%s)\n", (unsigned long long)bytes, kr, kr_name(kr)); return -1; }
    *h = r.handle; return 0;
}
static int map_bo(io_connect_t c, uint64_t h, uint64_t want, uint64_t *iova)
{
    struct nm_bo_map m; struct nm_bo_map_reply r; kern_return_t kr;
    memset(&m, 0, sizeof(m)); memset(&r, 0, sizeof(r));
    m.handle = h; m.iova = want; m.perms = 3; m.writeback = 0; m.shareability = 3;
    kr = call(c, kNmBoMap, &m, sizeof(m), &r, sizeof(r));
    if (kr != KERN_SUCCESS || r.iova != want) { printf("  FAIL BoMap(%#llx) kr=%#x (%s) got=%#llx\n", (unsigned long long)want, kr, kr_name(kr), (unsigned long long)r.iova); return -1; }
    *iova = r.iova; return 0;
}
static int cpu_map(io_connect_t c, uint64_t h, uint32_t *token, mach_vm_address_t *addr, mach_vm_size_t *bytes)
{
    struct nm_cpu_map req; struct nm_cpu_map_reply rep; kern_return_t kr;
    memset(&req, 0, sizeof(req)); memset(&rep, 0, sizeof(rep));
    req.handle = h;
    kr = call(c, kNmBoCpuMap, &req, sizeof(req), &rep, sizeof(rep));
    if (kr != KERN_SUCCESS) { printf("  FAIL BoCpuMap kr=%#x\n", kr); return -1; }
    kr = IOConnectMapMemory64(c, rep.token, mach_task_self(), addr, bytes, kIOMapAnywhere);
    if (kr != KERN_SUCCESS) { printf("  FAIL MapMemory64 kr=%#x\n", kr); return -1; }
    *token = rep.token; return 0;
}
static void cpu_unmap(io_connect_t c, uint64_t h, uint32_t token, mach_vm_address_t addr)
{
    if (addr) IOConnectUnmapMemory64(c, token, mach_task_self(), addr);
    if (token) { struct nm_cpu_unmap u; memset(&u, 0, sizeof(u)); u.handle = h; u.token = token; call(c, kNmBoCpuUnmap, &u, sizeof(u), NULL, 0); }
}
static void free_bo(io_connect_t c, uint64_t h)
{
    if (!h) return;
    struct nm_bo_free f; memset(&f, 0, sizeof(f)); f.handle = h;
    call(c, kNmBoFree, &f, sizeof(f), NULL, 0);
}
static int submit_ib(io_connect_t c, uint64_t queue, uint64_t ibh, uint64_t ib_iova, uint64_t ib_bytes, uint64_t *faults, uint64_t *suspends)
{
    struct nm_submit s; struct nm_submit_reply fr; struct nm_wait_fence w; struct nm_status st; kern_return_t kr;
    memset(&s, 0, sizeof(s)); memset(&fr, 0, sizeof(fr)); memset(&w, 0, sizeof(w)); memset(&st, 0, sizeof(st));
    s.buffer_count = 1; s.queue = queue;
    s.buffers[0].handle = ibh; s.buffers[0].iova = ib_iova; s.buffers[0].bytes = ib_bytes;
    kr = call(c, kNmSubmit, &s, sizeof(s), &fr, sizeof(fr));
    if (kr != KERN_SUCCESS || fr.fence == 0) { printf("  FAIL Submit kr=%#x (%s) fence=%llu\n", kr, kr_name(kr), (unsigned long long)fr.fence); return -1; }
    w.fence = fr.fence; w.timeout_ns = 2000000000ULL;
    kr = call(c, kNmWaitFence, &w, sizeof(w), NULL, 0);
    if (kr != KERN_SUCCESS) { printf("  FAIL WaitFence kr=%#x (%s)\n", kr, kr_name(kr)); return -1; }
    call(c, kNmGetStatus, NULL, 0, &st, sizeof(st));
    *faults = st.faults; *suspends = st.suspends;
    printf("  submit fence=%llu faults=%llu suspends=%llu\n", (unsigned long long)fr.fence, (unsigned long long)st.faults, (unsigned long long)st.suspends);
    return (st.faults == 0) ? 0 : -1;
}

// Three vertices at 40-byte stride (pos vec4 @0, color vec4 @16, uv vec2 @32),
// matching the T5-proven VFD fetch config. NDC triangle over the 64x64 RT.
struct nm_tri_vert { float pos[4]; float color[4]; float uv[2]; }; // 40B, matches VFD stride
static const struct nm_tri_vert kVerts[3] = {
    { { -0.9f, -0.9f, 0.0f, 1.0f }, { 0,1,0,1 }, {0,0} },
    { {  0.9f, -0.9f, 0.0f, 1.0f }, { 0,1,0,1 }, {1,0} },
    { {  0.0f,  0.9f, 0.0f, 1.0f }, { 0,1,0,1 }, {0.5f,1} },
};

int main(void)
{
    io_service_t service = IO_OBJECT_NULL;
    io_connect_t conn = IO_OBJECT_NULL;
    struct nm_params params; struct nm_device_info dev;
    struct nm_queue q; struct nm_queue_reply qr;
    kern_return_t kr;
    uint64_t va_base;
    int rc = 1, ok = 0;

    memset(&params, 0, sizeof(params)); memset(&dev, 0, sizeof(dev));
    memset(&q, 0, sizeof(q)); memset(&qr, 0, sizeof(qr));

    service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (service == IO_OBJECT_NULL) { printf("FAIL: AGXAccelerator not found\n"); return 2; }
    kr = IOServiceOpen(service, mach_task_self(), 0x4147u, &conn);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) { printf("FAIL: IOServiceOpen(0x4147) kr=%#x (%s)\n", kr, kr_name(kr)); return 2; }
    printf("SERVICE: AGXAccelerator OPEN 0x4147 OK\n");

    kr = call(conn, kNmQuery, NULL, 0, &params, sizeof(params));
    printf("QUERY: kr=%#x abi=%u\n", kr, params.abi_version);
    kr = call(conn, kNmGetDeviceInfo, NULL, 0, &dev, sizeof(dev));
    printf("DEVICE: kr=%#x chip_id=0x%08x va=%#llx+%#llx\n", kr, dev.chip_id, (unsigned long long)dev.va_start, (unsigned long long)dev.va_size);
    va_base = dev.va_start;

    kr = call(conn, kNmCreateQueue, &q, sizeof(q), &qr, sizeof(qr));
    if (kr != KERN_SUCCESS || qr.queue == 0) { printf("FAIL CreateQueue kr=%#x\n", kr); goto out; }

    {
        uint64_t ibh = 0, sh = 0, vh = 0, rh = 0;
        uint64_t ibiova = 0, siova = 0, viova = 0, riova = 0;
        uint32_t ibtok = 0, stok = 0, vtok = 0, rtok = 0;
        mach_vm_address_t iba = 0, sa = 0, va = 0, ra = 0;
        mach_vm_size_t ibb = 0, sb = 0, vb = 0, rb = 0;
        uint64_t faults = 0, suspends = 0;
        int pl = 0, ph = 0; size_t i;
        const unsigned char *px;

        printf("TRI: A830-native triangle (VS %uB + FS %uB)\n", g_tri2_vs_ir3_COUNT, g_tri_fs_ir3_COUNT);
        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 16384, &sh) ||
            alloc_bo(conn, 16384, &vh) || alloc_bo(conn, 16384, &rh)) goto tri_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, sh,  va_base + 0x700000ULL, &siova) ||
            map_bo(conn, vh,  va_base + 0x800000ULL, &viova) ||
            map_bo(conn, rh,  va_base + 0x900000ULL, &riova)) goto tri_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, sh,  &stok, &sa, &sb) ||
            cpu_map(conn, vh,  &vtok, &va, &vb) ||
            cpu_map(conn, rh,  &rtok, &ra, &rb)) goto tri_done;

        // Shader BO: VS at +0, FS at +0x100.
        memset((void *)(uintptr_t)sa, 0, (size_t)sb);
        memcpy((void *)(uintptr_t)sa, g_tri2_vs_ir3, g_tri2_vs_ir3_COUNT);
        memcpy((void *)(unsigned char *)(uintptr_t)sa + 0x100, g_tri_fs_ir3, g_tri_fs_ir3_COUNT);
        // Vertex BO: 3 vec4 positions, rest zero.
        memset((void *)(uintptr_t)va, 0, (size_t)vb);
        memcpy((void *)(uintptr_t)va, kVerts, sizeof(kVerts));
        // RT: mark with 0x5A.
        memset((void *)(uintptr_t)ra, 0x5A, (size_t)rb);

        // Patch IB VA sentinels.
        for (i = 0; i < g_ib_triangle_native_COUNT; ++i) {
            uint32_t w = g_ib_triangle_native[i];
            if (w == 0x56000000u) { w = (uint32_t)siova; ++pl; }
            else if (w == 0x56000100u) { w = (uint32_t)siova + 0x100u; ++pl; }
            else if (w == 0x12000001u) { w = (uint32_t)(siova >> 32); ++ph; }
            else if (w == 0x57000000u) { w = (uint32_t)viova; ++pl; }
            else if (w == 0x12000002u) { w = (uint32_t)(viova >> 32); ++ph; }
            else if (w == 0x58000000u) { w = (uint32_t)riova; ++pl; }
            else if (w == 0x12000003u) { w = (uint32_t)(riova >> 32); ++ph; }
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        printf("  lo_patch=%d hi_patch=%d ib=%u dwords\n", pl, ph, g_ib_triangle_native_COUNT);
        if (pl != 5 || ph != 5 || submit_ib(conn, qr.queue, ibh, ibiova, g_ib_triangle_native_COUNT * 4, &faults, &suspends)) goto tri_done;

        // The ABI fence signals command completion, not DDR visibility of
        // GPU RT writes; give the shader/CCU writes time to land before CPU
        // readback. Without this, the RT reads back as stale background.
        usleep(100000);
        px = (const unsigned char *)(uintptr_t)ra;
        printf("  RT row32:");
        for (i = 16; i < 28; ++i) printf(" %02x", px[32*256 + i]);
        printf("\n");
        printf("  center(32,32)=%02x %02x %02x %02x\n",
               px[32*256+32*4+0], px[32*256+32*4+1], px[32*256+32*4+2], px[32*256+32*4+3]);
        {
            int nonbg = 0, greenish = 0, minx = 999, maxx = -1, miny = 999, maxy = -1;
            for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
                const unsigned char *c = px + y*256 + x*4;
                if (!(c[0] == 0xff && c[1] == 0x00 && c[2] == 0x00 && c[3] == 0xff)) {
                    ++nonbg; if (x<minx)minx=x; if(x>maxx)maxx=x; if(y<miny)miny=y; if(y>maxy)maxy=y;
                    if (c[1] > 0x80 && c[0] < 0x80 && c[2] < 0x80) ++greenish;
                }
            }
            printf("  scan: nonbg=%d bbox=(%d,%d)-(%d,%d) greenish=%d\n",
                   nonbg, minx, miny, maxx, maxy, greenish);
            // Pass only when the triangle interior is the exact FS color:
            // BGRA green = bytes (0x00,0xff,0x00,0xff).
            int exact_green = 0;
            for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
                const unsigned char *c = px + y*256 + x*4;
                if (c[0]==0x00 && c[1]==0xff && c[2]==0x00 && c[3]==0xff) ++exact_green;
            }
            printf("  exact_green=%d\n", exact_green);
            ok = (nonbg > 1000 && exact_green > 1000);
        }
    tri_done:
        printf("TEST TRIANGLE_A830_NATIVE: %s\n", ok ? "PASS" : "FAIL");
        if (ok) rc = 0;
        cpu_unmap(conn, rh, rtok, ra); cpu_unmap(conn, vh, vtok, va);
        cpu_unmap(conn, sh, stok, sa); cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, rh); free_bo(conn, vh); free_bo(conn, sh); free_bo(conn, ibh);
    }

out:
    call(conn, kNmCloseQueue, &q, sizeof(q), NULL, 0);
    IOConnectRelease(conn);
    return rc;
}
