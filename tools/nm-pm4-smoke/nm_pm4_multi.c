// SPDX-License-Identifier: BSD-2-Clause-Patent
// D4: standalone multi-primitive A830 PM4 smoke test.
// Four INDEPENDENT tests, each with its own IB/BO set, submitted via the D1-
// proven direct NativeAdrenoABI v2 selectors, with CPU readback verification:
//   T1 A2D clear   : framebuffer must change from 0xAA to the clear pattern
//   T2 CP_MEM_WRITE fill : dst must become 0xDEADBEEF repeated
//   T3 CP_MEM_TO_MEM copy: dst must equal the known src pattern
//   T4 CP_REG_TO_MEM timestamp: dst 64-bit counter must become nonzero
// No Metal plugin is loaded; WindowServer and /System files are untouched.

#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_error.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "a830_multi_ib.h"
#include "f2_triangle_data.h"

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

static int g_pass = 0, g_fail = 0;

static const char *kr_name(kern_return_t kr)
{
    return mach_error_string(kr) ? mach_error_string(kr) : "unknown";
}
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
    if (kr != KERN_SUCCESS || r.handle == 0) {
        printf("  FAIL BoAlloc(%llu) kr=%#x (%s)\n", (unsigned long long)bytes, kr, kr_name(kr));
        return -1;
    }
    *h = r.handle; return 0;
}
static int map_bo(io_connect_t c, uint64_t h, uint64_t want, uint64_t *iova)
{
    struct nm_bo_map m; struct nm_bo_map_reply r; kern_return_t kr;
    memset(&m, 0, sizeof(m)); memset(&r, 0, sizeof(r));
    m.handle = h; m.iova = want; m.perms = 3; m.writeback = 0; m.shareability = 3;
    kr = call(c, kNmBoMap, &m, sizeof(m), &r, sizeof(r));
    if (kr != KERN_SUCCESS || r.iova != want) {
        printf("  FAIL BoMap(%#llx) kr=%#x (%s) got=%#llx\n",
               (unsigned long long)want, kr, kr_name(kr), (unsigned long long)r.iova);
        return -1;
    }
    *iova = r.iova; return 0;
}
static int cpu_map(io_connect_t c, uint64_t h, uint32_t *token,
                   mach_vm_address_t *addr, mach_vm_size_t *bytes)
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
    if (token) {
        struct nm_cpu_unmap u; memset(&u, 0, sizeof(u));
        u.handle = h; u.token = token;
        call(c, kNmBoCpuUnmap, &u, sizeof(u), NULL, 0);
    }
}
static void free_bo(io_connect_t c, uint64_t h)
{
    if (!h) return;
    struct nm_bo_free f; memset(&f, 0, sizeof(f)); f.handle = h;
    call(c, kNmBoFree, &f, sizeof(f), NULL, 0);
}
static int submit_ib(io_connect_t c, uint64_t queue, uint64_t ibh, uint64_t ib_iova,
                     uint64_t ib_bytes, uint64_t *faults)
{
    struct nm_submit s; struct nm_submit_reply fr; struct nm_wait_fence w;
    struct nm_status st; kern_return_t kr;
    memset(&s, 0, sizeof(s)); memset(&fr, 0, sizeof(fr));
    memset(&w, 0, sizeof(w)); memset(&st, 0, sizeof(st));
    s.buffer_count = 1; s.queue = queue;
    s.buffers[0].handle = ibh; s.buffers[0].iova = ib_iova; s.buffers[0].bytes = ib_bytes;
    kr = call(c, kNmSubmit, &s, sizeof(s), &fr, sizeof(fr));
    if (kr != KERN_SUCCESS || fr.fence == 0) {
        printf("  FAIL Submit kr=%#x (%s) fence=%llu\n", kr, kr_name(kr),
               (unsigned long long)fr.fence);
        return -1;
    }
    w.fence = fr.fence; w.timeout_ns = 2000000000ULL;
    kr = call(c, kNmWaitFence, &w, sizeof(w), NULL, 0);
    if (kr != KERN_SUCCESS) { printf("  FAIL WaitFence kr=%#x (%s)\n", kr, kr_name(kr)); return -1; }
    call(c, kNmGetStatus, NULL, 0, &st, sizeof(st));
    *faults = st.faults;
    if (st.faults != 0) { printf("  FAIL GPU faults=%llu suspends=%llu\n",
                                (unsigned long long)st.faults, (unsigned long long)st.suspends); return -1; }
    printf("  submit fence=%llu faults=%llu suspends=%llu\n",
           (unsigned long long)fr.fence, (unsigned long long)st.faults,
           (unsigned long long)st.suspends);
    return 0;
}
static void report(const char *name, int ok)
{
    printf("TEST %s: %s\n", name, ok ? "PASS" : "FAIL");
    if (ok) ++g_pass; else ++g_fail;
}

int main(void)
{
    io_service_t service = IO_OBJECT_NULL;
    io_connect_t conn = IO_OBJECT_NULL;
    struct nm_params params; struct nm_device_info dev;
    struct nm_queue q; struct nm_queue_reply qr;
    kern_return_t kr;
    uint64_t va_base;
    int rc = 1;

    memset(&params, 0, sizeof(params)); memset(&dev, 0, sizeof(dev));
    memset(&q, 0, sizeof(q)); memset(&qr, 0, sizeof(qr));

    service = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (service == IO_OBJECT_NULL) { printf("FAIL: AGXAccelerator not found\n"); return 2; }
    kr = IOServiceOpen(service, mach_task_self(), 0x4147u, &conn);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) {
        printf("FAIL: IOServiceOpen(0x4147) kr=%#x (%s)\n", kr, kr_name(kr)); return 2;
    }
    printf("SERVICE: AGXAccelerator OPEN 0x4147 OK\n");

    kr = call(conn, kNmQuery, NULL, 0, &params, sizeof(params));
    printf("QUERY: kr=%#x abi=%u input_bits=%u output_bits=%u flags=0x%x\n",
           kr, params.abi_version, params.input_bits, params.output_bits, params.flags);
    kr = call(conn, kNmGetDeviceInfo, NULL, 0, &dev, sizeof(dev));
    printf("DEVICE: kr=%#x chip_id=0x%08x gmem=%u KiB va=%#llx+%#llx\n",
           kr, dev.chip_id, dev.gmem_bytes >> 10,
           (unsigned long long)dev.va_start, (unsigned long long)dev.va_size);
    va_base = dev.va_start;

    kr = call(conn, kNmCreateQueue, &q, sizeof(q), &qr, sizeof(qr));
    if (kr != KERN_SUCCESS || qr.queue == 0) { printf("FAIL CreateQueue kr=%#x\n", kr); goto out; }

    /* ================= T1: A2D clear ================= */
    {
        uint64_t ibh = 0, fbh = 0, ibiova = 0, fbiova = 0;
        uint32_t ibtok = 0, fbtok = 0;
        mach_vm_address_t iba = 0, fba = 0; mach_vm_size_t ibb = 0, fbb = 0;
        uint64_t faults = 0; int patched = 0, changed = 0; size_t i; int j;
        printf("T1: A2D clear (64x64 BGRA8)\n");
        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 16384, &fbh)) goto t1_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, fbh, va_base + 0x200000ULL, &fbiova)) goto t1_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, fbh, &fbtok, &fba, &fbb)) goto t1_done;
        for (i = 0; i < g_ib_clear_COUNT; ++i) {
            uint32_t w = g_ib_clear[i];
            if (w == 0x50000000u) { w = (uint32_t)fbiova; ++patched; }
            if (w == 0x11000001u) { w = (uint32_t)(fbiova >> 32); ++patched; }
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        printf("  patched=%d ib=%u dwords\n", patched, g_ib_clear_COUNT);
        memset((void *)(uintptr_t)fba, 0xAA, (size_t)fbb);
        if (patched != 2 || submit_ib(conn, qr.queue, ibh, ibiova, g_ib_clear_COUNT * 4, &faults)) goto t1_done;
        {
            const unsigned char *p = (const unsigned char *)(uintptr_t)fba;
            printf("  pixels:"); for (j = 0; j < 16; ++j) printf(" %02x", p[j]); printf("\n");
            for (j = 0; j < 16; ++j) if (p[j] != 0xAA) ++changed;
        }
    t1_done:
        report("A2D_CLEAR", changed >= 12);
        cpu_unmap(conn, fbh, fbtok, fba); cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, fbh); free_bo(conn, ibh);
    }

    /* ================= T2: CP_MEM_WRITE fill ================= */
    {
        uint64_t ibh = 0, dbh = 0, ibiova = 0, diova = 0;
        uint32_t ibtok = 0, dbtok = 0;
        mach_vm_address_t iba = 0, dba = 0; mach_vm_size_t ibb = 0, dbb = 0;
        uint64_t faults = 0; int patched = 0, ok = 0; size_t i; uint32_t *dw;
        printf("T2: CP_MEM_WRITE fill (256 B = 0xDEADBEEF)\n");
        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 16384, &dbh)) goto t2_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, dbh, va_base + 0x300000ULL, &diova)) goto t2_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, dbh, &dbtok, &dba, &dbb)) goto t2_done;
        for (i = 0; i < g_ib_fill_COUNT; ++i) {
            uint32_t w = g_ib_fill[i];
            if (w == 0x51000000u) { w = (uint32_t)diova; ++patched; }
            if (w == 0x11000002u) { w = (uint32_t)(diova >> 32); ++patched; }
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        memset((void *)(uintptr_t)dba, 0x00, (size_t)dbb);
        printf("  patched=%d ib=%u dwords\n", patched, g_ib_fill_COUNT);
        if (patched != 2 || submit_ib(conn, qr.queue, ibh, ibiova, g_ib_fill_COUNT * 4, &faults)) goto t2_done;
        dw = (uint32_t *)(uintptr_t)dba;
        printf("  words[0..3]=%08x %08x %08x %08x\n", dw[0], dw[1], dw[2], dw[3]);
        ok = 1; for (i = 0; i < 64; ++i) if (dw[i] != 0xDEADBEEFu) { ok = 0; break; }
    t2_done:
        report("MEM_WRITE_FILL", ok);
        cpu_unmap(conn, dbh, dbtok, dba); cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, dbh); free_bo(conn, ibh);
    }

    /* ================= T3: CP_MEM_TO_MEM copy ================= */
    {
        uint64_t ibh = 0, sbh = 0, dbh = 0, ibiova = 0, siova = 0, diova = 0;
        uint32_t ibtok = 0, sbtok = 0, dbtok = 0;
        mach_vm_address_t iba = 0, sba = 0, dba = 0;
        mach_vm_size_t ibb = 0, sbb = 0, dbb = 0;
        uint64_t faults = 0; int lo_patch = 0, hi_patch = 0, ok = 0; size_t i; uint32_t k;
        uint32_t *src, *dst;
        printf("T3: CP_MEM_TO_MEM copy (256 B)\n");
        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 16384, &sbh) || alloc_bo(conn, 16384, &dbh)) goto t3_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, sbh, va_base + 0x400000ULL, &siova) ||
            map_bo(conn, dbh, va_base + 0x500000ULL, &diova)) goto t3_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, sbh, &sbtok, &sba, &sbb) ||
            cpu_map(conn, dbh, &dbtok, &dba, &dbb)) goto t3_done;
        src = (uint32_t *)(uintptr_t)sba; dst = (uint32_t *)(uintptr_t)dba;
        for (i = 0; i < 64; ++i) src[i] = 0x10000000u | (uint32_t)i;
        memset(dst, 0x00, (size_t)dbb);
        for (i = 0; i < g_ib_copy_COUNT; ++i) {
            uint32_t w = g_ib_copy[i];
            /* lo base + k*4 for src and dst */
            if (w >= 0x52000000u && w < 0x52000000u + 64u * 4u) {
                w = (uint32_t)siova + (w - 0x52000000u); ++lo_patch;
            } else if (w >= 0x53000000u && w < 0x53000000u + 64u * 4u) {
                w = (uint32_t)diova + (w - 0x53000000u); ++lo_patch;
            } else if (w == 0x11000003u) { w = (uint32_t)(siova >> 32); ++hi_patch; }
            else if (w == 0x11000004u) { w = (uint32_t)(diova >> 32); ++hi_patch; }
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        printf("  lo_patch=%d hi_patch=%d ib=%u dwords\n", lo_patch, hi_patch, g_ib_copy_COUNT);
        if (lo_patch != 128 || hi_patch != 128 ||
            submit_ib(conn, qr.queue, ibh, ibiova, g_ib_copy_COUNT * 4, &faults)) goto t3_done;
        printf("  dst[0..3]=%08x %08x %08x %08x\n", dst[0], dst[1], dst[2], dst[3]);
        ok = 1; for (k = 0; k < 64; ++k) if (dst[k] != (0x10000000u | k)) { ok = 0; break; }
    t3_done:
        report("MEM_TO_MEM_COPY", ok);
        cpu_unmap(conn, dbh, dbtok, dba); cpu_unmap(conn, sbh, sbtok, sba);
        cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, dbh); free_bo(conn, sbh); free_bo(conn, ibh);
    }

    /* ================= T4: CP_REG_TO_MEM timestamp ================= */
    {
        uint64_t ibh = 0, dbh = 0, ibiova = 0, diova = 0;
        uint32_t ibtok = 0, dbtok = 0;
        mach_vm_address_t iba = 0, dba = 0; mach_vm_size_t ibb = 0, dbb = 0;
        uint64_t faults = 0, stamp = 0; int patched = 0; size_t i;
        printf("T4: CP_REG_TO_MEM timestamp write\n");
        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 16384, &dbh)) goto t4_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, dbh, va_base + 0x600000ULL, &diova)) goto t4_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, dbh, &dbtok, &dba, &dbb)) goto t4_done;
        for (i = 0; i < g_ib_timestamp_COUNT; ++i) {
            uint32_t w = g_ib_timestamp[i];
            if (w == 0x54000000u) { w = (uint32_t)diova; ++patched; }
            if (w == 0x11000005u) { w = (uint32_t)(diova >> 32); ++patched; }
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        memset((void *)(uintptr_t)dba, 0x00, (size_t)dbb);
        printf("  patched=%d ib=%u dwords\n", patched, g_ib_timestamp_COUNT);
        if (patched != 2 || submit_ib(conn, qr.queue, ibh, ibiova, g_ib_timestamp_COUNT * 4, &faults)) goto t4_done;
        memcpy(&stamp, (void *)(uintptr_t)dba, sizeof(stamp));
        printf("  timestamp=0x%llx\n", (unsigned long long)stamp);
    t4_done:
        report("TIMESTAMP_WRITE", stamp != 0);
        cpu_unmap(conn, dbh, dbtok, dba); cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, dbh); free_bo(conn, ibh);
    }

    /* ================= T5: sysmem 3D triangle (cross-gen F2 IR3 shaders) ================= */
    {
        uint64_t ibh = 0, sh = 0, vh = 0, rh = 0;
        uint64_t ibiova = 0, siova = 0, viova = 0, riova = 0;
        uint32_t ibtok = 0, stok = 0, vtok = 0, rtok = 0;
        mach_vm_address_t iba = 0, sa = 0, va = 0, ra = 0;
        mach_vm_size_t ibb = 0, sb = 0, vb = 0, rb = 0;
        uint64_t faults = 0; int pl = 0, ph = 0; size_t i; int center_ok = 0;
        const unsigned char *px;
        printf("T5: sysmem 3D triangle (cross-gen A740 IR3 shaders on A830)\n");
        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 16384, &sh) ||
            alloc_bo(conn, 16384, &vh) || alloc_bo(conn, 16384, &rh)) goto t5_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, sh,  va_base + 0x700000ULL, &siova) ||
            map_bo(conn, vh,  va_base + 0x800000ULL, &viova) ||
            map_bo(conn, rh,  va_base + 0x900000ULL, &riova)) goto t5_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, sh,  &stok, &sa, &sb) ||
            cpu_map(conn, vh,  &vtok, &va, &vb) ||
            cpu_map(conn, rh,  &rtok, &ra, &rb)) goto t5_done;
        /* shader BO: VS at +0, FS at +0x100 */
        memset((void *)(uintptr_t)sa, 0, (size_t)sb);
        memcpy((void *)(uintptr_t)sa, g_f2_vs_vfd_var, g_f2_vs_len);
        memcpy((void *)(unsigned char *)(uintptr_t)sa + 0x100, g_f2_fs_var_bary, g_f2_fs_len);
        /* vertex BO at +0, rest zero */
        memset((void *)(uintptr_t)va, 0, (size_t)vb);
        memcpy((void *)(uintptr_t)va, g_triangle_verts, g_triangle_verts_len);
        /* RT: mark with 0x5A so we can see clear+draw effect */
        memset((void *)(uintptr_t)ra, 0x5A, (size_t)rb);
        /* patch IB sentinels */
        for (i = 0; i < g_ib_triangle_COUNT; ++i) {
            uint32_t w = g_ib_triangle[i];
            if (w == 0x56000000u) { w = (uint32_t)siova; ++pl; }            /* VS lo */
            else if (w == 0x56000100u) { w = (uint32_t)siova + 0x100u; ++pl; } /* PS lo */
            else if (w == 0x12000001u) { w = (uint32_t)(siova >> 32); ++ph; }/* shader hi x2 */
            else if (w == 0x57000000u) { w = (uint32_t)viova; ++pl; }        /* vertex lo */
            else if (w == 0x12000002u) { w = (uint32_t)(viova >> 32); ++ph; }/* vertex hi */
            else if (w == 0x58000000u) { w = (uint32_t)riova; ++pl; }        /* RT lo x2 */
            else if (w == 0x12000003u) { w = (uint32_t)(riova >> 32); ++ph; }/* RT hi x2 */
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        printf("  lo_patch=%d hi_patch=%d ib=%u dwords\n", pl, ph, g_ib_triangle_COUNT);
        /* expect lo: VS+PS+vertex+RTx2=5, hi: shader x2+vertex+RTx2=5 */
        if (pl != 5 || ph != 5 ||
            submit_ib(conn, qr.queue, ibh, ibiova, g_ib_triangle_COUNT * 4, &faults)) goto t5_done;
        px = (const unsigned char *)(uintptr_t)ra;
        printf("  RT row32:"); for (i = 16; i < 32; ++i) printf(" %02x", px[32*256 + i]); printf("\n");
        printf("  center(32,32)=%02x %02x %02x %02x\n",
               px[32*256+32*4+0], px[32*256+32*4+1], px[32*256+32*4+2], px[32*256+32*4+3]);
        /* Scan whole 64x64 RT: count pixels that differ from blue background (B=ff,G=00,R=00). */
        {
            int nonbg = 0, minx = 999, maxx = -1, miny = 999, maxy = -1;
            unsigned int hist[4] = {0};
            for (int y = 0; y < 64; ++y) for (int x = 0; x < 64; ++x) {
                const unsigned char *c = px + y*256 + x*4;
                if (!(c[0] == 0xff && c[1] == 0x00 && c[2] == 0x00 && c[3] == 0xff)) {
                    ++nonbg; if (x<minx)minx=x; if(x>maxx)maxx=x; if(y<miny)miny=y; if(y>maxy)maxy=y;
                    if (c[1] > 0x80) hist[0]++; /* green-ish (expected FS color) */
                    if (c[0] > 0x80 && c[2] > 0x80) hist[1]++; /* magenta-ish */
                    if (c[0] < 0x40 && c[1] < 0x40 && c[2] > 0x80) hist[2]++; /* other blue */
                    hist[3]++;
                }
            }
            printf("  scan: nonbg=%d bbox=(%d,%d)-(%d,%d) greenish=%u magenta=%u otherblue=%u\n",
                   nonbg, minx, miny, maxx, maxy, hist[0], hist[1], hist[2]);
        }
        /* expect BGRA ~ (64,255,0,255) for inside triangle; allow tolerance */
        {
            const unsigned char *c = px + 32*256 + 32*4;
            center_ok = (c[0] > 32 && c[1] > 200 && c[2] < 64 && c[3] > 200);
        }
        report("TRIANGLE_3D", center_ok);
    t5_done:
        cpu_unmap(conn, rh, rtok, ra); cpu_unmap(conn, vh, vtok, va);
        cpu_unmap(conn, sh, stok, sa); cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, rh); free_bo(conn, vh); free_bo(conn, sh); free_bo(conn, ibh);
    }

    rc = (g_fail == 0 && g_pass == 5) ? 0 : 1;

out:
    if (qr.queue) call(conn, kNmCloseQueue, &qr, sizeof(qr), NULL, 0);
    if (conn != IO_OBJECT_NULL) IOServiceClose(conn);
    printf("SUMMARY: %d PASS, %d FAIL -> %s\n", g_pass, g_fail, rc == 0 ? "ALL PASS" : "FAIL");
    return rc;
}
