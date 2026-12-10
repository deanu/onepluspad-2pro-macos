// SPDX-License-Identifier: BSD-2-Clause-Patent
// D4: A830-native compute shader smoke test.
// Submits a REAL IR3 compute shader (compiled from GLSL by spirv2ir3_a830, no
// metallib / Apple compiler) via the D1-proven direct NativeAdrenoABI v2 path.
//   Shader cs_imm: out_buf.data[0] = 0xCAFEBABE  (1 workgroup x 64 threads)
//   Descriptor: one 64B FMT6_16_UINT buffer descriptor at bindless slot 0.
// Verifies CPU readback of out[0] == 0xCAFEBABE with faults == 0, and that the
// rest of the out BO stays zero (the shader must not write anywhere else).
// No Metal plugin; WindowServer and /System files untouched.
//
// Usage: ./nm_pm4_cs

#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_error.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "a830_cs_ib.h"
#include "cs_imm_ir3.h"

#define NM_MAX_BUFFERS 128u
#define NM_DESC_TABLE_BYTES 64u
#define NM_OUT_BYTES 1024u      // the shader writes out[0] and nothing else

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

// A830 64B buffer descriptor packer (from pm4-a830/descriptors_a830.cpp).
// Declared with C linkage (the header wraps it in extern "C").
extern int nm_a830_pack_buffer_descriptor(uint64_t gpu_va, uint64_t size_bytes, uint32_t out_dwords[16]);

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
static int submit_ib(io_connect_t c, uint64_t queue, uint64_t ibh, uint64_t ib_iova, uint64_t ib_bytes,
                     uint64_t *faults, uint64_t *suspends)
{
    struct nm_submit s; struct nm_submit_reply fr; struct nm_wait_fence w; struct nm_status st; kern_return_t kr;
    memset(&s, 0, sizeof(s)); memset(&fr, 0, sizeof(fr)); memset(&w, 0, sizeof(w)); memset(&st, 0, sizeof(st));
    s.buffer_count = 1; s.queue = queue;
    s.buffers[0].handle = ibh; s.buffers[0].iova = ib_iova; s.buffers[0].bytes = ib_bytes;
    kr = call(c, kNmSubmit, &s, sizeof(s), &fr, sizeof(fr));
    if (kr != KERN_SUCCESS || fr.fence == 0) { printf("  FAIL Submit kr=%#x (%s) fence=%llu\n", kr, kr_name(kr), (unsigned long long)fr.fence); return -1; }
    w.fence = fr.fence; w.timeout_ns = 2000000000ULL;
    kr = call(c, kNmWaitFence, &w, sizeof(w), NULL, 0);
    if (kr != KERN_SUCCESS) {
        printf("  FAIL WaitFence kr=%#x (%s)\n", kr, kr_name(kr));
        call(c, kNmGetStatus, NULL, 0, &st, sizeof(st));
        *faults = st.faults; *suspends = st.suspends;
        printf("  faults=%llu suspends=%llu\n", (unsigned long long)st.faults, (unsigned long long)st.suspends);
        return -1;
    }
    // The fence does not guarantee DDR visibility for CPU readback (learned on the
    // triangle path): give the RT/CCU write path time to drain.
    usleep(100000);
    call(c, kNmGetStatus, NULL, 0, &st, sizeof(st));
    *faults = st.faults; *suspends = st.suspends;
    printf("  submit fence=%llu faults=%llu suspends=%llu\n", (unsigned long long)fr.fence, (unsigned long long)st.faults, (unsigned long long)st.suspends);
    return 0;
}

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
        uint64_t ibh = 0, shh = 0, deh = 0, ouh = 0;
        uint64_t ibiova = 0, shiova = 0, deiova = 0, ouiova = 0;
        uint32_t ibtok = 0, shtok = 0, detok = 0, outok = 0;
        mach_vm_address_t iba = 0, sha = 0, dea = 0, oua = 0;
        mach_vm_size_t ibb = 0, shb = 0, deb = 0, oub = 0;
        uint64_t faults = 0, suspends = 0;
        int sh_patch = 0, de_patch = 0, stray = 0; size_t i; uint32_t *dw; uint32_t desc[16];

        printf("CS: A830-native compute shader (cs_imm, IR3 %u bytes, IB %u dwords)\n",
               g_cs_imm_ir3_COUNT, g_ib_cs_COUNT);

        if (alloc_bo(conn, 4096, &ibh) || alloc_bo(conn, 4096, &shh) ||
            alloc_bo(conn, 16384, &deh) || alloc_bo(conn, 16384, &ouh)) goto cs_done;
        if (map_bo(conn, ibh, va_base + 0x100000ULL, &ibiova) ||
            map_bo(conn, shh, va_base + 0x600000ULL, &shiova) ||
            map_bo(conn, deh, va_base + 0x700000ULL, &deiova) ||
            map_bo(conn, ouh, va_base + 0x800000ULL, &ouiova)) goto cs_done;
        if (cpu_map(conn, ibh, &ibtok, &iba, &ibb) ||
            cpu_map(conn, shh, &shtok, &sha, &shb) ||
            cpu_map(conn, deh, &detok, &dea, &deb) ||
            cpu_map(conn, ouh, &outok, &oua, &oub)) goto cs_done;

        // turnip tu6_emit_xs(): binary_iova must be 128-byte aligned.
        if ((shiova & 0x7FULL) != 0ULL) { printf("  FAIL shader BO VA %#llx not 128B aligned\n", (unsigned long long)shiova); goto cs_done; }

        // Copy IR3 instruction stream into shader BO (SP_CS_BASE points here).
        memcpy((void *)(uintptr_t)sha, g_cs_imm_ir3, g_cs_imm_ir3_COUNT);
        // Zero-init the output so any GPU write is detectable.
        memset((void *)(uintptr_t)oua, 0x00, NM_OUT_BYTES);

        // Pack one 64B buffer descriptor at bindless slot 0 -> out BO VA.
        if (nm_a830_pack_buffer_descriptor(ouiova, NM_OUT_BYTES, desc) != 0) {
            printf("  FAIL pack_buffer_descriptor\n"); goto cs_done;
        }
        memcpy((void *)(uintptr_t)dea, desc, NM_DESC_TABLE_BYTES);

        printf("  shader_va=%#llx desc_va=%#llx out_va=%#llx\n",
               (unsigned long long)shiova, (unsigned long long)deiova, (unsigned long long)ouiova);
        printf("  desc[0..4]=%08x %08x %08x %08x %08x\n",
               desc[0], desc[1], desc[2], desc[3], desc[4]);

        // Patch the VA sentinels in the IB.
        for (i = 0; i < g_ib_cs_COUNT; ++i) {
            uint32_t w = g_ib_cs[i];
            if (w == 0x61000000u) { w = (uint32_t)shiova; ++sh_patch; }
            if (w == 0x13000001u) { w = (uint32_t)(shiova >> 32); ++sh_patch; }
            // Bindless base descriptor packs type nibble 0x3 (64B) into the
            // low VA word, so the lo sentinel is 0x62000003, not 0x62000000.
            if (w == 0x62000003u) { w = (uint32_t)deiova | 0x3u; ++de_patch; }
            if (w == 0x13000002u) { w = (uint32_t)(deiova >> 32); ++de_patch; }
            ((uint32_t *)(uintptr_t)iba)[i] = w;
        }
        printf("  patched shader=%d desc=%d ib=%u dwords\n", sh_patch, de_patch, g_ib_cs_COUNT);
        if (sh_patch != 2 || de_patch != 2) { printf("  FAIL sentinel patch count\n"); goto cs_done; }

        if (submit_ib(conn, qr.queue, ibh, ibiova, g_ib_cs_COUNT * 4, &faults, &suspends)) goto cs_done;

        dw = (uint32_t *)(uintptr_t)oua;
        printf("  out[0..3]=%08x %08x %08x %08x\n", dw[0], dw[1], dw[2], dw[3]);
        // The shader writes exactly one dword. Anything else non-zero means a
        // store landed at the wrong offset or with a wrong value.
        for (i = 1; i < NM_OUT_BYTES / 4; ++i) {
            if (dw[i] != 0u && stray++ < 8)
                printf("  STRAY out BO dword %zu (byte +0x%zx) = %08x\n", i, i * 4, dw[i]);
        }

        ok = (dw[0] == 0xCAFEBABEu) && (faults == 0) && (stray == 0);
        printf("  check: out[0]=%08x (expect cafebabe) faults=%llu stray=%d -> %s\n",
               dw[0], (unsigned long long)faults, stray, ok ? "OK" : "FAIL");

    cs_done:
        printf("TEST COMPUTE_CS_A830: %s\n", ok ? "PASS" : "FAIL");
        if (ok) rc = 0;
        cpu_unmap(conn, ouh, outok, oua); cpu_unmap(conn, deh, detok, dea);
        cpu_unmap(conn, shh, shtok, sha); cpu_unmap(conn, ibh, ibtok, iba);
        free_bo(conn, ouh); free_bo(conn, deh); free_bo(conn, shh); free_bo(conn, ibh);
    }

out:
    call(conn, kNmCloseQueue, &q, sizeof(q), NULL, 0);
    IOConnectRelease(conn);
    return rc;
}
