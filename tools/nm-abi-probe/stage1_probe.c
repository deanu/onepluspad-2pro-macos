// SPDX-License-Identifier: BSD-2-Clause-Patent
// Stage 1 device gate (roadmap section 3.1): a *read-only* probe of the Route 3 ABI additions.
//
// It never allocates a BO, never maps a GPU IB and never submits PM4, so a failure here cannot hang
// the GPU. It opens the existing AGXAccelerator user client, maps the two shared pages, and calls
// only methods whose kernel side is a pure state check or a bounded refusal.
//
// The discriminators against the old (pre-stage-1) kernel are deliberate:
//   * 'FN'  page: unchanged in this work; a failure means the baseline itself is broken.
//   * 'STAT' page: did not exist; kIOReturnNotFound / kIOReturnNotReady means stage 1.2 is absent.
//   * method 17 with TWO u32: old kernel's dispatch entry required DisplayHold's 16 B record, so
//     IOKit refused the size before reaching the core; the FIFO driver rejects a valid hint as unsupported.
//   * method 17 with 16 B op=NoteSync: proves DisplayHold still owns the other spelling of 17.
//   * method 18: a bounded note, kIOReturnSuccess proves the case reached NativeAdrenoUserClient.
//   * method 19: old kernel returned kIOReturnUnsupported for every well-sized record. Any other
//     answer (here BadArgument for a zero-buffer submit) proves submitManifest is live. A malformed
//     manifest must also be refused, never panic or block.
//   * method 20: still intentionally kIOReturnUnsupported; a success would be a surprise.
//
// Build on the device (macOS 27.3 / CommandLineTools):
//   clang -O2 -Wall -Wextra -o /tmp/stage1_probe stage1_probe.c
// Run as root after selecting native-gpu-backend=hybrid agx-nmv2=stage1_probe:
//   sudo /tmp/stage1_probe
// Exit 0 means every check passed; any other exit means stop and roll back.

#include <IOKit/IOKitLib.h>
#include <IOKit/IOReturn.h>
#include <mach/mach_error.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define NM_FN_TYPE   0x464Eu   /* 'FN'  */
#define NM_STAT_TYPE 0x53544154u /* 'STAT' */

#define NM_FN_MAGIC  ((uint32_t)'F' << 24 | (uint32_t)'N' << 16 | (uint32_t)'C' << 8 | (uint32_t)'1')
#define NM_STAT_MAGIC 0x41445253u /* 'ADRS' */

enum {
    kNmMethodSetPriority   = 17,
    kNmMethodNote          = 18,
    kNmMethodSubmitManifest = 19,
    kNmMethodGetSurfaceGen  = 20,

    kNmAbiMaxBuffers       = 128,
    kNmAbiMaxAccesses      = 40,
    kNmManifestFlagHas     = 1u << 0,
    kNmManifestFlagComplete = 1u << 1,
    kNmAccessRead          = 1u << 30,
    kNmNoteWords           = 30,
};

struct nm_submit_buffer { uint64_t handle, iova, bytes; };
struct nm_submit {
    uint32_t buffer_count, reserved;
    uint64_t queue, wait_fence, wait_timeout_ns;
    struct nm_submit_buffer buffers[kNmAbiMaxBuffers];
};
struct nm_access {
    uint64_t handle;
    uint32_t offset_pages, pages_and_flags;
    uint64_t cpu_tag;
};
struct nm_manifest {
    struct nm_submit base;
    uint32_t manifest_flags, access_count;
    uint64_t manifest_seq;
    struct nm_access accesses[kNmAbiMaxAccesses];
};
struct nm_note { uint32_t kind, count, words[kNmNoteWords]; };
struct nm_display_hold { uint64_t ticket; uint32_t op, reserved; };
struct nm_display_reply { uint64_t ticket; };

_Static_assert(sizeof(struct nm_submit) == 3104, "method 5/19 base layout");
_Static_assert(sizeof(struct nm_manifest) == 4080, "method 19 wire size");
_Static_assert(sizeof(struct nm_display_hold) == 16, "DisplayHold wire size");
_Static_assert(sizeof(struct nm_note) == 128, "method 18 wire size");

static int checks, failures;

static void check(int ok, const char *name, const char *detail)
{
    ++checks;
    if (!ok)
        ++failures;
    printf("%-18s %s%s\n", name, ok ? "OK" : "FAIL", detail ? detail : "");
}

static const char *kr_name(kern_return_t kr)
{
    static char buf[96];
    const char *s = mach_error_string((int)kr);
    snprintf(buf, sizeof(buf), "kr=%#x (%s)", (unsigned)kr, s ? s : "?");
    return buf;
}

static kern_return_t method(io_connect_t c, uint32_t m, const void *in, size_t in_bytes,
                            void *out, size_t out_bytes)
{
    size_t n = out_bytes;
    return IOConnectCallStructMethod(c, m, in, in_bytes, out_bytes ? out : NULL,
                                     out_bytes ? &n : NULL);
}

static void probe_fence_page(io_connect_t c)
{
    mach_vm_address_t addr = 0;
    mach_vm_size_t size = 0;
    kern_return_t kr = IOConnectMapMemory64(c, NM_FN_TYPE, mach_task_self(), &addr, &size,
                                            kIOMapAnywhere | kIOMapReadOnly);
    char detail[160];
    if (kr != KERN_SUCCESS || !addr || size < 24) {
        snprintf(detail, sizeof(detail), " %s size=%llu", kr_name(kr), (unsigned long long)size);
        check(0, "FN page", detail);
        return;
    }
    volatile const uint32_t *p = (volatile const uint32_t *)addr;
    uint32_t magic = p[0], version = p[1], retired = p[2], flags = p[3], epoch = p[4];
    snprintf(detail, sizeof(detail), " magic=%08x version=%u retired=%u flags=0x%x epoch=%u",
             magic, version, retired, flags, epoch);
    check(magic == NM_FN_MAGIC && version == 2 && epoch != 0, "FN page", detail);
    IOConnectUnmapMemory64(c, NM_FN_TYPE, mach_task_self(), addr);
}

static void probe_status_page(io_connect_t c, int scoped)
{
    mach_vm_address_t addr = 0;
    mach_vm_size_t size = 0;
    kern_return_t kr = IOConnectMapMemory64(c, NM_STAT_TYPE, mach_task_self(), &addr, &size,
                                            kIOMapAnywhere | kIOMapReadOnly);
    char detail[220];
    if (scoped) {
        /* The STAT page must be unmap-able in scoped mode.  Accept any refusal
         * (NotReady / BadArgument / NotFound): the kernel's clientMemoryForType
         * returns BadArgument here, and the ABI comment allows either NotFound
         * or NotReady as "stage 1.2 unavailable".  What matters is that no
         * status page is exposed, not the particular IOReturn spelling. */
        check(kr != KERN_SUCCESS && !addr, "scoped STAT unavailable", kr_name(kr));
        if (kr == KERN_SUCCESS) IOConnectUnmapMemory64(c, NM_STAT_TYPE, mach_task_self(), addr);
        return;
    }
    if (kr != KERN_SUCCESS || !addr || size < 64) {
        snprintf(detail, sizeof(detail), " %s size=%llu", kr_name(kr), (unsigned long long)size);
        check(0, "STAT page", detail);
        return;
    }
    volatile const uint32_t *p = (volatile const uint32_t *)addr;
    uint32_t s0 = p[2];                 /* seq: even = stable */
    uint32_t magic = p[0], version = p[1];
    uint32_t flags = p[3], submitted = p[4], retired = p[5], fault_epoch = p[8];
    uint32_t s1 = p[2];
    snprintf(detail, sizeof(detail),
             " magic=%08x version=%u seq=%u/%u flags=0x%x submitted=%u retired=%u faults=%u",
             magic, version, s0, s1, flags, submitted, retired, fault_epoch);
    check(magic == NM_STAT_MAGIC && version == 1 && !(s0 & 1u) && s0 == s1, "STAT page", detail);
    /* A poisoned page is legitimate after a fault; print it but do not fail the gate on flags. */
    IOConnectUnmapMemory64(c, NM_STAT_TYPE, mach_task_self(), addr);
}

static void probe_methods(io_connect_t c, int scoped)
{
    kern_return_t kr;
    char detail[160];

    struct { uint32_t version, in_bits, out_bits, flags; uint64_t max_bytes; } params = {0};
    kr = method(c, 1, NULL, 0, &params, sizeof(params));
    snprintf(detail, sizeof(detail), " %s flags=%#x", kr_name(kr), params.flags);
    check(kr == KERN_SUCCESS && params.version == 2 && (params.flags & (4u|8u|16u|32u)) == (scoped ? 8u : (8u|32u)),
          "native query (run under hybrid with stage1_probe listed)", detail);

    uint32_t prio[2] = {1, 2};
    kr = method(c, kNmMethodSetPriority, prio, sizeof(prio), NULL, 0);
    snprintf(detail, sizeof(detail), " %s (two-u32 spelling)", kr_name(kr));
    check((unsigned)kr == kIOReturnUnsupported, "M17 FIFO priority", detail);
    prio[0] = 3;
    kr = method(c, kNmMethodSetPriority, prio, sizeof(prio), NULL, 0);
    check((unsigned)kr == kIOReturnBadArgument, "M17 invalid priority", kr_name(kr));

    struct nm_display_hold hold = {0, 2u, 0};    /* op 2 = NoteSync, no state change */
    struct nm_display_reply hold_reply = {0};
    kr = method(c, kNmMethodSetPriority, &hold, sizeof(hold), &hold_reply, sizeof(hold_reply));
    snprintf(detail, sizeof(detail), " %s ticket=%llu (16B spelling)", kr_name(kr),
             (unsigned long long)hold_reply.ticket);
    check(kr == KERN_SUCCESS && hold_reply.ticket == 0, "M17 displayhold", detail);

    struct nm_note note;
    memset(&note, 0, sizeof(note));
    note.kind = 1;
    note.count = 1;
    note.words[0] = 0x53544147u;
    kr = method(c, kNmMethodNote, &note, sizeof(note), NULL, 0);
    snprintf(detail, sizeof(detail), " %s", kr_name(kr));
    check(kr == KERN_SUCCESS, "M18 note", detail);

    /* Well-formed envelope but zero IB buffers: the submit path must refuse by Count, not by
     * dispatch Unsupported. Nothing is queued, so no GPU work can start. */
    uint64_t fence = 0;  /* Method 19 requires an eight-byte output even on negative tests. */
    struct nm_manifest manifest;
    memset(&manifest, 0, sizeof(manifest));
    manifest.manifest_flags = kNmManifestFlagHas | kNmManifestFlagComplete;
    manifest.manifest_seq = 1;
    kr = method(c, kNmMethodSubmitManifest, &manifest, sizeof(manifest), &fence, sizeof(fence));
    snprintf(detail, sizeof(detail), " %s (zero buffers)", kr_name(kr));
    check((unsigned)kr != kIOReturnUnsupported && (unsigned)kr == kIOReturnBadArgument, "M19 manifest", detail);

    /* Unknown flag bit: submitManifest must validate before taking any reference. */
    manifest.manifest_flags |= 1u << 16;
    kr = method(c, kNmMethodSubmitManifest, &manifest, sizeof(manifest), &fence, sizeof(fence));
    snprintf(detail, sizeof(detail), " %s (unknown flag)", kr_name(kr));
    check((unsigned)kr == kIOReturnBadArgument, "M19 malformed", detail);

    /* A page count of zero with a nonzero handle is refused the same way. */
    memset(&manifest, 0, sizeof(manifest));
    manifest.manifest_flags = kNmManifestFlagHas;
    manifest.access_count = 1;
    manifest.accesses[0].handle = 1;
    manifest.accesses[0].pages_and_flags = kNmAccessRead;
    kr = method(c, kNmMethodSubmitManifest, &manifest, sizeof(manifest), &fence, sizeof(fence));
    snprintf(detail, sizeof(detail), " %s (zero pages)", kr_name(kr));
    check((unsigned)kr == kIOReturnBadArgument, "M19 bad access", detail);

    uint64_t handle = 0;
    uint64_t gen = 0;
    kr = method(c, kNmMethodGetSurfaceGen, &handle, sizeof(handle), &gen, sizeof(gen));
    snprintf(detail, sizeof(detail), " %s (expected Unsupported)", kr_name(kr));
    check((unsigned)kr == kIOReturnUnsupported, "M20 gen", detail);
}

int main(int argc, char **argv)
{
    int scoped = argc == 2 && !strcmp(argv[1], "--scoped");
    if (argc != 1 && !scoped) return 2;
    io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault,
                                                       IOServiceMatching("AGXAccelerator"));
    if (service == IO_OBJECT_NULL) {
        printf("FAIL: AGXAccelerator service not found\n");
        return 2;
    }
    io_connect_t conn = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceOpen(service, mach_task_self(), 0x4147u, &conn);
    IOObjectRelease(service);
    if (kr != KERN_SUCCESS || conn == IO_OBJECT_NULL) {
        printf("FAIL: IOServiceOpen(0x4147) %s\n", kr_name(kr));
        return 2;
    }

    printf("STAGE1 ABI PROBE: uid=%u\n", (unsigned)getuid());
    probe_fence_page(conn);
    probe_status_page(conn, scoped);
    probe_methods(conn, scoped);
    IOServiceClose(conn);

    printf("%s: %d checks, %d failures\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
