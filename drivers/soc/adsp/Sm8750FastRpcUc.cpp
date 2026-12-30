// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <IOKit/IOBufferMemoryDescriptor.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOUserClient.h>
#include <Sm8750SmmuLock.h>
#include "CdspStage1.h"
#include "ErhaiCdspBoard.h"
#include "FastRpcAbi.h"
#include "FastRpcArbiter.h"

extern "C" bool sm8750_cdsp_snapshot(uint32_t *state, uint64_t *generation, bool *handed,
                                     bool *versionAgreed, bool *channelUp);
extern "C" bool sm8750_cdsp_request_on_demand(void);
extern "C" uint64_t sm8750_adsp_now_ms(void);

namespace {

constexpr uint64_t kAppsSmmuPhys = 0x15000000ULL;
constexpr uint32_t kAppsSmmuSize = 0x100000u;
constexpr uint32_t kCdspSmmuTag = 0x43445350u; // "CDSP"
constexpr uint32_t kIovaBase = 0x20000000u;
constexpr uint32_t kIovaWindowBytes = 64u * 1024u * 1024u; // 64 MiB (1 L1 + 1 L2 + 32 L3 = 34 pages)
constexpr uint32_t kTablePages = 34u;
constexpr uint32_t kMaxMappings = 64u;
constexpr uint32_t kMaxMapBytes = 32u * 1024u * 1024u;
constexpr uint32_t kMaxSidsPerCb = 16u;
constexpr uint32_t kPageBytes = 4096u;

IOLock *gArbiterLock = nullptr;
fastrpc::MultiSessionArbiter *gArbiter = nullptr;
uint32_t gNextSessionId = 1u;

void ensureArbiterInit() {
    if (!gArbiterLock) gArbiterLock = IOLockAlloc();
    if (!gArbiter && gArbiterLock) {
        IOLockLock(gArbiterLock);
        if (!gArbiter) gArbiter = new fastrpc::MultiSessionArbiter();
        IOLockUnlock(gArbiterLock);
    }
}

void cleanCacheRange(const void *ptr, size_t bytes) {
    uint64_t ctr = 0;
    asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
    const uintptr_t line = static_cast<uintptr_t>(4u) << ((ctr >> 16) & 15u);
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr) & ~(line - 1u);
    const uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
    for (uintptr_t at = start; at < end; at += line) {
        asm volatile("dc cvac, %0" :: "r"(at) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
}

struct CdspSmmuBackend {
    struct SmrSave {
        uint32_t slot = 0;
        uint32_t oldSmr = 0;
        uint32_t oldS2cr = 0;
        uint32_t desired = 0;
    };
    struct PinEntry {
        uint64_t pa = 0;
        uint32_t refs = 0;
    };

    IOMemoryMap *mmuMap = nullptr;
    volatile uint32_t *mmuBase = nullptr;
    uint64_t *tableVa = nullptr;
    uint32_t tablePages = 0;
    uint32_t hwBank = 0;
    uint32_t cbOffset = 0;
    uint32_t nMatches = 0;
    uint32_t nWritten = 0;
    SmrSave matches[kMaxSidsPerCb]{};
    bool bankBound = false;
    PinEntry *pins = nullptr;
    uint32_t pinCap = 0;
    uint64_t totalPins = 0;

    uint32_t rd(uint32_t off) const {
        return mmuBase[off >> 2];
    }
    void wr(uint32_t off, uint32_t val) const {
        mmuBase[off >> 2] = val;
    }

    bool openMmio(uint32_t &idr2Out) {
        if (mmuMap) {
            idr2Out = rd(sm8750wifi::iova::kIdr2);
            return true;
        }
        auto *desc = IOMemoryDescriptor::withPhysicalAddress(kAppsSmmuPhys, kAppsSmmuSize, kIODirectionInOut);
        if (!desc) return false;
        mmuMap = desc->map(kIOMapInhibitCache);
        desc->release();
        if (!mmuMap) return false;
        mmuBase = reinterpret_cast<volatile uint32_t *>(mmuMap->getVirtualAddress());
        if (!mmuBase) {
            mmuMap->release();
            mmuMap = nullptr;
            return false;
        }
        idr2Out = rd(sm8750wifi::iova::kIdr2);
        return true;
    }

    void closeMmio() {
        if (mmuMap) {
            mmuMap->release();
            mmuMap = nullptr;
            mmuBase = nullptr;
        }
        if (pins) {
            IOFreeData(pins, pinCap * sizeof(PinEntry));
            pins = nullptr;
            pinCap = 0;
            totalPins = 0;
        }
    }

    bool globalSyncLocked() const {
        using namespace sm8750wifi::iova;
        wr(kTlbiAllNsNh, ~0u);
        wr(kTlbGSync, ~0u);
        const uint64_t deadline = sm8750_adsp_now_ms() + 100u;
        while (rd(kTlbGStatus) & 1u) {
            if (sm8750_adsp_now_ms() >= deadline) return false;
        }
        return true;
    }

    bool rollbackLocked() {
        using namespace sm8750wifi::iova;
        if (bankBound) {
            for (uint32_t i = nWritten; i > 0; --i) {
                const SmrSave &m = matches[i - 1u];
                wr(smrOffset(m.slot), m.oldSmr);
                wr(s2crOffset(m.slot), m.oldS2cr);
                if (rd(smrOffset(m.slot)) != m.oldSmr || rd(s2crOffset(m.slot)) != m.oldS2cr) return false;
            }
            if (!globalSyncLocked()) return false;
            wr(cbOffset + kCbSctlr, 0u);
            if (rd(cbOffset + kCbSctlr) & kSctlrM) return false;
            wr(cbOffset + kCbTtbr0Lo, 0u);
            wr(cbOffset + kCbTtbr0Hi, 0u);
            bankBound = false;
        }
        nWritten = 0;
        return true;
    }

    bool verify(unsigned cb, const cdsp::Stream *streams, uint64_t tablePa, unsigned pages) {
        using namespace sm8750wifi::iova;
        if (!mmuBase || !tableVa || !streams || bankBound) return false;
        uint32_t sids[kMaxSidsPerCb]{};
        uint32_t sidCount = 0;
        for (const auto &s : cdsp::streams) {
            if (s.context != cb) continue;
            if (s.ambiguous || sidCount >= kMaxSidsPerCb) return false;
            sids[sidCount++] = s.sid;
        }
        if (!sidCount) return false;

        tablePages = pages;
        cleanCacheRange(tableVa, static_cast<size_t>(pages) * kPageBytes);

        Sm8750AppsSmmuGuard guard(kCdspSmmuTag);
        if (!guard.held) return false;

        const uint32_t id0 = rd(kIdr0), id1 = rd(kIdr1), id2 = rd(kIdr2);
        const uint32_t groups = id0 & 255u, banks = id1 & 255u, numPages = 2u << ((id1 >> 28) & 7u);
        const uint32_t oas = idr2Oas(id2);
        if (!(id0 & kIdr0S1ts) || !(id2 & kIdr2Ptfs4k) || (id1 >> 31) || !groups || banks < 2u ||
            banks > 128u || (numPages + banks) * kPageBytes > kAppsSmmuSize || oas != 1u) {
            return false;
        }

        bool used[128]{};
        bool covered[kMaxSidsPerCb]{};
        uint32_t freeSlots[kMaxSidsPerCb]{};
        uint32_t nFree = 0;
        nMatches = 0;
        nWritten = 0;

        for (uint32_t i = 0; i < groups; ++i) {
            const uint32_t smr = rd(smrOffset(i)), s2cr = rd(s2crOffset(i));
            if (!(smr >> 31)) {
                if (nFree < sidCount) freeSlots[nFree++] = i;
                continue;
            }
            const uint32_t type = (s2cr >> 16) & 3u, assigned = s2cr & 255u, mask = (smr >> 16) & 0x7fffu;
            if (type == 0u && assigned < banks) used[assigned] = true;
            uint32_t hit = 0;
            for (uint32_t j = 0; j < sidCount; ++j) {
                if ((sids[j] ^ smr) & 0x7fffu & ~mask) continue;
                if (covered[j]) return false;
                covered[j] = true;
                ++hit;
            }
            if (!hit) continue;
            if (hit != (1u << __builtin_popcount(mask)) || nMatches >= kMaxSidsPerCb ||
                (type == 0u && (assigned >= banks || (rd((numPages + assigned) * kPageBytes) & kSctlrM)))) {
                return false;
            }
            matches[nMatches++] = {i, smr, s2cr, smr};
        }
        for (uint32_t i = 0; i < sidCount; ++i) {
            if (covered[i]) continue;
            if (!nFree || nMatches >= kMaxSidsPerCb) return false;
            const uint32_t slot = freeSlots[--nFree];
            matches[nMatches++] = {slot, rd(smrOffset(slot)), rd(s2crOffset(slot)), 0x80000000u | sids[i]};
        }

        const uint32_t firstS1 = (id1 >> 16) & 255u;
        bool foundBank = false;
        for (uint32_t b = banks - 1u; b-- > firstS1;) {
            if (used[b] || (rd((numPages + b) * kPageBytes) & kSctlrM)) continue;
            hwBank = b;
            cbOffset = (numPages + b) * kPageBytes;
            foundBank = true;
            break;
        }
        if (!foundBank) return false;

        bankBound = true;
        wr(cba2rOffset(hwBank), 1u);
        wr(cbarOffset(hwBank), kCbarStage1);
        wr(cbOffset + kCbTcr2, tcr2Window(oas));
        wr(cbOffset + kCbTcr, kTcrCoherent);
        wr(cbOffset + kCbTtbr0Lo, static_cast<uint32_t>(tablePa));
        wr(cbOffset + kCbTtbr0Hi, ttbr0Hi(tablePa, hwBank));
        wr(cbOffset + kCbTtbr1Lo, 0u);
        wr(cbOffset + kCbTtbr1Lo + 4u, 0u);
        wr(cbOffset + kCbContextIdr, 0u);
        wr(cbOffset + kCbMair0, kMair0Coherent);
        wr(cbOffset + kCbMair1, 0u);
        wr(cbOffset + kCbTlbiAll, ~0u);
        wr(cbOffset + kCbTlbSync, ~0u);
        const uint64_t deadline = sm8750_adsp_now_ms() + 100u;
        while (rd(cbOffset + kCbTlbStatus) & 1u) {
            if (sm8750_adsp_now_ms() >= deadline) {
                (void)rollbackLocked();
                return false;
            }
        }
        if (const uint32_t fsr = rd(cbOffset + kCbFsr) & kFsrFaults) wr(cbOffset + kCbFsr, fsr);
        wr(cbOffset + kCbSctlr, kSctlrWindow);
        if ((rd(cbOffset + kCbSctlr) & kSctlrRequired) != kSctlrRequired ||
            rd(cba2rOffset(hwBank)) != 1u || rd(cbarOffset(hwBank)) != kCbarStage1 ||
            rd(cbOffset + kCbTtbr0Lo) != static_cast<uint32_t>(tablePa) ||
            rd(cbOffset + kCbTtbr0Hi) != ttbr0Hi(tablePa, hwBank) ||
            (rd(cbOffset + kCbTcr2) & 7u) != oas || rd(cbOffset + kCbTcr) != kTcrCoherent ||
            rd(cbOffset + kCbMair0) != kMair0Coherent) {
            (void)rollbackLocked();
            return false;
        }
        for (uint32_t i = 0; i < nMatches; ++i) {
            const SmrSave &m = matches[i];
            if (rd(smrOffset(m.slot)) != m.oldSmr || rd(s2crOffset(m.slot)) != m.oldS2cr) {
                (void)rollbackLocked();
                return false;
            }
            ++nWritten;
            wr(s2crOffset(m.slot), hwBank);
            if (m.oldSmr != m.desired) wr(smrOffset(m.slot), m.desired);
            if ((rd(s2crOffset(m.slot)) & 0x300ffu) != hwBank || rd(smrOffset(m.slot)) != m.desired) {
                (void)rollbackLocked();
                return false;
            }
        }
        if (!globalSyncLocked()) {
            (void)rollbackLocked();
            return false;
        }
        IOLog("Sm8750FastRpc: bound compute-cb %u -> Apps SMMU bank %u (%u SMRs, table PA %#llx)\n",
              cb, hwBank, nMatches, (unsigned long long)tablePa);
        return true;
    }

    bool pin(uint64_t pa) {
        if ((pa & (kPageBytes - 1u)) || pa < (1ull << 32) || pa >= (1ull << 36)) return false;
        for (uint32_t i = 0; i < pinCap; ++i) {
            if (pins[i].refs && pins[i].pa == pa) {
                ++pins[i].refs;
                ++totalPins;
                return true;
            }
        }
        for (uint32_t i = 0; i < pinCap; ++i) {
            if (!pins[i].refs) {
                pins[i] = {pa, 1u};
                ++totalPins;
                return true;
            }
        }
        const uint32_t newCap = pinCap ? pinCap * 2u : 256u;
        if (newCap > 32768u) return false;
        auto *next = static_cast<PinEntry *>(IOMallocZeroData(newCap * sizeof(PinEntry)));
        if (!next) return false;
        if (pins) {
            memcpy(next, pins, pinCap * sizeof(PinEntry));
            IOFreeData(pins, pinCap * sizeof(PinEntry));
        }
        next[pinCap] = {pa, 1u};
        pins = next;
        pinCap = newCap;
        ++totalPins;
        return true;
    }

    void unpin(uint64_t pa) {
        for (uint32_t i = 0; i < pinCap; ++i) {
            if (pins[i].refs && pins[i].pa == pa) {
                --pins[i].refs;
                if (!pins[i].refs) pins[i].pa = 0;
                if (totalPins) --totalPins;
                return;
            }
        }
    }

    bool sync(unsigned, uint64_t start, uint64_t length) {
        using namespace sm8750wifi::iova;
        if (!mmuBase || !bankBound || !tableVa || !length) return false;
        // Clean modified L3 leaf descriptors to PoC before per-CB TLB invalidation.
        const uint64_t firstIdx = (start - kIovaBase) >> 12;
        const uint64_t pageCount = length >> 12;
        const uint64_t l3Offset = (1u + 1u) * 512u; // 1 L1 + 1 L2 for 64 MiB window in [0x20000000, 0x24000000)
        if (firstIdx + pageCount <= (kTablePages - 2u) * 512u) {
            cleanCacheRange(&tableVa[l3Offset + firstIdx], static_cast<size_t>(pageCount) * sizeof(uint64_t));
        } else {
            cleanCacheRange(tableVa, static_cast<size_t>(tablePages) * kPageBytes);
        }
        wr(cbOffset + kCbTlbiAll, ~0u);
        wr(cbOffset + kCbTlbSync, ~0u);
        const uint64_t deadline = sm8750_adsp_now_ms() + 100u;
        while (rd(cbOffset + kCbTlbStatus) & 1u) {
            if (sm8750_adsp_now_ms() >= deadline) return false;
        }
        return true;
    }

    bool detached(unsigned cb) {
        if (!bankBound) return true;
        Sm8750AppsSmmuGuard guard(kCdspSmmuTag);
        if (!guard.held) return false;
        const bool ok = rollbackLocked();
        if (ok) {
            IOLog("Sm8750FastRpc: detached compute-cb %u (SMMU bank %u, remaining pins %llu)\n",
                  cb, hwBank, (unsigned long long)totalPins);
        }
        return ok;
    }
};

struct LiveMapping {
    bool active = false;
    uint32_t mapId = 0;
    uint32_t flags = 0;
    uint32_t pageOffset = 0;
    uint32_t busyCount = 0;
    uint64_t length = 0;
    uint64_t alignedBytes = 0;
    IOMemoryDescriptor *desc = nullptr;
    cdsp::Stage1<CdspSmmuBackend, kMaxMappings>::Mapping smmu{};
};

} // namespace

class Sm8750FastRpc : public IOService {
    OSDeclareDefaultStructors(Sm8750FastRpc);
public:
    bool start(IOService *provider) override {
        if (!IOService::start(provider)) return false;
        ensureArbiterInit();
        setProperty("IOUserClientClass", "Sm8750FastRpcUserClient");
        setProperty("CdspVerified", ERHAI_CDSP_VERIFIED ? kOSBooleanTrue : kOSBooleanFalse);
        registerService();
        return true;
    }
};
OSDefineMetaClassAndStructors(Sm8750FastRpc, IOService)

extern "C" void erhai_fastrpc_publish(IOService *provider) {
    if (!ERHAI_CDSP_VERIFIED || !provider) return;
    auto *svc = OSTypeAlloc(Sm8750FastRpc);
    if (!svc) return;
    if (svc->init() && svc->attach(provider)) {
        if (!svc->start(provider)) svc->detach(provider);
    }
    svc->release();
}

// IOKit UserClient for SM8750 Hexagon CDSP FastRPC.
// Remains fail-closed while ERHAI_CDSP_VERIFIED is zero so unverified builds
// never expose live CDSP hardware paths to userspace.
class Sm8750FastRpcUserClient : public IOUserClient {
    OSDeclareDefaultStructors(Sm8750FastRpcUserClient);
    IOLock *fLock = nullptr;
    task_t fTask = TASK_NULL;
    bool fEntitled = false;
    bool fDead = false;
    uint32_t fSessionId = 0;
    uint32_t fComputeCb = 0;
    uint32_t fNextMapId = 1u;
    uint32_t fActiveMappings = 0;
    uint64_t fMappedBytes = 0;

    CdspSmmuBackend *fSmmuBackend = nullptr;
    cdsp::Stage1<CdspSmmuBackend, kMaxMappings> *fStage1 = nullptr;
    IOBufferMemoryDescriptor *fTableDesc = nullptr;
    LiveMapping fMaps[kMaxMappings]{};

    bool ensureSmmuLocked() {
        if (fStage1) return true;
        if (!fComputeCb) return false;
        auto *backend = new CdspSmmuBackend();
        if (!backend) return false;
        uint32_t idr2 = 0;
        if (!backend->openMmio(idr2)) {
            delete backend;
            return false;
        }
        auto *tableDesc = IOBufferMemoryDescriptor::inTaskWithPhysicalMask(
            kernel_task,
            static_cast<IOOptionBits>(kIODirectionInOut) | static_cast<IOOptionBits>(kIOMemoryPhysicallyContiguous),
            kTablePages * kPageBytes, 0x0000000ffffff000ULL);
        if (!tableDesc || tableDesc->prepare() != kIOReturnSuccess) {
            if (tableDesc) tableDesc->release();
            backend->closeMmio();
            delete backend;
            return false;
        }
        IOByteCount segLen = 0;
        const uint64_t tablePa = tableDesc->getPhysicalSegment(0, &segLen, kIOMemoryMapperNone);
        auto *tableVa = static_cast<uint64_t *>(tableDesc->getBytesNoCopy());
        auto *stage1 = new cdsp::Stage1<CdspSmmuBackend, kMaxMappings>(*backend);
        backend->tableVa = tableVa;
        const bool ok = stage1 && tableVa && tablePa && segLen >= kTablePages * kPageBytes &&
                        stage1->prepare(fComputeCb, idr2, kIovaBase, kIovaWindowBytes,
                                        tableVa, tablePa, kTablePages);
        if (!ok) {
            if (stage1) {
                (void)stage1->detach();
                delete stage1;
            }
            tableDesc->complete();
            tableDesc->release();
            backend->closeMmio();
            delete backend;
            IOLog("Sm8750FastRpc: Stage1 prepare failed for cb %u (idr2=%#x pa=%#llx seg=%llu)\n",
                  fComputeCb, idr2, (unsigned long long)tablePa, (unsigned long long)segLen);
            return false;
        }
        fSmmuBackend = backend;
        fTableDesc = tableDesc;
        fStage1 = stage1;
        return true;
    }

    void teardownAllLocked() {
        const bool detached = !fStage1 || fStage1->detach();
        for (uint32_t i = 0; i < kMaxMappings; ++i) {
            if (!fMaps[i].active) continue;
            if (detached && fMaps[i].desc) {
                fMaps[i].desc->complete();
                fMaps[i].desc->release();
            }
            fMaps[i] = {};
        }
        fActiveMappings = 0;
        fMappedBytes = 0;
        if (detached) {
            delete fStage1;
            fStage1 = nullptr;
            if (fTableDesc) {
                fTableDesc->complete();
                fTableDesc->release();
                fTableDesc = nullptr;
            }
            if (fSmmuBackend) {
                fSmmuBackend->closeMmio();
                delete fSmmuBackend;
                fSmmuBackend = nullptr;
            }
        } else {
            IOLog("Sm8750FastRpc: SMMU detach failed for cb %u, keeping tables/buffers pinned\n", fComputeCb);
        }
        if (detached && fSessionId && gArbiter && gArbiterLock) {
            IOLockLock(gArbiterLock);
            (void)gArbiter->clientDied(fSessionId);
            IOLockUnlock(gArbiterLock);
            fSessionId = 0;
            fComputeCb = 0;
        }
    }

    IOReturn handleMemMapLocked(const Sm8750FastRpcMemMapIn &in, Sm8750FastRpcMemMapOut &out) {
        if (!in.userVa || !in.length || in.length > kMaxMapBytes ||
            !in.flags || (in.flags & ~SM8750_FASTRPC_MAP_VALID_MASK) != 0u) {
            return kIOReturnBadArgument;
        }
        if (in.userVa > UINT64_MAX - in.length) return kIOReturnBadArgument;
        const uint64_t alignedStart = in.userVa & ~static_cast<uint64_t>(kPageBytes - 1u);
        const uint64_t endRaw = in.userVa + in.length;
        if (endRaw > UINT64_MAX - (kPageBytes - 1u)) return kIOReturnBadArgument;
        const uint64_t alignedEnd = (endRaw + (kPageBytes - 1u)) & ~static_cast<uint64_t>(kPageBytes - 1u);
        const uint64_t alignedBytes = alignedEnd - alignedStart;
        const uint64_t pageCount64 = alignedBytes / kPageBytes;
        if (!pageCount64 || pageCount64 > kIovaWindowBytes / kPageBytes) return kIOReturnBadArgument;
        const uint32_t pageCount = static_cast<uint32_t>(pageCount64);

        int slot = -1;
        for (uint32_t i = 0; i < kMaxMappings; ++i) {
            if (!fMaps[i].active) {
                slot = static_cast<int>(i);
                break;
            }
        }
        if (slot < 0) return kIOReturnNoResources;
        if (!ensureSmmuLocked()) return kIOReturnNoResources;

        const IODirection dir = (in.flags & SM8750_FASTRPC_MAP_WRITE) ? kIODirectionInOut : kIODirectionOut;
        auto *desc = IOMemoryDescriptor::withAddressRange(
            static_cast<mach_vm_address_t>(alignedStart), static_cast<mach_vm_size_t>(alignedBytes), dir, fTask);
        if (!desc) return kIOReturnNoMemory;
        if (desc->prepare(dir) != kIOReturnSuccess) {
            desc->release();
            return kIOReturnVMError;
        }

        auto *pages = static_cast<uint64_t *>(IOMallocData(pageCount * sizeof(uint64_t)));
        if (!pages) {
            desc->complete();
            desc->release();
            return kIOReturnNoMemory;
        }

        bool pagesOk = true;
        for (uint32_t p = 0; p < pageCount; ++p) {
            IOByteCount segLen = 0;
            const uint64_t pa = desc->getPhysicalSegment(static_cast<IOByteCount>(p) * kPageBytes,
                                                         &segLen, kIOMemoryMapperNone);
            if (!pa || segLen < kPageBytes || (pa & (kPageBytes - 1u))) {
                pagesOk = false;
                break;
            }
            pages[p] = pa;
        }

        cdsp::Stage1<CdspSmmuBackend, kMaxMappings>::Mapping mapping{};
        const bool mapped = pagesOk && fStage1->map(pages, pageCount, mapping);
        IOFreeData(pages, pageCount * sizeof(uint64_t));
        if (!mapped) {
            desc->complete();
            desc->release();
            return kIOReturnNoMemory;
        }

        uint32_t mapId = fNextMapId++;
        if (!mapId) mapId = fNextMapId++;
        fMaps[slot].active = true;
        fMaps[slot].mapId = mapId;
        fMaps[slot].flags = in.flags;
        fMaps[slot].pageOffset = static_cast<uint32_t>(in.userVa & (kPageBytes - 1u));
        fMaps[slot].busyCount = 0;
        fMaps[slot].length = in.length;
        fMaps[slot].alignedBytes = alignedBytes;
        fMaps[slot].desc = desc;
        fMaps[slot].smmu = mapping;
        ++fActiveMappings;
        fMappedBytes += alignedBytes;

        bzero(&out, sizeof(out));
        out.mapId = mapId;
        out.iova32 = mapping.iova;
        out.dspAddr64 = (static_cast<uint64_t>(fComputeCb) << 32) | mapping.iova;
        out.alignedBytes = alignedBytes;
        return kIOReturnSuccess;
    }

    IOReturn handleMemUnmapLocked(const Sm8750FastRpcMemUnmapIn &in) {
        if (!in.mapId) return kIOReturnBadArgument;
        for (uint32_t i = 0; i < kMaxMappings; ++i) {
            if (!fMaps[i].active || fMaps[i].mapId != in.mapId) continue;
            if (fMaps[i].busyCount) return kIOReturnBusy;
            if (!fStage1 || !fStage1->unmap(fMaps[i].smmu)) return kIOReturnError;
            if (fMaps[i].desc) {
                fMaps[i].desc->complete();
                fMaps[i].desc->release();
            }
            if (fActiveMappings) --fActiveMappings;
            if (fMappedBytes >= fMaps[i].alignedBytes) fMappedBytes -= fMaps[i].alignedBytes;
            else fMappedBytes = 0;
            fMaps[i] = {};
            return kIOReturnSuccess;
        }
        return kIOReturnNotFound;
    }

public:
    bool initWithTask(task_t owningTask, void *securityID, UInt32 type, OSDictionary *properties) override {
        if (!IOUserClient::initWithTask(owningTask, securityID, type, properties)) return false;
        if (!owningTask) return false;
        fLock = IOLockAlloc();
        if (!fLock) return false;
        fTask = owningTask;
        fEntitled = (clientHasPrivilege(securityID, kIOClientPrivilegeAdministrator) == kIOReturnSuccess);
        return true;
    }

    bool start(IOService *provider) override {
        if (!IOUserClient::start(provider)) return false;
        if (!ERHAI_CDSP_VERIFIED) {
            IOLog("Sm8750FastRpcUserClient blocked: CDSP board verification gate is closed\n");
            return false;
        }
        ensureArbiterInit();
        if (gArbiter && gArbiterLock) {
            uint64_t gen = 1u;
            (void)sm8750_cdsp_snapshot(nullptr, &gen, nullptr, nullptr, nullptr);
            if (!gen) gen = 1u;
            IOLockLock(gArbiterLock);
            const uint32_t sid = gNextSessionId++;
            uint32_t cb = 0;
            if (gArbiter->allocateSession(sid, gen, 2u, 1u, cb) == 0 ||
                gArbiter->allocateSession(sid, gen, 0u, 1u, cb) == 0) {
                fSessionId = sid;
                fComputeCb = cb;
            }
            IOLockUnlock(gArbiterLock);
        }
        if (!fComputeCb) fComputeCb = 2u;
        return true;
    }

    IOReturn clientDied() override {
        if (fLock) {
            IOLockLock(fLock);
            fDead = true;
            teardownAllLocked();
            IOLockUnlock(fLock);
        }
        return IOUserClient::clientDied();
    }

    IOReturn clientClose() override {
        if (fLock) {
            IOLockLock(fLock);
            fDead = true;
            teardownAllLocked();
            IOLockUnlock(fLock);
        }
        terminate();
        return kIOReturnSuccess;
    }

    void stop(IOService *provider) override {
        if (fLock) {
            IOLockLock(fLock);
            fDead = true;
            teardownAllLocked();
            IOLockUnlock(fLock);
            IOLockFree(fLock);
            fLock = nullptr;
        }
        IOUserClient::stop(provider);
    }

    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                            IOExternalMethodDispatch *, OSObject *, void *) override {
        if (!args || selector >= Sm8750FastRpcMethodCount) return kIOReturnBadArgument;
        if (!ERHAI_CDSP_VERIFIED) return kIOReturnUnsupported;
        if (!fLock) return kIOReturnNotReady;

        IOLockLock(fLock);
        if (fDead) {
            IOLockUnlock(fLock);
            return kIOReturnAborted;
        }
        if (selector != Sm8750FastRpcMethodGetDspInfo && !fEntitled) {
            IOLockUnlock(fLock);
            return kIOReturnNotPrivileged;
        }

        IOReturn kr = kIOReturnBadArgument;
        switch (selector) {
        case Sm8750FastRpcMethodGetDspInfo: {
            if (!args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcDspInfo)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *out = static_cast<Sm8750FastRpcDspInfo *>(args->structureOutput);
            bzero(out, sizeof(*out));
            uint32_t state = 0;
            uint64_t generation = 0;
            bool handed = false, versionAgreed = false, channelUp = false;
            const bool online = sm8750_cdsp_snapshot(&state, &generation, &handed, &versionAgreed, &channelUp);
            out->abiVersion = SM8750_FASTRPC_ABI_VERSION;
            out->cdspOnline = online ? 1u : 0u;
            out->computeCb = fComputeCb ? fComputeCb : 2u;
            out->dspArch = SM8750_FASTRPC_DSP_ARCH_V79;
            out->hvxUnits = 4u;
            out->hmxAvailable = 1u;
            out->vtcmBytes = fastrpc::kSm8750VtcmBytes;
            out->maxMappings = kMaxMappings;
            out->maxPending = 16u;
            out->activeMappings = fActiveMappings;
            out->mappedBytes = fMappedBytes;
            out->quarantined = (state == 8u || (fStage1 && fStage1->quarantined())) ? 1u : 0u;
            args->structureOutputSize = sizeof(*out);
            kr = kIOReturnSuccess;
            break;
        }
        case Sm8750FastRpcMethodMemMap: {
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcMemMapIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcMemMapOut)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *in = static_cast<const Sm8750FastRpcMemMapIn *>(args->structureInput);
            auto *out = static_cast<Sm8750FastRpcMemMapOut *>(args->structureOutput);
            kr = handleMemMapLocked(*in, *out);
            if (kr == kIOReturnSuccess) args->structureOutputSize = sizeof(*out);
            break;
        }
        case Sm8750FastRpcMethodMemUnmap: {
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcMemUnmapIn)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *in = static_cast<const Sm8750FastRpcMemUnmapIn *>(args->structureInput);
            kr = handleMemUnmapLocked(*in);
            break;
        }
        case Sm8750FastRpcMethodInitAttach:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcInitAttachIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcInitAttachOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        case Sm8750FastRpcMethodInitCreateUnsigned:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcInitCreateUnsignedIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcInitCreateUnsignedOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        case Sm8750FastRpcMethodInvoke:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcInvokeIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcInvokeOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        case Sm8750FastRpcMethodAsyncSubmit:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcAsyncSubmitIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcAsyncSubmitOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        case Sm8750FastRpcMethodAsyncPoll:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcAsyncPollIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcAsyncPollOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        case Sm8750FastRpcMethodAsyncCancel:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcAsyncCancelIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcAsyncCancelOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        case Sm8750FastRpcMethodControl:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcControlIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcControlOut)) {
                kr = kIOReturnBadArgument;
            } else {
                kr = kIOReturnNotReady;
            }
            break;
        default:
            kr = kIOReturnBadArgument;
            break;
        }
        IOLockUnlock(fLock);
        return kr;
    }
};

OSDefineMetaClassAndStructors(Sm8750FastRpcUserClient, IOUserClient)
