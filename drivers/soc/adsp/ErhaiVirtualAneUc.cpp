// SPDX-License-Identifier: BSD-2-Clause-Patent
// Clean-room Virtual Apple Neural Engine (ANE) IOKit driver and broker
// IOUserClient for SM8750 Hexagon v79 CDSP.
//
// Publishes H11ANEIn and AppleVirtIONeuralEngineDevice IOServices (with
// DeviceProperties for _ANEDeviceInfo and IODeviceTree:/arm-io ane-type /
// soc-generation) and routes both native Erhai ANE ABI and Apple
// _ANEVirtualClient (SEL0/15/16/17/18/19) requests to userspace erhai-npud
// via AppleVirtIONeuralEngineDeviceUserClient without DYLD_INSERT_LIBRARIES.
// Intentionally does NOT publish IOResources "aned"=true so stock /usr/libexec/aned
// is never auto-launched with proprietary .hwx microcode.

#include <IOKit/IODeviceTreeSupport.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <kern/clock.h>
#include <libkern/c++/OSBoolean.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <mach/vm_types.h>

#include "ErhaiCdspBoard.h"
#include "VirtualAneAbi.h"
#include "VirtualAneState.h"

#include <IOKit/IOMemoryDescriptor.h>
#include <kern/task.h>
#include <libkern/copyio.h>

extern "C" bool sm8750_cdsp_snapshot(uint32_t *state, uint64_t *generation, bool *handed,
                                     bool *versionAgreed, bool *channelUp);
extern "C" IOReturn sm8750_fastrpc_kernel_eval(
    uint32_t sessionId, uint32_t dspHandle, uint32_t sc, uint32_t argCount,
    const uint32_t *mapIds, const uint32_t *offsets, const uint32_t *lengths,
    uint32_t inArgIdx, uint32_t outArgIdx, uint32_t timeoutMs,
    IOMemoryDescriptor *inSurfMem, uint64_t inSurfOff, uint32_t inBytes,
    IOMemoryDescriptor *outSurfMem, uint64_t outSurfOff, uint32_t outBytes,
    int32_t *outDspRet);

/*
 * IOSurface.kext exported C++ symbols (same contract as Sm8750VideoVTCallerSurface.h):
 * IOSurfaceRoot::lookupSurface(id, owningTask) admits only surfaces owned by that task.
 */
extern OSObject *aneRootLookupSurface(OSObject *root, uint32_t id, task_t task)
    __asm("__ZN13IOSurfaceRoot13lookupSurfaceEjP4task");
extern IOMemoryDescriptor *aneSurfaceMemory(const OSObject *surface)
    __asm("__ZNK9IOSurface19getMemoryDescriptorEv");
extern uint64_t aneSurfaceAllocOffset(const OSObject *surface)
    __asm("__ZNK9IOSurface14getAllocOffsetEv");
extern uint64_t aneSurfaceAllocSize(const OSObject *surface)
    __asm("__ZNK9IOSurface12getAllocSizeEv");
extern IOReturn aneDeviceLockSurface(OSObject *surface, uint32_t options)
    __asm("__ZN9IOSurface17deviceLockSurfaceEj");
extern IOReturn aneDeviceUnlockSurface(OSObject *surface, uint32_t options)
    __asm("__ZN9IOSurface19deviceUnlockSurfaceEj");

namespace {

constexpr uint32_t kAneSubtypeH16 = 0xd0u;
constexpr uint32_t kSocGenerationH16 = 16u;
constexpr uint32_t kAneNumANEs = 1u;
constexpr uint32_t kAneNumCores = 16u;
constexpr size_t   kVirtEvalUserBufBytes = 640u;
constexpr uint32_t kMaxClientTasks = 16u;
constexpr size_t   kSurfaceBounceBytes = 65536u;
constexpr size_t   kSurfaceFallbackChunk = 256u;
constexpr uint64_t kVirtEvalClientSpinUs = 800u;
constexpr uint64_t kVirtEvalBrokerSpinUs = 600u;
constexpr uint64_t kVirtEvalBurstWindowUs = 3000u;

struct ClientTaskSlot {
    uint32_t clientId = 0;
    task_t   task = TASK_NULL;
};

uint64_t aneNowUs() {
    uint64_t ns = 0;
    absolutetime_to_nanoseconds(mach_absolute_time(), &ns);
    return ns / 1000ull;
}

IOLock *gAneLock = nullptr;
IOLock *gSurfaceBounceLock = nullptr;
uint8_t *gSurfaceBounce = nullptr;
ane::VirtualAneState<> *gAneState = nullptr;
IOService *gSurfaceRoot = nullptr;
ClientTaskSlot gClientTasks[kMaxClientTasks]{};
uint32_t gBrokerWakeChan = 0;
uint32_t gClientWakeChan = 0;
uint32_t gJobDoneSeq = 0;
uint32_t gBrokerQueueSeq = 0;
uint64_t gLastVirtEvalUs = 0;
uint32_t gUnsupportedLogCount = 0;

/* Scratch structs guarded by gAneLock to avoid 3+ KiB kernel stack frames. */
ErhaiAneVirtValidateIn  gScratchVirtValIn{};
ErhaiAneVirtDictIn      gScratchVirtDictIn{};
ErhaiAneVirtDictOut     gScratchVirtDictOut{};

IOService *cachedSurfaceRoot() {
    IOService *root = __atomic_load_n(&gSurfaceRoot, __ATOMIC_ACQUIRE);
    if (root) return root;
    OSDictionary *matching = IOService::nameMatching("IOSurfaceRoot");
    IOService *found = matching ? IOService::copyMatchingService(matching) : nullptr;
    OSSafeReleaseNULL(matching);
    if (!found) return nullptr;
    if (!found->metaCast("IOSurfaceRoot")) {
        found->release();
        return nullptr;
    }
    IOService *expected = nullptr;
    if (!__atomic_compare_exchange_n(&gSurfaceRoot, &expected, found, false,
                                     __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
        found->release();
        return expected;
    }
    return found;
}

void registerClientTaskLocked(uint32_t clientId, task_t task) {
    if (clientId == 0u || task == TASK_NULL) return;
    for (uint32_t i = 0; i < kMaxClientTasks; ++i) {
        if (gClientTasks[i].clientId == 0u) {
            task_reference(task);
            gClientTasks[i].clientId = clientId;
            gClientTasks[i].task = task;
            return;
        }
    }
}

task_t unregisterClientTaskLocked(uint32_t clientId) {
    if (clientId == 0u) return TASK_NULL;
    for (uint32_t i = 0; i < kMaxClientTasks; ++i) {
        if (gClientTasks[i].clientId == clientId) {
            task_t t = gClientTasks[i].task;
            gClientTasks[i].clientId = 0u;
            gClientTasks[i].task = TASK_NULL;
            return t;
        }
    }
    return TASK_NULL;
}

task_t copyClientTaskRefLocked(uint32_t clientId) {
    if (clientId == 0u) return TASK_NULL;
    for (uint32_t i = 0; i < kMaxClientTasks; ++i) {
        if (gClientTasks[i].clientId == clientId && gClientTasks[i].task != TASK_NULL) {
            task_reference(gClientTasks[i].task);
            return gClientTasks[i].task;
        }
    }
    return TASK_NULL;
}

IOReturn brokerAccessClientSurface(bool isWrite, IOExternalMethodArguments *args) {
    if (!args || !args->scalarInput || args->scalarInputCount < 4u) {
        return kIOReturnBadArgument;
    }
    uint32_t clientId = static_cast<uint32_t>(args->scalarInput[0]);
    uint32_t surfId   = static_cast<uint32_t>(args->scalarInput[1]);
    uint64_t reqOff   = args->scalarInput[2];
    uint64_t reqLen   = args->scalarInput[3];
    if (clientId == 0u || surfId == 0u || reqLen > ERHAI_ANE_MAX_WEIGHTS_BYTES) {
        return kIOReturnBadArgument;
    }

    IOLockLock(gAneLock);
    task_t ownerTask = copyClientTaskRefLocked(clientId);
    IOLockUnlock(gAneLock);
    if (ownerTask == TASK_NULL) return kIOReturnNotFound;

    IOService *root = cachedSurfaceRoot();
    OSObject *surf = root ? aneRootLookupSurface(root, surfId, ownerTask) : nullptr;
    task_deallocate(ownerTask);
    if (!surf) return kIOReturnNotFound;

    IOMemoryDescriptor *mem = aneSurfaceMemory(surf);
    uint64_t allocOff = aneSurfaceAllocOffset(surf);
    uint64_t allocSz  = aneSurfaceAllocSize(surf);
    if (!mem || allocOff > mem->getLength() || allocSz > mem->getLength() - allocOff || reqOff > allocSz) {
        surf->release();
        return kIOReturnBadArgument;
    }

    uint64_t avail = allocSz - reqOff;
    uint64_t toCopy = (reqLen == 0u || reqLen > avail) ? avail : reqLen;
    if (mem->prepare() != kIOReturnSuccess) {
        surf->release();
        return kIOReturnError;
    }
    uint32_t lockOpt = isWrite ? 0u : 1u;
    if (aneDeviceLockSurface(surf, lockOpt) != kIOReturnSuccess) {
        mem->complete();
        surf->release();
        return kIOReturnNotPrivileged;
    }

    IOReturn kr = kIOReturnSuccess;
    uint8_t fallbackChunk[kSurfaceFallbackChunk];
    bool lockedBounce = false;
    uint8_t *chunk = fallbackChunk;
    size_t chunkCap = kSurfaceFallbackChunk;
    if (gSurfaceBounceLock && gSurfaceBounce) {
        IOLockLock(gSurfaceBounceLock);
        lockedBounce = true;
        chunk = gSurfaceBounce;
        chunkCap = kSurfaceBounceBytes;
    }
    if (!isWrite) {
        bool useDesc = !(args->structureOutput && args->structureOutputSize > 0u) &&
                       (args->structureOutputDescriptor != nullptr);
        uint64_t outCap = 0u;
        if (args->structureOutput && args->structureOutputSize > 0u) {
            outCap = args->structureOutputSize;
        } else if (useDesc) {
            outCap = args->structureOutputDescriptor->getLength();
            if (args->structureOutputDescriptorSize && args->structureOutputDescriptorSize < outCap) {
                outCap = args->structureOutputDescriptorSize;
            }
        }
        if (toCopy > outCap) toCopy = outCap;
        bool descPrepared = false;
        if (useDesc && toCopy > 0u) {
            if (args->structureOutputDescriptor->prepare(kIODirectionIn) != kIOReturnSuccess) {
                kr = kIOReturnBadArgument;
            } else {
                descPrepared = true;
            }
        }
        uint64_t done = 0u;
        while (kr == kIOReturnSuccess && done < toCopy) {
            size_t n = static_cast<size_t>((toCopy - done > chunkCap) ? chunkCap : (toCopy - done));
            if (mem->readBytes(static_cast<IOByteCount>(allocOff + reqOff + done), chunk, n) != n) {
                kr = kIOReturnError;
                break;
            }
            if (!useDesc) {
                memcpy(static_cast<uint8_t *>(args->structureOutput) + done, chunk, n);
            } else {
                if (args->structureOutputDescriptor->writeBytes(static_cast<IOByteCount>(done), chunk, n) != n) {
                    kr = kIOReturnError;
                    break;
                }
            }
            done += n;
        }
        if (descPrepared) args->structureOutputDescriptor->complete(kIODirectionIn);
        if (kr == kIOReturnSuccess) {
            if (!useDesc && args->structureOutput && args->structureOutputSize > 0u) {
                args->structureOutputSize = static_cast<uint32_t>(done);
            } else if (useDesc) {
                args->structureOutputDescriptorSize = static_cast<uint32_t>(done);
            }
            if (args->scalarOutput && args->scalarOutputCount >= 2u) {
                args->scalarOutput[0] = done;
                args->scalarOutput[1] = allocSz;
                args->scalarOutputCount = 2u;
            }
        }
    } else {
        bool useDesc = !(args->structureInput && args->structureInputSize > 0u) &&
                       (args->structureInputDescriptor != nullptr);
        uint64_t inCap = 0u;
        if (args->structureInput && args->structureInputSize > 0u) {
            inCap = args->structureInputSize;
        } else if (useDesc) {
            inCap = args->structureInputDescriptor->getLength();
        }
        if (reqLen == 0u || reqLen > avail || reqLen > inCap) {
            kr = kIOReturnNoSpace;
        } else {
            bool descPrepared = false;
            if (useDesc) {
                if (args->structureInputDescriptor->prepare(kIODirectionOut) != kIOReturnSuccess) {
                    kr = kIOReturnBadArgument;
                } else {
                    descPrepared = true;
                }
            }
            uint64_t done = 0u;
            while (kr == kIOReturnSuccess && done < reqLen) {
                size_t n = static_cast<size_t>((reqLen - done > chunkCap) ? chunkCap : (reqLen - done));
                if (!useDesc) {
                    memcpy(chunk, static_cast<const uint8_t *>(args->structureInput) + done, n);
                } else {
                    if (args->structureInputDescriptor->readBytes(static_cast<IOByteCount>(done), chunk, n) != n) {
                        kr = kIOReturnError;
                        break;
                    }
                }
                if (mem->writeBytes(static_cast<IOByteCount>(allocOff + reqOff + done), chunk, n) != n) {
                    kr = kIOReturnError;
                    break;
                }
                done += n;
            }
            if (descPrepared) args->structureInputDescriptor->complete(kIODirectionOut);
        }
    }
    if (lockedBounce) IOLockUnlock(gSurfaceBounceLock);

    aneDeviceUnlockSurface(surf, lockOpt);
    mem->complete();
    surf->release();
    return kr;
}

IOReturn executeKernelFastEval(task_t owningTask, uint32_t inSurfId, uint32_t outSurfId,
                               const ErhaiAneFastEvalRegIn &reg, uint32_t timeoutMs,
                               int32_t *outDspRet) {
    if (owningTask == TASK_NULL || inSurfId == 0u || outSurfId == 0u || inSurfId == outSurfId || !outDspRet) {
        return kIOReturnBadArgument;
    }
    IOService *root = cachedSurfaceRoot();
    if (!root) return kIOReturnNotReady;
    OSObject *inSurf = aneRootLookupSurface(root, inSurfId, owningTask);
    if (!inSurf) return kIOReturnNotFound;
    OSObject *outSurf = aneRootLookupSurface(root, outSurfId, owningTask);
    if (!outSurf) {
        inSurf->release();
        return kIOReturnNotFound;
    }

    IOMemoryDescriptor *inMem = aneSurfaceMemory(inSurf);
    const uint64_t inOff = aneSurfaceAllocOffset(inSurf);
    const uint64_t inSz  = aneSurfaceAllocSize(inSurf);
    IOMemoryDescriptor *outMem = aneSurfaceMemory(outSurf);
    const uint64_t outOff = aneSurfaceAllocOffset(outSurf);
    const uint64_t outSz  = aneSurfaceAllocSize(outSurf);
    if (!inMem || !outMem ||
        inOff > inMem->getLength() || inSz > inMem->getLength() - inOff || reg.in_bytes > inSz ||
        outOff > outMem->getLength() || outSz > outMem->getLength() - outOff || reg.out_bytes > outSz) {
        outSurf->release();
        inSurf->release();
        return kIOReturnBadArgument;
    }

    IOReturn kr = inMem->prepare(kIODirectionOut);
    if (kr != kIOReturnSuccess) {
        outSurf->release();
        inSurf->release();
        return kr;
    }
    if (aneDeviceLockSurface(inSurf, 1u) != kIOReturnSuccess) {
        inMem->complete(kIODirectionOut);
        outSurf->release();
        inSurf->release();
        return kIOReturnNotPrivileged;
    }
    kr = outMem->prepare(kIODirectionIn);
    if (kr != kIOReturnSuccess) {
        aneDeviceUnlockSurface(inSurf, 1u);
        inMem->complete(kIODirectionOut);
        outSurf->release();
        inSurf->release();
        return kr;
    }
    if (aneDeviceLockSurface(outSurf, 0u) != kIOReturnSuccess) {
        outMem->complete(kIODirectionIn);
        aneDeviceUnlockSurface(inSurf, 1u);
        inMem->complete(kIODirectionOut);
        outSurf->release();
        inSurf->release();
        return kIOReturnNotPrivileged;
    }

    kr = sm8750_fastrpc_kernel_eval(
        reg.fastrpc_session_id, reg.dsp_handle, reg.sc, reg.arg_count,
        reg.map_ids, reg.offsets, reg.lengths,
        reg.in_arg_idx, reg.out_arg_idx, timeoutMs,
        inMem, inOff, reg.in_bytes,
        outMem, outOff, reg.out_bytes,
        outDspRet);

    aneDeviceUnlockSurface(outSurf, 0u);
    outMem->complete(kIODirectionIn);
    aneDeviceUnlockSurface(inSurf, 1u);
    inMem->complete(kIODirectionOut);
    outSurf->release();
    inSurf->release();
    return kr;
}

void ensureAneLockAtomic(IOLock **slot) {
    if (__atomic_load_n(slot, __ATOMIC_ACQUIRE) != nullptr) return;
    IOLock *fresh = IOLockAlloc();
    if (!fresh) return;
    IOLock *expected = nullptr;
    if (!__atomic_compare_exchange_n(slot, &expected, fresh, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
        IOLockFree(fresh);
    }
}

void ensureAneGlobals() {
    ensureAneLockAtomic(&gAneLock);
    ensureAneLockAtomic(&gSurfaceBounceLock);
    if (__atomic_load_n(&gSurfaceBounce, __ATOMIC_ACQUIRE) == nullptr) {
        auto *buf = static_cast<uint8_t *>(IOMallocData(kSurfaceBounceBytes));
        if (buf) {
            uint8_t *expected = nullptr;
            if (!__atomic_compare_exchange_n(&gSurfaceBounce, &expected, buf, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
                IOFreeData(buf, kSurfaceBounceBytes);
            }
        }
    }
    IOLock *aneLock = __atomic_load_n(&gAneLock, __ATOMIC_ACQUIRE);
    if (!__atomic_load_n(&gAneState, __ATOMIC_ACQUIRE) && aneLock) {
        IOLockLock(aneLock);
        if (!gAneState) {
            auto *st = new ane::VirtualAneState<>();
            if (st) st->reset();
            __atomic_store_n(&gAneState, st, __ATOMIC_RELEASE);
        }
        IOLockUnlock(aneLock);
    }
}

IOReturn statusToIOReturn(ane::Status st) {
    switch (st) {
    case ane::Status::Ok:           return kIOReturnSuccess;
    case ane::Status::InvalidArg:   return kIOReturnBadArgument;
    case ane::Status::NoBroker:     return kIOReturnNotReady;
    case ane::Status::BrokerBusy:   return kIOReturnBusy;
    case ane::Status::QueueFull:    return kIOReturnNoResources;
    case ane::Status::NotFound:     return kIOReturnNotFound;
    case ane::Status::AccessDenied: return kIOReturnNotPrivileged;
    case ane::Status::TimedOut:     return kIOReturnTimeout;
    case ane::Status::ClientDead:   return kIOReturnAborted;
    case ane::Status::BrokerDied:   return kIOReturnNotReady;
    case ane::Status::Unsupported:  return kIOReturnUnsupported;
    default:                        return kIOReturnError;
    }
}

bool populateAneServiceProperties(IOService *svc) {
    if (!svc) return false;
    svc->setProperty("IOUserClientClass", ERHAI_ANE_USERCLIENT_CLASS);
    svc->setProperty("ErhaiVirtualAne", kOSBooleanTrue);
    svc->setProperty("ErhaiAneBackend", "SM8750-Hexagon-v79-CDSP");
    svc->setProperty("ane-subtype", kAneSubtypeH16, 32);

    uint32_t aneType = kAneSubtypeH16;
    if (OSData *typeData = OSData::withBytes(&aneType, sizeof(aneType))) {
        svc->setProperty("ane-type", typeData);
        typeData->release();
    }

    OSDictionary *devProps = OSDictionary::withCapacity(4);
    if (devProps) {
        if (OSNumber *nAnes = OSNumber::withNumber(kAneNumANEs, 32)) {
            devProps->setObject("ANEDevicePropertyNumANEs", nAnes);
            nAnes->release();
        }
        if (OSNumber *nCores = OSNumber::withNumber(kAneNumCores, 32)) {
            devProps->setObject("ANEDevicePropertyNumANECores", nCores);
            nCores->release();
        }
        svc->setProperty("DeviceProperties", devProps);
        devProps->release();
    }
    return true;
}

void publishDeviceTreeAneType() {
    IORegistryEntry *armIo = IORegistryEntry::fromPath("IODeviceTree:/arm-io");
    if (!armIo) {
        armIo = IORegistryEntry::fromPath("IODeviceTree:/");
    }
    if (armIo) {
        uint32_t aneType = kAneSubtypeH16;
        if (OSData *typeData = OSData::withBytes(&aneType, sizeof(aneType))) {
            armIo->setProperty("ane-type", typeData);
            typeData->release();
        }
        uint32_t socGen = kSocGenerationH16;
        if (OSData *genData = OSData::withBytes(&socGen, sizeof(socGen))) {
            armIo->setProperty("soc-generation", genData);
            genData->release();
        }
        armIo->release();
    }
}

} // namespace

class AppleVirtIONeuralEngineDevice : public IOService {
    OSDeclareDefaultStructors(AppleVirtIONeuralEngineDevice);
public:
    bool start(IOService *provider) override {
        if (!IOService::start(provider)) return false;
        ensureAneGlobals();
        populateAneServiceProperties(this);
        registerService();
        return true;
    }
};
OSDefineMetaClassAndStructors(AppleVirtIONeuralEngineDevice, IOService)

class H11ANEIn : public IOService {
    OSDeclareDefaultStructors(H11ANEIn);
public:
    bool start(IOService *provider) override {
        if (!IOService::start(provider)) return false;
        ensureAneGlobals();
        populateAneServiceProperties(this);
        registerService();
        return true;
    }
};
OSDefineMetaClassAndStructors(H11ANEIn, IOService)

class AppleVirtIONeuralEngineDeviceUserClient : public IOUserClient {
    OSDeclareDefaultStructors(AppleVirtIONeuralEngineDeviceUserClient);

    uint32_t fType = ErhaiAneClientTypeApp;
    uint32_t fClientId = 0;
    uint32_t fBrokerId = 0;
    task_t   fOwningTask = TASK_NULL;
    bool     fDead = false;

    task_t cleanupLocked() {
        if (!gAneState || fDead) return TASK_NULL;
        fDead = true;
        task_t oldTask = TASK_NULL;
        if (fType == ErhaiAneClientTypeBroker && fBrokerId != 0u) {
            uint32_t aborted = gAneState->unregisterBroker(fBrokerId);
            fBrokerId = 0u;
            __atomic_fetch_add(&gJobDoneSeq, 1u, __ATOMIC_RELEASE);
            __atomic_fetch_add(&gBrokerQueueSeq, 1u, __ATOMIC_RELEASE);
            IOLockWakeup(gAneLock, &gClientWakeChan, false);
            IOLockWakeup(gAneLock, &gBrokerWakeChan, false);
            IOLog("ErhaiVirtualAne: broker disconnected (aborted %u jobs)\n", aborted);
        } else if (fClientId != 0u) {
            oldTask = unregisterClientTaskLocked(fClientId);
            uint32_t reclaimed = gAneState->closeClient(fClientId);
            fClientId = 0u;
            __atomic_fetch_add(&gJobDoneSeq, 1u, __ATOMIC_RELEASE);
            if (reclaimed > 0u) {
                __atomic_fetch_add(&gBrokerQueueSeq, 1u, __ATOMIC_RELEASE);
                IOLockWakeup(gAneLock, &gBrokerWakeChan, false);
            }
            IOLockWakeup(gAneLock, &gClientWakeChan, false);
        }
        return oldTask;
    }

    IOReturn waitJobLocked(uint32_t jobId, uint32_t timeoutMs,
                           ErhaiAneCompileOut *cOut, ErhaiAneEvalOut *eOut,
                           ErhaiAneModelOpOut *mOut,
                           ErhaiAneVirtValidateOut *vvOut = nullptr,
                           ErhaiAneVirtDictOut *vdOut = nullptr,
                           ErhaiAneVirtEvalOut *veOut = nullptr) {
        if (timeoutMs == 0u) timeoutMs = ERHAI_ANE_DEFAULT_TIMEOUT_MS;
        if (timeoutMs > ERHAI_ANE_MAX_TIMEOUT_MS) timeoutMs = ERHAI_ANE_MAX_TIMEOUT_MS;

        if (veOut != nullptr) {
            const uint64_t spinStart = aneNowUs();
            uint32_t lastSeq = __atomic_load_n(&gJobDoneSeq, __ATOMIC_ACQUIRE);
            while (!fDead && gAneState && !gAneState->isJobDone(jobId)) {
                if (aneNowUs() - spinStart >= kVirtEvalClientSpinUs) break;
                IOLockUnlock(gAneLock);
                while (__atomic_load_n(&gJobDoneSeq, __ATOMIC_ACQUIRE) == lastSeq) {
                    if (aneNowUs() - spinStart >= kVirtEvalClientSpinUs) break;
                    __asm__ volatile("yield" ::: "memory");
                }
                lastSeq = __atomic_load_n(&gJobDoneSeq, __ATOMIC_ACQUIRE);
                IOLockLock(gAneLock);
            }
        }

        uint64_t deadline = 0;
        clock_interval_to_deadline(timeoutMs, kMillisecondScale, &deadline);

        while (!fDead && gAneState && !gAneState->isJobDone(jobId)) {
            int wr = IOLockSleepDeadline(gAneLock, &gClientWakeChan, deadline, THREAD_ABORTSAFE);
            if (wr == THREAD_TIMED_OUT) {
                if (!gAneState->isJobDone(jobId)) {
                    gAneState->abortTimedOutJob(jobId);
                    IOLockWakeup(gAneLock, &gBrokerWakeChan, false);
                    return kIOReturnTimeout;
                }
                break;
            }
            if (wr == THREAD_INTERRUPTED) {
                if (!gAneState->isJobDone(jobId)) {
                    gAneState->abortTimedOutJob(jobId);
                    IOLockWakeup(gAneLock, &gBrokerWakeChan, false);
                    return kIOReturnAborted;
                }
                break;
            }
        }
        if (fDead || !gAneState) return kIOReturnAborted;
        ane::Status st = gAneState->collectJob(jobId, cOut, eOut, mOut, vvOut, vdOut, veOut);
        return statusToIOReturn(st);
    }

public:
    bool initWithTask(task_t owningTask, void *securityToken, UInt32 type,
                      OSDictionary *properties) override {
        if (!IOUserClient::initWithTask(owningTask, securityToken, type, properties)) {
            return false;
        }
        if (type != ErhaiAneClientTypeApp && type != ErhaiAneClientTypeBroker) {
            return false;
        }
        if (type == ErhaiAneClientTypeBroker) {
            if (clientHasPrivilege(securityToken, kIOClientPrivilegeAdministrator) != kIOReturnSuccess) {
                IOLog("ErhaiVirtualAne: rejected unprivileged broker open\n");
                return false;
            }
        }
        fType = type;
        fClientId = 0;
        fBrokerId = 0;
        fOwningTask = owningTask;
        if (fOwningTask != TASK_NULL) task_reference(fOwningTask);
        fDead = false;
        return true;
    }

    bool start(IOService *provider) override {
        if (!IOUserClient::start(provider)) return false;
        ensureAneGlobals();
        if (!gAneLock || !gAneState) return false;

        IOLockLock(gAneLock);
        ane::Status st = ane::Status::InvalidArg;
        if (fType == ErhaiAneClientTypeBroker) {
            st = gAneState->registerBroker(&fBrokerId);
            if (st == ane::Status::Ok) {
                IOLog("ErhaiVirtualAne: broker online (id=%u)\n", fBrokerId);
            }
        } else {
            st = gAneState->openClient(&fClientId);
            if (st == ane::Status::Ok) {
                registerClientTaskLocked(fClientId, fOwningTask);
            }
        }
        IOLockUnlock(gAneLock);
        return st == ane::Status::Ok;
    }

    IOReturn clientClose() override {
        task_t oldTask = TASK_NULL;
        if (gAneLock) {
            IOLockLock(gAneLock);
            oldTask = cleanupLocked();
            IOLockUnlock(gAneLock);
        }
        if (oldTask != TASK_NULL) task_deallocate(oldTask);
        terminate();
        return kIOReturnSuccess;
    }

    IOReturn clientDied() override {
        task_t oldTask = TASK_NULL;
        if (gAneLock) {
            IOLockLock(gAneLock);
            oldTask = cleanupLocked();
            IOLockUnlock(gAneLock);
        }
        if (oldTask != TASK_NULL) task_deallocate(oldTask);
        return IOUserClient::clientDied();
    }

    void stop(IOService *provider) override {
        task_t oldTask = TASK_NULL;
        if (gAneLock) {
            IOLockLock(gAneLock);
            oldTask = cleanupLocked();
            IOLockUnlock(gAneLock);
        }
        if (oldTask != TASK_NULL) task_deallocate(oldTask);
        IOUserClient::stop(provider);
    }

    void free() override {
        if (fOwningTask != TASK_NULL) {
            task_deallocate(fOwningTask);
            fOwningTask = TASK_NULL;
        }
        IOUserClient::free();
    }

    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                            IOExternalMethodDispatch *, OSObject *, void *) override {
        if (!args || !gAneLock || !gAneState) return kIOReturnBadArgument;

        /* Broker task-scoped IOSurface read/write runs outside gAneLock. */
        if (fType == ErhaiAneClientTypeBroker &&
            (selector == ErhaiAneSelBrokerReadSurface || selector == ErhaiAneSelBrokerWriteSurface)) {
            return brokerAccessClientSurface(selector == ErhaiAneSelBrokerWriteSurface, args);
        }

        /* _ANEVirtualClient SEL16 OOL descriptors must be prepared outside gAneLock. */
        if (fType == ErhaiAneClientTypeApp && selector == ErhaiAneSelVirtModelCmd) {
            bool inUseDesc = !(args->structureInput && args->structureInputSize > 0u) &&
                             (args->structureInputDescriptor != nullptr);
            size_t inLen = inUseDesc ? static_cast<size_t>(args->structureInputDescriptor->getLength())
                                     : static_cast<size_t>(args->structureInputSize);
            bool outUseDesc = !(args->structureOutput && args->structureOutputSize > 0u) &&
                              (args->structureOutputDescriptor != nullptr);
            size_t outCap = outUseDesc ? static_cast<size_t>(args->structureOutputDescriptor->getLength())
                                       : static_cast<size_t>(args->structureOutputSize);
            if (outUseDesc && args->structureOutputDescriptorSize && args->structureOutputDescriptorSize < outCap) {
                outCap = args->structureOutputDescriptorSize;
            }
            if (inLen == 0u || inLen > ERHAI_ANE_MAX_VIRT_DICT || outCap < 8u) {
                return kIOReturnBadArgument;
            }
            uint8_t *inBuf = nullptr;
            if (inUseDesc) {
                inBuf = static_cast<uint8_t *>(IOMallocData(inLen));
                if (!inBuf) return kIOReturnNoMemory;
                if (args->structureInputDescriptor->prepare(kIODirectionOut) != kIOReturnSuccess) {
                    IOFreeData(inBuf, inLen);
                    return kIOReturnBadArgument;
                }
                IOByteCount got = args->structureInputDescriptor->readBytes(0, inBuf, inLen);
                args->structureInputDescriptor->complete(kIODirectionOut);
                if (got != inLen) {
                    IOFreeData(inBuf, inLen);
                    return kIOReturnBadArgument;
                }
            }

            IOLockLock(gAneLock);
            if (fDead) {
                IOLockUnlock(gAneLock);
                if (inBuf) IOFreeData(inBuf, inLen);
                return kIOReturnNotOpen;
            }
            memset(&gScratchVirtDictIn, 0, sizeof(gScratchVirtDictIn));
            gScratchVirtDictIn.data_len = static_cast<uint32_t>(inLen);
            gScratchVirtDictIn.timeout_ms = ERHAI_ANE_DEFAULT_TIMEOUT_MS;
            memcpy(gScratchVirtDictIn.data, inBuf ? inBuf : static_cast<const uint8_t *>(args->structureInput), inLen);
            if (inBuf) IOFreeData(inBuf, inLen);

            uint32_t jobId = 0;
            ane::Status st = gAneState->submitVirtModelCmd(fClientId, gScratchVirtDictIn, &jobId);
            IOReturn kr = kIOReturnSuccess;
            uint8_t *outBuf = nullptr;
            uint32_t outDataLen = 0;
            if (st != ane::Status::Ok) {
                kr = statusToIOReturn(st);
            } else {
                IOLockWakeup(gAneLock, &gBrokerWakeChan, true);
                memset(&gScratchVirtDictOut, 0, sizeof(gScratchVirtDictOut));
                kr = waitJobLocked(jobId, ERHAI_ANE_DEFAULT_TIMEOUT_MS,
                                   nullptr, nullptr, nullptr, nullptr, &gScratchVirtDictOut, nullptr);
                if (kr == kIOReturnSuccess) {
                    if (gScratchVirtDictOut.data_len > ERHAI_ANE_MAX_VIRT_DICT ||
                        8u + gScratchVirtDictOut.data_len > outCap) {
                        kr = kIOReturnNoSpace;
                    } else if (!outUseDesc) {
                        uint64_t len64 = gScratchVirtDictOut.data_len;
                        memset(args->structureOutput, 0, args->structureOutputSize);
                        memcpy(args->structureOutput, &len64, sizeof(len64));
                        memcpy(static_cast<uint8_t *>(args->structureOutput) + 8u,
                               gScratchVirtDictOut.data, gScratchVirtDictOut.data_len);
                        args->structureOutputSize = 8u + gScratchVirtDictOut.data_len;
                    } else {
                        outDataLen = gScratchVirtDictOut.data_len;
                        outBuf = static_cast<uint8_t *>(IOMallocData(outDataLen ? outDataLen : 1u));
                        if (!outBuf) {
                            kr = kIOReturnNoMemory;
                        } else if (outDataLen > 0u) {
                            memcpy(outBuf, gScratchVirtDictOut.data, outDataLen);
                        }
                    }
                }
            }
            IOLockUnlock(gAneLock);

            if (outUseDesc && kr == kIOReturnSuccess) {
                uint64_t len64 = outDataLen;
                if (args->structureOutputDescriptor->prepare(kIODirectionIn) != kIOReturnSuccess) {
                    kr = kIOReturnBadArgument;
                } else {
                    bool ok = (args->structureOutputDescriptor->writeBytes(0, &len64, sizeof(len64)) == sizeof(len64));
                    if (ok && outDataLen > 0u) {
                        ok = (args->structureOutputDescriptor->writeBytes(8, outBuf, outDataLen) == outDataLen);
                    }
                    args->structureOutputDescriptor->complete(kIODirectionIn);
                    if (ok) {
                        args->structureOutputDescriptorSize = 8u + outDataLen;
                    } else {
                        kr = kIOReturnError;
                    }
                }
            }
            if (outBuf) IOFreeData(outBuf, outDataLen ? outDataLen : 1u);
            return kr;
        }

        /*
         * Perform user-space copyin for _ANEVirtualClient SEL19 BEFORE taking
         * gAneLock, because copyin() may fault and sleep.
         */
        ErhaiAneVirtEvalIn virtEvalIn{};
        bool haveVirtEval = false;
        if (fType == ErhaiAneClientTypeApp && selector == ErhaiAneSelVirtEvaluate) {
            if (!args->structureInput || args->structureInputSize < 16u) {
                return kIOReturnBadArgument;
            }
            uint64_t userPtr = 0;
            memcpy(&userPtr, args->structureInput, sizeof(userPtr));
            if (userPtr == 0u) return kIOReturnBadArgument;
            uint32_t ubuf[kVirtEvalUserBufBytes / sizeof(uint32_t)]{};
            if (copyin(CAST_USER_ADDR_T(userPtr), ubuf, sizeof(ubuf)) != 0) {
                return kIOReturnBadArgument;
            }
            virtEvalIn.program_handle = static_cast<uint64_t>(ubuf[0]);
            uint32_t nIn = 0u, nOut = 0u;
            for (uint32_t i = 0u; i < ERHAI_ANE_MAX_IO; ++i) {
                const uint32_t isid = ubuf[96u / 4u + i];
                const uint32_t osid = ubuf[608u / 4u + i];
                virtEvalIn.in_surface_ids[i] = isid;
                virtEvalIn.out_surface_ids[i] = osid;
                if (isid != 0u) nIn = i + 1u;
                if (osid != 0u) nOut = i + 1u;
            }
            virtEvalIn.in_surface_id = virtEvalIn.in_surface_ids[0];
            virtEvalIn.out_surface_id = virtEvalIn.out_surface_ids[0];
            virtEvalIn.num_inputs = nIn;
            virtEvalIn.num_outputs = nOut;
            virtEvalIn.flags = 0u;
            virtEvalIn.timeout_ms = ERHAI_ANE_DEFAULT_TIMEOUT_MS;
            haveVirtEval = true;

            /* Kernel-direct FastRPC fast-eval path: zero erhai-npud wakeup or context switch. */
            ErhaiAneFastEvalRegIn fastCfg{};
            bool haveFast = false;
            IOLockLock(gAneLock);
            if (!fDead) {
                haveFast = gAneState->lookupFastEval(fClientId, virtEvalIn.program_handle, &fastCfg);
            }
            IOLockUnlock(gAneLock);
            if (haveFast && virtEvalIn.num_inputs == 1u && virtEvalIn.num_outputs == 1u &&
                virtEvalIn.in_surface_id != virtEvalIn.out_surface_id) {
                int32_t dspRet = 0;
                const IOReturn fkr = executeKernelFastEval(
                    fOwningTask, virtEvalIn.in_surface_id, virtEvalIn.out_surface_id,
                    fastCfg, virtEvalIn.timeout_ms, &dspRet);
                if (fkr == kIOReturnSuccess && dspRet == 0) {
                    IOLockLock(gAneLock);
                    if (gAneState) gAneState->recordFastEvalComplete();
                    IOLockUnlock(gAneLock);
                    if (args->structureOutput && args->structureOutputSize >= 48u) {
                        memset(args->structureOutput, 0, args->structureOutputSize);
                        static_cast<uint8_t *>(args->structureOutput)[0] = 1u;
                    }
                    return kIOReturnSuccess;
                }
                /* Fail-closed fallback: invalidate stale fast-eval entry and proceed via erhai-npud. */
                IOLockLock(gAneLock);
                if (gAneState) gAneState->invalidateFastEval(virtEvalIn.program_handle);
                IOLockUnlock(gAneLock);
            }
        }

        IOLockLock(gAneLock);
        if (fDead) {
            IOLockUnlock(gAneLock);
            return kIOReturnNotOpen;
        }

        IOReturn kr = kIOReturnUnsupported;

        if (fType == ErhaiAneClientTypeBroker) {
            switch (selector) {
            case ErhaiAneSelGetInfo: {
                if (!args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneDeviceInfoOut)) {
                    kr = kIOReturnBadArgument;
                    break;
                }
                uint32_t cState = 0;
                uint64_t cGen = 0;
                bool handed = false, verAgreed = false, chUp = false;
                bool snapOk = sm8750_cdsp_snapshot(&cState, &cGen, &handed, &verAgreed, &chUp);
                uint32_t cdspOnline = (snapOk && cState == 4u && chUp) ? 1u : 0u;
                auto *out = static_cast<ErhaiAneDeviceInfoOut *>(args->structureOutput);
                gAneState->fillInfo(out, cdspOnline, cGen);
                args->structureOutputSize = sizeof(*out);
                kr = kIOReturnSuccess;
                break;
            }

            case ErhaiAneSelBrokerDequeue: {
                if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneBrokerDequeueIn) ||
                    !args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneBrokerJobOut)) {
                    kr = kIOReturnBadArgument;
                    break;
                }
                auto *in = static_cast<const ErhaiAneBrokerDequeueIn *>(args->structureInput);
                auto *out = static_cast<ErhaiAneBrokerJobOut *>(args->structureOutput);
                uint32_t timeoutMs = in->timeout_ms ? in->timeout_ms : 500u;
                if (timeoutMs > 5000u) timeoutMs = 5000u;

                bool dequeued = !fDead && gAneState->dequeueForBroker(fBrokerId, out);
                if (!dequeued && !fDead) {
                    const uint64_t now = aneNowUs();
                    const uint64_t lastVirt = __atomic_load_n(&gLastVirtEvalUs, __ATOMIC_ACQUIRE);
                    if (lastVirt != 0u && now >= lastVirt && (now - lastVirt) < kVirtEvalBurstWindowUs) {
                        uint32_t lastSeq = __atomic_load_n(&gBrokerQueueSeq, __ATOMIC_ACQUIRE);
                        while (!fDead && !(dequeued = gAneState->dequeueForBroker(fBrokerId, out))) {
                            if (aneNowUs() - now >= kVirtEvalBrokerSpinUs) break;
                            IOLockUnlock(gAneLock);
                            while (__atomic_load_n(&gBrokerQueueSeq, __ATOMIC_ACQUIRE) == lastSeq) {
                                if (aneNowUs() - now >= kVirtEvalBrokerSpinUs) break;
                                __asm__ volatile("yield" ::: "memory");
                            }
                            lastSeq = __atomic_load_n(&gBrokerQueueSeq, __ATOMIC_ACQUIRE);
                            IOLockLock(gAneLock);
                        }
                    }
                }

                uint64_t deadline = 0;
                clock_interval_to_deadline(timeoutMs, kMillisecondScale, &deadline);

                while (!fDead && !dequeued && !(dequeued = gAneState->dequeueForBroker(fBrokerId, out))) {
                    int wr = IOLockSleepDeadline(gAneLock, &gBrokerWakeChan, deadline, THREAD_ABORTSAFE);
                    if (wr == THREAD_TIMED_OUT) {
                        kr = kIOReturnTimeout;
                        goto done;
                    }
                    if (wr == THREAD_INTERRUPTED) {
                        kr = kIOReturnAborted;
                        goto done;
                    }
                }
                if (fDead) {
                    kr = kIOReturnAborted;
                    break;
                }
                args->structureOutputSize = sizeof(*out);
                kr = kIOReturnSuccess;
                break;
            }

            case ErhaiAneSelBrokerComplete: {
                if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneBrokerCompleteIn)) {
                    kr = kIOReturnBadArgument;
                    break;
                }
                auto *in = static_cast<const ErhaiAneBrokerCompleteIn *>(args->structureInput);
                bool wake = false;
                ane::Status st = gAneState->completeFromBroker(fBrokerId, *in, &wake);
                if (wake) {
                    __atomic_fetch_add(&gJobDoneSeq, 1u, __ATOMIC_RELEASE);
                    IOLockWakeup(gAneLock, &gClientWakeChan, false);
                }
                kr = statusToIOReturn(st);
                break;
            }

            case ErhaiAneSelBrokerHeartbeat: {
                if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneBrokerHeartbeatIn)) {
                    kr = kIOReturnBadArgument;
                    break;
                }
                kr = kIOReturnSuccess;
                break;
            }

            case ErhaiAneSelBrokerRegisterFastEval: {
                if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneFastEvalRegIn)) {
                    kr = kIOReturnBadArgument;
                    break;
                }
                auto *in = static_cast<const ErhaiAneFastEvalRegIn *>(args->structureInput);
                kr = statusToIOReturn(gAneState->registerFastEval(fBrokerId, *in));
                break;
            }

            case ErhaiAneSelBrokerUnregisterFastEval: {
                if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneFastEvalUnregIn)) {
                    kr = kIOReturnBadArgument;
                    break;
                }
                auto *in = static_cast<const ErhaiAneFastEvalUnregIn *>(args->structureInput);
                kr = statusToIOReturn(gAneState->unregisterFastEval(fBrokerId, in->program_handle));
                break;
            }

            default:
                gAneState->recordUnsupportedCall();
                kr = kIOReturnUnsupported;
                break;
            }
            goto done;
        }

        /* App client (fType == ErhaiAneClientTypeApp): Erhai ABI + _ANEVirtualClient SEL0/15-19 */
        switch (selector) {
        case ErhaiAneSelGetInfo: {
            if (args->scalarOutput && args->scalarOutputCount >= 1u &&
                args->structureOutputSize == 0u && !args->structureOutputDescriptor) {
                /* _ANEVirtualClient scalar connection readiness probe */
                args->scalarOutput[0] = gAneState->brokerOnline() ? 1ULL : 0ULL;
                args->scalarOutputCount = 1u;
                kr = kIOReturnSuccess;
                break;
            }
            if (!args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneDeviceInfoOut)) {
                kr = kIOReturnBadArgument;
                break;
            }
            uint32_t cState = 0;
            uint64_t cGen = 0;
            bool handed = false, verAgreed = false, chUp = false;
            bool snapOk = sm8750_cdsp_snapshot(&cState, &cGen, &handed, &verAgreed, &chUp);
            uint32_t cdspOnline = (snapOk && cState == 4u && chUp) ? 1u : 0u;
            auto *out = static_cast<ErhaiAneDeviceInfoOut *>(args->structureOutput);
            gAneState->fillInfo(out, cdspOnline, cGen);
            args->structureOutputSize = sizeof(*out);
            kr = kIOReturnSuccess;
            break;
        }

        case ErhaiAneSelCompileModel: {
            if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneCompileIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneCompileOut)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *in = static_cast<const ErhaiAneCompileIn *>(args->structureInput);
            auto *out = static_cast<ErhaiAneCompileOut *>(args->structureOutput);
            uint32_t jobId = 0;
            ane::Status st = gAneState->submitCompile(fClientId, *in, &jobId);
            if (st != ane::Status::Ok) {
                kr = statusToIOReturn(st);
                break;
            }
            IOLockWakeup(gAneLock, &gBrokerWakeChan, true);
            kr = waitJobLocked(jobId, in->timeout_ms, out, nullptr, nullptr);
            if (kr == kIOReturnSuccess) args->structureOutputSize = sizeof(*out);
            break;
        }

        case ErhaiAneSelLoadModel: {
            if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneModelOpIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneModelOpOut)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *in = static_cast<const ErhaiAneModelOpIn *>(args->structureInput);
            auto *out = static_cast<ErhaiAneModelOpOut *>(args->structureOutput);
            ane::Status st = gAneState->loadModel(fClientId, in->model_handle, out);
            kr = statusToIOReturn(st);
            if (kr == kIOReturnSuccess) args->structureOutputSize = sizeof(*out);
            break;
        }

        case ErhaiAneSelEvaluate: {
            if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneEvalIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneEvalOut)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *in = static_cast<const ErhaiAneEvalIn *>(args->structureInput);
            auto *out = static_cast<ErhaiAneEvalOut *>(args->structureOutput);
            uint32_t jobId = 0;
            ane::Status st = gAneState->submitEval(fClientId, *in, &jobId);
            if (st != ane::Status::Ok) {
                kr = statusToIOReturn(st);
                break;
            }
            IOLockWakeup(gAneLock, &gBrokerWakeChan, true);
            kr = waitJobLocked(jobId, in->timeout_ms, nullptr, out, nullptr);
            if (kr == kIOReturnSuccess) args->structureOutputSize = sizeof(*out);
            break;
        }

        case ErhaiAneSelUnloadModel: {
            if (!args->structureInput || args->structureInputSize != sizeof(ErhaiAneModelOpIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneModelOpOut)) {
                kr = kIOReturnBadArgument;
                break;
            }
            auto *in = static_cast<const ErhaiAneModelOpIn *>(args->structureInput);
            auto *out = static_cast<ErhaiAneModelOpOut *>(args->structureOutput);
            memset(out, 0, sizeof(*out));
            out->model_handle = in->model_handle;
            uint32_t jobId = 0;
            ane::Status st = gAneState->submitUnload(fClientId, in->model_handle, &jobId);
            if (st != ane::Status::Ok) {
                kr = statusToIOReturn(st);
                break;
            }
            if (jobId != 0u) {
                IOLockWakeup(gAneLock, &gBrokerWakeChan, true);
                kr = waitJobLocked(jobId, 2000u, nullptr, nullptr, out);
            } else {
                kr = kIOReturnSuccess;
            }
            if (kr == kIOReturnSuccess) args->structureOutputSize = sizeof(*out);
            break;
        }

        case ErhaiAneSelVirtNegotiate: {
            if (!args->structureOutput || args->structureOutputSize < 192u) {
                kr = kIOReturnBadArgument;
                break;
            }
            memset(args->structureOutput, 0, 192u);
            auto *u = static_cast<uint32_t *>(args->structureOutput);
            auto *q = static_cast<uint64_t *>(args->structureOutput);
            u[0] = 0u;
            u[1] = 3u;
            /* Bit 2 (0x4) enables SEL16 IOCFSerialize compile/load/unload legacy protocol (<= 0x20406). */
            q[1] = 0x0000000700000007ULL;
            args->structureOutputSize = 192u;
            kr = kIOReturnSuccess;
            break;
        }

        case ErhaiAneSelVirtDeviceInfo: {
            if (!args->structureOutput || args->structureOutputSize < 88u) {
                kr = kIOReturnBadArgument;
                break;
            }
            memset(args->structureOutput, 0, 88u);
            if (gAneState->brokerOnline()) {
                auto *b = static_cast<uint8_t *>(args->structureOutput);
                auto *u = static_cast<uint32_t *>(args->structureOutput);
                auto *q = static_cast<uint64_t *>(args->structureOutput);
                q[2] = kAneSubtypeH16;
                b[24] = 1u; /* hasANE = YES */
                u[9] = kAneNumANEs;
                u[10] = kAneNumCores;
                memcpy(b + 44, "h16", 4);
            }
            args->structureOutputSize = 88u;
            kr = kIOReturnSuccess;
            break;
        }

        case ErhaiAneSelVirtValidate: {
            if (!args->structureInput || args->structureInputSize == 0u ||
                args->structureInputSize > ERHAI_ANE_VIRT_VALIDATE_LEN ||
                !args->scalarOutput || args->scalarOutputCount < 1u) {
                kr = kIOReturnBadArgument;
                break;
            }
            memset(&gScratchVirtValIn, 0, sizeof(gScratchVirtValIn));
            gScratchVirtValIn.data_len = static_cast<uint32_t>(args->structureInputSize);
            gScratchVirtValIn.timeout_ms = ERHAI_ANE_DEFAULT_TIMEOUT_MS;
            memcpy(gScratchVirtValIn.data, args->structureInput, args->structureInputSize);

            uint32_t jobId = 0;
            ane::Status st = gAneState->submitVirtValidate(fClientId, gScratchVirtValIn, &jobId);
            if (st != ane::Status::Ok) {
                args->scalarOutput[0] = 0ULL;
                args->scalarOutputCount = 1u;
                kr = statusToIOReturn(st);
                break;
            }
            IOLockWakeup(gAneLock, &gBrokerWakeChan, true);
            ErhaiAneVirtValidateOut vOut{};
            kr = waitJobLocked(jobId, ERHAI_ANE_DEFAULT_TIMEOUT_MS,
                               nullptr, nullptr, nullptr, &vOut, nullptr, nullptr);
            if (kr == kIOReturnSuccess) {
                args->scalarOutput[0] = vOut.written_len;
                args->scalarOutputCount = 1u;
            } else {
                args->scalarOutput[0] = 0ULL;
                args->scalarOutputCount = 1u;
            }
            break;
        }



        case ErhaiAneSelVirtEvaluate: {
            if (!haveVirtEval) {
                kr = kIOReturnBadArgument;
                break;
            }
            uint32_t jobId = 0;
            ane::Status st = gAneState->submitVirtEval(fClientId, virtEvalIn, &jobId);
            if (st != ane::Status::Ok) {
                kr = statusToIOReturn(st);
                break;
            }
            __atomic_store_n(&gLastVirtEvalUs, aneNowUs(), __ATOMIC_RELEASE);
            __atomic_fetch_add(&gBrokerQueueSeq, 1u, __ATOMIC_RELEASE);
            IOLockWakeup(gAneLock, &gBrokerWakeChan, true);
            ErhaiAneVirtEvalOut veOut{};
            kr = waitJobLocked(jobId, virtEvalIn.timeout_ms,
                               nullptr, nullptr, nullptr, nullptr, nullptr, &veOut);
            if (args->structureOutput && args->structureOutputSize >= 48u) {
                memset(args->structureOutput, 0, args->structureOutputSize);
                static_cast<uint8_t *>(args->structureOutput)[0] = (kr == kIOReturnSuccess) ? 1u : 0u;
            }
            break;
        }

        default: {
            /* Fail-closed for any unknown Apple daemon selector (never panic/hang). */
            gAneState->recordUnsupportedCall();
            if (gUnsupportedLogCount < 8u) {
                gUnsupportedLogCount++;
                IOLog("ErhaiVirtualAne: fail-closed unsupported selector=%u type=%u\n",
                      selector, fType);
            }
            kr = kIOReturnUnsupported;
            break;
        }
        }

    done:
        IOLockUnlock(gAneLock);
        return kr;
    }
};
OSDefineMetaClassAndStructors(AppleVirtIONeuralEngineDeviceUserClient, IOUserClient)

extern "C" void erhai_virtual_ane_publish(IOService *provider) {
    if (!ERHAI_CDSP_VERIFIED || !provider) return;
    ensureAneGlobals();
    publishDeviceTreeAneType();

    if (auto *virtSvc = OSTypeAlloc(AppleVirtIONeuralEngineDevice)) {
        if (virtSvc->init() && virtSvc->attach(provider)) {
            if (!virtSvc->start(provider)) virtSvc->detach(provider);
        }
        virtSvc->release();
    }
    if (auto *h11Svc = OSTypeAlloc(H11ANEIn)) {
        if (h11Svc->init() && h11Svc->attach(provider)) {
            if (!h11Svc->start(provider)) h11Svc->detach(provider);
        }
        h11Svc->release();
    }
    IOLog("ErhaiVirtualAne: published AppleVirtIONeuralEngineDevice + H11ANEIn (SM8750 CDSP, h16/0xd0, SEL15-19 direct)\n");
}
