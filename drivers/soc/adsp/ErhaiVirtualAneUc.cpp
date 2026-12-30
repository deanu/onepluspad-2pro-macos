// SPDX-License-Identifier: BSD-2-Clause-Patent
// Clean-room Virtual Apple Neural Engine (ANE) IOKit driver and broker
// IOUserClient for SM8750 Hexagon v79 CDSP.
//
// Publishes H11ANEIn and AppleVirtIONeuralEngineDevice IOServices (with
// DeviceProperties for _ANEDeviceInfo) and routes MIL/Espresso compile/eval/
// unload requests to userspace erhai-npud via AppleVirtIONeuralEngineDeviceUserClient.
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

#include "ErhaiCdspBoard.h"
#include "VirtualAneAbi.h"
#include "VirtualAneState.h"

extern "C" bool sm8750_cdsp_snapshot(uint32_t *state, uint64_t *generation, bool *handed,
                                     bool *versionAgreed, bool *channelUp);

namespace {

constexpr uint32_t kAneSubtypeH16 = 0x50u;
constexpr uint32_t kAneNumANEs = 1u;
constexpr uint32_t kAneNumCores = 16u;

IOLock *gAneLock = nullptr;
ane::VirtualAneState<> *gAneState = nullptr;
uint32_t gBrokerWakeChan = 0;
uint32_t gClientWakeChan = 0;
uint32_t gUnsupportedLogCount = 0;

void ensureAneGlobals() {
    if (!gAneLock) gAneLock = IOLockAlloc();
    if (!gAneState && gAneLock) {
        IOLockLock(gAneLock);
        if (!gAneState) {
            gAneState = new ane::VirtualAneState<>();
            if (gAneState) gAneState->reset();
        }
        IOLockUnlock(gAneLock);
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
    if (!armIo) return;

    uint32_t aneType = kAneSubtypeH16;
    if (OSData *typeData = OSData::withBytes(&aneType, sizeof(aneType))) {
        armIo->setProperty("ane-type", typeData);
        typeData->release();
    }
    armIo->release();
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
    bool     fDead = false;

    void cleanupLocked() {
        if (!gAneState || fDead) return;
        fDead = true;
        if (fType == ErhaiAneClientTypeBroker && fBrokerId != 0u) {
            uint32_t aborted = gAneState->unregisterBroker(fBrokerId);
            fBrokerId = 0u;
            IOLockWakeup(gAneLock, &gClientWakeChan, false);
            IOLockWakeup(gAneLock, &gBrokerWakeChan, false);
            IOLog("ErhaiVirtualAne: broker disconnected (aborted %u jobs)\n", aborted);
        } else if (fClientId != 0u) {
            uint32_t reclaimed = gAneState->closeClient(fClientId);
            fClientId = 0u;
            if (reclaimed > 0u) {
                IOLockWakeup(gAneLock, &gBrokerWakeChan, false);
            }
            IOLockWakeup(gAneLock, &gClientWakeChan, false);
        }
    }

    IOReturn waitJobLocked(uint32_t jobId, uint32_t timeoutMs,
                           ErhaiAneCompileOut *cOut, ErhaiAneEvalOut *eOut,
                           ErhaiAneModelOpOut *mOut) {
        if (timeoutMs == 0u) timeoutMs = ERHAI_ANE_DEFAULT_TIMEOUT_MS;
        if (timeoutMs > ERHAI_ANE_MAX_TIMEOUT_MS) timeoutMs = ERHAI_ANE_MAX_TIMEOUT_MS;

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
        ane::Status st = gAneState->collectJob(jobId, cOut, eOut, mOut);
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
        }
        IOLockUnlock(gAneLock);
        return st == ane::Status::Ok;
    }

    IOReturn clientClose() override {
        if (gAneLock) {
            IOLockLock(gAneLock);
            cleanupLocked();
            IOLockUnlock(gAneLock);
        }
        terminate();
        return kIOReturnSuccess;
    }

    IOReturn clientDied() override {
        if (gAneLock) {
            IOLockLock(gAneLock);
            cleanupLocked();
            IOLockUnlock(gAneLock);
        }
        return IOUserClient::clientDied();
    }

    void stop(IOService *provider) override {
        if (gAneLock) {
            IOLockLock(gAneLock);
            cleanupLocked();
            IOLockUnlock(gAneLock);
        }
        IOUserClient::stop(provider);
    }

    IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *args,
                            IOExternalMethodDispatch *, OSObject *, void *) override {
        if (!args || !gAneLock || !gAneState) return kIOReturnBadArgument;

        IOLockLock(gAneLock);
        if (fDead) {
            IOLockUnlock(gAneLock);
            return kIOReturnNotOpen;
        }

        IOReturn kr = kIOReturnUnsupported;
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

        case ErhaiAneSelCompileModel: {
            if (fType != ErhaiAneClientTypeApp ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneCompileIn) ||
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
            if (fType != ErhaiAneClientTypeApp ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneModelOpIn) ||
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
            if (fType != ErhaiAneClientTypeApp ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneEvalIn) ||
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
            if (fType != ErhaiAneClientTypeApp ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneModelOpIn) ||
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

        case ErhaiAneSelBrokerDequeue: {
            if (fType != ErhaiAneClientTypeBroker ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneBrokerDequeueIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(ErhaiAneBrokerJobOut)) {
                kr = kIOReturnNotPrivileged;
                break;
            }
            auto *in = static_cast<const ErhaiAneBrokerDequeueIn *>(args->structureInput);
            auto *out = static_cast<ErhaiAneBrokerJobOut *>(args->structureOutput);
            uint32_t timeoutMs = in->timeout_ms ? in->timeout_ms : 500u;
            if (timeoutMs > 5000u) timeoutMs = 5000u;

            uint64_t deadline = 0;
            clock_interval_to_deadline(timeoutMs, kMillisecondScale, &deadline);

            while (!fDead && !gAneState->dequeueForBroker(fBrokerId, out)) {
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
            if (fType != ErhaiAneClientTypeBroker ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneBrokerCompleteIn)) {
                kr = kIOReturnNotPrivileged;
                break;
            }
            auto *in = static_cast<const ErhaiAneBrokerCompleteIn *>(args->structureInput);
            bool wake = false;
            ane::Status st = gAneState->completeFromBroker(fBrokerId, *in, &wake);
            if (wake) IOLockWakeup(gAneLock, &gClientWakeChan, false);
            kr = statusToIOReturn(st);
            break;
        }

        case ErhaiAneSelBrokerHeartbeat: {
            if (fType != ErhaiAneClientTypeBroker ||
                !args->structureInput || args->structureInputSize != sizeof(ErhaiAneBrokerHeartbeatIn)) {
                kr = kIOReturnNotPrivileged;
                break;
            }
            kr = kIOReturnSuccess;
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
    IOLog("ErhaiVirtualAne: published AppleVirtIONeuralEngineDevice + H11ANEIn (SM8750 CDSP)\n");
}
