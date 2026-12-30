// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <IOKit/IOLib.h>
#include <IOKit/IOLocks.h>
#include <IOKit/IOUserClient.h>
#include "ErhaiCdspBoard.h"
#include "FastRpcAbi.h"

extern "C" bool sm8750_cdsp_snapshot(uint32_t *state, uint64_t *generation, bool *handed,
                                     bool *versionAgreed, bool *channelUp);
extern "C" bool sm8750_cdsp_request_on_demand(void);

class Sm8750FastRpc : public IOService {
    OSDeclareDefaultStructors(Sm8750FastRpc);
public:
    bool start(IOService *provider) override {
        if (!IOService::start(provider)) return false;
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

// IOKit UserClient shell for SM8750 Hexagon CDSP FastRPC.
// Remains fail-closed while ERHAI_CDSP_VERIFIED is zero so unverified builds
// never expose live CDSP hardware paths to userspace.
class Sm8750FastRpcUserClient : public IOUserClient {
    OSDeclareDefaultStructors(Sm8750FastRpcUserClient);
    IOLock *fLock = nullptr;
    task_t fTask = TASK_NULL;
    bool fEntitled = false;
    bool fDead = false;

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
        return true;
    }

    IOReturn clientDied() override {
        if (fLock) {
            IOLockLock(fLock);
            fDead = true;
            IOLockUnlock(fLock);
        }
        return IOUserClient::clientDied();
    }

    IOReturn clientClose() override {
        if (fLock) {
            IOLockLock(fLock);
            fDead = true;
            IOLockUnlock(fLock);
        }
        terminate();
        return kIOReturnSuccess;
    }

    void stop(IOService *provider) override {
        if (fLock) {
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
        const bool dead = fDead;
        const bool allowed = fEntitled;
        IOLockUnlock(fLock);
        if (dead) return kIOReturnAborted;
        if (selector != Sm8750FastRpcMethodGetDspInfo && !allowed) return kIOReturnNotPrivileged;

        switch (selector) {
        case Sm8750FastRpcMethodGetDspInfo: {
            if (!args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcDspInfo))
                return kIOReturnBadArgument;
            auto *out = static_cast<Sm8750FastRpcDspInfo *>(args->structureOutput);
            bzero(out, sizeof(*out));
            uint32_t state = 0;
            uint64_t generation = 0;
            bool handed = false, versionAgreed = false, channelUp = false;
            const bool online = sm8750_cdsp_snapshot(&state, &generation, &handed, &versionAgreed, &channelUp);
            out->abiVersion = SM8750_FASTRPC_ABI_VERSION;
            out->cdspOnline = online ? 1u : 0u;
            out->computeCb = 2u;
            out->dspArch = SM8750_FASTRPC_DSP_ARCH_V79;
            out->hvxUnits = 4u;
            out->hmxAvailable = 1u;
            out->vtcmBytes = 8u * 1024u * 1024u;
            out->maxMappings = 64u;
            out->maxPending = 16u;
            out->quarantined = (state == 8u) ? 1u : 0u;
            args->structureOutputSize = sizeof(*out);
            return kIOReturnSuccess;
        }
        case Sm8750FastRpcMethodInitAttach:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcInitAttachIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcInitAttachOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodInitCreateUnsigned:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcInitCreateUnsignedIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcInitCreateUnsignedOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodMemMap:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcMemMapIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcMemMapOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodMemUnmap:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcMemUnmapIn))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodInvoke:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcInvokeIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcInvokeOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodAsyncSubmit:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcAsyncSubmitIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcAsyncSubmitOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodAsyncPoll:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcAsyncPollIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcAsyncPollOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodAsyncCancel:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcAsyncCancelIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcAsyncCancelOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        case Sm8750FastRpcMethodControl:
            if (!args->structureInput || args->structureInputSize != sizeof(Sm8750FastRpcControlIn) ||
                !args->structureOutput || args->structureOutputSize < sizeof(Sm8750FastRpcControlOut))
                return kIOReturnBadArgument;
            return kIOReturnNotReady;
        default:
            return kIOReturnBadArgument;
        }
    }
};

OSDefineMetaClassAndStructors(Sm8750FastRpcUserClient, IOUserClient)
