// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "ErhaiCdspBoard.h"
#include "QcomGlink.h"
#include "QcomSmp2p.h"
#include "QcomMdt.h"

// Linux-sm8750 v7.2.6 sm8750.dtsi:5826-5876 and qcom_q6v5_pas.c:1567-1583.
// The ErhaiAdsp worker owns this edge. No IRQ callback touches its state.
static_assert(ERHAI_CDSP_PAS == 18 && ERHAI_CDSP_DTB_PAS == 37, "unexpected PAS owner");
static_assert(ERHAI_CDSP_IMAGE_BASE + ERHAI_CDSP_IMAGE_SIZE <= ERHAI_CDSP_DTB_BASE,
              "overlapping compute firmware");
struct Sm8750Cdsp {
    struct Region {
        uint32_t pas;
        uint64_t base, size;
        bool fits(const QcomMdtImage &mdt) const {
            if (!size || (base | size) & 4095 || base + size < base ||
                !mdt.count || mdt.count > QCOM_MDT_MAX_SEGMENTS ||
                !qcom_mdt_span(&mdt) || qcom_mdt_span(&mdt) > size) return false;
            bool any = false;
            for (unsigned i = 0; i < mdt.count; ++i) {
                uint64_t at;
                if (!mdt.segment[i].load) continue;
                if (qcom_mdt_place(&mdt, i, base, size, &at)) return false;
                any = true;
            }
            return any;
        }
    };
    static constexpr Region dtb() { return {ERHAI_CDSP_DTB_PAS, ERHAI_CDSP_DTB_BASE, ERHAI_CDSP_DTB_SIZE}; }
    static constexpr Region image() { return {ERHAI_CDSP_PAS, ERHAI_CDSP_IMAGE_BASE, ERHAI_CDSP_IMAGE_SIZE}; }
    enum State { Off, Starting, Waiting, Negotiating, Online, Stopped, Fault, Quarantined };
    State state;
    bool ownDtb, ownImage, proxy, handed;
    QcomSmp2p signals;
    QcomGlink link;
    QcomGlinkChannel *channel;

    template<class Owner> void stop(Owner &owner, bool fault) {
        if (state == Off || state == Fault || state == Stopped || state == Quarantined) return;
        state = Quarantined;
        owner.mask();
        if (ownImage && !owner.shutdown(image().pas)) return;
        ownImage = false;
        if (ownDtb && !owner.shutdown(dtb().pas)) return;
        ownDtb = false;
        if (proxy && !owner.drop()) return;
        proxy = false;
        if (!owner.unload()) return;
        state = fault ? Fault : Stopped;
    }

    template<class Owner> bool boot(Owner &owner, bool verified) {
        if (!verified || state != Off || !owner.available()) return false;
        state = Starting;
        bool ok = owner.open() && dtb().fits(owner.dtb.mdt) && image().fits(owner.main.mdt);
        if (ok) {
            proxy = true;
            ok = owner.acquire() && owner.prepare(signals) &&
                 owner.start(owner.dtb, dtb(), ownDtb) && owner.start(owner.main, image(), ownImage);
        }
        if (!ok) stop(owner, true);
        else state = Waiting;
        if (state != Quarantined) owner.close();
        return ok;
    }

    template<class Owner> void service(Owner &owner) {
        if (state != Waiting && state != Negotiating && state != Online) return;
        if (!signals.in) signals.in = owner.inbound();
        if (!signals.in && state == Waiting) return;
        uint32_t value, changed;
        if (qcom_smp2p_service(&signals, "slave-kernel", &value, &changed)) owner.kick();
        // fatal wins over coincident ready/handover. Never reconnect across a restart.
        if ((value & 1) || signals.ssr_acked || (!(value & 2) && state != Waiting)) return stop(owner, true);
        if ((value & 4) && !handed) {
            proxy = false;
            if (!owner.drop()) {
                stop(owner, true);
                state = Quarantined;
                return;
            }
            handed = true;
        }
        if (!(value & 2)) return;
        if (state == Waiting) {
            if (!owner.connect(link)) return stop(owner, true);
            link.require_v1 = 1;
            // N0 advertises no incoming data intents. Only the channel handshake is public.
            const QcomGlinkClient client = {};
            channel = qcom_glink_channel(&link, ERHAI_CDSP_CHANNEL, 0, 0, nullptr, &client, nullptr, 1);
            if (!channel) return stop(owner, true);
            state = Negotiating;
        }
        if (!link.rx.data) owner.receive(link);
        if (*link.tx.tail >= link.tx.length || (*link.tx.tail & 7) ||
            (link.rx.data && (*link.rx.head >= link.rx.length || (*link.rx.head & 7)))) return stop(owner, true);
        if (qcom_glink_poll(&link) < 0 || (state == Online && !channel->up)) return stop(owner, true);
        if (handed && link.version_agreed && channel->up) state = Online;
    }

    int send(const void *data, uint32_t bytes) {
        if (state != Online || !channel || !channel->up || !link.version_agreed) return QcomGlinkNotOpen;
        if (bytes > link.tx.length / 2) return QcomGlinkTooBig;
        return qcom_glink_send(&link, channel, data, bytes);
    }
};
