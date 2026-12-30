// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <initializer_list>
#include <cassert>
#include <cstring>
#include "Sm8750Cdsp.h"
#include "Sm8750DspPas.h"

using Edge = Sm8750Cdsp;
struct Fixture {
    struct Firmware {QcomMdtImage mdt;};
    Firmware dtb{}, main{};
    Edge edge{};
    unsigned calls = 0, starts = 0, fail = 0, drops = 0, stops = 0, closes = 0;
    unsigned order[2]{};
    bool shutdownOk = true, availableNow = true;
    uint32_t out[QCOM_SMP2P_ITEM_BYTES/4]{}, in[QCOM_SMP2P_ITEM_BYTES/4]{};
    QcomSmp2p peer{};
    QcomGlink remote{};
    uint32_t offsets[4]{};
    uint8_t tx[1024]{}, rx[1024]{}, intent[128]{};

    Fixture() {
        auto &m = main.mdt;
        m.count = 1;
        m.max_address = m.segment[0].memory_size = 4096;
        m.relocatable = m.segment[0].load = 1;
        dtb = main;
    }
    bool available() {++calls; return availableNow;}
    bool open() {++calls; return true;}
    bool acquire() {++calls; return true;}
    void mask() {++calls;}
    void close() {++closes;}
    bool drop() {++drops; return true;}
    bool unload() {++calls; return true;}
    bool start(Firmware &, Edge::Region region, bool &owned) {
        ++starts;
        assert(region.pas == (starts == 1 ? 37u : 18u));
        owned = fail != 2*starts-1;
        return owned && fail != 2*starts;
    }
    bool shutdown(unsigned pas) {
        assert(stops < 2);
        order[stops++] = pas;
        Sm8750ScmOps ops{};
        ops.cookie = this;
        ops.smc = [](void *cookie, uint64_t *regs) {
            assert(regs[0] == 0x42000206 && (regs[2] == 18 || regs[2] == 37));
            regs[0] = 0;
            regs[1] = static_cast<Fixture *>(cookie)->shutdownOk ? 0 : 1;
            return 0;
        };
        ops.now_us = [](void *) -> uint64_t {return 0;};
        ops.sleep_us = [](void *, uint32_t) {};
        Sm8750Scm scm{};
        Sm8750ScmInit(&scm,&ops);
        Sm8750SmcResult result{};
        return sm8750_dsp_shutdown(&scm,pas,&result) == Sm8750ScmOk;
    }
    bool prepare(QcomSmp2p &s) {
        qcom_smp2p_init_out(&s, out, 0, 5);
        qcom_smp2p_init_out(&peer, in, 5, 0);
        return qcom_smp2p_add_entry(&peer, "slave-kernel") == 0;
    }
    uint32_t *inbound() {return in;}
    void kick() {}
    void receive(QcomGlink &) {assert(false);}
    bool connect(QcomGlink &link) {
        QcomGlinkFifo a{offsets, offsets+1, tx, sizeof tx}, b{offsets+2, offsets+3, rx, sizeof rx};
        qcom_glink_init(&link, a, b, nullptr, nullptr);
        qcom_glink_init(&remote, b, a, nullptr, nullptr);
        const QcomGlinkClient client{};
        return qcom_glink_channel(&remote, "fastrpcglink-apps-dsp", sizeof intent, 1, intent, &client, nullptr, 1);
    }
    void bits(unsigned value) {
        qcom_smp2p_update(&peer, 0, ~0u, value);
        edge.service(*this);
    }
    void boot() {
        assert(edge.boot(*this,true) && edge.state == Edge::Waiting);
        assert(edge.send("a",1) == QcomGlinkNotOpen);
        bits(2);
        assert(edge.state == Edge::Negotiating);
    }
};

int main()
{
    {
        Fixture f;
        assert(!f.edge.boot(f,ERHAI_CDSP_VERIFIED) && !f.calls && !f.starts);
        f.availableNow = false;
        assert(!f.edge.boot(f,true) && f.calls == 1);
        f.availableNow = true;
        f.main.mdt.max_address = Edge::image().size + 1;
        assert(!f.edge.boot(f,true) && !f.starts && !f.drops);
        auto m = f.dtb.mdt;
        m.relocatable = 0;
        assert(!Edge::dtb().fits(m));
        m.segment[0].address = Edge::dtb().base + Edge::dtb().size - 4096;
        assert(Edge::dtb().fits(m));
        ++m.segment[0].address;
        assert(!Edge::dtb().fits(m));
    }
    for (unsigned i=1; i<=4; ++i) {
        Fixture f;
        f.fail = i;
        assert(!f.edge.boot(f,true) && f.edge.state == Edge::Fault);
        assert(f.stops == i/2 && f.drops == 1 && f.closes == 1);
        if (f.stops) assert(f.order[f.stops-1] == 37);
        if (f.stops == 2) assert(f.order[0] == 18);
        assert(!f.edge.boot(f,true));
    }
    {
        Fixture f;
        f.fail = 4;
        f.shutdownOk = false;
        assert(!f.edge.boot(f,true) && f.edge.state == Edge::Quarantined);
        assert(f.stops == 1 && f.order[0] == 18 && !f.drops && !f.closes);
    }
    for (unsigned cmd : {unsigned(QCOM_GLINK_OPEN), unsigned(QCOM_GLINK_VERSION_ACK)}) {
        Fixture f;
        f.boot();
        f.rx[0] = cmd;
        f.rx[2] = 2;
        f.offsets[2] = 8;
        f.bits(2);
        assert(f.edge.state == Edge::Fault && f.stops == 2);
    }
    for (unsigned end = 0; end < 3; ++end) {
        Fixture f;
        f.boot();
        for (unsigned i=0; i<6; ++i) {
            assert(qcom_glink_poll(&f.remote) >= 0);
            f.bits(2);
        }
        assert(f.edge.link.version_agreed && f.edge.channel->up);
        assert(f.edge.send("a",1) == QcomGlinkNotOpen);
        f.bits(6);
        assert(f.edge.state == Edge::Online && f.edge.send("a",1) == 0);
        if (end) f.bits(end == 1 ? 7 : 0);
        else f.edge.stop(f,false);
        f.bits(6);
        assert(f.edge.state == (end ? Edge::Fault : Edge::Stopped));
        assert(f.edge.send("a",1) == QcomGlinkNotOpen && f.drops == 1);
        assert(f.stops == 2 && f.order[0] == 18 && f.order[1] == 37);
    }
}
