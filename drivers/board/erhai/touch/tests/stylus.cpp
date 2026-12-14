// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../StylusHid.h"
#include <cassert>
#include <cstdio>
using namespace erhaitouch::stylus;
int main(){
    assert(validatePenDescriptor(kPenDescriptor.bytes,kPenDescriptor.length));
    uint8_t frame[120]={};auto *p=frame+65;p[0]=1;p[1]=0x42;p[2]=0x40;p[3]=0x2e;p[4]=0xe0;
    p[5]=0x40;p[7]=uint8_t(-30);p[8]=45;p[11]=3;
    for(unsigned i=0;i<13;++i)p[13]-=p[i];
    NtPen codec;PenSample sample;assert(checksum(frame,65) && codec.decode(frame,120,sample));
    assert(sample.point.x==16960 && sample.point.y==12000 && sample.axes.pressure==16384);
    for(unsigned angle=0;angle<360;angle+=90){
        uint8_t report[10];assert(packPenReport(sample,angle,report,10));PenSample decoded;
        assert(decodePenReport(report,10,decoded));assert(decoded.axes.pressure==16384);
        int tx[]={-30,-45,30,45},ty[]={45,-30,-45,30};
        assert(decoded.axes.tiltX==tx[angle/90] && decoded.axes.tiltY==ty[angle/90]);
        auto expected=pat_rotate(angle,16960,12000,33920,24000);
        assert(decoded.point.x==(int64_t(expected.x)*33919+(expected.width-1)/2)/(expected.width-1));
    }
    for(unsigned angle=0;angle<360;angle+=90){
        PenSample corner{{0,0},{kInRange|kTip,10,20,-30}};
        auto mapped=mapSensorPen(corner,angle);
        int x[]={0,0,33919,33919},y[]={23999,0,0,23999};
        int tx[]={-30,20,30,-20},ty[]={-20,-30,20,30};
        assert(mapped.point.x==x[angle/90] && mapped.point.y==y[angle/90]);
        assert(mapped.axes.tiltX==tx[angle/90] && mapped.axes.tiltY==ty[angle/90]);
    }
    auto opposite=mapSensorPen({{23999,33919},{kInRange,0,0,0}},0);
    assert(opposite.point.x==33919 && opposite.point.y==0);
    frame[0]=1;assert(!checksum(frame,65) && codec.decode(frame,120,sample));
    p[13]^=1;assert(!codec.decode(frame,120,sample));p[13]^=1;
    p[0]=0xff;assert(codec.decode(frame,120,sample));assert(!sample.axes.flags && sample.point.x==16960);
    assert(!codec.decode(frame,119,sample));
    for(unsigned enable=0;enable<2;++enable){unsigned writes=0,reads=0;
        assert(scanCommand(enable,[&](uint16_t c){assert(c==(enable?0x107f:0x117f));++writes;},
                           [&](){return ++reads==3?0:0x7f;},[](unsigned ms){assert(ms==20);}));
        assert(writes==1 && reads==3);
    }
    unsigned polls=0;assert(!scanCommand(true,[](uint16_t){},[&](){++polls;return 0x7f;},[](unsigned){}));assert(polls==5);
    puts("stylus descriptor, frame, rotation and scan command PASS");
}
