#!/usr/bin/env python3
"""Decode an A830 PM4 IB (from a generated a830_*_ib.h) packet by packet.

Usage: decode_ib.py a830_cs_ib.h [g_ib_cs]

Register and opcode names come from the Mesa-generated headers checked into
NativeMetal-a8xx (cpp/pm4-a740/third_party/mesa-registers/generated). Point
NM_MESA_REG at that directory if this tree is not laid out as a sibling of
native-metal-port/.
"""
import re, sys, os

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.environ.get(
    "NM_MESA_REG",
    os.path.normpath(os.path.join(
        HERE, "..", "..", "..", "NativeMetal-a8xx", "cpp", "pm4-a740",
        "third_party", "mesa-registers", "generated")))

def load_regs():
    m = {}
    for f in ["a6xx.xml.h", "adreno_control_regs.xml.h", "adreno_pipe_regs.xml.h"]:
        p = os.path.join(GEN, f)
        if not os.path.exists(p):
            continue
        for line in open(p, errors="replace"):
            g = re.match(r"\s*#define\s+(REG_[A-Za-z0-9_]+)\s+(?:__FD_DEPRECATED\s+)?0x([0-9a-fA-F]+)", line)
            if g:
                name, val = g.group(1), int(g.group(2), 16)
                if name not in m:
                    m[name] = val
    byval = {}
    for n, v in m.items():
        byval.setdefault(v, []).append(n)
    return byval

def load_opcodes():
    p = os.path.join(GEN, "adreno_pm4.xml.h")
    txt = open(p, errors="replace").read()
    blk = re.search(r"enum adreno_pm4_type3_packets\s*\{(.*?)\};", txt, re.S)
    ops = {}
    for line in blk.group(1).splitlines():
        g = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*(\d+)", line)
        if g:
            ops.setdefault(int(g.group(2)), []).append(g.group(1))
    return ops

def odd_parity_bit(val):
    v = val
    v ^= v >> 16
    v ^= v >> 8
    v ^= v >> 4
    v &= 0xf
    return (~0x6996 >> v) & 1

def calc_odd_parity_bit(val):
    idx = 0xf & (val ^ (val >> 4) ^ (val >> 8) ^ (val >> 12) ^ (val >> 16) ^ (val >> 20) ^ (val >> 24) ^ (val >> 28))
    return (0x9669 >> idx) & 1

def load_ib(path, name):
    txt = open(path).read()
    m = re.search(r"static const uint32_t\s+" + re.escape(name) + r"\s*\[\]\s*=\s*\{(.*?)\};", txt, re.S)
    body = re.sub(r"/\*.*?\*/", "", m.group(1), flags=re.S)
    return [int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{1,8})u", body)]

def regname(byval, r):
    names = byval.get(r)
    if not names:
        return "0x%04x" % r
    # prefer non-deprecated-looking shortest
    names = sorted(names, key=lambda n: (n.startswith("REG_A6XX"), len(n)))
    return "0x%04x %s" % (r, "/".join(names[:3]))

def decode(ib, byval, ops):
    i = 0
    n = len(ib)
    while i < n:
        w = ib[i]
        top = w & 0xF0000000
        if top == 0x70000000 and (w & 0x0F000000) == 0:
            op = (w >> 16) & 0x7F
            cnt = w & 0x3FFF
            names = ops.get(op, ["OP_%02x" % op])
            print("%4d: PKT7 op=0x%02x cnt=%d  %s" % (i, op, cnt, "/".join(names[:2])))
            payload = ib[i+1:i+1+cnt]
            if op == 92:  # CP_CONTEXT_REG_BUNCH: reg/val pairs
                for k in range(0, cnt - 1, 2):
                    r = payload[k]; v = payload[k+1]
                    print("        %-46s = 0x%08x" % (regname(byval, r), v))
            elif op == 54 or op == 52 or op == 50:  # LOAD_STATE6
                print("        hdr=0x%08x" % payload[0])
                for k in range(1, cnt, 2):
                    print("        raw[%d]=0x%08x" % (k, payload[k]))
            else:
                for k, v in enumerate(payload):
                    print("        [%d]=0x%08x" % (k, v))
            i += 1 + cnt
        elif top == 0x40000000:
            r = (w >> 8) & 0x3FFFF
            cnt = w & 0x7F
            print("%4d: PKT4 reg=%s cnt=%d" % (i, regname(byval, r), cnt))
            for k in range(cnt):
                print("        = 0x%08x" % ib[i+1+k])
            i += 1 + cnt
        elif top == 0xC0000000 or top == 0x00000000:
            cnt = ((w >> 16) & 0x3FFF) + 1
            r = w & 0x7FFF
            print("%4d: PKT0 reg=%s cnt=%d" % (i, regname(byval, r), cnt))
            for k in range(cnt):
                print("        = 0x%08x" % ib[i+1+k])
            i += 1 + cnt
        elif w == 0x80000000:
            print("%4d: PKT2 NOP" % i)
            i += 1
        else:
            print("%4d: ?? 0x%08x (unrecognized, stopping)" % (i, w))
            i += 1

if __name__ == "__main__":
    path = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "g_ib_cs"
    byval = load_regs()
    ops = load_opcodes()
    ib = load_ib(path, name)
    print("== %s: %d dwords ==" % (name, len(ib)))
    decode(ib, byval, ops)
