#!/usr/bin/env python3
"""Pack a raw IR3 binary (.ir3 from spirv2ir3_a830) into a C header.

Usage: gen_ir3_header.py IN.ir3 OUT.h SYMBOL [COMMENT_LINE ...]

The header is a plain `static const uint8_t SYMBOL[]` array plus a
`SYMBOL_COUNT` define, which is what nm_pm4_cs.c includes.
"""
import sys


def main(argv):
    if len(argv) < 4:
        sys.stderr.write(__doc__)
        return 2
    src, dst, sym = argv[1], argv[2], argv[3]
    comments = argv[4:]

    data = open(src, "rb").read()
    lines = ["// %s" % c for c in comments]
    if lines:
        lines.append("")
    lines.append("static const uint8_t %s[] = {" % sym)
    for i in range(0, len(data), 12):
        lines.append("    " + ", ".join("0x%02x" % b for b in data[i:i + 12]) + ",")
    lines.append("};")
    lines.append("#define %s_COUNT %uu" % (sym, len(data)))
    open(dst, "w").write("\n".join(lines) + "\n")
    sys.stderr.write("%s: %s %d bytes\n" % (dst, sym, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
