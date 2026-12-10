#!/bin/bash
# Build + run the A830-native triangle smoke test on the device.
set -e
cd /home/ehai/Desktop/erhai-handover
WS=$PWD
NM=NativeMetal-a8xx
SCHEMA=native-metal-port/$NM/schema/include
PM4A=native-metal-port/$NM/cpp/pm4-a830
PM4740=native-metal-port/$NM/cpp/pm4-a740
MESAREG=$PM4740/third_party/mesa-registers/generated
TOOLS=native-metal-port/onepluspad-2pro-macos/tools/nm-pm4-smoke
SDK=$WS/erhai-inputs/MacOSX26.1.sdk
OUT=/tmp/a830shader
mkdir -p "$OUT" build

# Regenerate VS/FS IR3 from GLSL (needs glslang + spirv2ir3_a830).
GV=/tmp/glslang-bin/root/usr/bin/glslang
$GV -V --target-env vulkan1.2 "$TOOLS/tri2_vs.vert" -o $OUT/tri2_vs.spv
$GV -V --target-env vulkan1.2 "$TOOLS/tri_fs.frag" -o $OUT/tri_fs.spv
$OUT/spirv2ir3_a830 $OUT/tri2_vs.spv main vert $OUT/tri2_vs.ir3 >/dev/null
# noaliasrt: force GPR FS output (r0) instead of alias.rt direct RT-register
# writes, which conflict with the SP_PS_OUTPUT_REG[0]=regid 0 GPR mapping.
IR3_SHADER_DEBUG=noaliasrt $OUT/spirv2ir3_a830 $OUT/tri_fs.spv main frag $OUT/tri_fs.ir3 >/dev/null
python3 - "$OUT" "$TOOLS" <<'PY'
import sys
out,tools=sys.argv[1],sys.argv[2]
for name in ("tri2_vs","tri_fs"):
    data=open(f"{out}/{name}.ir3","rb").read()
    with open(f"{tools}/{name}_ir3.h","w") as f:
        f.write(f"// A830 IR3 shader binary ({name}), compiled by spirv2ir3_a830 from GLSL.\n")
        f.write(f"static const uint8_t g_{name}_ir3[] = {{\n")
        for i in range(0,len(data),12):
            f.write("    "+", ".join(f"0x{b:02x}" for b in data[i:i+12])+",\n")
        f.write("};\n")
        f.write(f"#define g_{name}_ir3_COUNT {len(data)}u\n")
PY

# Host: PM4 library objects + IB generator.
CF="-std=c++20 -O1 -DCP_REG_TO_MEM_0_64B=CP_REG_TO_MEM_0_IS_64B \
-I$SCHEMA -I$PM4A/include -I$PM4740/include -I$MESAREG"
g++ $CF -c $PM4A/src/pm4_a830.cpp -o $OUT/pm4_a830.o
g++ $CF -c $PM4A/src/descriptors_a830.cpp -o $OUT/descriptors_a830.o
g++ $CF $TOOLS/gen_a830_triangle.cpp $OUT/pm4_a830.o $OUT/descriptors_a830.o -o $OUT/gen_a830_triangle
$OUT/gen_a830_triangle > $TOOLS/a830_triangle_ib.h

# Device: cross-compile and run.
docker run --rm -v "$WS:/ws" -v "$SDK:/sdk:ro" gunyahvm-macos-kit-build:1a685a24600754c0 bash -c '
set -e
CC=/usr/lib/llvm-21/bin/clang
$CC -target arm64-apple-macos14.0 -isysroot /sdk -arch arm64 -std=c11 -O1 -DNDEBUG \
  -I/ws/native-metal-port/onepluspad-2pro-macos/tools/nm-pm4-smoke \
  /ws/native-metal-port/onepluspad-2pro-macos/tools/nm-pm4-smoke/nm_pm4_triangle.c \
  -framework IOKit -framework CoreFoundation \
  --ld-path=/usr/lib/llvm-21/bin/ld64.lld -Wl,-platform_version,macos,14.0,26.1 \
  -o /ws/build/nm_pm4_triangle
'
# Fresh device filename each run: the IOKit client remembers the code
# signature of a process that previously hung the GPU and refuses to reopen
# 0x4147 for it (kr=0xe00002e2 "not permitted").
DEVNAME="nm_tri_$(date +%s)"
scp -q build/nm_pm4_triangle macroot:/tmp/$DEVNAME
ssh macroot "cd /tmp && codesign -s - --force $DEVNAME >/dev/null 2>&1 && ./$DEVNAME"
