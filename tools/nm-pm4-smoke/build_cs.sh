#!/bin/bash
# Build the A830-native compute shader smoke tool for the device.
# Host generator (x86_64 g++) + device binary (arm64 Mach-O via macOS kit-build container).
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

# 1) Host: compile the A830 PM4 library objects + IB generator.
CF="-std=c++20 -O1 -DCP_REG_TO_MEM_0_64B=CP_REG_TO_MEM_0_IS_64B \
-I$SCHEMA -I$PM4A/include -I$PM4740/include -I$MESAREG"
g++ $CF -c $PM4A/src/pm4_a830.cpp -o $OUT/pm4_a830.o
g++ $CF -c $PM4A/src/descriptors_a830.cpp -o $OUT/descriptors_a830.o
g++ $CF $TOOLS/gen_a830_cs.cpp $OUT/pm4_a830.o $OUT/descriptors_a830.o -o $OUT/gen_a830_cs
$OUT/gen_a830_cs > $TOOLS/a830_cs_ib.h

# 2) Device: cross-compile and link the smoke program in the container.
docker run --rm -v "$WS:/ws" -v "$SDK:/sdk:ro" gunyahvm-macos-kit-build:1a685a24600754c0 bash -c '
set -e
CC=/usr/lib/llvm-21/bin/clang; CXX=/usr/lib/llvm-21/bin/clang++
CFC="-target arm64-apple-macos14.0 -isysroot /sdk -arch arm64 -std=c11 -O1 -DNDEBUG"
CXXFLAGS="-target arm64-apple-macos14.0 -isysroot /sdk -arch arm64 -std=c++20 -O1 -DNDEBUG \
-DCP_REG_TO_MEM_0_64B=CP_REG_TO_MEM_0_IS_64B \
-I/ws/native-metal-port/NativeMetal-a8xx/schema/include \
-I/ws/native-metal-port/NativeMetal-a8xx/cpp/pm4-a830/include \
-I/ws/native-metal-port/NativeMetal-a8xx/cpp/pm4-a740/include \
-I/ws/native-metal-port/NativeMetal-a8xx/cpp/pm4-a740/third_party/mesa-registers/generated"
$CXX $CXXFLAGS -c /ws/native-metal-port/NativeMetal-a8xx/cpp/pm4-a830/src/descriptors_a830.cpp -o /tmp/desc.o
$CC $CFC -c /ws/native-metal-port/onepluspad-2pro-macos/tools/nm-pm4-smoke/nm_pm4_cs.c -o /tmp/main.o
$CXX -target arm64-apple-macos14.0 -isysroot /sdk -arch arm64 \
  --ld-path=/usr/lib/llvm-21/bin/ld64.lld -Wl,-platform_version,macos,14.0,26.1 \
  /tmp/main.o /tmp/desc.o -framework IOKit -framework CoreFoundation \
  -o /ws/build/nm_pm4_cs
'
echo "=== device binary ==="
file build/nm_pm4_cs
echo "=== run on device ==="
# Unique remote name: after a GPU hang IOKit remembers the process signature and
# re-running the same file name can fail with 0xe00002e2.
REMOTE=nm_cs_$(date +%s)
scp -q build/nm_pm4_cs macroot:/tmp/$REMOTE
ssh macroot "cd /tmp && codesign -s - --force $REMOTE >/dev/null 2>&1 && ./$REMOTE; echo 'exit='\$?"
