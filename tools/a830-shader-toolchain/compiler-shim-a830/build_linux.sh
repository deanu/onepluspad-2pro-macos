#!/bin/bash
# Build A830 SPIR-V->IR3 tool on Linux host with ELF Mesa libs from /tmp/mesa-linux-build.
set -e
cd /home/ehai/Desktop/erhai-handover
SHIM=native-metal-port/compiler-shim-a830
NM_ROOT=native-metal-port/NativeMetal-a8xx
MESA=erhai-output/turnip/mesa
BLD=/tmp/mesa-linux-build/src
OUT=/tmp/a830shader
mkdir -p "$OUT"

CF="-std=c++20 -O2 -Wall -Wextra -DNM_COMPILER_HAS_MESA=1 -DNDEBUG \
-DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 \
-DHAVE_PTHREAD=1 -DHAVE_TIMESPEC_GET=1 -DHAVE_STRUCT_TIMESPEC=1 \
-DHAVE_FUNC_ATTRIBUTE_PACKED=1 \
-I$NM_ROOT/schema/include -I$SHIM/include \
-isystem $MESA/include -isystem $MESA/src \
-isystem $MESA/src/compiler -isystem $MESA/src/compiler/nir \
-isystem $MESA/src/compiler/spirv \
-isystem $MESA/src/freedreno -isystem $MESA/src/freedreno/common \
-isystem $MESA/src/freedreno/ir3 \
-isystem $BLD -isystem $BLD/compiler -isystem $BLD/compiler/nir \
-isystem $BLD/freedreno/ir3 -isystem $BLD/freedreno/isa \
-isystem $BLD/compiler/spirv"

LIB_LIST="\
$BLD/freedreno/ir3/libfreedreno_ir3.a \
$BLD/freedreno/isa/libir3encode.a \
$BLD/freedreno/isa/libir3decode.a \
$BLD/freedreno/common/libfreedreno_common.a \
$BLD/compiler/nir/libnir.a \
$BLD/compiler/spirv/libvtn.a \
$BLD/compiler/isaspec/libisaspec.a \
$BLD/compiler/libcompiler.a \
$BLD/util/libmesa_util.a \
$BLD/c11/impl/libmesa_util_c11.a \
$BLD/util/libmesa_util_simd.a \
$BLD/util/blake3/libblake3.a"

echo "=== compile compiler_shim.cpp ==="
g++ $CF -c "$SHIM/src/compiler_shim.cpp" -o "$OUT/shim_linux.o" 2>"$OUT/shim_linux.err" || {
  echo FAIL; head -40 "$OUT/shim_linux.err"; exit 1; }
echo OK

echo "=== compile driver ==="
g++ $CF -c "$SHIM/spirv2ir3_a830.cpp" -o "$OUT/driver_linux.o" 2>"$OUT/driver_linux.err" || {
  echo FAIL; head -40 "$OUT/driver_linux.err"; exit 1; }
echo OK

echo "=== link ==="
g++ -L/tmp/zlib-dev/usr/lib/x86_64-linux-gnu \
  "$OUT/shim_linux.o" "$OUT/driver_linux.o" \
  -Wl,--start-group $LIB_LIST -Wl,--end-group \
  -lpthread -lm -ldl -lz -o "$OUT/spirv2ir3_a830" 2>"$OUT/link_linux.err" || {
  echo LINK FAIL; head -60 "$OUT/link_linux.err"; exit 1; }
echo LINK OK
file "$OUT/spirv2ir3_a830"
