#!/bin/bash
# Build A830 SPIR-V->IR3 tool using Apple clang + ld64.lld inside macOS kit-build container.
# Run from inside container with /ws = erhai-handover, /sdk = MacOSX26.1.sdk mounted.
set -e
WS=/ws
SHIM=$WS/native-metal-port/compiler-shim-a830
NM_ROOT=$WS/native-metal-port/NativeMetal-a8xx
MESA=$WS/erhai-output/turnip/mesa
BLD=$WS/erhai-output/turnip/compile/src
OUT=$SHIM/build
mkdir -p "$OUT"

CXX=/usr/lib/llvm-21/bin/clang++
CF="-target arm64e-apple-macos14.0 -isysroot /sdk -arch arm64e \
-std=c++20 -O2 -Wall -Wextra -DNM_COMPILER_HAS_MESA=1 -DNDEBUG \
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
-isystem $BLD/freedreno/ir3 -isystem $BLD/freedreno/isa"

LIB_LIST="\
$BLD/freedreno/ir3/libfreedreno_ir3.a \
$BLD/freedreno/isa/libir3encode.a \
$BLD/freedreno/isa/libir3decode.a \
$BLD/freedreno/common/libfreedreno_common.a \
$BLD/compiler/nir/libnir.a \
$BLD/compiler/isaspec/libisaspec.a \
$BLD/compiler/libcompiler.a \
$BLD/util/libmesa_util.a \
$BLD/c11/impl/libmesa_util_c11.a \
$BLD/util/libmesa_util_simd.a \
$BLD/util/blake3/libblake3.a"
# ld64 has no --start-group; repeat the group to resolve circular static-lib deps.
LIBS="$LIB_LIST $LIB_LIST"

echo "=== compile compiler_shim.cpp ==="
$CXX $CF -c "$SHIM/src/compiler_shim.cpp" -o "$OUT/compiler_shim.o" 2>"$OUT/shim.err" || {
  echo FAIL; head -40 "$OUT/shim.err"; exit 1; }
echo OK

echo "=== compile driver ==="
$CXX $CF -c "$SHIM/spirv2ir3_a830.cpp" -o "$OUT/driver.o" 2>"$OUT/driver.err" || {
  echo FAIL; head -40 "$OUT/driver.err"; exit 1; }
echo OK

echo "=== link ==="
$CXX -target arm64e-apple-macos14.0 -isysroot /sdk -arch arm64e \
  --ld-path=/usr/lib/llvm-21/bin/ld64.lld \
  -Wl,-platform_version,macos,14.0,26.1 -Wl,-arch,arm64e \
  "$OUT/compiler_shim.o" "$OUT/driver.o" \
  -framework CoreFoundation -framework Foundation \
  $LIBS -o "$OUT/spirv2ir3_a830" 2>"$OUT/link.err" || {
  echo LINK FAIL; head -60 "$OUT/link.err"; exit 1; }
echo LINK OK
file "$OUT/spirv2ir3_a830"
