#!/bin/bash
# Build A830 AIR->NIR->IR3 test tool on Linux host with ELF Mesa libs.
set -e
cd /home/ehai/Desktop/erhai-handover
AIR=native-metal-port/air-to-nir-a830
MESA=erhai-output/turnip/mesa
BLD=/tmp/mesa-linux-build/src
OUT=/tmp/a830shader
mkdir -p "$OUT/air_obj"

CF="-std=c++20 -O2 -Wall -Wextra -DNM_AIR_HAS_MESA=1 -DNM_ICELAND_BUILD_TAG=\"a83000000001\" -DNDEBUG \
-DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 \
-DHAVE_PTHREAD=1 -DHAVE_TIMESPEC_GET=1 -DHAVE_STRUCT_TIMESPEC=1 \
-DHAVE_FUNC_ATTRIBUTE_PACKED=1 \
-I$AIR/include -I$AIR/src \
-isystem $MESA/include -isystem $MESA/src \
-isystem $MESA/src/compiler -isystem $MESA/src/compiler/nir \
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

SRCS="mtlb_parser bitcode_reader air_metadata air_to_nir ir3_pipeline air_to_nir_cabi air_cache"
OBJS=""
for f in $SRCS; do
  echo "compile $f"
  g++ $CF -c "$AIR/src/$f.cpp" -o "$OUT/air_obj/$f.o" 2>"$OUT/air_$f.err" || {
    echo FAIL $f; head -30 "$OUT/air_$f.err"; exit 1; }
  OBJS="$OBJS $OUT/air_obj/$f.o"
done

echo "compile test_air_a830"
g++ $CF -c "$AIR/tests/test_air_a830.cpp" -o "$OUT/air_obj/test_air_a830.o" 2>"$OUT/air_test.err" || {
  echo FAIL test; head -30 "$OUT/air_test.err"; exit 1; }

echo "link"
g++ -L/tmp/zlib-dev/usr/lib/x86_64-linux-gnu \
  "$OUT/air_obj/test_air_a830.o" $OBJS \
  -Wl,--start-group $LIB_LIST -Wl,--end-group \
  -lpthread -lm -ldl -lz -o "$OUT/test_air_a830_linux" 2>"$OUT/air_link.err" || {
  echo LINK FAIL; head -60 "$OUT/air_link.err"; exit 1; }
echo LINK OK
file "$OUT/test_air_a830_linux"
