#!/bin/bash
# Build NMAdrenoMetal.bundle from the vendored, pinned NativeMetal snapshot.
# Phase 0.4 of docs/NATIVE-METAL-ROADMAP.md.
#
# RUN ON: macOS runner with Xcode (macos-26), target arm64e-apple-macos27.0.
#         Local hosts should run preflight.py instead; it needs no Apple SDK.
#
# The bundle is written to build/native-bundle/ and is never installed over the
# shipped NativeAdrenoMetal.bundle. See README.md for the full stage list.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
VENDOR="$ROOT/third_party/nativemetal"
OUT="$ROOT/build/native-bundle"
mkdir -p "$OUT"

# ---- Pinned inputs. Changing any of these is a separate, reviewable commit. ----
NATIVEMETAL_HEAD=5de5cba7a8d7367870c7fcce4ab95bdfe13bd539
NATIVEMETAL_TREE=f657970caaee293ed7b8d12e1dc1a29c2889b0d3
MESA_MIRROR=https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa
MESA_BASE=1b7dfc3d56f45fedf0c2c76cf12c6804b3c45e49
MESA_TREE=b7eb8787f9d499670539a56cf22f57748a579eae
UNIXNU_REPO=https://github.com/UniXNU/UniXNU
UNIXNU_COMMIT=d8210e089792946841ca23a8ff39f3b3641b002f
SDK=${SDK_PATH:-$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)}
TARGET=arm64e-apple-macos27.0

echo "=== phase 0.4: native bundle build ==="
echo "ROOT=$ROOT"
echo "VENDOR=$VENDOR"
echo "TARGET=$TARGET SDK=$SDK"

# ---- 1. Verify the vendored snapshot (never edit third_party/). ----
python3 "$ROOT/tools/native-bundle/preflight.py"

# ---- 2. Fetch the PAC rewriter at its pin. ----
if [ ! -f "$OUT/rust-pac-rewrite.py" ]; then
    echo "--- fetch PAC rewriter $UNIXNU_COMMIT ---"
    git init -q "$OUT/unixnu"
    git -C "$OUT/unixnu" fetch -q --depth 1 "$UNIXNU_REPO" "$UNIXNU_COMMIT"
    git -C "$OUT/unixnu" checkout -q FETCH_HEAD -- scripts/rust-pac-rewrite.py
    cp "$OUT/unixnu/scripts/rust-pac-rewrite.py" "$OUT/rust-pac-rewrite.py"
fi
sha256sum "$OUT/rust-pac-rewrite.py" | tee "$OUT/pac-rewriter.sha256"

# ---- 3. Mesa static compiler libraries for arm64e. ----
# Cache by tree id + options + Xcode version, as iceland's nm.yml does.
MESA_CACHE="$OUT/mesa-$MESA_TREE"
if [ ! -f "$MESA_CACHE/libnir.a" ]; then
    echo "--- fetch Mesa $MESA_BASE ---"
    git init -q "$OUT/mesa"
    git -C "$OUT/mesa" fetch -q --depth 1 "$MESA_MIRROR" "$MESA_BASE"
    git -C "$OUT/mesa" checkout -q FETCH_HEAD
    got=$(git -C "$OUT/mesa" rev-parse 'HEAD^{tree}')
    [ "$got" = "$MESA_TREE" ] || { echo "FAIL Mesa tree $got != pinned $MESA_TREE"; exit 1; }
    echo "Mesa tree OK: $got"

    mkdir -p "$MESA_CACHE"
    # NativeMetal's own patches for this Mesa base (from the snapshot).
    for p in "$VENDOR"/patches/000*.patch; do
        [ -e "$p" ] || continue
        patch -s -d "$OUT/mesa" -p1 < "$p"
    done
    # NativeMetal's own build script carries the arm64e cross options. If a
    # cross-file is present in a future snapshot, prefer it; today the explicit
    # options below are what iceland's nm.yml uses.
    meson setup "$OUT/mesa-build" "$OUT/mesa" \
        -Dtarget=$TARGET -Dfreedreno=enabled -Dvulkan-drivers=freedreno \
        -Dgallium-drivers= -Dtools=freedreno -Dbuild-tests=false -Dvideo-codecs=
    ninja -C "$OUT/mesa-build" \
        src/compiler/nir/libnir.a src/freedreno/ir3/libfreedreno_ir3.a \
        src/compiler/isaspec/libisaspec.a src/util/libmesa_util.a
    find "$OUT/mesa-build/src" -name '*.a' -exec cp {} "$MESA_CACHE/" \;
fi
for lib in libnir.a libfreedreno_ir3.a libisaspec.a libmesa_util.a; do
    [ -s "$MESA_CACHE/$lib" ] || { echo "FAIL missing Mesa library $lib"; exit 1; }
done

# ---- 4. Rust FFI staticlib for arm64e. ----
echo "--- Rust FFI staticlib ---"
(cd "$VENDOR" && \
    rustup target add "$TARGET" --toolchain nightly 2>/dev/null || true; \
    cargo +nightly build --release --target "$TARGET" -p native-metal-v2-ffi -Z build-std)
RUST_LIB="$VENDOR/target/$TARGET/release/libnative_metal_v2_ffi.a"
[ -s "$RUST_LIB" ] || { echo "FAIL missing $RUST_LIB"; exit 1; }

# ---- 5. C++ objects: pm4 A7XX + A830, compiler shim, air-to-nir. ----
echo "--- C++ objects ---"
CXX=${CXX:-xcrun clang++}
CF="-target $TARGET -isysroot $SDK -arch arm64e -std=c++20 -O2 -Wall -Wextra -Wno-deprecated-declarations \
    -I$VENDOR/schema/include -I$VENDOR/cpp/pm4-a740/include -I$VENDOR/cpp/pm4-a830/include \
    -I$VENDOR/cpp/air-to-nir/include -I$VENDOR/cpp/compiler-shim/include \
    -I$VENDOR/cpp/pm4-a740/third_party/mesa-registers/generated \
    -I$MESA_CACHE"
mkdir -p "$OUT/objs"
$CXX $CF -c "$VENDOR/cpp/pm4-a830/src/pm4_a830.cpp" -o "$OUT/objs/pm4_a830.o"
$CXX $CF -c "$VENDOR/cpp/pm4-a830/src/descriptors_a830.cpp" -o "$OUT/objs/descriptors_a830.o"
$CXX $CF -c "$VENDOR/cpp/air-to-nir/src/air_to_nir_cabi.cpp" -o "$OUT/objs/air_to_nir.o"
$CXX $CF -c "$VENDOR/cpp/air-to-nir/src/ir3_pipeline.cpp" -o "$OUT/objs/ir3_pipeline.o"
$CXX $CF -c "$VENDOR/cpp/compiler-shim/src/compiler_shim.cpp" -o "$OUT/objs/compiler_shim.o"
$CXX $CF -c "$VENDOR/objc/NativeAdrenoMetalV2/NativeAdrenoMetalV2.mm" \
    -fobjc-arc -o "$OUT/objs/nmv2.o"

# ---- 6. Link the bundle. ----
BIN="$OUT/NMAdrenoMetal.bundle/Contents/MacOS/NMAdrenoMetal"
mkdir -p "$(dirname "$BIN")"
$CXX -target "$TARGET" -isysroot "$SDK" -arch arm64e -bundle \
    -Wl,-undefined,error -Wl,-dead_strip -Wl,-map,"$OUT/link.map" \
    -F"$SDK/System/Library/PrivateFrameworks" \
    -framework IOGPU -framework Metal -framework IOSurface \
    -framework IOKit -framework Foundation -lz \
    "$OUT/objs/"*.o \
    "$MESA_CACHE"/*.a "$RUST_LIB" \
    -o "$BIN"

# ---- 7. PAC rewrite + hygiene gates. ----
echo "--- PAC rewrite ---"
python3 "$OUT/rust-pac-rewrite.py" "$BIN" "$OUT/link.map" "$RUST_LIB" | tee "$OUT/pac-rewrite.txt"
grep -q ', 0 x30 left' "$OUT/pac-rewrite.txt" || { echo "FAIL PAC rewrite left indirect branches"; exit 1; }

xcrun lipo -archs "$BIN" | tee "$OUT/archs.txt"
grep -qx 'arm64e' "$OUT/archs.txt"
xcrun vtool -show-build "$BIN" | tee "$OUT/build-version.txt"
grep -q 'minos 27.0' "$OUT/build-version.txt"

otool -L "$BIN" > "$OUT/otool-L.txt" 2>/dev/null || true
nm -m "$BIN" > "$OUT/nm-all.txt" 2>/dev/null || true
# grep returns 1 for "no match" (the good case), so guard with || true.
grep -iE 'vulkan|libvk|turnip|llvm' "$OUT/otool-L.txt" > "$OUT/forbidden-libs.txt" || true
if [ -s "$OUT/forbidden-libs.txt" ]; then
    echo "FAIL forbidden library in the image"; cat "$OUT/forbidden-libs.txt"; exit 1
fi
grep -E '(^|[ _])(vk[A-Z]|tu_|_tu_|LLVM)' "$OUT/nm-all.txt" > "$OUT/forbidden-syms.txt" || true
if [ -s "$OUT/forbidden-syms.txt" ]; then
    echo "FAIL forbidden symbols in the image"; head -20 "$OUT/forbidden-syms.txt"; exit 1
fi
echo "hygiene: forbidden libraries 0, forbidden symbols 0"

codesign -s - --force --pagesize 4096 "$OUT/NMAdrenoMetal.bundle"
codesign --verify --strict "$OUT/NMAdrenoMetal.bundle"

# ---- 8. Record the build. ----
cat > "$OUT/NMAdrenoMetal.bundle/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>NMAdrenoMetal</string>
<key>CFBundleIdentifier</key><string>org.nm_a830.NMAdrenoMetal</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleShortVersionString</key><string>0.1.0</string>
<key>MetalPluginClassName</key><string>NMAdrenoMetalDevice</string>
<key>MetalPluginName</key><string>NMAdrenoMetal</string>
<key>NSPrincipalClass</key><string>NMAdrenoMetalDevice</string>
</dict></plist>
EOF

{
  echo "nativemetal=$NATIVEMETAL_HEAD"
  echo "nativemetal_tree=$NATIVEMETAL_TREE"
  echo "mesa=$MESA_BASE"
  echo "mesa_tree=$MESA_TREE"
  echo "unixnu=$UNIXNU_COMMIT"
  echo "script=$(sha256sum "$0" | cut -c1-16)"
} > "$OUT/build-tag.txt"
sha256sum "$BIN" > "$OUT/sha256.txt"

echo "=== NMAdrenoMetal.bundle built at $OUT ==="
echo "Note: pm4_backend_ready is still false in the vendored snapshot; stage 2"
echo "      flips it in NativeMetal-a8xx before a new snapshot is cut."
