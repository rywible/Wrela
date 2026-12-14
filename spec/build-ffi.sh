#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

echo "[1/3] Building WrelaCore..WrelaVerify, WrelaSpec, and WrelaFfi static archives..."
lake build WrelaCore:static WrelaLang:static WrelaIR:static WrelaBackends:static WrelaVerify:static WrelaSpec:static WrelaFfi:static

LEAN_SYSROOT="$(lake env lean --print-prefix)"
OUT_DIR="$SCRIPT_DIR/.lake/build/lib"
mkdir -p "$OUT_DIR"

if [[ "$(uname -s)" == "Darwin" ]]; then
  OUT_LIB="$OUT_DIR/libwrela_oracle_ffi.dylib"
  echo "[2/3] Compiling & linking $OUT_LIB (macOS)..."
  clang -shared -O2 -fPIC \
    -I"$LEAN_SYSROOT/include" \
    "$SCRIPT_DIR/ffi/wrela_ffi_shim.c" \
    -Wl,-force_load,"$OUT_DIR/libwrelaSpec_WrelaFfi.a" \
    "$OUT_DIR/libwrelaSpec_WrelaSpec.a" \
    "$OUT_DIR/libwrelaSpec_WrelaVerify.a" \
    "$OUT_DIR/libwrelaSpec_WrelaBackends.a" \
    "$OUT_DIR/libwrelaSpec_WrelaIR.a" \
    "$OUT_DIR/libwrelaSpec_WrelaLang.a" \
    "$OUT_DIR/libwrelaSpec_WrelaCore.a" \
    -L"$LEAN_SYSROOT/lib/lean" \
    -lleanshared -lInit_shared \
    -Wl,-rpath,"$LEAN_SYSROOT/lib/lean" \
    -Wl,-install_name,@rpath/libwrela_oracle_ffi.dylib \
    -o "$OUT_LIB"
else
  OUT_LIB="$OUT_DIR/libwrela_oracle_ffi.so"
  echo "[2/3] Compiling & linking $OUT_LIB (Linux)..."
  cc -shared -O2 -fPIC \
    -I"$LEAN_SYSROOT/include" \
    "$SCRIPT_DIR/ffi/wrela_ffi_shim.c" \
    -Wl,--whole-archive "$OUT_DIR/libwrelaSpec_WrelaFfi.a" -Wl,--no-whole-archive \
    "$OUT_DIR/libwrelaSpec_WrelaSpec.a" \
    "$OUT_DIR/libwrelaSpec_WrelaVerify.a" \
    "$OUT_DIR/libwrelaSpec_WrelaBackends.a" \
    "$OUT_DIR/libwrelaSpec_WrelaIR.a" \
    "$OUT_DIR/libwrelaSpec_WrelaLang.a" \
    "$OUT_DIR/libwrelaSpec_WrelaCore.a" \
    -L"$LEAN_SYSROOT/lib/lean" \
    -lleanshared -lInit_shared \
    -Wl,-rpath,"$LEAN_SYSROOT/lib/lean" \
    -lpthread -ldl -lm \
    -o "$OUT_LIB"
fi

echo "[3/3] Built in-process Lean compiler library: $OUT_LIB ($(wc -c < "$OUT_LIB" | tr -d ' ') bytes)"
