#!/usr/bin/env bash
# Phase 29 Colab G4 (RTX PRO 6000 Blackwell) Automated GPU Mining & Checkpoint Pull-Back Runbook
#
# Prerequisites:
#   - `colab` CLI authenticated on the local workstation
#   - Repo synced or tarball uploaded to the remote Colab G4 runtime
#
# Usage:
#   ./scripts/colab_mine_g4.sh [--budget-secs 1800] [--out catalog_g4.json] [--target both]
set -euo pipefail

BUDGET_SECS=1800
OUT_LOCAL="catalog_g4.json"
TARGET="both"
ROUNDS=64
BATCH=65536
INSTANCE_NAME="wrela-mine-g4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --budget-secs) BUDGET_SECS="$2"; shift 2 ;;
    --out) OUT_LOCAL="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --batch) BATCH="$2"; shift 2 ;;
    --name) INSTANCE_NAME="$2"; shift 2 ;;
    -h|--help)
      echo "usage: $0 [--budget-secs N] [--out catalog.json] [--target wasm|wgsl|both] [--rounds N] [--batch N]"
      exit 0
      ;;
    *) echo "error: unknown flag $1" >&2; exit 2 ;;
  esac
done

case "$TARGET" in
  wasm|wgsl|both) ;;
  *) echo "error: --target must be wasm, wgsl, or both (got '$TARGET')" >&2; exit 2 ;;
esac
for num_var in "$BUDGET_SECS" "$ROUNDS" "$BATCH"; do
  if ! [[ "$num_var" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: numeric option must be a positive integer (got '$num_var')" >&2
    exit 2
  fi
done

echo "[1/5] Provisioning Colab G4 GPU runtime ($INSTANCE_NAME)..."
if ! command -v colab >/dev/null 2>&1; then
  echo "error: 'colab' CLI not found on PATH; install Google Colab CLI before running remote G4 jobs." >&2
  exit 1
fi
colab new --gpu G4 --name "$INSTANCE_NAME"

echo "[2/5] Verifying headless Vulkan hardware GPU (explicitly rejecting CPU llvmpipe / SwiftShader)..."
colab exec --name "$INSTANCE_NAME" -- bash -euo pipefail -c '
  if ! command -v vulkaninfo >/dev/null 2>&1; then
    echo "Installing vulkan-tools..."
    sudo apt-get update -qq && sudo apt-get install -y -qq vulkan-tools mesa-vulkan-drivers >/dev/null
  fi
  VINFO="$(vulkaninfo --summary 2>&1 || true)"
  echo "$VINFO" | grep -E "deviceName|deviceType" || true
  if ! echo "$VINFO" | grep -qiE "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU|NVIDIA|RTX|Blackwell"; then
    if echo "$VINFO" | grep -qiE "llvmpipe|swiftshader|PHYSICAL_DEVICE_TYPE_CPU"; then
      echo "FATAL: Only software Vulkan adapter (llvmpipe/SwiftShader) detected — refusing to mine on CPU!" >&2
    else
      echo "FATAL: No discrete NVIDIA/Blackwell Vulkan GPU detected — refusing to mine without hardware GPU!" >&2
    fi
    exit 1
  fi
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
'

echo "[3/5] Syncing workspace & existing resumable checkpoint (if any)..."
if [[ -f "$OUT_LOCAL" ]]; then
  colab cp "$OUT_LOCAL" "${INSTANCE_NAME}:/content/wrela/catalog_ckpt.json"
  RESUME_FLAG="--resume /content/wrela/catalog_ckpt.json"
else
  RESUME_FLAG=""
fi

echo "[4/5] Running wrela mine (--require-gpu --target $TARGET --budget-secs $BUDGET_SECS)..."
colab exec --name "$INSTANCE_NAME" -- bash -euo pipefail -c "
  cd /content/wrela
  export WGPU_BACKEND=vulkan
  cargo build --offline --release -p wrela-cli
  (cd spec && lake build && ./check-axioms.sh)
  ./target/release/wrela mine \
    --require-gpu \
    --target '${TARGET}' \
    --budget-secs '${BUDGET_SECS}' \
    --rounds '${ROUNDS}' \
    --batch '${BATCH}' \
    --bootstrap-wrelac \
    --bootstrap-progs 1000 \
    ${RESUME_FLAG} \
    --out /content/wrela/catalog_ckpt.json
"

echo "[5/5] Pulling resumable certified catalog checkpoint back to ${OUT_LOCAL}..."
colab cp "${INSTANCE_NAME}:/content/wrela/catalog_ckpt.json" "$OUT_LOCAL"
echo "ok: pulled certified Phase 29 catalog to ${OUT_LOCAL}"
