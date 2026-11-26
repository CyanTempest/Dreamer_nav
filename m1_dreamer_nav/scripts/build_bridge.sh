#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT/build"
mkdir -p "$BUILD_DIR"
cmake -S "$ROOT/cpp" -B "$BUILD_DIR" -DM1_SDK_ROOT="${M1_SDK_ROOT:-$HOME/atec_m1}"
cmake --build "$BUILD_DIR" -j"$(nproc)"
"$BUILD_DIR/m1_dreamer_sdk_bridge" --self-test
