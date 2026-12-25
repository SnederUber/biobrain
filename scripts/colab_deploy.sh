#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v cmake >/dev/null 2>&1; then pip -q install cmake ninja; fi
ARCH=${CUDA_ARCH:-}
if [ -z "$ARCH" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    NV=$(nvcc --version | grep -oE 'release [0-9]+\.[0-9]+' | awk '{print $2}')
    if awk "BEGIN{exit !($NV >= 12.8)}"; then ARCH="120"; else ARCH="90-virtual"; fi
  else
    ARCH="86"
  fi
fi
echo "CUDA arch: $ARCH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBIOBRAIN_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" -DBIOBRAIN_BUILD_TESTS=ON
cmake --build build -j "$(nproc)"
./build/biobrain --gpu rtx6000pro --memory-map | tail -14
