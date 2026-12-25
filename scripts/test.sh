#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -d build ]; then
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
fi
cmake --build build -j "${JOBS:-$(nproc 2>/dev/null || echo 4)}"
ctest --test-dir build --output-on-failure
python3 scripts/behavior_test.py "$@"
