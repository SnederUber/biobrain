#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD_DIR=${BUILD_DIR:-build_colab}
if ! command -v cmake >/dev/null 2>&1; then pip -q install cmake ninja; fi
if [ ! -f data/feed/curated.jsonl ]; then python scripts/fetch_feed.py || true; fi
if [ ! -f data/eyes/manifest.jsonl ]; then python scripts/fetch_eyes.py 64 48 || true; fi
cmake -S . -B "$BUILD_DIR" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBIOBRAIN_ENABLE_CUDA=ON -DBIOBRAIN_BUILD_TESTS=OFF
cmake --build "$BUILD_DIR" -j "$(nproc)"
BIN="$BUILD_DIR/biobrain"
"$BIN" --gpu rtx6000pro --memory-map
if [ "$#" -eq 0 ]; then
  exec "$BIN" --gpu rtx6000pro --human --cuda --duration 30 --report colab_report.json
fi
exec "$BIN" --gpu rtx6000pro "$@"
