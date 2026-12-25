#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-./build/biobrain}
SCALE_ARGS="--neurons 1000000 --grid 256 --synapses 500000000 --syn-per-neuron 350"
if [ "${1:-}" = "viewer" ]; then
  shift
  exec "$BIN" $SCALE_ARGS --cuda --viewer --port "${PORT:-8080}" --scenario "${SCENARIO:-free}" "$@"
fi
exec "$BIN" $SCALE_ARGS --cuda --speed max --scenario "${SCENARIO:-stage1}" "$@"
