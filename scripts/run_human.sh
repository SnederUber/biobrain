#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-./build/biobrain}
MODE=${1:-plan}
shift || true
case "$MODE" in
  a40) VRAM=${VRAM:-48} ;;
  80g) VRAM=${VRAM:-80} ;;
  plan) VRAM=${VRAM:-80} ;;
  *) echo "usage: run_human.sh plan|a40|80g [extra biobrain args, e.g. --cuda --duration 10]" >&2; exit 2 ;;
esac
ARGS="--mode tiered --atlas human --neurons 100000000000 --vram-gb $VRAM"
if [ "$MODE" = "plan" ]; then
  exec "$BIN" $ARGS --memory-map
fi
"$BIN" $ARGS --memory-map
exec "$BIN" $ARGS --scenario free "$@"
