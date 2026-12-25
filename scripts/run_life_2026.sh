#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-./build/biobrain}
BASE=${BASE:-"--mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --learn-ms 20 --life-neural-ms 20"}
DAYS=${1:-3}
exec "$BIN" $BASE --life "$DAYS" --report "${REPORT:-life_report.json}" "${@:2}"
