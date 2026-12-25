#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-./build/biobrain}
BASE=${BASE:-"--mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --learn-ms 20 --shift-neural-ms 20"}
HOURS=${1:-3}
DAYS=${2:-1}
ROLE=${3:-owner}
shift $(( $# > 3 ? 3 : $# )) || true
OUT=${PC:-studio_workspace}
REPORT=${REPORT:-studio_report.json}
exec "$BIN" $BASE --work "$ROLE" --business studio --shift-hours "$HOURS" --work-days "$DAYS" --pc "$OUT" --report "$REPORT" "$@"
