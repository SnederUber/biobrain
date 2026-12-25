#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-./build/biobrain}
BASE=${BASE:-"--mode tiered --neurons 400000 --modules 32 --degree 4 --warm 400 --hot 64 --hot-block 16 --vram-gb 4 --learn-ms 20 --shift-neural-ms 20"}
ROLE=${ROLE:-owner}
BIZ=${BIZ:-bookshop}
HOURS=${HOURS:-9}
DAYS=${DAYS:-2}
shift $(( $# > 0 ? 1 : 0 )) || true
exec "$BIN" $BASE --work "$ROLE" --business "$BIZ" --shift-hours "$HOURS" --work-days "$DAYS" --report "${REPORT:-work_report.json}" --output "${OUTPUT:-work_orders.jsonl}" "$@"
