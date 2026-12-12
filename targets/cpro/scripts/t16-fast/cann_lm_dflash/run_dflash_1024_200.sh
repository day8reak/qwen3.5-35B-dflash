#!/usr/bin/env sh
# Official cann-local-lm 6-OMC single-graph DFlash 1024->200 board runner.
# Usage on KirinX90 CPro:
#   sh runtime/run_dflash_1024_200.sh [BUNDLE_DIR] [INPUT1024_BIN] [OUT_DIR] [MAX_GEN=200]
set -eu

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
BUNDLE_DIR=${1:-$(cd -- "$SCRIPT_DIR/.." && pwd)}
MODELS_DIR=${DFLASH_MODELS_DIR:-"$BUNDLE_DIR/models"}
INPUT_BIN=${2:-"${DFLASH_INPUT_BIN:-$BUNDLE_DIR/input1024.bin}"}
OUT_DIR=${3:-"${DFLASH_OUT_DIR:-$BUNDLE_DIR/out_1024_200}"}
MAX_GEN=${4:-200}

if [ ! -f "$INPUT_BIN" ]; then
  echo "ERROR: Missing 1024-token int32 input file: $INPUT_BIN" >&2
  echo "Pass it as arg 2 or set DFLASH_INPUT_BIN=/path/to/input1024.bin" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

# Lock KirinX90 performance mode (600) and disable profiling for formal measurement
if command -v power-shell >/dev/null 2>&1; then
  power-shell setmode 600 >/dev/null 2>&1 || true
fi
unset X90_PROFILE_DIR

export LD_LIBRARY_PATH="$SCRIPT_DIR:${LD_LIBRARY_PATH:-}"
export DFLASH_T64_PREFIX="${DFLASH_T64_PREFIX:-t64s40}"
export DFLASH_T64_BLOCKS="${DFLASH_T64_BLOCKS:-1}"

if [ -z "${DFLASH_VERIFY_PREFIX:-}" ]; then
  if [ -f "$MODELS_DIR/vopt7_64k-t16_part0/t16_part0.omc" ] && [ -f "$MODELS_DIR/vopt7_64k-t16_part1/t16_part1.omc" ] && [ -f "$MODELS_DIR/vopt7_64k-t16_part2/t16_part2.omc" ]; then
    DFLASH_VERIFY_PREFIX="vopt7_64k"
  elif [ -f "$MODELS_DIR/vopt7-t16_part0/t16_part0.omc" ] && [ -f "$MODELS_DIR/vopt7-t16_part1/t16_part1.omc" ] && [ -f "$MODELS_DIR/vopt7-t16_part2/t16_part2.omc" ]; then
    DFLASH_VERIFY_PREFIX="vopt7"
  elif [ -f "$MODELS_DIR/vopt6-t8_half0/t8_half0.omc" ] || [ -f "$MODELS_DIR/vopt6-t16_half0/t16_half0.omc" ]; then
    DFLASH_VERIFY_PREFIX="vopt6"
  else
    DFLASH_VERIFY_PREFIX="vopt5d"
  fi
fi

if [ "$DFLASH_VERIFY_PREFIX" = "vopt7_64k" ] || [ "$DFLASH_VERIFY_PREFIX" = "vopt7" ] || [ "$DFLASH_VERIFY_PREFIX" = "vopt6" ]; then
  export DFLASH_DRAFT_DIR="${DFLASH_DRAFT_DIR:-draft6-fast-v5}"
  export DFLASH_DHEAD_DIR="${DFLASH_DHEAD_DIR:-vopt6-draft-w4-head}"
else
  export DFLASH_DRAFT_DIR="${DFLASH_DRAFT_DIR:-draft6-fast-v4}"
  export DFLASH_DHEAD_DIR="${DFLASH_DHEAD_DIR:-vopt5-draft-w4-head}"
fi

exec "$SCRIPT_DIR/dflash_cann_lm_bench" \
  "$MODELS_DIR" "$INPUT_BIN" "$OUT_DIR" "$MAX_GEN" "$DFLASH_VERIFY_PREFIX"
