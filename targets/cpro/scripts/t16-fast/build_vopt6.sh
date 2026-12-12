#!/usr/bin/env bash
# Build & audit KirinX90 vopt6 DFlash OMCs (2x20L T16/T8 Verify, W8A8 Draft, Fused DHead, commit_gdn30).
# All paths are configured via environment variables (no hardcoded host paths).
#
# Required env:
#   ASCEND_HOME_PATH        CANN 9.3.0 install root (after sourcing activate.sh)
#   DFLASH_WORK_DIR         Output working directory outside the git repo
#   QWEN35_TARGET_CKPT      Target Qwen3.5-35B-A3B checkpoint directory
#   QWEN35_DRAFT_CKPT       Draft Qwen3.5-35B-A3B-DFlash checkpoint directory
#   DFLASH_PACKED_WEIGHTS   Packed board-aligned 40L Target weights directory
#   VOPT_OPP                Colon-separated custom OPP overlay path for Verify ops
#   DRAFT_OPP               Custom OPP overlay path for Draft W8A8 ops
# Optional env:
#   FRONTEND_PYTHON         Python binary with torch + torchair (default: python3)
#   GE_FUSION_SWITCH_FILE   ATC fusion switch file
#   GE_COMMON_BASE_LIB      Patched libge_common_base.so for >5 GiB FileConstant OMCs (half0/half1)
#   DFLASH_BOARD_ROOT       Target board root path for zero-delta assemble.plan (default: /data/local/tmp/dflash)
#   SKIP_PACK               Set to 1 to skip zero-delta packing and only emit weight_sha256.txt (e.g. T=8 reusing T=16 weights)
set -eo pipefail

TARGET="${1:?usage: build_vopt6.sh <draft6|commit16|commit8|dhead|block16|block8|block16_v7|block16_v7_64k|half0_16|half1_16|half0_8|half1_8|part0_16|part1_16|part2_16|part0_16_64k|part1_16_64k|part2_16_64k>}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../../../.." && pwd)"
FRONTEND_PYTHON="${FRONTEND_PYTHON:-python3}"
R="${DFLASH_WORK_DIR:?Set DFLASH_WORK_DIR to a workspace outside the git repo}"
BOARD_ROOT="${DFLASH_BOARD_ROOT:-/data/local/tmp/dflash}"
: "${ASCEND_HOME_PATH:?Set ASCEND_HOME_PATH (source CANN activate.sh first)}"

mkdir -p "$R/logs" "$R/atc-op-cache-vopt6" "$R/atc-op-cache-vopt7-64k" "$R/atc-op-cache-draft6-v5"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MULTI_THREAD_COMPILE="${MULTI_THREAD_COMPILE:-0}"
export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-1}"
export MAX_COMPILE_CORE_NUMBER="${MAX_COMPILE_CORE_NUMBER:-1}"

USE_EXT=1
USE_PATCHED_GE=0
ZERO_DELTA_SUBDIR=""

case "$TARGET" in
  draft6)
    OUT_DIR="$R/draft6-fast-v5"
    NAME="draft6_inc"
    export ASCEND_CUSTOM_OPP_PATH="${DRAFT_OPP:?Set DRAFT_OPP}"
    CACHE_DIR="$R/atc-op-cache-draft6-v5"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_draft6_w8.py")
    ;;
  commit16)
    OUT_DIR="$R/vopt6-commit_gdn30"
    NAME="commit_gdn30"
    USE_EXT=0
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" commit_gdn30 --rows 16)
    ;;
  commit8)
    OUT_DIR="$R/vopt6-commit_gdn30_t8"
    NAME="commit_gdn30_t8"
    USE_EXT=0
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" commit_gdn30 --rows 8)
    ;;
  dhead)
    OUT_DIR="$R/vopt6-draft-w4-head"
    NAME="draft_w4_head"
    ZERO_DELTA_SUBDIR="vopt6-draft-w4-head"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" draft_w4_head --rows 16)
    ;;
  block16)
    OUT_DIR="$R/vopt6-t16_block0"
    NAME="t16_block0"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_block --block 0 --rows 16)
    ;;
  block8)
    OUT_DIR="$R/vopt6-t8_block0"
    NAME="t8_block0"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_block --block 0 --rows 8)
    ;;
  block16_v7)
    OUT_DIR="$R/vopt7-t16_block0"
    NAME="t16_block0_v7"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_block_v7 --block 0 --rows 16)
    ;;
  block16_v7_64k)
    OUT_DIR="$R/vopt7_64k-t16_block0"
    NAME="t16_block0_v7_64k"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt7-64k"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_block_v7 --block 0 --rows 16 --max-ctx 65536 --name t16_block0_v7_64k)
    ;;
  part0_16_64k)
    OUT_DIR="$R/vopt7_64k-t16_part0"
    NAME="t16_part0"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt7_64k-t16_part0"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt7-64k"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_part0 --rows 16 --max-ctx 65536)
    ;;
  part1_16_64k)
    OUT_DIR="$R/vopt7_64k-t16_part1"
    NAME="t16_part1"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt7_64k-t16_part1"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt7-64k"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_part1 --rows 16 --max-ctx 65536)
    ;;
  part2_16_64k)
    OUT_DIR="$R/vopt7_64k-t16_part2"
    NAME="t16_part2"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt7_64k-t16_part2"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt7-64k"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_part2 --rows 16 --max-ctx 65536)
    ;;
  part0_16)
    OUT_DIR="$R/vopt7-t16_part0"
    NAME="t16_part0"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt7-t16_part0"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_part0 --rows 16)
    ;;
  part1_16)
    OUT_DIR="$R/vopt7-t16_part1"
    NAME="t16_part1"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt7-t16_part1"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_part1 --rows 16)
    ;;
  part2_16)
    OUT_DIR="$R/vopt7-t16_part2"
    NAME="t16_part2"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt7-t16_part2"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_part2 --rows 16)
    ;;
  half0_16)
    OUT_DIR="$R/vopt6-t16_half0"
    NAME="t16_half0"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt6-t16_half0"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_half0 --rows 16)
    ;;
  half1_16)
    OUT_DIR="$R/vopt6-t16_half1"
    NAME="t16_half1"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt6-t16_half1"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_half1 --rows 16)
    ;;
  half0_8)
    OUT_DIR="$R/vopt6-t8_half0"
    NAME="t8_half0"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt6-t8_half0"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_half0 --rows 8)
    ;;
  half1_8)
    OUT_DIR="$R/vopt6-t8_half1"
    NAME="t8_half1"
    USE_PATCHED_GE=1
    ZERO_DELTA_SUBDIR="vopt6-t8_half1"
    export ASCEND_CUSTOM_OPP_PATH="${VOPT_OPP:?Set VOPT_OPP}"
    CACHE_DIR="$R/atc-op-cache-vopt6"
    EXPORT_CMD=("$FRONTEND_PYTHON" -u "$SCRIPT_DIR/export_vopt6.py" verify_half1 --rows 8)
    ;;
  *)
    echo "Unknown target: $TARGET" >&2; exit 2 ;;
esac

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

t0=$(date +%s)
echo "=== [1/4] EXPORT $TARGET ($NAME) ==="
"${EXPORT_CMD[@]}" > export.log 2>&1
tail -n 6 export.log

t1=$(date +%s)
echo "=== [2/4] COMPILE $TARGET ($NAME) (export=$((t1-t0))s) ==="
rm -rf kernel_meta
ATC_ARGS=(
  --framework=1
  --model="$PWD/weight/${NAME}.air"
  --input_format=ND
  --soc_version=KirinX90
  --op_compiler_cache_mode=enable
  --op_compiler_cache_dir="$CACHE_DIR"
  --output="$PWD/${NAME}"
)
if [ -n "${GE_FUSION_SWITCH_FILE:-}" ]; then
  ATC_ARGS+=(--fusion_switch_file="$GE_FUSION_SWITCH_FILE")
fi
if [ "$USE_EXT" -eq 1 ]; then
  export GE_EXTERNAL_WEIGHT=2
  ln -sfn "weight/${NAME}_weight_combined" "${NAME}_weight_combined"
  ATC_ARGS=(--external_weight=2 "${ATC_ARGS[@]}")
else
  unset GE_EXTERNAL_WEIGHT || true
fi

if [ "$USE_PATCHED_GE" -eq 1 ]; then
  PATCHED_GE_DIR="$(dirname -- "${GE_COMMON_BASE_LIB:?Set GE_COMMON_BASE_LIB to patched libge_common_base.so for >5 GiB OMCs}")"
  flock /tmp/dflash-board-atc.lock env \
    LD_LIBRARY_PATH="${PATCHED_GE_DIR}:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}" \
    PYTHONPATH="$ASCEND_HOME_PATH/python/site-packages:${PYTHONPATH:-}" \
    "$ASCEND_HOME_PATH/bin/atc.bin" "${ATC_ARGS[@]}" > compile.log 2>&1
else
  flock /tmp/dflash-board-atc.lock "$ASCEND_HOME_PATH/bin/atc" "${ATC_ARGS[@]}" > compile.log 2>&1
fi

t2=$(date +%s)
echo "=== [3/4] AUDIT $TARGET ($NAME) (compile=$((t2-t1))s) ==="
"$ASCEND_HOME_PATH/bin/atc" --mode=1 --om="$PWD/${NAME}.omc" --json="$PWD/model.json" > inspect.log 2>&1
python3 - <<'PY'
import json
from collections import Counter
doc = json.load(open('model.json'))
libs = Counter(); ops = Counter(); bad = []
for g in doc['graph']:
    for op in g['op']:
        ops[op['type']] += 1
        lib = ''
        for a in op.get('attr', []):
            if a['key'] == '_ge_attr_op_kernel_lib_name':
                lib = a['value'].get('s', '')
        libs[lib] += 1
        if 'aicpu' in lib.lower() or 'host_cpu' in lib.lower():
            bad.append((op['name'], op['type'], lib))
rep = {'pass': len(bad) == 0, 'bad': bad, 'libs': dict(libs), 'ops': dict(ops)}
open('placement-audit.json', 'w').write(json.dumps(rep, indent=2) + '\n')
print('PLACEMENT_AUDIT:', {'pass': rep['pass'], 'bad_count': len(bad), 'libs': rep['libs'], 'total_ops': sum(ops.values())})
assert rep['pass'], bad
PY
rm -f model.json

if [ -n "$ZERO_DELTA_SUBDIR" ]; then
  if [ "${SKIP_PACK:-0}" = "1" ]; then
    echo "=== [4/4] SHA256-ONLY (SKIP_PACK=1) $TARGET -> $ZERO_DELTA_SUBDIR ==="
    (cd weight && sha256sum SubGraph_*.weight > ../weight_sha256.txt)
    cat weight_sha256.txt
  else
    echo "=== [4/4] ZERO-DELTA PACK $TARGET -> $ZERO_DELTA_SUBDIR ==="
    python3 -u "$SCRIPT_DIR/pack_t64_zero_delta.py" \
      --single-dir "$PWD" --single-name "$NAME" --single-board-subdir "$ZERO_DELTA_SUBDIR" \
      --packed-dir "${DFLASH_PACKED_WEIGHTS:?Set DFLASH_PACKED_WEIGHTS}" --board-root "$BOARD_ROOT"
  fi
  rm -rf weight "${NAME}_weight_combined" kernel_meta
else
  rm -rf kernel_meta "weight/${NAME}.air" "${NAME}_weight_combined"
  if [ "$USE_EXT" -eq 0 ] || [ "$TARGET" = "block16" ] || [ "$TARGET" = "block8" ]; then
    rm -rf weight
  fi
fi

t3=$(date +%s)
echo "BUILD_VOPT6_DONE target=$TARGET name=$NAME total=$((t3-t0))s export=$((t1-t0))s compile=$((t2-t1))s"
ls -lh "$PWD/${NAME}.omc" "$PWD"/delta.bin "$PWD"/weight/SubGraph_*.weight 2>/dev/null || true
