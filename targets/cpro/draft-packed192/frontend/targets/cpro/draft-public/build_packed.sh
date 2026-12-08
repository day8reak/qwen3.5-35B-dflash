#!/usr/bin/env bash
# Run under the public CANN 9.3.0 KirinX90 environment.
set -euo pipefail
prepared=$(realpath "$1")
output=$(realpath -m "$2")
positions=${3:-absolute}
capacity=${4:-192}
projections=${5:-spatial}
: "${X90_PYTORCH:?Set X90_PYTORCH to the public PyTorch frontend interpreter}"
: "${X90_UPSTREAM:?Set X90_UPSTREAM to the cann-local-lm source directory}"
: "${ASCEND_CUSTOM_OPP_PATH:?Register the KirinX90 StableArgMax implementation}"
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$output/tmp" "$output/compiler-inputs"
export TMPDIR="$output/tmp" TMP="$output/tmp" TEMP="$output/tmp"
export ASCEND_CACHE_PATH="$output/cache" ASCEND_WORK_PATH="$output/work" XDG_CACHE_HOME="$output/cache"
export PYTHONPATH="$X90_UPSTREAM/torch_delegate:$X90_UPSTREAM${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 SOC_VERSION=KirinX90
"$X90_PYTORCH" -B "$here/export_packed.py" "$prepared" "$output/compiler-inputs" --cache-capacity "$capacity" --positions "$positions" --projections "$projections"
cd "$output"
SAVE_AIR_FILE="$output/draft.air" cann_lm_compile compiler-inputs/ep_json_with_ascend_ir.json compiler-inputs/weight_info.json draft
test -s draft.air && test -s draft.omc
sha256sum draft.air draft.omc > SHA256SUMS
