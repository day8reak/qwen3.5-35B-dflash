#!/usr/bin/env bash
# The reference path uses standard GE operations. Keep the exported IR immutable.
set -eo pipefail
if [[ $# -lt 2 || $# -gt 3 || ${SOC_VERSION:-} != Kirin9030 ]]; then
    echo "Activate the CHS environment, then run build-draft.sh PREPARED NEW_OUTPUT [reference|nz]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
prepared=$(realpath "$1")
output=$(realpath -m "$2")
mkdir -p "$(dirname "$output")"
mkdir "$output"
mkdir -p "$output"/{tmp,work,cache,compiler-inputs}
export TMPDIR="$output/tmp" ASCEND_WORK_PATH="$output/work" ASCEND_CACHE_PATH="$output/cache"
export PYTHONDONTWRITEBYTECODE=1
cd "$output"
PYTHONPATH="$CHS_UPSTREAM/torch_delegate:$CHS_UPSTREAM${PYTHONPATH:+:$PYTHONPATH}" \
    "$CHS_FRONTEND_PYTHON" "$here/export_draft.py" "$prepared" "$output/compiler-inputs" --projections "${3:-reference}"
unset GE_EXTERNAL_WEIGHT
SAVE_AIR_FILE="$output/draft.air" cann_lm_compile compiler-inputs/ep_json_with_ascend_ir.json compiler-inputs/weight_info.json draft
test -s draft.air && test -s draft.omc
sha256sum draft.air draft.omc
