#!/usr/bin/env bash
# Compile a static x+x epair and run it on the device selected by HDC serial.
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)

compile_case() {
    local env_dir case_dir
    env_dir=$(realpath -- "$1")
    case_dir=$(realpath -m -- "$2")
    mkdir -p -- "$(dirname -- "$case_dir")"
    mkdir -- "$case_dir"
    cd -- "$case_dir"
    source "$env_dir/activate.sh" >activate.log 2>&1
    cp "$here/../assets/add.epair.json" ep_json_with_ascend_ir.json
    python - <<'PY'
import json
import struct
from pathlib import Path
values = [((i % 113) - 56) / 8 for i in range(4096)]
Path("input.bin").write_bytes(struct.pack("<4096e", *values))
Path("expected.bin").write_bytes(struct.pack("<4096e", *(x + x for x in values)))
Path("weight_info.json").write_text(json.dumps({"blobs": {}, "graphs": {"single": {}}}))
PY
    # This graph has no FileConstant or external weights.
    if ! GE_EXTERNAL_WEIGHT=0 TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-4}" SAVE_AIR=1 \
        cann_lm_compile "$case_dir/ep_json_with_ascend_ir.json" "$case_dir/weight_info.json" "$case_dir/add" >compile.log 2>&1; then
        tail -30 compile.log >&2
        return 1
    fi
    test -s add.omc
    stat -c '%n %s bytes' "$case_dir/add.omc"
}

run_case() {
    local case_dir serial sdk run_dir remote nonce model_bytes input_bytes exe_bytes
    case_dir=$(realpath -- "$1")
    serial=$2
    sdk=${OHOS_NATIVE_SDK:?Set OHOS_NATIVE_SDK to the public OHOS native SDK directory}
    local -a hd=("${HDC:-hdc}" -t "$serial")
    test -s "$case_dir/add.omc" && test -f "$case_dir/input.bin" && test -f "$case_dir/expected.bin" || return 1
    mkdir -p -- "$case_dir/replays"
    run_dir=$(mktemp -d "$case_dir/replays/run-XXXXXXXX")
    mkdir "$run_dir/payload"
    "$sdk/llvm/bin/clang" --target=aarch64-linux-ohos --sysroot="$sdk/sysroot" \
        -Wall -Wextra -Werror -O2 "$here/run_add.c" -o "$run_dir/payload/run_add" -lneural_network_core -ldl
    cp "$case_dir"/{add.omc,input.bin} "$run_dir/payload/"
    model_bytes=$(stat -c %s "$case_dir/add.omc")
    input_bytes=$(stat -c %s "$case_dir/input.bin")
    exe_bytes=$(stat -c %s "$run_dir/payload/run_add")
    [[ $input_bytes == 8192 && $(stat -c %s "$case_dir/expected.bin") == 8192 ]] || return 1
    nonce=$(python3 -c 'import secrets; print(secrets.token_hex(12))')
    remote="/data/local/tmp/x90_add_$nonce"
    printf '%s\n' "$remote" > "$run_dir/remote-dir.txt"
    "${hd[@]}" shell "umask 077; mkdir '$remote' && echo '$nonce' > '$remote/.owner' && echo READY_$nonce" \
        | tr -d '\r' | grep -Fx "READY_$nonce"
    echo "Board directory: $remote"
    for f in run_add add.omc input.bin; do
        "${hd[@]}" file send "$run_dir/payload/$f" "$remote/$f"
    done
    "${hd[@]}" shell "cd '$remote' &&
        test \"\$(wc -c < run_add)\" -eq '$exe_bytes' &&
        test \"\$(wc -c < add.omc)\" -eq '$model_bytes' &&
        test \"\$(wc -c < input.bin)\" -eq '$input_bytes' &&
        chmod 700 run_add &&
        ./run_add '$remote/add.omc' input.bin output.bin; rc=\$?; echo RETURN_${nonce}=\$rc" \
        | tr -d '\r' | tee "$run_dir/board.log"
    grep -qx "RETURN_${nonce}=0" "$run_dir/board.log"
    "${hd[@]}" file recv "$remote/output.bin" "$run_dir/output.bin"
    cmp "$case_dir/expected.bin" "$run_dir/output.bin"
    printf '4096/4096 FP16 values matched, 8192 bytes identical.\n' | tee "$run_dir/compare.log"
    "${hd[@]}" shell "test ! -L '$remote' && test \"\$(cat '$remote/.owner')\" = '$nonce' &&
        rm -r '$remote' && test ! -e '$remote' && echo CLEAN_$nonce" | tr -d '\r' | grep -Fx "CLEAN_$nonce"
    echo "Board results: $run_dir"
}

case "${1:-}:$#" in
    compile:3) compile_case "$2" "$3" ;;
    board:3) run_case "$2" "$3" ;;
    *) echo "Usage: check.sh compile ENV_DIR NEW_CASE_DIR | board CASE_DIR HDC_SERIAL" >&2; exit 2 ;;
esac
