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

compile_pytorch() {
    local env_dir frontend case_dir
    env_dir=$(realpath -- "$1")
    frontend=$(realpath -- "$2")/venv/bin/python
    case_dir=$(realpath -m -- "$3")
    test -x "$frontend"
    mkdir -p -- "$(dirname -- "$case_dir")"
    mkdir -- "$case_dir"
    cd -- "$case_dir"
    source "$env_dir/activate.sh" >activate.log 2>&1
    # Keep the emitter tied to the same public upstream revision as the compiler.
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$env_dir/upstream/torch_delegate:$env_dir/upstream${PYTHONPATH:+:$PYTHONPATH}" \
        "$frontend" "$here/pytorch_add.py" "$4" "$case_dir" >pytorch.log 2>&1
    export GE_EXTERNAL_WEIGHT=0 TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-2}"
    if [[ $4 == air ]]; then
        test -s add.air
        # ATC's only graph input is the AIR written by the PyTorch process.
        atc --framework=1 --model="$case_dir/add.air" --soc_version=KirinX90 --output="$case_dir/add" >atc.log 2>&1
    else
        SAVE_AIR=1 cann_lm_compile "$case_dir/ep_json_with_ascend_ir.json" \
            "$case_dir/weight_info.json" "$case_dir/add" >compile.log 2>&1
        test -s add.air
    fi
    test -s add.omc
    stat -c '%n %s bytes' "$case_dir/add.air" "$case_dir/add.omc"
}

run_case() {
    local case_dir serial sdk run_dir remote nonce model_bytes input_bytes exe_bytes
    case_dir=$(realpath -- "$1")
    serial=$2
    sdk=${OHOS_NATIVE_SDK:?Set OHOS_NATIVE_SDK to the public OHOS native SDK directory}
    local -a hd=("${HDC:-hdc}" -t "$serial")
    test -s "$case_dir/add.omc" && test -f "$case_dir/input.bin" && test -f "$case_dir/expected.bin" || return 1
    local output_root=${3:-"$case_dir/replays"} profile_env=""
    local -a options=()
    if [[ $# == 3 ]]; then
        local include=${CANN_ENGINE_ROOT:?Set CANN_ENGINE_ROOT to cann_local_lm/engine}/external_cann/hiai_foundation
        test -f "$include/hiai_options.h"
        options=(-DX90_HIAI_PROFILE "-I$include")
    fi
    mkdir -p -- "$output_root"
    run_dir=$(mktemp -d "$output_root/run-XXXXXXXX")
    mkdir "$run_dir/payload"
    "$sdk/llvm/bin/clang" --target=aarch64-linux-ohos --sysroot="$sdk/sysroot" \
        -Wall -Wextra -Werror -O2 "${options[@]}" "$here/run_add.c" -o "$run_dir/payload/run_add" -lneural_network_core -ldl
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
    if [[ $# == 3 ]]; then
        "${hd[@]}" shell "chmod 711 '$remote' && mkdir -m 770 '$remote/prof' &&
            chown hiaiserver:hiaiserver '$remote/prof' && echo PROFILE_READY" | tr -d '\r' | grep -Fx PROFILE_READY
        profile_env="X90_PROFILE_DIR=$remote/prof"
    fi
    for f in run_add add.omc input.bin; do
        "${hd[@]}" file send "$run_dir/payload/$f" "$remote/$f"
    done
    "${hd[@]}" shell "cd '$remote' &&
        test \"\$(wc -c < run_add)\" -eq '$exe_bytes' &&
        test \"\$(wc -c < add.omc)\" -eq '$model_bytes' &&
        test \"\$(wc -c < input.bin)\" -eq '$input_bytes' &&
        chmod 700 run_add &&
        $profile_env ./run_add '$remote/add.omc' input.bin output.bin; rc=\$?; echo RETURN_${nonce}=\$rc" \
        | tr -d '\r' | tee "$run_dir/board.log"
    grep -qx "RETURN_${nonce}=0" "$run_dir/board.log"
    "${hd[@]}" file recv "$remote/output.bin" "$run_dir/output.bin"
    cmp "$case_dir/expected.bin" "$run_dir/output.bin"
    printf '4096/4096 FP16 values matched, 8192 bytes identical.\n' | tee "$run_dir/compare.log"
    if [[ $# == 3 ]]; then
        python3 "$here/collect-profile.py" "$serial" "$remote/prof" "$run_dir/profile"
    fi
    "${hd[@]}" shell "test ! -L '$remote' && test \"\$(cat '$remote/.owner')\" = '$nonce' &&
        rm -r '$remote' && test ! -e '$remote' && echo CLEAN_$nonce" | tr -d '\r' | grep -Fx "CLEAN_$nonce"
    echo "Board results: $run_dir"
}

case "${1:-}:$#" in
    compile:3) compile_case "$2" "$3" ;;
    pytorch:4) compile_pytorch "$2" "$3" "$4" air ;;
    pytorch-epair:4) compile_pytorch "$2" "$3" "$4" epair ;;
    board-profile:4) run_case "$2" "$3" "$4" ;;
    board:3) run_case "$2" "$3" ;;
    *) echo "Usage: check.sh compile ENV_DIR NEW_CASE_DIR | {pytorch|pytorch-epair} ENV_DIR FRONTEND_DIR NEW_CASE_DIR | board CASE_DIR HDC_SERIAL | board-profile CASE_DIR HDC_SERIAL OUTPUT_ROOT" >&2; exit 2 ;;
esac
