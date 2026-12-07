#!/usr/bin/env bash
set -eo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd -- "$here/../../.." && pwd)

build() {
    local env_dir frontend draft out kind
    env_dir=$(realpath -- "$1")
    frontend=$(realpath -- "$2")/venv/bin/python
    draft=$(realpath -- "$3")
    out=$(realpath -m -- "$4")
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -- "$out"
    source "$env_dir/activate.sh" >"$out/environment.log" 2>&1
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0 GE_EXTERNAL_WEIGHT=0
    export TE_PARALLEL_COMPILER="${TE_PARALLEL_COMPILER:-2}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
    export PYTHONPATH="$repo/model:$env_dir/upstream/torch_delegate:$env_dir/upstream${PYTHONPATH:+:$PYTHONPATH}"
    bash "$here/../ops/draft/attention/build.sh" "$out/attention"
    export ASCEND_CUSTOM_OPP_PATH="$out/attention/overlay/draftatt"
    for kind in core head_tile; do
        mkdir "$out/$kind"
        (
            cd "$out/$kind"
            "$frontend" "$here/export_air.py" "$kind" --draft "$draft" >export.log 2>&1
            cp "weight/$kind.air" .
            atc --framework=1 --model="$PWD/$kind.air" --input_format=ND --soc_version=KirinX90 \
                --fusion_switch_file="$GE_FUSION_SWITCH_FILE" --output="$PWD/$kind" >compile.log 2>&1
            test -s "$kind.omc"
            sha256sum "$kind.air" "$kind.omc"
        )
    done
}

board() {
    local models top cases serial sdk run remote nonce seed f
    models=$(realpath -- "$1")
    top=$(realpath -- "$2")
    cases=$(realpath -- "$3")
    serial=$4
    sdk=${OHOS_NATIVE_SDK:?Set OHOS_NATIVE_SDK to the public OHOS Native SDK directory}
    local -a hd=("${HDC:-hdc}" -t "$serial")
    for f in "$models/core/core.omc" "$models/head_tile/head_tile.omc" "$top" "$cases/lm_head.bf16"; do test -s "$f"; done
    run=$(mktemp -d "$cases/replay-XXXXXXXX")
    "$sdk/llvm/bin/clang" --target=aarch64-linux-ohos --sysroot="$sdk/sysroot" -O2 \
        -march=armv8.2-a+fp16 -Wall -Wextra -Werror "$here/replay.c" -o "$run/replay" -lneural_network_core -ldl
    nonce=$(python3 -c 'import secrets; print(secrets.token_hex(12))')
    remote="/data/local/tmp/x90_draft_$nonce"
    printf '%s\n' "$remote" >"$run/device-dir.txt"
    "${hd[@]}" shell "umask 077; mkdir '$remote' && echo '$nonce' > '$remote/.owner' && echo READY_$nonce" | tr -d '\r' | grep -Fx "READY_$nonce"
    "${hd[@]}" file send "$run/replay" "$remote/replay"
    "${hd[@]}" file send "$models/core/core.omc" "$remote/core.omc"
    "${hd[@]}" file send "$models/head_tile/head_tile.omc" "$remote/head.omc"
    "${hd[@]}" file send "$top" "$remote/top.omc"
    "${hd[@]}" file send "$(realpath "$cases/lm_head.bf16")" "$remote/lm_head.bf16"
    for seed in 17 23; do
        mkdir "$run/$seed"
        "${hd[@]}" shell "mkdir '$remote/$seed'"
        for f in features noise cos sin blocked; do
            "${hd[@]}" file send "$cases/$seed/$f.bin" "$remote/$seed/$f.bin"
        done
        "${hd[@]}" shell "cd '$remote/$seed' && chmod 700 ../replay &&
            ../replay core '$remote/core.omc' &&
            ../replay head '$remote/head.omc' '$remote/lm_head.bf16' &&
            ../replay tokens '$remote/top.omc' && echo DONE_$nonce" | tr -d '\r' >"$run/$seed/board.log"
        grep -Fx "DONE_$nonce" "$run/$seed/board.log"
        for f in hidden logits tokens; do
            "${hd[@]}" file recv "$remote/$seed/out-$f.bin" "$run/$seed/out-$f.bin"
            ln -s "$cases/$seed/ref-$f.bin" "$run/$seed/ref-$f.bin"
        done
    done
    echo "Results in $run"
    "${REFERENCE_PYTHON:-python3}" "$here/compare.py" "$run"
    "${hd[@]}" shell "test ! -L '$remote' && test \"\$(cat '$remote/.owner')\" = '$nonce' && rm -r '$remote' && echo CLEAN_$nonce" | tr -d '\r' | grep -Fx "CLEAN_$nonce"
}

case "${1:-}:$#" in
    build:5) shift; build "$@" ;;
    board:5) shift; board "$@" ;;
    *) echo "Usage: run.sh build ENV_DIR FRONTEND_DIR DRAFT_DIR NEW_MODEL_DIR | board MODEL_DIR TOP1_OMC FIXTURE_DIR HDC_SERIAL" >&2; exit 2 ;;
esac
