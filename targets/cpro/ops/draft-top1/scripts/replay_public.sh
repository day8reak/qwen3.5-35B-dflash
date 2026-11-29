#!/usr/bin/env bash
# Validate the full-vocabulary OMC against the independent NumPy/PyTorch fixtures.
set -euo pipefail
if [[ $# != 4 && $# != 5 ]]; then
    echo "Usage: replay_public.sh PYTORCH_FRONTEND_DIR OMC HDC_SERIAL NEW_RESULTS_DIR [DRAFT_LOGITS_DIR]" >&2
    exit 2
fi
py=$(realpath -- "$1")/venv/bin/python
omc=$(realpath -- "$2")
hd=("${HDC:-hdc}" -t "$3")
out=$(realpath -m -- "$4")
extra=""
if [[ $# == 5 ]]; then extra=$(realpath -- "$5"); fi
op=$(cd -- "$(dirname -- "$0")/.." && pwd)
skill=$(cd -- "$op/../../../.." && pwd)/.skills/setup-x90-environment/scripts
sdk=${OHOS_NATIVE_SDK:?Set OHOS_NATIVE_SDK to the public OHOS Native SDK}
test -s "$omc"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
cd -- "$out"
mkdir logs collected
"$py" "$op/scripts/reference.py" golden --output "$out/fixtures" >logs/golden.log
"$sdk/llvm/bin/clang" --target=aarch64-linux-ohos --sysroot="$sdk/sysroot" -Wall -Wextra -Werror -O2 \
    "$skill/run_add.c" -o runner -lneural_network_core -ldl
nonce=$(python3 -c 'import secrets;print(secrets.token_hex(12))')
remote="/data/local/tmp/x90_top1_$nonce"
echo "$remote" >remote-dir.txt
"${hd[@]}" shell "umask 077; mkdir '$remote' && echo '$nonce' > '$remote/.owner' && echo READY_$nonce" | tr -d '\r' | grep -Fx "READY_$nonce"
"${hd[@]}" file send runner "$remote/runner"
"${hd[@]}" file send "$omc" "$remote/model.omc"
cases=(fixtures/*/)
if [[ -n $extra ]]; then
    "$py" - "$extra" <<'PYTHON'
from pathlib import Path
import sys
import numpy as np
case = Path(sys.argv[1])
logits = np.fromfile(case / "input.bin", dtype="<f2").reshape(1, 15, 248320)
if not np.isfinite(logits).all():
    raise ValueError("Nonfinite Draft logits")
expected = np.argmax(logits, axis=-1).astype("<i4").tobytes()
if (case / "expected.bin").read_bytes() != expected:
    raise ValueError("Draft CPU indices disagree with independent NumPy argmax")
PYTHON
    cases+=("$extra")
fi
for folder in "${cases[@]}"; do
    name=$(basename "$folder")
    if [[ $folder == "$extra" ]]; then name=draft_logits; fi
    [[ $name =~ ^[a-z0-9_]+$ ]]
    "${hd[@]}" file send "$folder/input.bin" "$remote/input.bin"
    run="./runner '$remote/model.omc' input.bin"
    abi='fp16:1x1x15x248320 i32:1x15x1x1'
    "${hd[@]}" shell "cd '$remote' && test \"\$(cat .owner)\" = '$nonce' &&
        test \"\$(wc -c < input.bin)\" -eq 7449600 && chmod 700 runner && mkdir '$name' &&
        $run warmup.bin $abi && {
            for i in 000 001 002 003 004 005 006 007 008 009; do $run $name/\$i.bin $abi || exit 1; done;
        } && echo PASS_$name" | tr -d '\r' > "logs/$name.log"
    grep -Fx "PASS_$name" "logs/$name.log"
    "${hd[@]}" file recv "$remote/$name" "$out/collected"
done
if [[ -n $extra ]]; then
    for i in 000 001 002 003 004 005 006 007 008 009; do
        cmp "$extra/expected.bin" "collected/draft_logits/$i.bin"
    done
    echo "10/10 Draft outputs matched the CPU indices." | tee draft-compare.log
fi
"$py" "$op/scripts/reference.py" compare --fixtures "$out/fixtures" --outputs "$out/collected" --report "$out/compare.json"
"${hd[@]}" shell "test ! -L '$remote' && test \"\$(cat '$remote/.owner')\" = '$nonce' && rm -r '$remote' && echo CLEAN_$nonce" | tr -d '\r' | grep -Fx "CLEAN_$nonce"
