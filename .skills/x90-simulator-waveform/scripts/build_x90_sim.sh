#!/usr/bin/env bash
# Compile a standalone Ascend C (.cpp) test harness for KirinX90 (dav-l300) CAModel simulation.
#
# Usage:
#   build_x90_sim.sh <src.cpp> <out_bin> [extra bisheng flags...]
#
# Configurable environment variables:
#   ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME : CANN installation root
#   X90_SIM_LIBSTDCXX_DIR                  : Directory containing libstdc++.so.6 with >= GLIBCXX_3.4.32
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <src.cpp> <out_bin> [extra bisheng flags...]" >&2
    exit 1
fi

SRC="$1"
OUT="$2"
shift 2

detect_cann_home() {
    local cand
    for cand in \
        "${ASCEND_HOME_PATH:-}" \
        "${ASCEND_TOOLKIT_HOME:-}" \
        "$HOME/.local/share/cann-x90/9.3.0/Ascend/cann-9.3.0" \
        "/usr/local/Ascend/ascend-toolkit/latest"; do
        if [[ -n "$cand" && -d "$cand/tools/simulator/KirinX90/lib" ]]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

detect_libstdcxx_dir() {
    local cand
    for cand in \
        "${X90_SIM_LIBSTDCXX_DIR:-}" \
        "${CONDA_PREFIX:+${CONDA_PREFIX}/lib}" \
        "$HOME/miniconda3/lib" \
        "$HOME/anaconda3/lib" \
        "/usr/lib/x86_64-linux-gnu" \
        "/lib/x86_64-linux-gnu"; do
        if [[ -n "$cand" && -f "$cand/libstdc++.so.6" ]]; then
            if grep -aFq "GLIBCXX_3.4.32" "$cand/libstdc++.so.6" 2>/dev/null; then
                echo "$cand"
                return 0
            fi
        fi
    done
    return 1
}

CANN_HOME="$(detect_cann_home)" || {
    echo "ERROR: Could not locate CANN with tools/simulator/KirinX90/lib. Set ASCEND_HOME_PATH." >&2
    exit 1
}

if [[ -f "$CANN_HOME/bin/setenv.bash" ]]; then
    # shellcheck disable=SC1090
    source "$CANN_HOME/bin/setenv.bash" >/dev/null 2>&1 || true
fi

LIBSTDCXX_FLAGS=()
if LIBSTDCXX_DIR="$(detect_libstdcxx_dir)"; then
    LIBSTDCXX_FLAGS=(-L"$LIBSTDCXX_DIR" -Wl,-rpath,"$LIBSTDCXX_DIR")
else
    echo "WARNING: No libstdc++.so.6 with GLIBCXX_3.4.32 detected; set X90_SIM_LIBSTDCXX_DIR if runtime fails." >&2
fi

mkdir -p "$(dirname "$(realpath -m "$OUT")")"

bisheng -x cce -O3 -g -std=c++17 --cce-aicore-arch=dav-l300 \
    -Wno-deprecated-declarations -Wno-ignored-attributes \
    --cce-auto-sync --cce-mask-opt \
    -mllvm -cce-aicore-function-stack-size=16000 \
    -mllvm -cce-aicore-addr-transform \
    -mllvm --cce-aicore-or-combine=false \
    -mllvm -instcombine-code-sinking=false \
    -mllvm -cce-aicore-jump-expand=false \
    -mllvm -cce-aicore-mask-opt=false \
    -I"$CANN_HOME/x86_64-linux/include" \
    -I"$CANN_HOME/x86_64-linux/asc/include" \
    -I"$CANN_HOME/x86_64-linux/asc/include/basic_api" \
    -I"$CANN_HOME/x86_64-linux/asc/include/basic_api/reg_compute" \
    -I"$CANN_HOME/x86_64-linux/asc/impl/basic_api" \
    -I"$CANN_HOME/x86_64-linux/asc/impl/basic_api/reg_compute" \
    -I"$CANN_HOME/x86_64-linux/tikcpp/tikcfw" \
    -I"$CANN_HOME/x86_64-linux/tikcpp/tikcfw/interface" \
    -I"$CANN_HOME/x86_64-linux/tikcpp/tikcfw/impl" \
    "$@" \
    "$SRC" \
    "${LIBSTDCXX_FLAGS[@]}" \
    -L"$CANN_HOME/tools/simulator/KirinX90/lib" -Wl,-rpath,"$CANN_HOME/tools/simulator/KirinX90/lib" \
    -L"$CANN_HOME/x86_64-linux/lib64" -Wl,-rpath,"$CANN_HOME/x86_64-linux/lib64" \
    -L"$CANN_HOME/lib64" -Wl,-rpath,"$CANN_HOME/lib64" \
    -lascendcl -lruntime_camodel -lstdc++ \
    -o "$OUT"
