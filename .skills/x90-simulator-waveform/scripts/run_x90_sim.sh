#!/usr/bin/env bash
# Run a KirinX90 CAModel / msprof op simulator binary and generate instruction-level waveform reports.
#
# Usage:
#   run_x90_sim.sh [--mode fast|msprof] --out <out_dir> [--elf <kernel.o>] [--json <swimlane.json>]
#                  [--zoom START:END] [--width 100] [--bubble-pipe AUTO] -- <app> [app args...]
#
# Modes:
#   fast   : Direct CAModel run with CAMODEL_LOG_PATH=<out_dir>/dump (fast, 2-10s, no msopprof parse wait).
#   msprof : Official `msprof op simulator --soc-version=KirinX90 --aic-metrics=PipeUtilization`,
#            which also dumps `aicore_binary.o` (with -g source lines) and PipeUtilization CSV.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="fast"
OUT_DIR=""
ELF_PATH=""
JSON_PATH=""
ZOOM=""
WIDTH="100"
BUBBLE_PIPE="AUTO"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="$2"; shift 2 ;;
        --out) OUT_DIR="$2"; shift 2 ;;
        --elf) ELF_PATH="$2"; shift 2 ;;
        --json) JSON_PATH="$2"; shift 2 ;;
        --zoom) ZOOM="$2"; shift 2 ;;
        --width) WIDTH="$2"; shift 2 ;;
        --bubble-pipe) BUBBLE_PIPE="$2"; shift 2 ;;
        --) shift; break ;;
        -h|--help)
            sed -n '2,14p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1 (put target app after --)" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$OUT_DIR" || $# -lt 1 ]]; then
    echo "Usage: $0 [--mode fast|msprof] --out <out_dir> [options...] -- <app> [args...]" >&2
    exit 2
fi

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

LIBSTDCXX_DIR=""
if LIBSTDCXX_DIR="$(detect_libstdcxx_dir)"; then
    :
else
    LIBSTDCXX_DIR=""
fi

OUT_ABS="$(realpath -m "$OUT_DIR")"
APP_ABS="$(realpath "$1")"
shift
APP_ARGS=("$@")

mkdir -p "$OUT_ABS"

# Always run from OUT_ABS so any simulator scratch files (e.g. aicore_binary.*) stay out of source repos.
BASE_SIM_LD_PATH="$CANN_HOME/tools/simulator/KirinX90/lib:$CANN_HOME/x86_64-linux/lib64:$CANN_HOME/lib64:${LD_LIBRARY_PATH:-}"
PRELOAD_ENV=()
if [[ -n "$LIBSTDCXX_DIR" && -f "$LIBSTDCXX_DIR/libstdc++.so.6" ]]; then
    PRELOAD_ENV=(LD_PRELOAD="$LIBSTDCXX_DIR/libstdc++.so.6")
fi

if [[ "$MODE" == "fast" ]]; then
    DUMP_DIR="$OUT_ABS/dump"
    rm -rf "$DUMP_DIR"
    mkdir -p "$DUMP_DIR"
    echo "[x90-sim] Running direct CAModel -> $DUMP_DIR"
    (
        cd "$OUT_ABS"
        env "${PRELOAD_ENV[@]}" \
        CAMODEL_LOG_PATH="$DUMP_DIR" \
        LD_LIBRARY_PATH="$BASE_SIM_LD_PATH" \
        "$APP_ABS" "${APP_ARGS[@]}"
    )
    ANALYZE_TARGET="$DUMP_DIR"
elif [[ "$MODE" == "msprof" ]]; then
    PROF_DIR="$OUT_ABS/msprof"
    rm -rf "$PROF_DIR"
    mkdir -p "$PROF_DIR"
    echo "[x90-sim] Running msprof op simulator (KirinX90) -> $PROF_DIR"
    (
        cd "$OUT_ABS"
        env "${PRELOAD_ENV[@]}" \
        LD_LIBRARY_PATH="$BASE_SIM_LD_PATH" \
        msprof op simulator --soc-version=KirinX90 \
            --output="$PROF_DIR" \
            --aic-metrics=PipeUtilization \
            "$APP_ABS" "${APP_ARGS[@]}"
    )
    ANALYZE_TARGET="$PROF_DIR"
else
    echo "ERROR: Invalid --mode '$MODE' (expected fast or msprof)" >&2
    exit 2
fi

ANALYZE_ARGS=("$ANALYZE_TARGET" "--width" "$WIDTH" "--bubble-pipe" "$BUBBLE_PIPE")
if [[ -n "$ELF_PATH" ]]; then
    ANALYZE_ARGS+=("--elf" "$(realpath "$ELF_PATH")")
fi
if [[ -n "$JSON_PATH" ]]; then
    ANALYZE_ARGS+=("--json" "$(realpath -m "$JSON_PATH")")
fi
if [[ -n "$ZOOM" ]]; then
    ANALYZE_ARGS+=("--zoom" "$ZOOM")
fi

python3 "$SCRIPT_DIR/analyze_x90_sim.py" "${ANALYZE_ARGS[@]}"
