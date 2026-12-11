#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
: "${HF_CHECKPOINT:?HF checkpoint directory}" "${W4_CHECKPOINT:?group-256 W4 checkpoint directory}"
: "${TORCH_NPU_WHEEL:?torch_npu 2.9.0.post9 wheel}" "${ASCEND_HOME_PATH:?activate CANN 9.3.0}"
: "${TORCH_DELEGATE_SRC:?directory containing the torch_delegate package}" "${EXPORT_DIR:?output directory}"
: "${TORCH_PYTHON:?path to PyTorch 2.9.0 CPU Python 3.10}"
mkdir -p "$EXPORT_DIR"
export GE_SCHEMA_PROBE="$EXPORT_DIR/check_op_schema"
lib="$ASCEND_HOME_PATH/x86_64-linux/lib64"
g++ -std=c++17 "$root/pytorch/cpro/check_op_schema.cpp" -I"$ASCEND_HOME_PATH/include" -L"$lib" -Wl,-rpath,"$lib" -lgraph -lgraph_base -ldl -o "$GE_SCHEMA_PROBE"
export TARGET_WEIGHT_CACHE="${TARGET_WEIGHT_CACHE:-$EXPORT_DIR/packed-cache}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$TORCH_DELEGATE_SRC"
extra=()
if [[ -n "${3:-}" ]]; then
    extra+=(--context "$3")
fi
exec "$TORCH_PYTHON" "$root/pytorch/export.py" --rows "${1:-64}" --layers "${2:-40}" --mapped-weights "${extra[@]}"
