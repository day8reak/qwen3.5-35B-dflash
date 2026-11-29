#!/usr/bin/env bash
# Build and register the host and kernel sources within a dedicated work directory.
set -eo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: build_public.sh ENV_DIR PYTORCH_FRONTEND_DIR NEW_WORK_DIR" >&2
    exit 2
fi
env_dir=$(realpath -- "$1")
frontend=$(realpath -- "$2")/venv/bin/python
work=$(realpath -m -- "$3")
op=$(cd -- "$(dirname -- "$0")/.." && pwd)
skill=$(cd -- "$op/../../../.." && pwd)/.skills/setup-x90-environment/scripts
test -x "$frontend"
mkdir -p -- "$(dirname -- "$work")"
mkdir -- "$work"
cd -- "$work"
mkdir logs air omc overlay
source "$env_dir/activate.sh" >logs/activate.log 2>&1
cp -R -- "$ASCEND_HOME_PATH/tools/op_project_templates/ascendc/customize" project
cp -- "$op"/op_host/stable_arg_max{.cpp,_tiling.h} project/op_host/
cp -- "$op/op_kernel/stable_arg_max.cpp" project/op_kernel/
cmake -S project -B build --preset=default -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -DASCEND_COMPUTE_UNIT=kirinx90 -Dvendor_name=x90draft -DENABLE_SOURCE_PACKAGE=ON \
    -DENABLE_BINARY_PACKAGE=OFF -DENABLE_TEST=OFF >logs/cmake.log 2>&1
cmake --build build --target package --parallel 3 >logs/package.log 2>&1
cp -R -- project/build_out/_CPack_Packages/Linux/External/*/packages/vendors/x90draft overlay/
export ASCEND_CUSTOM_OPP_PATH="$work/overlay/x90draft"
dynamic="$ASCEND_CUSTOM_OPP_PATH/op_impl/ai_core/tbe/x90draft_impl/dynamic"
python "$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/ascendc_impl_build.py" \
    "$work/build/autogen/aic-kirinx90-ops-info.ini" '' '' "$work/project/op_kernel" \
    "$dynamic" "$work/build/autogen" >logs/adapter.log 2>&1
test -s "$dynamic/stable_arg_max.py"
PYTHONPATH="$op/python:$skill:$env_dir/upstream/torch_delegate${PYTHONPATH:+:$PYTHONPATH}" \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$frontend" "$op/scripts/export_public.py" "$work/air" >logs/export.log 2>&1
GE_EXTERNAL_WEIGHT=0 TE_PARALLEL_COMPILER=2 atc --framework=1 --model="$work/air/stable_arg_max.air" \
    --soc_version=KirinX90 --output="$work/omc/stable_arg_max" >logs/atc.log 2>&1
test -s "$work/omc/stable_arg_max.omc"
printf '%s\n' "$work/omc/stable_arg_max.omc"
