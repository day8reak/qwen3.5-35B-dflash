#!/usr/bin/env bash
# Run in the activated public Toolkit environment. Build a process-local operator package.
set -eo pipefail
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(realpath -m -- "$1")
mkdir -- "$work"
cd "$work"
cp -R "$ASCEND_HOME_PATH/tools/op_project_templates/ascendc/customize" project
cp "$source_dir"/op_host/* project/op_host/
cp "$source_dir"/op_kernel/* project/op_kernel/
cmake -S project -B build --preset=default -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -DASCEND_COMPUTE_UNIT=kirinx90 -Dvendor_name=draftatt -DENABLE_SOURCE_PACKAGE=ON \
    -DENABLE_BINARY_PACKAGE=OFF -DENABLE_TEST=OFF >cmake.log 2>&1
cmake --build build --target package --parallel 3 >package.log 2>&1
mkdir overlay
cp -R project/build_out/_CPack_Packages/Linux/External/*/packages/vendors/draftatt overlay/
dynamic="$work/overlay/draftatt/op_impl/ai_core/tbe/draftatt_impl/dynamic"
python "$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/ascendc_impl_build.py" \
    "$work/build/autogen/aic-kirinx90-ops-info.ini" '' '' "$work/project/op_kernel" \
    "$dynamic" "$work/build/autogen" >adapter.log 2>&1
test -s "$dynamic/draft_attention.py"
