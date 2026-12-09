#!/usr/bin/env bash
set -eo pipefail
r=$(cd -- "$(dirname -- "$0")" && pwd)/ops-vopt
source /home/zjx/.local/share/cann-x90/9.3.0/activate.sh > "$r/activate.log" 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1
rm -rf "$r/build" "$r/project/build_out" "$r/overlay/verify40vopt"
cmake -S "$r/project" -B "$r/build" --preset=default \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
  -DASCEND_COMPUTE_UNIT=kirinx90 \
  -Dvendor_name=verify40vopt \
  -DENABLE_SOURCE_PACKAGE=ON -DENABLE_BINARY_PACKAGE=OFF -DENABLE_TEST=OFF > "$r/cmake.log" 2>&1
cmake --build "$r/build" --target package --parallel 2 > "$r/package.log" 2>&1
mkdir -p "$r/overlay"
cp -R "$r"/project/build_out/_CPack_Packages/Linux/External/*/packages/vendors/verify40vopt "$r/overlay/"
python "$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/ascendc_impl_build.py" \
  "$r/build/autogen/aic-kirinx90-ops-info.ini" '' '' "$r/project/op_kernel" \
  "$r/overlay/verify40vopt/op_impl/ai_core/tbe/verify40vopt_impl/dynamic" "$r/build/autogen" > "$r/adapter.log" 2>&1
echo VERIFY40_VOPT_OVERLAY_BUILT
