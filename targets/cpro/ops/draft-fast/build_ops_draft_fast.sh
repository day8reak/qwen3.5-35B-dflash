#!/usr/bin/env bash
set -eo pipefail
r=$(cd -- "$(dirname -- "$0")" && pwd)/ops-draft-fast
if [ -n "${CANN_ACTIVATE_SH:-}" ] && [ -f "$CANN_ACTIVATE_SH" ]; then
  source "$CANN_ACTIVATE_SH" > "$r/activate.log" 2>&1
elif [ -z "${ASCEND_HOME_PATH:-}" ]; then
  echo "ERROR: Please activate CANN 9.3.0 (ASCEND_HOME_PATH) or set CANN_ACTIVATE_SH" >&2
  exit 1
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TE_PARALLEL_COMPILER=1 MAX_COMPILE_CORE_NUMBER=1
cmake -S "$r/project" -B "$r/build" --preset=default -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" -DASCEND_COMPUTE_UNIT=kirinx90 -Dvendor_name=verify40draftfast -DENABLE_SOURCE_PACKAGE=ON -DENABLE_BINARY_PACKAGE=OFF -DENABLE_TEST=OFF > "$r/cmake.log" 2>&1
cmake --build "$r/build" --target package --parallel 2 > "$r/package.log" 2>&1
mkdir -p "$r/overlay"
rm -rf "$r/overlay/verify40draftfast"
cp -R "$r"/project/build_out/_CPack_Packages/Linux/External/*/packages/vendors/verify40draftfast "$r/overlay/"
python "$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/ascendc_impl_build.py" "$r/build/autogen/aic-kirinx90-ops-info.ini" '' '' "$r/project/op_kernel" "$r/overlay/verify40draftfast/op_impl/ai_core/tbe/verify40draftfast_impl/dynamic" "$r/build/autogen" > "$r/adapter.log" 2>&1
echo OPS_DRAFT_FAST_OVERLAY_BUILT
