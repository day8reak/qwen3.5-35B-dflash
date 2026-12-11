#!/usr/bin/env bash
# Build a CANN source vendor from selected host registrations and device implementations.
set -eo pipefail
: "${ASCEND_HOME_PATH:?activate CANN first}"
out=$(realpath -m "${1:?build directory}")
shift
root=$(cd "$(dirname "$0")" && pwd)
test "$#" -gt 0
mkdir -p "$out"
project=$(mktemp -d "$out/project.XXXXXXXX")
cp -a "$ASCEND_HOME_PATH/tools/op_project_templates/ascendc/customize/." "$project/"
cp -a "$root/op_host/include/." "$project/op_host/"
sdk="$ASCEND_HOME_PATH/x86_64-linux"
ln -s "$sdk/asc/include/adv_api" "$project/op_host/lib"
export CPLUS_INCLUDE_PATH="$project/op_host:$sdk/include/op_common/op_host/util:$sdk/asc/include/adv_api:$sdk/asc/include/utils/tiling:$sdk/asc/include:$sdk/include:${CPLUS_INCLUDE_PATH:-}"
for pair in "$@"; do
    name=${pair%%:*}
    variant=${pair#*:}
    host="$root/op_host/$name"
    kernel="$root/op_kernel/$variant"
    case "$name" in
        X90FloatGateGdr) host="$host/single_core";;
        X90RoutedGmmFp32|X90WeightedExpertSum) host="$host/t64_t1";;
    esac
    cp "$host"/*.cpp "$project/op_host/"
    for f in "$host"/*.cc; do if test -f "$f"; then cp "$f" "$project/op_host/"; fi; done
    for f in "$host"/*.h; do if test -f "$f"; then cp "$f" "$project/op_host/"; fi; done
    for f in "$kernel"/*.cpp "$kernel"/*.h; do
        if test -f "$f"; then cp "$f" "$project/op_kernel/"; fi
    done
done
cd "$project"
compute_unit="${ASCEND_COMPUTE_UNIT:-kirinx90}"
vendor_name="${ASCEND_VENDOR_NAME:-cprotarget}"
cmake -S . -B build --preset=default -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -DASCEND_COMPUTE_UNIT="$compute_unit" -Dvendor_name="$vendor_name" -DENABLE_SOURCE_PACKAGE=ON \
    -DENABLE_BINARY_PACKAGE=OFF -DENABLE_TEST=OFF >& cmake.log
cmake --build build --target package --parallel "${BUILD_JOBS:-2}" >& build.log
vendor=$(realpath "build_out/_CPack_Packages/Linux/External/"*"/packages/vendors/$vendor_name")
dynamic="$vendor/op_impl/ai_core/tbe/${vendor_name}_impl/dynamic"
python "$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/ascendc_impl_build.py" \
    "$project/build/autogen/aic-${compute_unit}-ops-info.ini" '' '' "$project/op_kernel" "$dynamic" "$project/build/autogen" >& adapter.log
# Compiler adapters locate the matching Ascend C and headers beside their entry points.
for f in "$project"/op_kernel/*.{cpp,h}; do
    if test -f "$f"; then cp "$f" "$dynamic/"; fi
done
printf '%s\n' "$vendor"
