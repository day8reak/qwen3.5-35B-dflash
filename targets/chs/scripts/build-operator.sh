#!/usr/bin/env bash
# Build one source vendor package in a fresh local directory, using the selected SDK template.
set -euo pipefail
if [[ $# != 2 || ${SOC_VERSION:-} != Kirin9030 ]]; then
    echo "Usage in CHS environment: build-operator.sh {nz|attention|qkv} NEW_OUTPUT" >&2
    exit 2
fi
ops=$(cd "$(dirname "$0")/../operators" && pwd)
case "$1" in
    nz) src="$ops/0.8b"; host="$src/op_host/language"; stem=mat_mul_fp16_nz; kernel=$stem ;;
    attention) src="$ops/4b/Qwen35DFlashAttentionCore"; host="$src/op_host"; stem=qwen35_dflash_attention_core; kernel=qwen35_d_flash_attention_core ;;
    qkv) src="$ops/4b/qwen35-dflash-qkv-prepare"; host="$src/op_host"; stem=qwen35_dflash_qkv_prepare; kernel=qwen35_d_flash_qkv_prepare ;;
    *) echo "Unknown source package: $1" >&2; exit 2 ;;
esac
vendor="chs$1"
work=$(realpath -m "$2")
mkdir -p "$(dirname "$work")"
mkdir "$work"
cd "$work"
cp -R "$ASCEND_HOME_PATH/tools/op_project_templates/ascendc/customize" project
cp "$host/$stem.cpp" "$host/${stem}_tiling.h" project/op_host/
cp "$src/op_kernel/$kernel.cpp" project/op_kernel/
cmake -S project -B build --preset=default -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    -DASCEND_COMPUTE_UNIT=kirin9030 -Dvendor_name="$vendor" -DENABLE_SOURCE_PACKAGE=ON \
    -DENABLE_BINARY_PACKAGE=OFF -DENABLE_TEST=OFF
cmake --build build --target package --parallel "${BUILD_JOBS:-2}"
shopt -s nullglob
packages=(project/build_out/_CPack_Packages/Linux/External/*/packages/vendors/"$vendor")
[[ ${#packages[@]} == 1 ]] || { echo "Expected a single generated vendor package" >&2; exit 1; }
mkdir overlay
cp -R "${packages[0]}" overlay/
dynamic="$work/overlay/$vendor/op_impl/ai_core/tbe/${vendor}_impl/dynamic"
"$CONVERTER_PYTHON" "$ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/ascendc_impl_build.py" \
    "$work/build/autogen/aic-kirin9030-ops-info.ini" '' '' "$work/project/op_kernel" "$dynamic" "$work/build/autogen"
test -s "$dynamic/$kernel.py"
printf '%s\n' "$work/overlay/$vendor"
