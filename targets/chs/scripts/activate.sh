# Source from Bash after configuring a trusted local env.example.sh copy.
_chs_activate() {
    local config=$1 info version root
    source "$config" || return
    : "${CHS_CANN_ENV:?configure CHS_CANN_ENV}"
    source "$CHS_CANN_ENV" || return
    root=${ASCEND_HOME_PATH:?CANN environment did not set ASCEND_HOME_PATH}
    version="$root/$(uname -m)-linux/ascend_toolkit_install.info"
    if ! grep -Eq '^version=9\.3\.0([[:space:]]|$)' "$version"; then
        echo "Expected CANN 9.3.0 in $version" >&2
        return 1
    fi
    info=${CHS_OPP_INFO:-"${ASCEND_OPP_PATH:-$root/opp}/built-in/op_impl/ai_core/tbe/config/kirin9030/aic-kirin9030-ops-info-nn.json"}
    if [[ ! -s "$info" || ! ${info##*/} =~ ^aic-kirin9030-ops-info-(nn|transformer)\.json$ ]]; then
        echo "Set CHS_OPP_INFO to the installed Kirin9030 NN or transformer operator inventory" >&2
        return 1
    fi
    export SOC_VERSION=Kirin9030
    export CHS_UPSTREAM CHS_FRONTEND_PYTHON OHOS_NATIVE_SDK HDC HDC_SERVER SN
    : "${CHS_UPSTREAM:?configure CHS_UPSTREAM}" "${CHS_COMPILER_PYTHON:?configure CHS_COMPILER_PYTHON}"
    [[ -x $CHS_COMPILER_PYTHON && -x $CHS_FRONTEND_PYTHON ]] || { echo "Configure the frontend and compiler Python interpreters" >&2; return 1; }
    export CONVERTER_PYTHON="$CHS_COMPILER_PYTHON"
    export PATH="$(dirname "$CHS_COMPILER_PYTHON"):$CHS_UPSTREAM/build:$PATH"
    source "$CHS_UPSTREAM/scripts/cann_lm_compile/set_env.sh" || return
    command -v atc && command -v cann_lm_compile && [[ $SOC_VERSION == Kirin9030 ]]
}
_chs_activate "${1:?source activate.sh /path/to/chs.env}"
