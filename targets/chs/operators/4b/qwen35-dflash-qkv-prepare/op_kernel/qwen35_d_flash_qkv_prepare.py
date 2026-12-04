#!/usr/bin/env python3
"""DDK dynamic compiler wrapper for Qwen35DFlashQkvPrepare."""

import os
import shutil

from impl.util.platform_adapter import tbe_register
from tbe.common.buildcfg import get_current_build_config, get_default_build_config
from tbe.common.utils import para_check
from tbe.tikcpp import OpInfo, compile_op, get_code_channel


PYF_PATH = os.path.dirname(os.path.realpath(__file__))
DTYPE_MAP = {"float16": ["DT_FLOAT16", "half"]}
INPUT_NAMES = [
    "query_flat",
    "key_flat",
    "value_flat",
    "q_norm_weight_delta",
    "k_norm_weight_delta",
    "rotary_cos",
    "rotary_sin",
]
OUTPUT_NAMES = [
    "query_rope",
    "key_context128_noise16",
    "value_context128_noise16",
    "key_committable_context128",
    "value_committable_context128",
]


def dtype_format_options(inputs, outputs):
    options = []
    for descriptor, name in zip(inputs, INPUT_NAMES):
        dtype, ctype = DTYPE_MAP[descriptor["dtype"]]
        options += [
            f"-DDTYPE_{name.upper()}={ctype}",
            f"-DORIG_DTYPE_{name.upper()}={dtype}",
            f"-DFORMAT_{name.upper()}=FORMAT_{descriptor['format']}",
        ]
    for descriptor, name in zip(outputs, OUTPUT_NAMES):
        dtype, ctype = DTYPE_MAP[descriptor["dtype"]]
        options += [
            f"-DDTYPE_{name.upper()}={ctype}",
            f"-DORIG_DTYPE_{name.upper()}={dtype}",
            f"-DFORMAT_{name.upper()}=FORMAT_{descriptor['format']}",
        ]
    return options


@tbe_register.register_operator(
    "Qwen35DFlashQkvPrepare", trans_bool_to_s8=False
)
@para_check.check_op_params(
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.KERNEL_NAME,
)
def qwen35_d_flash_qkv_prepare(
    query_flat,
    key_flat,
    value_flat,
    q_norm_weight_delta,
    k_norm_weight_delta,
    rotary_cos,
    rotary_sin,
    query_rope,
    key_context128_noise16,
    value_context128_noise16,
    key_committable_context128,
    value_committable_context128,
    kernel_name="qwen35_d_flash_qkv_prepare",
    impl_mode="",
):
    if get_current_build_config("enable_op_prebuild"):
        return
    inputs = [
        query_flat,
        key_flat,
        value_flat,
        q_norm_weight_delta,
        k_norm_weight_delta,
        rotary_cos,
        rotary_sin,
    ]
    outputs = [
        query_rope,
        key_context128_noise16,
        value_context128_noise16,
        key_committable_context128,
        value_committable_context128,
    ]
    options = dtype_format_options(inputs, outputs) + ["-x", "cce", "-O2"]
    bisheng = shutil.which("bisheng")
    if bisheng is None:
        tikcpp_path = "/usr/local/Ascend/latest/compiler/tikcpp"
    else:
        tikcpp_path = os.path.realpath(
            os.path.join(os.path.dirname(bisheng), "..", "..", "tikcpp")
        )
        if not os.path.exists(tikcpp_path):
            tikcpp_path = os.path.realpath(
                os.path.join(
                    os.path.dirname(bisheng), "..", "..", "include", "tikcpp"
                )
            )
    options += [
        "-I" + tikcpp_path,
        "-I" + os.path.join(tikcpp_path, "api"),
        "-I" + os.path.join(tikcpp_path, "tikcfw"),
        "-I" + os.path.join(tikcpp_path, "tikcfw", "impl"),
        "-I" + os.path.join(tikcpp_path, "tikcfw", "interface"),
        "-I" + os.path.join(tikcpp_path, "..", "ai_ddk_lib", "include"),
        "-I"
        + os.path.join(tikcpp_path, "..", "ai_ddk_lib", "include", "secure"),
    ]
    if get_default_build_config("enable_deterministic_mode") == 1:
        options.append("-DDETEMINISTIC_MODE=1")
    source = os.path.join(PYF_PATH, "qwen35_d_flash_qkv_prepare.cpp")
    op_info = OpInfo(
        kernel_name=kernel_name,
        op_type="Qwen35DFlashQkvPrepare",
        inputs=inputs,
        outputs=outputs,
        attrs=[],
        impl_mode=impl_mode,
        origin_inputs=inputs,
        origin_outputs=outputs,
        param_type_dynamic=False,
        mc2_ctx=None,
        param_type_list=["required"] * 12,
    )
    code_channel = get_code_channel(
        source, kernel_name, "Qwen35DFlashQkvPrepare", options
    )
    compile_op(
        source,
        "qwen35_d_flash_qkv_prepare",
        op_info,
        options,
        code_channel,
        "{}",
    )
