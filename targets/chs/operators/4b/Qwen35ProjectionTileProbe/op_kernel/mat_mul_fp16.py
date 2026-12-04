"""Dynamic AscendC MatMulFp16AccFp32 implementation for output-major ND weights.

The operator deliberately exposes no transpose attribute: the second input is
the official [N,K] row-major weight and the AscendC B operand is marked
transposed.  This keeps the public tensor bytes and the official linear
weight stride visible to the converter.
"""

import os
import shutil

from impl.util.platform_adapter import tbe_register
from tbe.common.buildcfg import get_current_build_config, get_default_build_config
from tbe.common.utils import para_check
from tbe.common.platform import get_soc_spec
from tbe.tikcpp import OpInfo, compile_op, get_code_channel


PYF_PATH = os.path.dirname(os.path.realpath(__file__))
DTYPE_MAP = {"float16": ("DT_FLOAT16", "half")}


def _dtype_format_options(inputs, outputs):
    options = []
    for descriptor, name in zip(inputs, ("X", "WEIGHT")):
        dtype, ctype = DTYPE_MAP[descriptor["dtype"]]
        options.extend(
            [
                f"-DDTYPE_{name}={ctype}",
                f"-DORIG_DTYPE_{name}={dtype}",
                f"-DFORMAT_{name}=FORMAT_{descriptor['format']}",
            ]
        )
    descriptor = outputs[0]
    dtype, ctype = DTYPE_MAP[descriptor["dtype"]]
    options.extend(
        [
            f"-DDTYPE_Y={ctype}",
            f"-DORIG_DTYPE_Y={dtype}",
            f"-DFORMAT_Y=FORMAT_{descriptor['format']}",
        ]
    )
    return options


def _tikcpp_path():
    bisheng = shutil.which("bisheng")
    if bisheng is None:
        return "/usr/local/Ascend/latest/compiler/tikcpp"
    root = os.path.realpath(os.path.join(os.path.dirname(bisheng), "..", "..", "tikcpp"))
    if not os.path.exists(root):
        root = os.path.realpath(
            os.path.join(os.path.dirname(bisheng), "..", "..", "include", "tikcpp")
        )
    return root


@tbe_register.register_operator("MatMulFp16AccFp32", trans_bool_to_s8=False)
@para_check.check_op_params(
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_INPUT,
    para_check.REQUIRED_OUTPUT,
    para_check.KERNEL_NAME,
)
def mat_mul_fp16_acc_fp32(x_in__, weight_in__, y_out_, kernel_name="mat_mul_fp16_acc_fp32", impl_mode=""):
    if get_current_build_config("enable_op_prebuild"):
        return
    inputs = [x_in__, weight_in__]
    outputs = [y_out_]
    options = _dtype_format_options(inputs, outputs) + ["-x", "cce", "-O2"]
    tikcpp = _tikcpp_path()
    options.extend(
        [
            "-I" + tikcpp,
            "-I" + os.path.join(tikcpp, "api"),
            "-I" + os.path.join(tikcpp, "tikcfw"),
            "-I" + os.path.join(tikcpp, "tikcfw", "impl"),
            "-I" + os.path.join(tikcpp, "tikcfw", "interface"),
            "-I" + os.path.join(tikcpp, "..", "ai_ddk_lib", "include"),
            "-I" + os.path.join(tikcpp, "..", "ai_ddk_lib", "include", "secure"),
        ]
    )
    if get_default_build_config("enable_deterministic_mode") == 1:
        options.append("-DDETEMINISTIC_MODE=1")
    source = os.path.join(PYF_PATH, "mat_mul_fp16_acc_fp32.cpp")
    op_info = OpInfo(
        kernel_name=kernel_name,
        op_type="MatMulFp16AccFp32",
        inputs=inputs,
        outputs=outputs,
        attrs=[],
        impl_mode=impl_mode,
        origin_inputs=inputs,
        origin_outputs=outputs,
        param_type_dynamic=False,
        mc2_ctx=None,
        param_type_list=["required", "required", "required"],
    )
    code_channel = get_code_channel(source, kernel_name, "MatMulFp16AccFp32", options)
    compile_op(source, "mat_mul_fp16_acc_fp32", op_info, options, code_channel, "{}")
