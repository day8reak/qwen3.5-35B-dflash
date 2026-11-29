"""Export the Draft custom Torch operator with the public X90 CPU frontend."""
from pathlib import Path
import sys

import torch
from pytorch_add import export_air
from stable_arg_max import StableArgMax


def register(torchair):
    # The Lite frontend omits native IR discovery. Describe the ports registered
    # by this operator's OpDef and let the CANN compiler load its real implementation.
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @torchair.register_fx_node_ge_converter(torch.ops.custom_ops.stable_arg_max.default)
    def convert(x, meta_outputs=None):
        return ge_op(op_type="StableArgMax", inputs={"x": x}, outputs=["indices"], attrs={})


if __name__ == "__main__":
    export_air(StableArgMax().eval(), torch.zeros((1, 15, 248320), dtype=torch.float16),
               Path(sys.argv[1]).resolve(), name="stable_arg_max", op_type="StableArgMax", register=register)
