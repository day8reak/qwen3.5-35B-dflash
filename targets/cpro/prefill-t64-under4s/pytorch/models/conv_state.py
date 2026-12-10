"""Convolution history at the last valid token of a right-padded block."""
import torch


@torch.library.custom_op("cpro::conv_state_window", mutates_args=())
def conv_state_window(joined: torch.Tensor, length: torch.Tensor, width: int) -> torch.Tensor:
    offsets = torch.arange(width, device=joined.device, dtype=torch.long)
    return joined.index_select(-1, length.reshape(1).long() + offsets).contiguous()


@conv_state_window.register_fake
def _meta(joined, length, width):
    torch._check(len(joined.shape) == 3)
    torch._check(length.shape == (1,))
    torch._check(length.dtype == torch.int16)
    torch._check(0 < width <= joined.shape[-1])
    return joined.new_empty((*joined.shape[:-1], width))


def register_converter():
    from torchair import ge, register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @register_fx_node_ge_converter(torch.ops.cpro.conv_state_window.default)
    def convert(joined, length, width, meta_outputs=None):
        if width != 4 or joined.dtype != ge.DataType.DT_FLOAT16:
            raise ValueError("ConvStateWindow on KirinX90 requires FP16 input and four history values")
        return ge_op(op_type="ConvStateWindow", inputs={"joined": joined, "effective_length": length},
                            outputs=["state"])


def last_conv_state(joined, width, effective_length):
    if effective_length is None:
        return joined[..., -width:].contiguous()
    return conv_state_window(joined, effective_length, width)
