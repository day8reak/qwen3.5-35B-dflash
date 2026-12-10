"""Copy a fixed interval across the last dimension using static operator attributes."""
import torch


def slice_last_dim(x, start, width):
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Expected FP16 or FP32, got {x.dtype}")
    if x.ndim == 0 or start < 0 or width < 1 or start + width > x.shape[-1]:
        raise ValueError(f"Invalid last-dimension interval ({start}, {width}) for {tuple(x.shape)}")
    return x.narrow(-1, start, width).clone(memory_format=torch.contiguous_format)


def register(library):
    library.define("slice_last_dim(Tensor x, int start, int width) -> Tensor")
    library.impl("slice_last_dim", slice_last_dim, "CPU")
    library.impl("slice_last_dim", slice_last_dim, "Meta")


def register_converter():
    from torchair import ge, register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @register_fx_node_ge_converter(torch.ops.cpro.slice_last_dim.default)
    def convert(x, start, width, meta_outputs=None):
        # A mixed-dtype registration permits the mobile compiler to insert a lossy
        # FP32-to-FP16 round trip even when the original tensor is only being copied.
        from torchair.ge import DataType
        kinds = {DataType.DT_FLOAT: "X90SliceLastDimFp32", DataType.DT_FLOAT16: "X90SliceLastDim"}
        return ge_op(op_type=kinds[x.dtype], inputs={"x": x}, outputs=["y"],
                     attrs={"start": ge.attr.Int(start), "width": ge.attr.Int(width)})
