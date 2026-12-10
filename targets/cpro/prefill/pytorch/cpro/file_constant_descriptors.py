"""TorchAir 2.9 Lite FileConstant lacks static output descriptors on the x86 export path."""
from functools import wraps


def typed_file_constant(original):
    from torchair.ge._ge_graph import ge_type_to_torch_type

    @wraps(original)
    def create(*, shape, dtype, file_path, node_name):
        tensor = original(shape=shape, dtype=dtype, file_path=file_path, node_name=node_name)
        tensor.set_torch_dtype(ge_type_to_torch_type(dtype))
        tensor.desc.shape.dim[:] = shape
        return tensor

    return create
