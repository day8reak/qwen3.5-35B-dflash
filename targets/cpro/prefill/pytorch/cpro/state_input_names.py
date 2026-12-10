"""Preserve nested KV/GDN argument names at the TorchAir FX input boundary."""
from torch._dynamo.source import GetItemSource, LocalSource


def name_state_source(source):
    # TorchAir 2.9 names LocalSource inputs. For nested list/tuple arguments it
    # otherwise uses an FX arg<number>_1 name that also depends on lifted weights.
    if not isinstance(source, GetItemSource) or not isinstance(source.base, GetItemSource):
        return source
    layer = source.base
    if not isinstance(layer.base, LocalSource) or layer.base.local_name != "past_key_values":
        return source
    if type(layer.index) is not int or not 0 <= layer.index < 40 or source.index not in (0, 1):
        raise ValueError(f"Unsupported Target state argument {source}")
    return LocalSource(f"RefData_layer_{layer.index}_{source.index}")


def preserve_state_input_names(original):
    def bind(graph, arg_pos_to_source=None):
        if arg_pos_to_source is not None:
            arg_pos_to_source = tuple(name_state_source(source) for source in arg_pos_to_source)
        return original(graph, arg_pos_to_source)
    return bind
