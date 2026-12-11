"""CPU weight preparation for TransQuantParamV2 with no offset and round_mode=1.

Matches CalQuantPreScaleValue in the public KirinX90 CANN 9.3.0 kernel.
"""
import numpy as np


def convert_qparam(scale):
    """Return a same-shaped INT64 ndarray from a native FP32 scale ndarray."""
    values = np.asarray(scale)
    if values.dtype != np.float32:
        raise TypeError("Expected FP32 input to TransQuantParamV2")
    raw = values.ravel().view(np.uint32)
    packed = np.empty(raw.size, dtype=np.int64)
    for start in range(0, raw.size, 1 << 20):
        bits = raw[start:start + (1 << 20)]
        exponent = bits & np.uint32(0x7f800000)
        # Round the mantissa to 10 stored fractional bits, ties to even.
        bias = np.uint32(0xfff) + ((bits >> 13) & np.uint32(1))
        rounded = (bits + bias) & np.uint32(0xffffe000)
        # The kernel flushes subnormal inputs and truncates NaN payloads.
        np.copyto(rounded, bits & np.uint32(0x80000000), where=exponent == 0)
        np.copyto(rounded, bits & np.uint32(0xffffe000), where=exponent == 0x7f800000)
        dest = packed[start:start + bits.size]
        dest[:] = rounded
        dest |= np.int64(1 << 46)
    return packed.reshape(values.shape)


def trans_quant_param_cpu(scale, offset=None, round_mode=1):
    """Torch CPU equivalent for the expert-scale conversion used before AIR tracing."""
    import torch

    if offset is not None or round_mode != 1:
        raise ValueError("Target expert weights require offset=None and round_mode=1")
    if not isinstance(scale, torch.Tensor) or scale.device.type != "cpu" or scale.dtype != torch.float32:
        raise TypeError("Expected a CPU FP32 Torch tensor")
    return torch.from_numpy(convert_qparam(scale.detach().numpy()))
