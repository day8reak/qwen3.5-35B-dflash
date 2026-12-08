"""Time-major feature and small-M Cube projections for the KirinX90 Draft."""

import torch
from torch import nn
from torch.nn import functional as F

from .packed_x90 import AbsolutePositionPackedDraft


class FeatureGemmDraft(AbsolutePositionPackedDraft):
    def project_features(self, features):
        fc = self.draft.fc
        projected = F.linear(features.reshape(self.context_rows, fc.in_features), fc.weight)
        return projected.reshape(1, self.context_rows, fc.out_features)

    def abi(self):
        contract = super().abi()
        contract["feature_layout"] = "time_major"
        contract["inputs"][0] = dict(name="target_features", dtype="float16",
                                     shape=[1, self.context_rows, self.draft.fc.in_features])
        return contract


def pack_weight(weight):
    """Make the 16 output-channel lanes for each input element contiguous."""
    n, k = weight.shape
    if weight.dtype != torch.float16 or n < 16 or n % 16 or k % 32 or not (32 <= k <= 2048):
        raise ValueError("CustomMatmul requires FP16, aligned N and a supported K")
    return weight.reshape(n // 16, 16, k).transpose(1, 2).contiguous().reshape(n, k)


@torch.library.custom_op("qwen35_x90::custom_matmul", mutates_args=(), device_types="cpu")
def custom_matmul(x: torch.Tensor, packed_weight: torch.Tensor) -> torch.Tensor:
    n, k = packed_weight.shape
    weight = packed_weight.reshape(n // 16, k, 16).transpose(1, 2).reshape(n, k)
    return F.linear(x, weight)


@custom_matmul.register_fake
def _custom_matmul_meta(x, packed_weight):
    if x.ndim != 2 or packed_weight.ndim != 2:
        raise ValueError("CustomMatmul requires two matrices")
    m, k = x.shape
    n, wk = packed_weight.shape
    if (x.dtype != torch.float16 or packed_weight.dtype != torch.float16
            or not (1 <= m <= 16) or k != wk or not (32 <= k <= 2048)
            or k % 32 or n < 16 or n % 16):
        raise ValueError("Unsupported KirinX90 CustomMatmul operands")
    return x.new_empty((m, n))


class CubeLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        if getattr(linear, "bias", None) is not None:
            raise ValueError("KirinX90 CustomMatmul requires a bias-free projection")
        self.register_buffer("packed_weight", pack_weight(linear.weight.detach()))

    def forward(self, x):
        n, k = self.packed_weight.shape
        if x.shape[-1] != k or not 1 <= x.numel() // k <= 16:
            raise ValueError("Projection input must contain 1 to 16 rows of width K")
        y = custom_matmul(x.reshape(-1, k), self.packed_weight)
        return y.reshape(*x.shape[:-1], n)


class CustomProjectionDraft(FeatureGemmDraft):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for layer in self.draft.layers:
            layer.self_attn.q_proj = CubeLinear(layer.self_attn.q_proj)
            layer.mlp.gate_up_proj = CubeLinear(layer.mlp.gate_up_proj)
        self.head = CubeLinear(self.head)


def register_custom_matmul(torchair, ge_op):
    @torchair.register_fx_node_ge_converter(torch.ops.qwen35_x90.custom_matmul.default)
    def lower(x, packed_weight, meta_outputs=None):
        return ge_op(op_type="CustomMatmul", inputs={"x1": x, "x2": packed_weight},
                     attrs={}, outputs=["y"])
