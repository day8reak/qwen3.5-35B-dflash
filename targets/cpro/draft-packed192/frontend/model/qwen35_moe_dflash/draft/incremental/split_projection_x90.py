"""K-blocked FP16 projections for the six-layer CPro Draft."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mobile_window import HeadProductDraft


def check_operands(x, weight):
    if (x.ndim != 2 or weight.ndim != 2 or x.dtype != torch.float16 or weight.dtype != torch.float16
            or x.shape[0] != 16 or weight.shape[0] != 2048 or x.shape[1] != weight.shape[1]
            or x.shape[1] not in (4096, 6144, 16384)):
        raise ValueError('DraftSplitGemm requires [16,K] and [2048,K] FP16 for K=4096,6144,16384')


@torch.library.custom_op('private_draft::draft_split_gemm', mutates_args=(), device_types='cpu')
def draft_split_gemm(x: Tensor, packed_weight: Tensor) -> Tensor:
    check_operands(x, packed_weight)
    n, k = packed_weight.shape
    weight = packed_weight.reshape(n // 16, k, 16).transpose(1, 2).reshape(n, k)
    return F.linear(x, weight)


@draft_split_gemm.register_fake
def _meta(x, packed_weight):
    check_operands(x, packed_weight)
    return x.new_empty((16, 2048))


def register_split_gemm(torchair, ge_op):
    @torchair.register_fx_node_ge_converter(torch.ops.private_draft.draft_split_gemm.default)
    def lower(x, packed_weight, meta_outputs=None):
        return ge_op(op_type='DraftSplitGemm', inputs={'x1': x, 'x2': packed_weight}, attrs={}, outputs=['y'])


class SplitLinear(nn.Module):
    def __init__(self, linear):
        super().__init__()
        weight = linear.weight.detach()
        n, k = weight.shape
        if (getattr(linear, "bias", None) is not None or n != 2048 or k not in (4096,6144,16384)
                or weight.dtype != torch.float16):
            raise ValueError('Unsupported checkpoint projection for DraftSplitGemm')
        self.in_features = k
        self.out_features = n
        self.register_buffer('packed_weight', weight.reshape(n // 16,16,k).transpose(1,2).contiguous().reshape(n,k))

    def forward(self, x):
        if x.shape[-1] != self.in_features or x.numel() != 16 * self.in_features:
            raise ValueError('DraftSplitGemm requires 16 projection rows')
        out = draft_split_gemm(x.reshape(16,self.in_features), self.packed_weight)
        return out.reshape(*x.shape[:-1], self.out_features)


class SplitHeadProductDraft(HeadProductDraft):
    def replace_projections(self, roles):
        if not set(roles) <= {'down','out','feature'}:
            raise ValueError(roles)
        for layer in self.draft.layers:
            if 'down' in roles:
                layer.mlp.down_proj = SplitLinear(layer.mlp.down_proj)
            if 'out' in roles:
                layer.self_attn.o_proj = SplitLinear(layer.self_attn.o_proj)
        if 'feature' in roles:
            self.draft.fc = SplitLinear(self.draft.fc)

    def project_features(self, features):
        layer = self.draft.fc
        return layer(features.reshape(self.context_rows,layer.in_features)).reshape(1,self.context_rows,layer.out_features)
