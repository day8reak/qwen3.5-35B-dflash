"""W4 projection operators for the CPro Target."""
import torch
from torch import nn
from .target_ops import ops


class QLinear(nn.Module):
    def __init__(self, W_q, scale, idx):
        super().__init__()
        self.register_buffer('W_q', W_q)
        self.register_buffer('scale', scale.to(torch.float16))

    def project(self, codes, token_scale, shape):
        rows, k = codes.shape
        n = self.scale.shape[-1]
        if n == 248320:
            kernel = ops.lm_head
        elif rows in (64, 128, 256):
            wide = (k, n) in ((2048, 8192), (2048, 4096), (4096, 2048))
            kernel = ops.prefill_linear if wide else ops.prefill_small_linear
        elif rows == 1:
            wide = k == 2048 and n in (8192, 4096, 256)
            kernel = ops.decode_linear if wide else ops.decode_extra_linear
        else:
            raise ValueError(f"Unsupported CPro projection shape {(rows, k, n)}")
        y = kernel(codes, self.W_q, self.scale.half(), token_scale)
        return y.reshape(*shape[:-1], n)

    def forward(self, x):
        inputs = ops.dynamic_quant(x.reshape(-1, x.shape[-1]).half())
        return self.project(*inputs, x.shape)


def prepare_prefill_projections(x, *layers):
    """Share one set of token scales among quantized projections of the same T1/T64/T128/T256 rows."""
    rows = x.numel() // x.shape[-1]
    if rows in (1, 64, 128, 256) and all(isinstance(layer, QLinear) for layer in layers):
        return ops.dynamic_quant(x.reshape(rows, x.shape[-1]).half())
    return None


def apply_projection(layer, x, prepared):
    if prepared is None:
        return layer(x)
    return layer.project(*prepared, x.shape)
