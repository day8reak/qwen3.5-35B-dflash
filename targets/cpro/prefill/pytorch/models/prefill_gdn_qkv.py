"""Produce the activated Q, K, V and the last four valid convolution input rows."""
import torch
from . import prefill_conv_state

def meta(projected, history, weight, effective_length):
    prefill_conv_state.meta(projected, history, weight, effective_length)
    t = projected.shape[1]
    return (projected.new_empty((1, t, 2048)), projected.new_empty((1, t, 2048)),
            projected.new_empty((1, t, 4096)), torch.empty_like(history))

def eager(projected, history, weight, effective_length):
    conv, state = prefill_conv_state.eager(projected, history, weight, effective_length)
    # Match the FP16 tensor separating the original convolution and FP32 SiLU.
    x = conv.float()
    activated = (x / (1.0 + torch.exp(-x))).half()
    q, k, v = activated.split((2048,2048,4096),dim=-1)
    return q.contiguous(), k.contiguous(), v.contiguous(), state
