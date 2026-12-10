"""Ordered top-eight reduction used by the resident T64 MoE epilogue."""
import torch

def validate(expanded, mapping, scales, shared, residual):
    for x, shape, dtype in (
        (expanded, (512, 2048), torch.float16), (mapping, (512,), torch.int32),
        (scales, (64, 8), torch.float16), (shared, (64, 2048), torch.float16),
        (residual, (64, 2048), torch.float16),
    ):
        if tuple(x.shape) != shape or x.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype}, got {tuple(x.shape)} {x.dtype}")

def meta(expanded, mapping, scales, shared, residual):
    validate(expanded, mapping, scales, shared, residual)
    return shared.new_empty(shared.shape)

def eager(expanded, mapping, scales, shared, residual):
    validate(expanded, mapping, scales, shared, residual)
    ids = mapping.reshape(64, 8).long()
    routed = expanded[ids[:, 0]].float() * scales[:, :1].float()
    for expert in range(1, 8):
        routed = routed + expanded[ids[:, expert]].float() * scales[:, expert:expert+1].float()
    return residual + (routed.half() + shared)
