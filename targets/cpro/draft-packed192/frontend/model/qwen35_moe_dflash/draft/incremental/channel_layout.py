"""Contiguous FP16 channel ranges for KirinX90's native StridedSlice lowering."""
import torch


def rotary_partner(heads):
    return torch.cat((heads[..., 64:128], heads[..., 0:64]), dim=-1)


def key_and_value_channels(kv):
    return kv[..., 0:1024], kv[..., 1024:2048]
