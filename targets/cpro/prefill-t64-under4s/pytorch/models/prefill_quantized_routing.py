"""Route prepared W4A8 inputs in stable expert order. The inverse map is used for the MoE sum."""
import torch

def meta(codes, scales, expert_ids):
    for tensor, shape, dtype in ((codes, (64,2048), torch.int8), (scales, (64,), torch.float32),
                                  (expert_ids, (64,8), torch.int32)):
        if tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}")
    return (codes.new_empty((512,2048)), expert_ids.new_empty(512), expert_ids.new_empty(256),
            scales.new_empty(512))

def eager(codes, scales, expert_ids):
    meta(codes, scales, expert_ids)
    ids = expert_ids.flatten().long()
    if ids.min().item() < 0 or ids.max().item() >= 256:
        raise ValueError("CPro router produced an expert ID outside [0, 256)")
    ordered = torch.argsort(ids, stable=True)
    tokens = ordered // 8
    inverse = torch.empty_like(ordered, dtype=torch.int32)
    inverse[ordered] = torch.arange(512, dtype=torch.int32, device=ids.device)
    counts = torch.bincount(ids, minlength=256).int()
    return codes.index_select(0,tokens), inverse, counts, scales.index_select(0,tokens)
