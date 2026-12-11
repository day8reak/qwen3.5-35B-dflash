"""Route prepared W4A8 inputs in stable expert order. The inverse map is used for the MoE sum."""
import torch

def meta(codes, scales, expert_ids):
    t = codes.shape[0] if codes.ndim == 2 else -1
    if t not in (64, 128, 256):
        raise ValueError(f"Expected T in (64, 128, 256), got {tuple(codes.shape)}")
    for tensor, shape, dtype in ((codes, (t, 2048), torch.int8), (scales, (t,), torch.float32),
                                  (expert_ids, (t, 8), torch.int32)):
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype}, got {tuple(tensor.shape)} {tensor.dtype}")
    exp = t * 8
    return (codes.new_empty((exp, 2048)), expert_ids.new_empty(exp), expert_ids.new_empty(256),
            scales.new_empty(exp))

def eager(codes, scales, expert_ids):
    meta(codes, scales, expert_ids)
    exp = codes.shape[0] * 8
    ids = expert_ids.flatten().long()
    if ids.min().item() < 0 or ids.max().item() >= 256:
        raise ValueError("CPro router produced an expert ID outside [0, 256)")
    ordered = torch.argsort(ids, stable=True)
    tokens = ordered // 8
    inverse = torch.empty_like(ordered, dtype=torch.int32)
    inverse[ordered] = torch.arange(exp, dtype=torch.int32, device=ids.device)
    counts = torch.bincount(ids, minlength=256).int()
    return codes.index_select(0,tokens), inverse, counts, scales.index_select(0,tokens)
