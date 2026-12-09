"""Four-tap GDN convolution and the history committed at the last valid input."""
import torch

def meta(projected, history, weight, effective_length):
    for tensor, shape, dtype in ((projected, (1, 64, 8192), torch.float16),
                                 (history, (1, 8192, 4), torch.float16),
                                 (weight, (8192, 1, 4), torch.float16),
                                 (effective_length, (1,), torch.int16)):
        if tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype}, received {tuple(tensor.shape)} {tensor.dtype}")
    return torch.empty_like(projected), torch.empty_like(history)

def eager(projected, history, weight, effective_length):
    meta(projected, history, weight, effective_length)
    joined = torch.cat((history.transpose(1, 2), projected), dim=1)
    kernel = weight[:, 0].float()
    taps = torch.zeros_like(projected, dtype=torch.float32)
    for tap in range(4):
        taps = taps + joined[:, 1+tap:65+tap].float() * kernel[:, tap]
    indices = effective_length.long() + torch.arange(4, device=history.device)
    state = joined.index_select(1, indices).transpose(1, 2).contiguous()
    return taps.half(), state
