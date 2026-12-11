"""SwiGLU followed by row-wise quantization for T64 routed expert rows."""
import torch

def meta(gate_up):
    m = gate_up.shape[0] if gate_up.ndim == 2 else -1
    if m not in (512, 1024, 2048) or tuple(gate_up.shape) != (m, 1024) or gate_up.dtype != torch.float16:
        raise ValueError("Prefill routed SwiGLU requires 512/1024/2048 FP16 rows of 512 gate and 512 up channels")
    return (gate_up.new_empty((m, 512), dtype=torch.int8),
            gate_up.new_empty((m,), dtype=torch.float32))

def eager(gate_up):
    meta(gate_up)
    gate, up = gate_up.float().chunk(2, dim=-1)
    # The separate operator rounds the activated value to FP16 before quantization.
    values = ((gate / (1.0 + torch.exp(-gate))) * up).half().float()
    maxima = values.abs().amax(dim=-1)
    scale = maxima * (1.0 / 127.0)
    divisor = torch.where(maxima > 0, maxima, torch.ones_like(maxima))
    codes = (values * (127.0 / divisor).unsqueeze(-1)).round().clamp(-127, 127)
    return codes.to(torch.int8), scale
