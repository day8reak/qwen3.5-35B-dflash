"""KirinX90 T64 partial rotary embedding on untransposed FP16 attention rows."""
import torch


def _meta(x, cos, sin):
    if (len(x.shape) != 4 or x.shape[0] != 1 or x.shape[1] not in (1, 64, 128, 256)
            or x.shape[2] not in (2, 16) or x.shape[3] != 256
            or tuple(cos.shape) != (1, x.shape[1], 64) or sin.shape != cos.shape
            or any(t.dtype != torch.float16 for t in (x, cos, sin))):
        raise ValueError('Partial RoPE requires FP16 [1,T,2|16,256] (T in 1/64/128/256) and two [1,T,64] tables')
    return x.new_empty(x.shape)


def _eager(x, cos, sin):
    _meta(x, cos, sin)
    prefix = x[..., :64].float()
    swapped = torch.cat((-prefix[..., 32:], prefix[..., :32]), dim=-1)
    direct = prefix * cos.float().unsqueeze(2)
    rotated = swapped * sin.float().unsqueeze(2)
    return torch.cat(((direct + rotated).to(x.dtype), x[..., 64:].float().to(x.dtype)), dim=-1)


def register(lib, operator):
    operator('partial_rope_t64', 'X90PrefillPartialRope', 'x cos sin', 'y', _meta)
    lib.impl('partial_rope_t64', _eager, 'CPU')


def prefill_partial_rope(query, key, cos, sin):
    op = torch.ops.cpro.partial_rope_t64
    return op(query, cos, sin), op(key, cos, sin)
