"""Expose the packed signed-W4 bytes in the carrier required by GroupedMatmulV555."""
import torch

def compact_gate_up_scales(encoded):
    """Preserve the FP32 value in the low word of each original CPro channel scale."""
    if encoded.dtype != torch.int64 or encoded.ndim != 3:
        raise ValueError("Expected a rank-three INT64 CPro group scale")
    return encoded.contiguous().view(torch.float32)[..., ::2].contiguous()

def bind_packed_bytes(model):
    banks = 0
    for name, module in model.named_modules():
        if not name.endswith('.mlp.experts'):
            continue
        for key in ('w13_weight', 'w2_weight'):
            weight = module.get_parameter(key).detach()
            assert weight.dtype == torch.int32 and weight.ndim == 3 and weight.is_contiguous()
            carrier = weight.view(torch.int8)
            assert carrier.shape == (*weight.shape[:-1], 4 * weight.shape[-1])
            assert carrier.data_ptr() == weight.data_ptr() and carrier.nbytes == weight.nbytes
            module.register_parameter(key, torch.nn.Parameter(carrier, requires_grad=False))
            banks += 1
    assert banks > 0
    print('Bound packed expert byte views', banks, flush=True)

def bind_prefill_gate_up_scales(model):
    """Preserve every original FP32 scale bit after the rest of the model has been cast."""
    for name, module in model.named_modules():
        if name.endswith('.mlp.experts'):
            for key in ('w13_scale', 'w2_scale'):
                original = module.get_parameter(key).detach()
                values = compact_gate_up_scales(original)
                module.register_parameter(key, torch.nn.Parameter(values, requires_grad=False))
