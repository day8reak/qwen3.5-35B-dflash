"""T64 prefill fusion schemas, meta rules, and CPU eager references."""
import torch


def _rms_norm_quant_eager_core(x, delta):
    values = x.float()
    inv_rms = torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    normalized = (values * inv_rms * (1.0 + delta.float())).half()
    nf = normalized.float()
    maxima = nf.abs().amax(-1)
    scales = (maxima.double() / 127.0).float()
    divisor = torch.where(scales > 0, scales, torch.ones_like(scales))
    codes = (nf / divisor.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return normalized, codes, scales


def rms_quant_meta(x, delta):
    if x.shape != (64, 2048) or delta.shape != (2048,) or x.dtype != torch.float16 or delta.dtype != torch.float16:
        raise ValueError("Expected T64 FP16 hidden rows (64, 2048) and FP16 offset (2048,)")
    return x.new_empty((64, 2048), dtype=torch.int8), x.new_empty((64,), dtype=torch.float32)


def rms_quant_eager(x, delta):
    rms_quant_meta(x, delta)
    _, codes, scales = _rms_norm_quant_eager_core(x, delta)
    return codes, scales


def rms_quant_gate_meta(x, delta, gate_weight):
    rms_quant_meta(x, delta)
    if gate_weight.shape != (2048,) or gate_weight.dtype != torch.float16:
        raise ValueError("Expected FP16 shared_expert_gate weight (2048,)")
    return (
        x.new_empty((64, 2048), dtype=torch.int8),
        x.new_empty((64,), dtype=torch.float32),
        x.new_empty((64,), dtype=torch.float16),
    )


def rms_quant_gate_eager(x, delta, gate_weight):
    rms_quant_gate_meta(x, delta, gate_weight)
    normalized, codes, scales = _rms_norm_quant_eager_core(x, delta)
    dot = (normalized.float() @ gate_weight.float()).half()
    shared_gate = torch.sigmoid(dot.float()).half()
    return codes, scales, shared_gate


def _moe_proj_geometry(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale):
    if codes.shape != (64, 2048) or codes.dtype != torch.int8:
        raise ValueError("Expected 64 W4A8 activation rows of width 2048")
    if token_scale.shape not in ((64,), (64, 1)) or token_scale.dtype != torch.float32:
        raise ValueError("Expected one FP32 scale for each activation")
    projections = ((gate_weight, gate_scale, 512), (up_weight, up_scale, 512), (router_weight, router_scale, 256))
    for weight, scale, width in projections:
        if weight.shape != (2048, width // 8) or weight.dtype != torch.int32:
            raise ValueError("Packed INT4 weight has unexpected shape or dtype")
        if scale.shape != (8, width) or scale.dtype != torch.float16:
            raise ValueError("Expected eight FP16 K256 weight-scale groups")
    return projections


def moe_proj_meta(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale):
    _moe_proj_geometry(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale)
    return (
        codes.new_empty((64, 512), dtype=torch.int8),
        codes.new_empty((64,), dtype=torch.float32),
        codes.new_empty((64, 256), dtype=torch.float16),
    )


def moe_proj_eager(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale):
    projections = _moe_proj_geometry(
        codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale
    )
    results = []
    for weight, scale, width in projections:
        physical = weight.view(torch.uint8).reshape(32, width, 32)
        for group in range(8):
            packed = physical[group * 4 : (group + 1) * 4].transpose(0, 1).reshape(width, 128)
            low = (packed << 4).view(torch.int8) >> 4
            high = packed.view(torch.int8) >> 4
            values = torch.stack((low, high), dim=-1).reshape(width, 256)
            x = codes[:, group * 256 : (group + 1) * 256].contiguous()
            partial = torch._int_mm(x, values.T.contiguous()).float() * scale[group].float()
            total = total + partial if group else partial
        results.append((total * token_scale.reshape(64, 1)).half())
    gate, up, router = results
    act = (torch.nn.functional.silu(gate.float()).half() * up).float()
    maxima = act.abs().amax(-1)
    scales = (maxima.double() / 127.0).float()
    divisor = torch.where(scales > 0, scales, torch.ones_like(scales))
    shared_codes = (act / divisor.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return shared_codes, scales, router


def expert_sum_gated_residual_meta(expanded, mapping, scales, shared, shared_gate, residual):
    if (
        expanded.shape != (512, 2048)
        or mapping.shape != (512,)
        or scales.shape != (64, 8)
        or shared.shape != (64, 2048)
        or shared_gate.shape not in ((64,), (64, 1))
        or residual.shape != (64, 2048)
    ):
        raise ValueError("Unexpected shapes for X90ExpertSumGatedResidual")
    return torch.empty_like(shared)


def expert_sum_gated_residual_eager(expanded, mapping, scales, shared, shared_gate, residual):
    expert_sum_gated_residual_meta(expanded, mapping, scales, shared, shared_gate, residual)
    gathered = expanded.index_select(0, mapping.long()).reshape(64, 8, 2048).float()
    routed = (gathered * scales.float().unsqueeze(-1)).sum(dim=1).half()
    gated_shared = shared * shared_gate.reshape(64, 1).half()
    return residual + (routed + gated_shared)


def register(operator, lib):
    operator("prefill_rms_quant", "X90RmsNormQuant", "x delta", "codes scales", rms_quant_meta)
    lib.impl("prefill_rms_quant", rms_quant_eager, "CPU")
    operator(
        "prefill_rms_quant_gate",
        "X90RmsNormQuantGate",
        "x delta gate_weight",
        "codes scales shared_gate",
        rms_quant_gate_meta,
    )
    lib.impl("prefill_rms_quant_gate", rms_quant_gate_eager, "CPU")
    operator(
        "prefill_moe_input_projections",
        "X90MoeInputProjections",
        "x token_scale gate_weight gate_scale up_weight up_scale router_weight router_scale",
        "shared_codes shared_scales router",
        moe_proj_meta,
    )
    lib.impl("prefill_moe_input_projections", moe_proj_eager, "CPU")
    operator(
        "expert_sum_gated_residual",
        "X90ExpertSumGatedResidual",
        "expanded mapping scales shared shared_gate residual",
        "y",
        expert_sum_gated_residual_meta,
    )
    lib.impl("expert_sum_gated_residual", expert_sum_gated_residual_eager, "CPU")
