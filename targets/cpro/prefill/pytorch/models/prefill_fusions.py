"""Multi-width (T64/T128/T256) prefill fusion schemas, meta rules, and CPU eager references."""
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
    t = x.shape[0] if x.ndim == 2 else -1
    if t not in (64, 128, 256) or x.shape != (t, 2048) or delta.shape != (2048,) or x.dtype != torch.float16 or delta.dtype != torch.float16:
        raise ValueError("Expected Prefill FP16 hidden rows (T, 2048) and FP16 offset (2048,)")
    return x.new_empty((t, 2048), dtype=torch.int8), x.new_empty((t,), dtype=torch.float32)


def rms_quant_eager(x, delta):
    rms_quant_meta(x, delta)
    _, codes, scales = _rms_norm_quant_eager_core(x, delta)
    return codes, scales


def add_rms_quant_gate_meta(residual, attn_out, delta, gate_weight):
    rms_quant_meta(residual, delta)
    t = residual.shape[0]
    if attn_out.shape != (t, 2048) or attn_out.dtype != torch.float16:
        raise ValueError("Expected FP16 attn_out matching residual (T, 2048)")
    if gate_weight.shape != (2048,) or gate_weight.dtype != torch.float16:
        raise ValueError("Expected FP16 shared_expert_gate weight (2048,)")
    return (
        residual.new_empty((t, 2048), dtype=torch.float16),
        residual.new_empty((t, 2048), dtype=torch.int8),
        residual.new_empty((t,), dtype=torch.float32),
        residual.new_empty((t,), dtype=torch.float16),
    )


def add_rms_quant_gate_eager(residual, attn_out, delta, gate_weight):
    add_rms_quant_gate_meta(residual, attn_out, delta, gate_weight)
    hidden = (residual.float() + attn_out.float()).half()
    normalized, codes, scales = _rms_norm_quant_eager_core(hidden, delta)
    dot = (normalized.float() @ gate_weight.float()).half()
    shared_gate = torch.sigmoid(dot.float()).half()
    return hidden, codes, scales, shared_gate


def gdn_gate_quant_meta(core, gamma, gate):
    t = core.shape[0] if core.ndim == 3 else -1
    if (
        t not in (64, 128, 256)
        or core.shape != (t, 32, 128)
        or gate.shape != (t, 32, 128)
        or gamma.shape != (128,)
        or any(x.dtype != torch.float16 for x in (core, gamma, gate))
    ):
        raise ValueError("Expected Prefill GDN gate quant inputs FP16 (T, 32, 128) and gamma (128,)")
    return core.new_empty((t, 4096), dtype=torch.int8), core.new_empty((t,), dtype=torch.float32)


def gdn_gate_quant_eager(core, gamma, gate):
    gdn_gate_quant_meta(core, gamma, gate)
    t = core.shape[0]
    v = core.float()
    inv_rms = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + 1e-6)
    y = (v * inv_rms * gamma.float() * torch.nn.functional.silu(gate.float())).half().reshape(t, 4096)
    yf = y.float()
    maxima = yf.abs().amax(-1)
    scales = (maxima.double() / 127.0).float()
    divisor = torch.where(scales > 0, scales, torch.ones_like(scales))
    codes = (yf / divisor.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return codes, scales


def _moe_proj_geometry(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale):
    t = codes.shape[0] if codes.ndim == 2 else -1
    if t not in (64, 128, 256) or codes.shape != (t, 2048) or codes.dtype != torch.int8:
        raise ValueError("Expected 64/128/256 W4A8 activation rows of width 2048")
    if token_scale.shape not in ((t,), (t, 1)) or token_scale.dtype != torch.float32:
        raise ValueError("Expected one FP32 scale for each activation")
    projections = ((gate_weight, gate_scale, 512), (up_weight, up_scale, 512), (router_weight, router_scale, 256))
    for weight, scale, width in projections:
        if weight.shape != (2048, width // 8) or weight.dtype != torch.int32:
            raise ValueError("Packed INT4 weight has unexpected shape or dtype")
        if scale.shape != (8, width) or scale.dtype != torch.float16:
            raise ValueError("Expected eight FP16 K256 weight-scale groups")
    return t, projections


def moe_proj_meta(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale):
    t, _ = _moe_proj_geometry(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale)
    return (
        codes.new_empty((t, 512), dtype=torch.int8),
        codes.new_empty((t,), dtype=torch.float32),
        codes.new_empty((t, 256), dtype=torch.float16),
    )


def moe_proj_eager(codes, token_scale, gate_weight, gate_scale, up_weight, up_scale, router_weight, router_scale):
    t, projections = _moe_proj_geometry(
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
        results.append((total * token_scale.reshape(t, 1)).half())
    gate, up, router = results
    act = (torch.nn.functional.silu(gate.float()).half() * up).float()
    maxima = act.abs().amax(-1)
    scales = (maxima.double() / 127.0).float()
    divisor = torch.where(scales > 0, scales, torch.ones_like(scales))
    shared_codes = (act / divisor.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return shared_codes, scales, router


def expert_sum_gated_residual_meta(expanded, mapping, scales, shared, shared_gate, residual):
    t = shared.shape[0] if shared.ndim == 2 else -1
    if (
        t not in (64, 128, 256)
        or expanded.shape != (8 * t, 2048)
        or mapping.shape != (8 * t,)
        or scales.shape != (t, 8)
        or shared.shape != (t, 2048)
        or shared_gate.shape not in ((t,), (t, 1))
        or residual.shape != (t, 2048)
    ):
        raise ValueError("Unexpected shapes for X90ExpertSumGatedResidual")
    return torch.empty_like(shared)


def expert_sum_gated_residual_eager(expanded, mapping, scales, shared, shared_gate, residual):
    expert_sum_gated_residual_meta(expanded, mapping, scales, shared, shared_gate, residual)
    t = shared.shape[0]
    gathered = expanded.index_select(0, mapping.long()).reshape(t, 8, 2048).float()
    routed = (gathered * scales.float().unsqueeze(-1)).sum(dim=1).half()
    gated_shared = shared * shared_gate.reshape(t, 1).half()
    return residual + (routed + gated_shared)


def expert_sum_gated_residual_rms_quant_meta(
    expanded, mapping, scales, shared, shared_gate, residual, next_delta
):
    expert_sum_gated_residual_meta(expanded, mapping, scales, shared, shared_gate, residual)
    if next_delta.shape != (2048,) or next_delta.dtype != torch.float16:
        raise ValueError("Expected FP16 next_delta offset (2048,) for X90ExpertSumGatedResidualRmsQuant")
    t = shared.shape[0]
    return (
        torch.empty_like(shared),
        shared.new_empty((t, 2048), dtype=torch.int8),
        shared.new_empty((t,), dtype=torch.float32),
    )


def expert_sum_gated_residual_rms_quant_eager(
    expanded, mapping, scales, shared, shared_gate, residual, next_delta
):
    expert_sum_gated_residual_rms_quant_meta(
        expanded, mapping, scales, shared, shared_gate, residual, next_delta
    )
    hidden = expert_sum_gated_residual_eager(expanded, mapping, scales, shared, shared_gate, residual)
    _, next_codes, next_scales = _rms_norm_quant_eager_core(hidden, next_delta)
    return hidden, next_codes, next_scales


def register(operator, lib):
    operator("prefill_rms_quant", "X90RmsNormQuant", "x delta", "codes scales", rms_quant_meta)
    lib.impl("prefill_rms_quant", rms_quant_eager, "CPU")
    operator(
        "prefill_add_rms_quant_gate",
        "X90AddRmsNormQuantGate",
        "residual attn_out delta gate_weight",
        "hidden_out codes scales shared_gate",
        add_rms_quant_gate_meta,
    )
    lib.impl("prefill_add_rms_quant_gate", add_rms_quant_gate_eager, "CPU")
    operator(
        "prefill_gdn_gate_quant",
        "X90GdnGateQuant",
        "core gamma gate",
        "codes scales",
        gdn_gate_quant_meta,
    )
    lib.impl("prefill_gdn_gate_quant", gdn_gate_quant_eager, "CPU")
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
    operator(
        "expert_sum_gated_residual_rms_quant",
        "X90ExpertSumGatedResidualRmsQuant",
        "expanded mapping scales shared shared_gate residual next_delta",
        "y next_codes next_scales",
        expert_sum_gated_residual_rms_quant_meta,
    )
    lib.impl("expert_sum_gated_residual_rms_quant", expert_sum_gated_residual_rms_quant_eager, "CPU")
