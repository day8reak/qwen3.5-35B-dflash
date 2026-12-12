"""PyTorch schemas and shape rules for the KirinX90 Target kernels used by the model."""
import torch

lib = torch.library.Library("cpro", "FRAGMENT")
ops = torch.ops.cpro
from . import last_dim_slice
last_dim_slice.register(lib)
_converters = []


def operator(name, kernel, ports, outputs, meta, attrs=None):
    args = ", ".join("Tensor " + port for port in ports.split())
    result = "Tensor" if len(outputs.split()) == 1 else "(" + ", ".join("Tensor" for _ in outputs.split()) + ")"
    lib.define(f"{name}({args}) -> {result}")
    lib.impl(name, meta, "Meta")
    _converters.append((name, kernel, ports.split(), outputs.split(), attrs or {}))


def register_converters():
    from .paged_gqa import register_converters as register_paged_gqa
    register_paged_gqa()
    last_dim_slice.register_converter()
    from torchair import ge, register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op

    def register(name, kernel, ports, outputs, attributes):
        @register_fx_node_ge_converter(getattr(ops, name).default)
        def convert(*args, meta_outputs=None):
            attrs = {key: ge.attr.Int(value) for key, value in attributes.items()}
            return ge_op(op_type=kernel, inputs=dict(zip(ports, args, strict=True)), outputs=outputs, attrs=attrs)

    @register_fx_node_ge_converter(ops.concat.default)
    def concat(left, right, axis, meta_outputs=None):
        return ge_op(op_type="X90ConcatPair", inputs={"left": left, "right": right},
                     attrs={"axis": ge.attr.Int(axis)}, outputs=["y"])

    for entry in _converters:
        register(*entry)


lib.define("concat(Tensor left, Tensor right, int axis) -> Tensor")
lib.impl("concat", lambda left, right, axis: torch.cat((left, right), dim=axis), "CompositeExplicitAutograd")
lib.impl("concat", lambda left, right, axis: torch.cat((left, right), dim=axis), "Meta")


def half_shape(x, *unused):
    return torch.empty_like(x, dtype=torch.float16)


def linear(x, w, scale, token_scale):
    return x.new_empty((x.shape[0], scale.shape[-1]), dtype=torch.float16)


def expert_linear(x, w, scale, groups, token_scale):
    if scale.dtype != torch.float32:
        raise ValueError("Routed expert projections require FP32 group scales")
    return linear(x, w, scale, token_scale)


def recurrent(q, k, v, gate, beta, state, length, *params):
    return torch.empty_like(v), torch.empty_like(state)


operator("dynamic_quant", "DynamicQuant", "x", "y scale",
         lambda x: (torch.empty_like(x, dtype=torch.int8), x.new_empty(x.shape[:-1], dtype=torch.float32)))
for name, kernel in (("prefill_linear", "X90QLinearFp32Token"), ("prefill_small_linear", "X90QLinearSmallFp32Token"),
                     ("decode_linear", "X90DecodeQLinear"), ("decode_extra_linear", "X90DecodeQLinearExtra"),
                     ("lm_head", "X90ExactLmHead")):
    operator(name, kernel, "x1 x2 scale pertoken_scale", "y", linear)
for name, kernel in (("prefill_experts", "X90RoutedGmmFp32"), ("decode_experts", "X90DecodeRoutedGmmFp32")):
    operator(name, kernel, "x weight scale group_list per_token_scale", "y", expert_linear)
operator("expert_swiglu", "TargetExpertSwiglu", "gate_up", "y",
         lambda x: x.new_empty((*x.shape[:-1], x.shape[-1] // 2)))
operator("offset_rms", "X90OffsetRmsnorm", "x gamma", "z", half_shape)
operator("sigmoid", "X90Sigmoid", "x", "y", half_shape)
operator("shared_dot", "X90SharedGateDot", "x w", "y", lambda x, w: x.new_empty((x.shape[0], 1)))
operator("route_top8", "X90MainRouter", "x", "y ids", lambda x: (
    x.new_empty((x.shape[0], 8)), x.new_empty((x.shape[0], 8), dtype=torch.int32)))
operator("weighted_sum", "X90WeightedExpertSum", "expanded mapping scales", "y",
         lambda x, mapping, scales: x.new_empty((scales.shape[0], x.shape[-1])))
from . import prefill_expert_activation
from . import prefill_expert_up_quant
operator("prefill_expert_up_quant", "X90ExpertUpQuant", "x weight scale group_list per_token_scale",
         "codes output_scale", prefill_expert_up_quant.meta)
lib.impl("prefill_expert_up_quant", prefill_expert_up_quant.eager, "CPU")
operator("prefill_swiglu_quant", "X90SwigluQuant", "gate_up", "s8 scale", prefill_expert_activation.meta)
lib.impl("prefill_swiglu_quant", prefill_expert_activation.eager, "CPU")

from . import expert_residual
operator("expert_sum_residual", "X90ExpertSumResidual", "expanded mapping scales shared residual", "y", expert_residual.meta)
lib.impl("expert_sum_residual", expert_residual.eager, "CPU")
operator("paged_update", "X90PagedCacheUpdate", "x updates targetBlock offsetInBlock", "cache_after", half_shape)
from . import prefill_quantized_routing
operator("route_quantized_rows", "X90RouteQuantizedRows", "codes scales expert_ids",
         "expanded mapping counts expanded_scales", prefill_quantized_routing.meta)
lib.impl("route_quantized_rows", prefill_quantized_routing.eager, "CPU")

from . import prefill_gdn_qkv
operator("prefill_gdn_qkv", "X90PrefillGdnQkv", "projected history filter effective_length",
         "query key value state", prefill_gdn_qkv.meta)
lib.impl("prefill_gdn_qkv", prefill_gdn_qkv.eager, "CPU")

from . import prefill_conv_state
operator("prefill_conv_state", "X90PrefillConvState", "projected history filter effective_length",
         "conv state", prefill_conv_state.meta)
lib.impl("prefill_conv_state", prefill_conv_state.eager, "CPU")

operator("depthwise_conv4", "TargetGdnConv4", "x filter", "y",
         lambda x, weight: x.new_empty((*x.shape[:-1], x.shape[-1] - 3)))
operator("gdn_decay", "X90GdrDecayFp32", "a dt_bias negative_exp_A", "g", lambda a, bias, factor: a.float())
def prefill_gdn_gates(a, b, dt_bias, negative_exp_A):
    decay = torch.nn.functional.softplus(a.float() + dt_bias.float()) * negative_exp_A
    return decay, torch.sigmoid(b.float()).to(b.dtype)


operator("prefill_gdn_gates", "TargetGdnPrefillGates", "a b dt_bias negative_exp_A", "g beta",
         lambda a, b, bias, factor: (a.new_empty(a.shape, dtype=torch.float32), torch.empty_like(b)))
lib.impl("prefill_gdn_gates", prefill_gdn_gates, "CompositeExplicitAutograd")


operator("gdn_gate", "TargetGdnGate", "core gamma gate", "y", half_shape)
def gated_rms_reference(core, gamma, gate):
    values = core.float()
    inv_rms = torch.rsqrt(torch.mean(values.square(), dim=-1, keepdim=True) + 1e-6)
    return (values * inv_rms * gamma.float() * torch.nn.functional.silu(gate.float())).to(core.dtype)

lib.impl("gdn_gate", gated_rms_reference, "CPU")
operator("gdn_gate_table", "TargetGdnGateTable", "core gamma gate silu_table", "y", half_shape)
for name, kernel, rows, ports in (
    ("prefill_gdr", "X90FloatGateGdr", 64, "query key value g beta initial_state effective_length"),
    ("decode_gdr", "X90StepGatesGdr", 1, "query key value a b initial_state effective_length bias factor"),
):
    operator(name, kernel, ports, "core_attn last_recurrent_state", recurrent,
             {"chunk_size": rows, "output_final_state": 1, "use_qk_l2norm_in_kernel": 1})

from . import prefill_partial_rope as _partial_rope_t64
_partial_rope_t64.register(lib, operator)

from . import prefill_fusions as _prefill_fusions
_prefill_fusions.register(operator, lib)
