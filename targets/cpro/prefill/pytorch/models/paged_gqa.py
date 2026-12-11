"""Context-agnostic fused paged FlashAttention (T64/T128/T256, up to 128K) for Target Prefill."""
import torch

lib = torch.library.Library("cpro", "FRAGMENT")
lib.define(
    "flash_gqa_prefill(Tensor query, Tensor key, Tensor value, Tensor pages, "
    "Tensor length, Tensor effective_length) -> (Tensor, Tensor)"
)
lib.define("gqa_merge_gate_quant(Tensor first, Tensor second, Tensor gate) -> (Tensor, Tensor)")
ops = torch.ops.cpro


def flash_gqa_prefill_meta(query, key, value, pages, length, effective_length):
    t = query.shape[1] if query.ndim == 4 else -1
    max_pages = key.shape[0] if key.ndim == 4 else -1
    if (
        t not in (64, 128, 256)
        or tuple(query.shape) != (1, t, 16, 256)
        or max_pages <= 0
        or max_pages > 4096
        or tuple(key.shape) != (max_pages, 32, 32, 16)
        or tuple(value.shape) != (max_pages, 32, 32, 16)
        or tuple(pages.shape) != (1, max_pages)
        or tuple(length.shape) != (1,)
        or tuple(effective_length.shape) != (1,)
        or query.dtype != torch.float16
        or key.dtype != torch.float16
        or value.dtype != torch.float16
        or pages.dtype != torch.int32
        or length.dtype != torch.int64
        or effective_length.dtype != torch.int16
    ):
        raise ValueError(
            "X90FlashGqaPrefill expects query[1,T,16,256] fp16, key/value[P,32,32,16] fp16 (1<=P<=4096), "
            "pages[1,P] int32, length[1] int64, effective_length[1] int16"
        )
    return query.new_empty((8 * t, 256)), query.new_empty((8 * t, 256))


def flash_gqa_prefill_eager(query, key, value, pages, length, effective_length):
    flash_gqa_prefill_meta(query, key, value, pages, length, effective_length)
    t = query.shape[1]
    max_pages = key.shape[0]
    end_pos = max(0, min(int(length.item()), max_pages * 32))
    valid_len = max(0, min(int(effective_length.item()), t))
    start_pos = max(0, end_pos - valid_len)
    pages_flat = pages.reshape(-1)
    outputs = []
    for kv_head in (0, 1):
        out_h = torch.zeros((8, t, 256), dtype=torch.float32, device=query.device)
        if valid_len > 0 and end_pos > 0:
            kv_pos = torch.arange(end_pos, device=query.device)
            phys_p = pages_flat[kv_pos // 32].long()
            off_p = kv_pos % 32
            k_blocks = key.reshape(max_pages, 2, 16, 32, 16)[:, kv_head].transpose(1, 2)
            v_blocks = value.reshape(max_pages, 2, 16, 32, 16)[:, kv_head].transpose(1, 2)
            k_lin = k_blocks[phys_p, off_p].reshape(end_pos, 256).float()
            v_lin = v_blocks[phys_p, off_p].reshape(end_pos, 256).float()
            q_h = (query[0, :valid_len, kv_head * 8:(kv_head + 1) * 8, :].transpose(0, 1) * 0.0625).half().float()
            scores = torch.matmul(q_h, k_lin.T)
            q_abs = start_pos + torch.arange(valid_len, device=query.device).unsqueeze(1)
            k_abs = torch.arange(end_pos, device=query.device).unsqueeze(0)
            scores = scores.masked_fill((k_abs > q_abs).unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1).half().float()
            out_h[:, :valid_len, :] = torch.matmul(probs, v_lin)
        outputs.append(out_h.reshape(8 * t, 256).half())
    return outputs[0], outputs[1]


def merge(first, second):
    t = first.shape[0] // 8
    return torch.stack((first, second)).reshape(16, t, 256).transpose(0, 1).reshape(1, t, 4096)


def merge_gate_quant_meta(first, second, gate):
    t = gate.shape[1] if gate.ndim == 3 else -1
    if (
        t not in (64, 128, 256)
        or tuple(first.shape) != (8 * t, 256)
        or tuple(second.shape) != (8 * t, 256)
        or tuple(gate.shape) != (1, t, 4096)
        or any(x.dtype != torch.float16 for x in (first, second, gate))
    ):
        raise ValueError("Expected FP16 GQA merge gate quant inputs [8*T,256], [8*T,256], [1,T,4096]")
    return first.new_empty((t, 4096), dtype=torch.int8), first.new_empty((t,), dtype=torch.float32)


def merge_gate_quant_eager(first, second, gate):
    merge_gate_quant_meta(first, second, gate)
    t = gate.shape[1]
    merged = merge(first, second)
    sig = torch.sigmoid(gate.float()).half()
    y = (merged * sig).reshape(t, 4096).float()
    maxima = y.abs().amax(-1)
    scales = (maxima.double() / 127.0).float()
    divisor = torch.where(scales > 0, scales, torch.ones_like(scales))
    codes = (y / divisor.unsqueeze(1)).round().clamp(-127, 127).to(torch.int8)
    return codes, scales


for name, eager, meta in (
    ("flash_gqa_prefill", flash_gqa_prefill_eager, flash_gqa_prefill_meta),
    ("gqa_merge_gate_quant", merge_gate_quant_eager, merge_gate_quant_meta),
):
    lib.impl(name, eager, "CompositeExplicitAutograd")
    lib.impl(name, meta, "Meta")


def prefill_paged_gqa(query, key, value, pages, length, effective_length):
    first, second = ops.flash_gqa_prefill(query, key, value, pages, length, effective_length)
    return merge(first, second)


def prefill_paged_gqa_gate_quant(query, key, value, pages, length, effective_length, gate):
    first, second = ops.flash_gqa_prefill(query, key, value, pages, length, effective_length)
    return ops.gqa_merge_gate_quant(first, second, gate)


def register_converters():
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @register_fx_node_ge_converter(ops.flash_gqa_prefill.default)
    def flash_gqa_ge(query, key, value, pages, length, effective_length, meta_outputs=None):
        return ge_op(
            op_type="X90FlashGqaPrefill",
            inputs=dict(
                query=query,
                key=key,
                value=value,
                pages=pages,
                length=length,
                effective_length=effective_length,
            ),
            outputs=["first", "second"],
        )

    @register_fx_node_ge_converter(ops.gqa_merge_gate_quant.default)
    def merge_gate_quant_ge(first, second, gate, meta_outputs=None):
        return ge_op(
            op_type="X90MergeGqaGateQuant",
            inputs=dict(first=first, second=second, gate=gate),
            outputs=["codes", "scales"],
        )
