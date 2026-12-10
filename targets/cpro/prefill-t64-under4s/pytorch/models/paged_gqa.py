"""Full-cache T64 Prefill attention. The logical page table and mask belong to each request."""
import torch

lib = torch.library.Library("cpro", "FRAGMENT")
lib.define("gqa_pack(Tensor query, Tensor key, Tensor value, Tensor pages, Tensor length, int head) -> (Tensor, Tensor, Tensor)")
lib.define("gqa_window_softmax(Tensor score, Tensor mask, Tensor length) -> Tensor")
lib.define("gqa_merge(Tensor first, Tensor second) -> Tensor")
lib.define("gqa_mm(Tensor left, Tensor right, bool transpose_right) -> Tensor")
lib.define("gqa_window_qk(Tensor query, Tensor key, Tensor length) -> Tensor")
lib.define("gqa_window_pv(Tensor prob, Tensor value, Tensor length) -> Tensor")
ops = torch.ops.cpro


def pack(query, key, value, pages, length, head):
    sequence = query.shape[1]
    q = query.reshape(sequence, 2, 8, 256)[:, head].transpose(0, 1).reshape(8 * sequence, 256)
    logical_positions = torch.arange(pages.numel() * 32, device=pages.device)
    live = logical_positions < length.reshape(())
    # Past the logical end, even the page IDs may be unused. Never dereference them.
    page = torch.where(live, pages.flatten()[logical_positions // 32].long(), 0)
    def cache_rows(cache):
        blocks = cache.reshape(-1, 2, 16, 32, 16)[:, head].transpose(1, 2)
        rows = blocks[page, logical_positions % 32].reshape(-1, 256)
        return torch.where(live.unsqueeze(1), rows, 0)
    return q * 0.0625, cache_rows(key), cache_rows(value)


def probabilities(score, mask, length):
    t, capacity = mask.shape[-2:]
    mask = mask.reshape(t, capacity).float()
    live = torch.arange(capacity, device=mask.device) < length.reshape(())
    visible = live & (mask > torch.finfo(torch.float16).min)
    logits = (score.reshape(8, t, capacity).float() + mask).masked_fill(~visible, -torch.inf)
    # Every key can be masked for a padding query. Return an exact zero row in that case.
    active = visible.any(-1, keepdim=True)
    values = torch.softmax(torch.where(active, logits, 0.0), -1)
    return torch.where(active, values, 0.0).reshape_as(score).half()


def merge(first, second):
    t = first.shape[0] // 8
    return torch.stack((first, second)).reshape(16, t, 256).transpose(0, 1).reshape(1, t, 4096)


def window_qk_shape(query, key, length):
    if (query.shape != (512, 256) or key.shape != (2048, 256) or length.shape != (1,)
            or query.dtype != torch.float16 or key.dtype != torch.float16 or length.dtype != torch.int64):
        raise ValueError("T64 window QK requires FP16 ND [512,256], [2048,256] and INT64 length[1]")
    return query.new_empty((512, 2048))


def window_qk(query, key, length):
    # Packed rows beyond the sequence length are inactive. Emit canonical
    # binary16 positive zero for each such column; all live rows use the same mm.
    score = torch.mm(query, key.T)
    cols = torch.arange(key.shape[0], device=key.device)
    live = cols < length.reshape(())
    return torch.where(live, score, score.new_zeros(()))


def window_pv_shape(prob, value, length):
    if (prob.shape != (512, 2048) or value.shape != (2048, 256) or length.shape != (1,)
            or prob.dtype != torch.float16 or value.dtype != torch.float16 or length.dtype != torch.int64):
        raise ValueError("Windowed T64 PV requires half ND [512,2048] and [2048,256], and int64 length[1]")
    return prob.new_empty((512, 256))


def window_pv(prob, value, length):
    # This private model operator consumes gqa_window_softmax and gqa_pack outputs.
    # The out-of-window cache and probability suffix is positive zero on both native producers.
    live = int(length.item())
    if not 0 <= live <= 2048:
        raise ValueError("PV length must be between 0 and 2048")
    # The eager reference retains the parent mm and its original reduction; the CCE
    # kernel omits only whole positive-zero product tiles after one retained zero tile.
    return torch.mm(prob, value)


def multiply(left, right, transpose_right):
    return torch.mm(left, right.T if transpose_right else right)


def pack_shapes(query, key, value, pages, length, head):
    rows = pages.numel() * 32
    return query.new_empty((query.shape[1] * 8, 256)), key.new_empty((rows, 256)), value.new_empty((rows, 256))


for name, eager, meta in (
    ("gqa_window_qk", window_qk, window_qk_shape),
    ("gqa_window_pv", window_pv, window_pv_shape),
    ("gqa_pack", pack, pack_shapes),
    ("gqa_window_softmax", probabilities, lambda score, mask, length: torch.empty_like(score)),
    ("gqa_merge", merge, lambda a, b: a.new_empty((1, a.shape[0] // 8, 4096))),
    ("gqa_mm", multiply, lambda a, b, trans: a.new_empty((a.shape[0], b.shape[0] if trans else b.shape[1]))),
):
    lib.impl(name, eager, "CompositeExplicitAutograd")
    lib.impl(name, meta, "Meta")


def prefill_paged_gqa(query, key, value, mask, pages, length):
    groups = []
    for head in (0, 1):
        q, k, v = ops.gqa_pack(query, key, value, pages, length, head)
        score = ops.gqa_window_qk(q, k, length)
        prob = ops.gqa_window_softmax(score, mask, length)
        groups.append(ops.gqa_window_pv(prob, v, length))
    return ops.gqa_merge(*groups)


def register_converters():
    from torchair import ge, register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @register_fx_node_ge_converter(ops.gqa_pack.default)
    def pack_ge(query, key, value, pages, length, head, meta_outputs=None):
        return ge_op(op_type="X90PackGqa", inputs=dict(query=query, key=key, value=value, pages=pages, length=length),
                     attrs=dict(head=ge.attr.Int(head), columns=ge.attr.Int(2048)), outputs=["q", "k", "v"])

    @register_fx_node_ge_converter(ops.gqa_window_softmax.default)
    def softmax_ge(score, mask, length, meta_outputs=None):
        return ge_op(op_type="X90WindowSoftmax", inputs=dict(score=score, mask=mask, length=length), outputs=["y"])

    @register_fx_node_ge_converter(ops.gqa_merge.default)
    def merge_ge(first, second, meta_outputs=None):
        return ge_op(op_type="X90MergeGqa", inputs=dict(first=first, second=second), outputs=["y"])

    @register_fx_node_ge_converter(ops.gqa_window_qk.default)
    def qk_ge(query, key, length, meta_outputs=None):
        return ge_op(op_type="X90GqaWindowQk", inputs=dict(query=query, key=key, length=length), outputs=["score"])

    @register_fx_node_ge_converter(ops.gqa_window_pv.default)
    def pv_ge(prob, value, length, meta_outputs=None):
        return ge_op(op_type="X90GqaWindowPv", inputs=dict(prob=prob, value=value, length=length), outputs=["output"])

    @register_fx_node_ge_converter(ops.gqa_mm.default)
    def mm_ge(left, right, transpose_right, meta_outputs=None):
        return ge_op(op_type="MatMulV3", inputs=dict(x1=left, x2=right), outputs=["y"],
                     attrs=dict(transpose_x1=ge.attr.Bool(False), transpose_x2=ge.attr.Bool(transpose_right)))
