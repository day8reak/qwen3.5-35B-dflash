"""Verify that Prefill GQA uses fused X90FlashGqaPrefill feeding X90MergeGqaGateQuant."""
from collections import Counter


def check_paged_gqa(graph, layer_count, max_pages=None):
    nodes = {node.name: node for node in graph.op}

    def source(edge, kind, port=0):
        name, index = edge.rsplit(":", 1)
        node = nodes[name]
        if node.type != kind or int(index) != port:
            raise ValueError(f"Expected {kind} output {port} on {edge}")
        return node

    merges = [node for node in graph.op if node.type == "X90MergeGqaGateQuant"]
    counts = Counter(node.type for node in graph.op)
    if (
        len(merges),
        counts["X90FlashGqaPrefill"],
        counts["AdnFusedInferAttention"],
        counts["X90PackGqa"] + counts["X90GqaWindowQk"] + counts["X90WindowSoftmax"] + counts["X90GqaWindowPv"],
    ) != (layer_count, layer_count, 0, 0):
        raise ValueError(
            f"Unexpected Prefill GQA op counts: merges={len(merges)} flash={counts['X90FlashGqaPrefill']} "
            f"fia={counts['AdnFusedInferAttention']} legacy="
            f"{counts['X90PackGqa'] + counts['X90GqaWindowQk'] + counts['X90WindowSoftmax'] + counts['X90GqaWindowPv']}"
        )

    visited = set()
    for merge in merges:
        if len(merge.input) != 3:
            raise ValueError(f"Expected 3 inputs at {merge.name}, got {len(merge.input)}")
        flash0 = source(merge.input[0], "X90FlashGqaPrefill", 0)
        flash1 = source(merge.input[1], "X90FlashGqaPrefill", 1)
        if flash0.name != flash1.name:
            raise ValueError(f"Mismatched X90FlashGqaPrefill producer at {merge.name}")
        if flash0.name in visited:
            raise ValueError(f"Unexpected sharing of {flash0.name} between layers")
        visited.add(flash0.name)
        if len(flash0.input) != 6:
            raise ValueError(f"Expected 6 inputs at {flash0.name}, got {len(flash0.input)}")
        eff = nodes[flash0.input[5].rsplit(":", 1)[0]]
        if eff.name != "effective_length" or eff.type != "Data":
            raise ValueError(f"{flash0.name} lost its effective_length Data input: {eff.name} ({eff.type})")
        if max_pages is not None:
            k_src = nodes[flash0.input[1].rsplit(":", 1)[0]]
            v_src = nodes[flash0.input[2].rsplit(":", 1)[0]]
            if k_src.type != "X90PagedCacheUpdate" or v_src.type != "X90PagedCacheUpdate":
                raise ValueError(f"{flash0.name} K/V producers must be X90PagedCacheUpdate, got {k_src.type}/{v_src.type}")
            p_dims = tuple(flash0.input_desc[3].shape.dim)
            if p_dims and p_dims != (1, max_pages):
                raise ValueError(f"{flash0.name} pages dims {p_dims} != expected (1, {max_pages})")
    return len(merges)
