"""Verify that both KV head groups are wired through the paged matrix attention."""
from collections import Counter


def check_paged_gqa(graph, layer_count):
    nodes = {node.name: node for node in graph.op}

    def source(edge, kind, port=0):
        name, index = edge.rsplit(":", 1)
        node = nodes[name]
        if node.type != kind or int(index) != port:
            raise ValueError(f"Expected {kind} output {port} on {edge}")
        return node

    merges = [node for node in graph.op if node.type in ("X90MergeGqa", "X90MergeGqaGateQuant")]
    counts = Counter(node.type for node in graph.op)
    if (len(merges), counts["X90PackGqa"], counts["X90WindowSoftmax"], counts["AdnFusedInferAttention"]) != (
            layer_count, 2 * layer_count, 2 * layer_count, 0):
        raise ValueError("Unexpected number of paged Prefill attention groups")

    if counts["X90GqaWindowQk"] != 2 * layer_count:
        raise ValueError("Expected a length-aware QK product for every Prefill KV head")

    if counts["X90GqaWindowPv"] != 2 * layer_count:
        raise ValueError("Expected a length-aware PV product for every Prefill KV head")

    visited = set()
    for merge in merges:
        expected_inputs = 3 if merge.type == "X90MergeGqaGateQuant" else 2
        if len(merge.input) != expected_inputs:
            raise ValueError(f"Expected {expected_inputs} inputs at {merge.name}")
        group_inputs = []
        for head, edge in enumerate(merge.input[:2]):
            pv = source(edge, "X90GqaWindowPv")
            if len(pv.input) != 3:
                raise ValueError(f"Expected probability, value and length at {pv.name}")
            prob = source(pv.input[0], "X90WindowSoftmax")
            qk = source(prob.input[0], "X90GqaWindowQk")
            pack = source(qk.input[0], "X90PackGqa")
            if (source(qk.input[1], "X90PackGqa", 1).name != pack.name or
                    source(pv.input[1], "X90PackGqa", 2).name != pack.name or
                    qk.input[2] != pack.input[4] or prob.input[2] != pack.input[4] or
                    pv.input[2] != pack.input[4] or
                    pack.attr["head"].i != head or pack.attr["columns"].i != 2048):
                raise ValueError(f"Mismatched Q/K/V, length or head at {merge.name}")
            group_inputs.append((tuple(pack.input), prob.input[1]))
            for operator in (pack, qk, prob, pv):
                if operator.name in visited:
                    raise ValueError(f"Unexpected sharing of {operator.name} between heads or layers")
                visited.add(operator.name)
        if group_inputs[0] != group_inputs[1]:
            raise ValueError(f"Query groups use different query, caches, mask or page table at {merge.name}")
    return len(merges)
