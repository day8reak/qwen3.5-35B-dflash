"""Check that each Prefill layer uses the fused RMSNorm/MoE projections and gated residual epilogue."""


def check_expert_residual(graph, layer_count):
    nodes = {node.name: node for node in graph.op}
    fused_next_rms = [node for node in graph.op if node.type == "X90ExpertSumGatedResidualRmsQuant"]
    final_epilogue = [node for node in graph.op if node.type == "X90ExpertSumGatedResidual"]
    epilogues = fused_next_rms + final_epilogue
    if (len(fused_next_rms) != layer_count - 1
            or len(final_epilogue) != 1
            or any(n.type in {"X90WeightedExpertSum", "X90ExpertSumResidual", "X90SharedGateDot"} for n in graph.op)):
        raise ValueError(
            f"Expected {layer_count - 1} X90ExpertSumGatedResidualRmsQuant and 1 final "
            f"X90ExpertSumGatedResidual across {layer_count} layers, found "
            f"{len(fused_next_rms)} and {len(final_epilogue)}"
        )

    if sum(node.type == "X90RmsNormQuant" for node in graph.op) != 1:
        raise ValueError("Expected exactly 1 standalone X90RmsNormQuant node (layer 0)")
    for op_type in ("X90AddRmsNormQuantGate", "X90MoeInputProjections"):
        found = sum(node.type == op_type for node in graph.op)
        if found != layer_count:
            raise ValueError(f"Expected {layer_count} {op_type} nodes, found {found}")

    gdn_layers = layer_count * 3 // 4
    if sum(node.type == "X90GdnGateQuant" for node in graph.op) != gdn_layers:
        raise ValueError(f"Expected {gdn_layers} X90GdnGateQuant nodes")

    def producer(edge):
        name, index = edge.rsplit(":", 1)
        node = nodes[name]
        while node.type in {"Reshape", "Identity", "Cast", "Squeeze", "Unsqueeze"}:
            name, index = node.input[0].rsplit(":", 1)
            node = nodes[name]
        return node, int(index)

    visited = set()
    for node in epilogues:
        is_fused_rms = node.type == "X90ExpertSumGatedResidualRmsQuant"
        expected_dtypes = [2, 7, 2, 2, 2, 2, 2] if is_fused_rms else [2, 7, 2, 2, 2, 2]
        if [t.dtype for t in node.input_desc] != expected_dtypes:
            raise ValueError(f"Expert reduction {node.name} has unexpected operand types: {[t.dtype for t in node.input_desc]}")
        inputs = [producer(edge) for edge in node.input if edge and not edge.endswith(":-1")]
        expanded, mapping, scores, shared, shared_gate, residual = inputs[:6]
        if is_fused_rms and inputs[6][0].type not in {"FileConstant", "Const"}:
            raise ValueError(f"Unexpected next-layer RMSNorm weight producer at {node.name}: {inputs[6]}")
        dispatch, map_port = mapping
        # Prepared-token routing emits the expanded-to-original row mapping on port 1.
        expert_id_port = {"MoeInitRoutingV3": 1, "X90RouteQuantizedRows": 2}.get(dispatch.type)
        if expert_id_port is None or map_port != 1:
            raise ValueError(f"Unexpected row mapping at {node.name}")
        expected = [
            ("X90RoutedGmmFp32", 0),
            ("X90MainRouter", 0),
            ("X90QLinearSmallFp32Token", 0),
            ("X90AddRmsNormQuantGate", 3),
            ("X90AddRmsNormQuantGate", 0),
        ]
        if [(n.type, i) for n, i in (expanded, scores, shared, shared_gate, residual)] != expected:
            raise ValueError(
                f"Incorrect expert output, router, shared branch, gate or residual at {node.name}: "
                f"{[(n.type, i) for n, i in (expanded, scores, shared, shared_gate, residual)]}"
            )
        count_source, count_port = producer(expanded[0].input[3])
        if count_source.name != dispatch.name or count_port != 2:
            raise ValueError(f"Expert matmul counts and output mapping differ at {node.name}")
        routing, port = producer(dispatch.input[expert_id_port])
        if routing.name != scores[0].name or port != 1 or routing.name in visited:
            raise ValueError(f"Expert weights and row indices must use the same layer's router at {node.name}")
        visited.add(routing.name)
