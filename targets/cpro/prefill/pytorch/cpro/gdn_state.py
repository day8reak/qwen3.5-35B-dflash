from contextlib import contextmanager
import importlib, inspect, functools

@contextmanager
def gdn_state_contract(enabled, state_dtype='float32', expected_calls=1, *, sequence_rows=None):
    if not enabled:
        yield None
        return
    if state_dtype not in ('float16', 'float32'):
        raise ValueError('GDN state dtype must be float16 or float32')
    import torch
    module = importlib.import_module('torchair._ge_concrete_graph.fx2ge_converter')
    ge = importlib.import_module('torchair._ge_concrete_graph.ge_apis')
    from torchair.ge import DataType
    half = state_dtype == 'float16'
    dtype = DataType.DT_FLOAT16 if half else DataType.DT_FLOAT
    torch_dtype = getattr(torch, state_dtype)
    op = torch.ops.npu.npu_chunk_gated_delta_rule.default
    (getter, registry) = (module._get_converter, module._CONVERTERS)
    original = getter(op)
    signature = inspect.signature(original)
    if not {'query', 'value', 'g', 'initial_state'} <= set(signature.parameters):
        raise ValueError('review installed GDN converter signature')
    evidence = dict(calls=0, restored=False, state_dtype=state_dtype, policy='EXPLICIT_OPERATOR_STATE_DTYPE; NO_POSTHOC_AIR_REWRITE', gate_policy='SOURCE_COMPUTATION_THEN_GE_FP16_CAST' if half else 'SOURCE_UNCHANGED', frontend_state_policy='FP16_KERNEL_OUTPUT_CAST_TO_STOCK_FP32_META_THEN_SOURCE_FP16_WRITEBACK' if half else 'FP32_META_AND_OPERATOR_OUTPUT', internal_accumulation='NOT_ESTABLISHED_BY_OUTPUT_METADATA')

    @functools.wraps(original)
    def adapted(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        values = bound.arguments
        rows = sequence_rows if sequence_rows is not None else 1 if expected_calls > 1 else None
        if rows is not None:
            for port in ('query', 'key', 'value', 'g', 'beta'):
                if tuple(values[port].meta.shape[:2]) != (1, rows):
                    raise ValueError(f'GDR converter requires [1, {rows}] {port} leading dimensions')
        state = values['initial_state']
        if state.dtype != dtype or not isinstance(state.meta, torch.Tensor) or state.meta.dtype != torch_dtype:
            raise ValueError(f'GDN candidate requires {state_dtype} initial_state and metadata')
        if half:
            gate = values['g']
            if gate.dtype != DataType.DT_FLOAT or not isinstance(gate.meta, torch.Tensor) or gate.meta.dtype != torch.float32:
                raise ValueError('expected original FP32 decay calculation before the FP16 GDN input')
            gate_half = ge.Cast(gate, dst_type=DataType.DT_FLOAT16)
            gate_half.set_meta(gate.meta.to(torch.float16))
            values['g'] = gate_half
        outputs = list(original(*bound.args, **bound.kwargs))
        if len(outputs) != 2:
            raise ValueError('GDN candidate requires two outputs')
        outputs[1].set_meta(torch.empty_like(state.meta))
        if outputs[1].dtype != dtype:
            raise ValueError('GDN GE state output did not retain the selected contract')
        if half:
            bridge = ge.Cast(outputs[1], dst_type=DataType.DT_FLOAT)
            bridge.set_meta(state.meta.to(torch.float32))
            outputs[1] = bridge
        evidence['calls'] += 1
        return outputs
    (existed, previous) = (op in registry, registry.get(op))
    (had_attr, previous_attr) = (hasattr(op, '_ge_converter'), getattr(op, '_ge_converter', None))
    try:
        (registry[op], op._ge_converter) = (adapted, adapted)
        if getter(op) is not adapted:
            raise ValueError('TorchAir did not select the GDN state adapter')
        yield evidence
        if evidence['calls'] != expected_calls:
            raise ValueError(f"whole GDN needs {expected_calls} GDR calls, converted {evidence['calls']}")
    finally:
        if existed:
            registry[op] = previous
        else:
            registry.pop(op, None)
        if had_attr:
            op._ge_converter = previous_attr
        else:
            delattr(op, '_ge_converter')
        evidence['restored'] = getter(op) is original
