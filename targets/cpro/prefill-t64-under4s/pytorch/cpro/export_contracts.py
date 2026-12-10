"""Adapt an owner's local exporter and weight loader for the T64 CPro prefix."""
from contextlib import contextmanager
from contextvars import ContextVar


_GDR_WIDTH = ContextVar('cpro_t64_gdr_width', default=None)


def validate_gdr_inputs(chunk_size, *operands):
    width = _GDR_WIDTH.get()
    if width is not None:
        from torchair.ge import DataType
        if chunk_size != width or any(x.dtype != DataType.DT_FLOAT16 for x in operands):
            raise ValueError(f'T64 GDR requires chunk_size={width} and FP16 query, key, value and beta')


@contextmanager
def cpro_export_contracts(enabled, chunk_size=1, *, gdn_layers=3, sequence_rows=64):
    if not enabled:
        yield
        return
    from .gdn_state import gdn_state_contract

    if chunk_size not in (1, 64) or sequence_rows not in (1, 64) or chunk_size > sequence_rows:
        raise ValueError('Unsupported GDR chunk width')
    active = _GDR_WIDTH.set(chunk_size)
    try:
        with gdn_state_contract(gdn_layers > 0, state_dtype='float16', expected_calls=gdn_layers * (sequence_rows // chunk_size),
                                sequence_rows=chunk_size) as gdr:
            yield
        print('CPro GDR adapter calls:', gdr['calls'] if gdr else 0)
    finally:
        _GDR_WIDTH.reset(active)


def half_model_preserving_qlinear_scales(model, qlinear_cls):
    """Cast the floating model while retaining the loader's original QLinear buffers."""
    scales = [(module, module.scale) for module in model.modules() if isinstance(module, qlinear_cls)]
    model.half()
    for module, scale in scales:
        module.scale = scale


