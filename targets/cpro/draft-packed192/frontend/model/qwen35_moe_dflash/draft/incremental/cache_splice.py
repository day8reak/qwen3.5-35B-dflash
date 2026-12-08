"""KirinX90 contiguous cache updates for the six-layer Draft."""
import torch
from torch import Tensor


def check(previous, rows, start, valid):
    if previous.shape != (1,8,192,128) or rows.shape != (1,8,32,128):
        raise ValueError("DraftCacheSplice needs eight 192-row banks and 32 incoming rows")
    if previous.dtype != torch.float16 or rows.dtype != torch.float16:
        raise ValueError("The Draft banks must be FP16")
    if any(s.shape != (1,) or s.dtype != torch.int32 for s in (start,valid)):
        raise ValueError("The cache controls must be one-element INT32 tensors")


@torch.library.custom_op("qwen35_x90::draft_cache_splice", mutates_args=(), device_types="cpu")
def cache_splice(previous: Tensor, rows: Tensor, start: Tensor, valid: Tensor) -> tuple[Tensor,Tensor]:
    check(previous,rows,start,valid)
    pos=torch.arange(192,device=previous.device,dtype=torch.int32)
    indices=torch.where((pos >= start) & (pos < start + valid),192 + pos - start,pos)
    present=torch.cat((previous,rows[:,:,:16]),dim=2).index_select(2,indices)
    return present,torch.cat((present,rows[:,:,16:]),dim=2)


@cache_splice.register_fake
def splice_shape(previous, rows, start, valid):
    check(previous,rows,start,valid)
    return torch.empty_like(previous), previous.new_empty((1,8,208,128))


def register(torchair, ge_op):
    @torchair.register_fx_node_ge_converter(torch.ops.qwen35_x90.draft_cache_splice.default)
    def lower(previous, rows, start, valid, meta_outputs=None):
        return ge_op(op_type="DraftCacheSplice",inputs={"previous":previous,"rows":rows,"start":start,"valid":valid},
                     attrs={},outputs=["present","attention"])
