"""Fused 32-row K/V projection using two 16-row KirinX90 Cube blocks."""
import torch

@torch.library.custom_op("private_draft::draft_kv_row_gemm", mutates_args=())
def draft_kv_row_gemm(x: torch.Tensor, packed_weight: torch.Tensor) -> torch.Tensor:
    m,k=x.shape
    n,k2=packed_weight.shape
    if not (m==32 and k==k2==2048 and n==2048 and x.dtype==packed_weight.dtype==torch.float16):
        raise ValueError("Unsupported DraftKvRowGemm dtype or M/K/N")
    logical_weight=packed_weight.reshape(n//16,k,16).permute(0,2,1).reshape(n,k)
    return torch.nn.functional.linear(x,logical_weight)

@draft_kv_row_gemm.register_fake
def meta(x,packed_weight):
    return x.new_empty((x.shape[0],packed_weight.shape[0]))


class KvProjection(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        if tuple(weight.shape)!=(2048,2048) or weight.dtype!=torch.float16:
            raise ValueError("Expected concatenated K and V checkpoint weights")
        packed=weight.detach().reshape(128,16,2048).permute(0,2,1).contiguous().reshape(2048,2048)
        self.register_buffer('packed_weight',packed)

    def forward(self,x):
        if tuple(x.shape) not in ((1,32,2048),(32,2048)):
            raise ValueError("Expected 16 context rows and 16 block rows")
        y=draft_kv_row_gemm(x.reshape(32,2048),self.packed_weight)
        return y.reshape_as(x)

def register_converter():
    import torchair
    from torchair._ge_concrete_graph.compat_ir import ge_op
    @torchair.register_fx_node_ge_converter(torch.ops.private_draft.draft_kv_row_gemm.default)
    def lower(x,packed_weight,meta_outputs=None):
        return ge_op(op_type='DraftKvRowGemm',inputs={'x1':x,'x2':packed_weight},attrs={},outputs=['y'])

def use_kv32(prepared_model):
    for layer in prepared_model.draft.layers:
        attn=layer.self_attn
        attn.kv_proj=KvProjection(attn.kv_proj.weight)
    return prepared_model
