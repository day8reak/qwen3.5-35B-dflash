"""T64 grouped W4 gate/up projection followed by row-wise SwiGLU quantization."""
import torch
from . import prefill_expert_activation

def meta(x, weight, scale, group_list, per_token_scale):
    m = x.shape[0] if x.ndim == 2 else -1
    operands=(x, weight, scale, group_list, per_token_scale)
    expected=(((m,2048),torch.int8),((256,2048,512),torch.int8),
              ((256,8,1024),torch.float32),((256,),torch.int32),((m,),torch.float32))
    if m not in (512, 1024, 2048) or any(tuple(value.shape)!=shape or value.dtype!=dtype for value,(shape,dtype) in zip(operands,expected)):
        raise ValueError("Prefill gate/up needs sorted W4A8 rows (512/1024/2048), 256 expert counts and eight K256 scales")
    return x.new_empty((m,512),dtype=torch.int8), x.new_empty((m,),dtype=torch.float32)

def project(x, weight, scale, group_list, per_token_scale):
    meta(x,weight,scale,group_list,per_token_scale)
    m = x.shape[0]
    counts=group_list.tolist()
    if sum(counts)!=m or min(counts)<0:
        raise ValueError("Expert counts must account for each routed row exactly once")
    packed_weights=weight.reshape(256,8,4,64,16,32)
    result=x.new_empty((m,1024),dtype=torch.float16)
    row=0
    for expert,count in enumerate(counts):
        if count==0:
            continue
        rows=slice(row,row+count)
        for group in range(8):
            # Physical W4 storage orders K64, N16 tiles, N lane, packed K nibbles.
            packed=packed_weights[expert,group]
            nibbles=torch.stack(((packed<<4)>>4, packed>>4),dim=-1)
            matrix=nibbles.reshape(4,64,16,64).permute(1,2,0,3).reshape(1024,256).int()
            activation=x[rows,group*256:(group+1)*256].int()
            term=(activation @ matrix.T).float()*scale[expert,group]
            total=term if group==0 else total+term
        result[rows]=(total*per_token_scale[rows,None]).half()
        row+=count
    return result

def eager(x, weight, scale, group_list, per_token_scale):
    return prefill_expert_activation.eager(project(x,weight,scale,group_list,per_token_scale))
