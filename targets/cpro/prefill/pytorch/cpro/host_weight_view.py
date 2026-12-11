"""Memory-bounded checkpoint staging for the original module and W4 packer."""
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
import os
import re
import tempfile

import numpy as np
import torch
from safetensors import safe_open
from cpro.original_quant import OriginalQuantWeights, canonicalkeys

def module_param(model,name,tensor):
    path,key=name.rsplit('.',1)
    owner=model.get_submodule(path)
    owner.register_parameter(key,torch.nn.Parameter(tensor,requires_grad=False))

def load_owner(model_path,device,dtype,variant='cpro',layer_num=None,start_layer_idx=0,quant_enable=False,pseudo_quant=False):
    assert device=='cpu' and quant_enable and not pseudo_quant and variant in ('nz','cpro')
    source=import_module('models.export_model_wrapper_qwen3_5_moe')
    model_type=import_module('models.modeling_qwen3_5_moe_hiai_'+variant).Qwen3_5MoeForCausalLM
    cfg=source._load_text_config(model_path)
    cfg.kv_cache_max_len=int(os.environ.get('KV_CACHE_MAX_LEN','2048'))
    cfg.mode_quant_enable=True
    cfg.pseudo_quant_enable=False
    original=torch.nn.Module.register_parameter
    def placeholder(mod,name,param):
        if param is not None:
            param=torch.nn.Parameter(param.detach().to('meta'),requires_grad=param.requires_grad)
        return original(mod,name,param)
    with patch.object(torch.nn.Module,'register_parameter',placeholder):
        model=model_type(cfg,num_layers=layer_num,start_layer_idx=start_layer_idx)
    checkpoint=Path(model_path)
    index=__import__('json').loads((checkpoint/'model.safetensors.index.json').read_bytes())['weight_map']
    for name,param in list(model.named_parameters()):
        local_name=name.removeprefix('model.')
        hf_name=re.sub(r'^layers\.(\d+)\.',lambda m:f'layers.{int(m[1])+start_layer_idx}.',local_name)
        if '.experts.' in hf_name:
            continue
        try:
            canonicalkeys('target.'+hf_name)
        except ValueError:
            pass
        else:
            # These hold shape only until the owner's QLinear replaces the module.
            continue
        matches=[k for k in ('model.language_model.'+hf_name,'model.'+hf_name,hf_name) if k in index]
        if len(matches)!=1:
            raise ValueError(f'{variant}: cannot bind {name} to one HF weight: {matches}')
        key=matches[0]
        with safe_open(checkpoint/index[key],framework='pt',device='cpu') as sf:
            src=sf.get_tensor(key)
            assert tuple(src.shape)==tuple(param.shape)
            if key.endswith('embed_tokens.weight'):
                dest=asset_dir()/'embedding-f16.raw'
                ready=materialize(dest,src.shape,torch.float16,lambda t: cast_rows(t,src))
            else:
                ready=src.to(torch.float16).contiguous()
        module_param(model,name,ready)
    return model

def asset_dir():
    d=Path(os.environ['TARGET_WEIGHT_CACHE']).resolve()
    d.mkdir(mode=0o700,parents=True,exist_ok=True)
    return d

def cast_rows(out,src):
    for i in range(0,len(src),1024):
        out[i:i+1024].copy_(src[i:i+1024])

def materialize(path,shape,dtype,writer):
    import fcntl
    import math
    count=math.prod(shape)
    size=count*torch.empty((),dtype=dtype).element_size()
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            fd,tmp=tempfile.mkstemp(dir=path.parent)
            os.close(fd)
            try:
                with open(tmp,'r+b') as file:
                    file.truncate(size)
                buffer=torch.from_file(tmp,shared=True,size=count,dtype=dtype).reshape(shape)
                writer(buffer)
                del buffer
                os.replace(tmp,path)
            finally:
                Path(tmp).unlink(missing_ok=True)
        assert path.stat().st_size==size
    return torch.from_file(str(path),shared=False,size=count,dtype=dtype).reshape(shape)

def quantize(model,quant_weight_path,num_experts,start_layer_idx=0,device='cpu',quant_bits=4,qlinear_cls=None):
    from cpro.x90_qparam import trans_quant_param_cpu
    import utils
    assert device=='cpu' and start_layer_idx==0 and quant_bits==4 and qlinear_cls is not None
    weights=OriginalQuantWeights(quant_weight_path)
    # Identical owner packing primitives, bounded at K64 or one expert per call.
    def packed(name,src):
        shape=tuple(src.shape); n,k=shape[-2:]
        dest=asset_dir()/(name+'.i4zn')
        def fill(buf):
            if src.ndim==2:
                for row in range(0,k,64):
                    buf[row:row+64].copy_(utils.nd_to_i4zn(src[:,row:row+64].T))
            else:
                for expert in range(len(src)):
                    view=src[expert:expert+1].transpose(1,2).contiguous()
                    buf[expert:expert+1].copy_(utils.nd_to_packed_i4zn(utils.pack_int4_to_int32_simple(view)))
        return materialize(dest,(*shape[:-2],k,n//8),torch.int32,fill)
    linears=0
    for full,mod in list(model.named_modules()):
        if not isinstance(mod,torch.nn.Linear) or 'shared_expert_gate' in full or 'mlp.experts' in full: continue
        stem=full[full.index('layers.'):] if 'layers.' in full else 'lm_head' if full.endswith('lm_head') else None
        if not stem: raise ValueError(full)
        identifier='target.'+stem+'.weight'
        logical,scales=weights._views(weights.describe(identifier,tuple(mod.weight.shape)))
        w=packed(stem,torch.from_numpy(logical))
        s=torch.from_numpy(scales).to(torch.float32).squeeze(2).T.contiguous()
        modparent,leaf=full.rsplit('.',1)
        model.get_submodule(modparent).add_module(leaf,qlinear_cls(W_q=w,scale=s,idx=linears))
        linears+=1
    for full,bank in list(model.named_modules()):
        if not full.endswith('.mlp.experts'): continue
        stem=full[full.index('layers.'):]
        for label,key in (('w13','gate_up_proj'),('w2','down_proj')):
            name=stem+'.'+key
            idw,ids=canonicalkeys('target.'+name)
            spec=weights.mapping[idw]
            # Prefer the source shape from the inspected safetensors header.
            sh=spec['shape'] if isinstance(spec,dict) else None
            if not sh:
                raw=bank._parameters[label+'_weight'].shape
                sh=(raw[0],raw[2]*8,raw[1])
            logical,scales=weights._views(weights.describe('target.'+name,tuple(sh)))
            packed_tensor=packed(name,torch.from_numpy(logical))
            scale=trans_quant_param_cpu(torch.from_numpy(scales).transpose(1,2).contiguous().float())
            assert tuple(scale.shape)==tuple(bank._parameters[label+'_scale'].shape)
            assert tuple(packed_tensor.shape)==tuple(bank._parameters[label+'_weight'].shape)
            for suffix,val in (('weight',packed_tensor),('scale',scale),('bias',torch.zeros(bank._parameters[label+'_bias'].shape,dtype=torch.float16))):
                bank.register_parameter(label+'_'+suffix,torch.nn.Parameter(val,requires_grad=False))
        print('Bound packed expert bank',stem,flush=True)
    remaining=[n for n,x in model.named_parameters() if x.is_meta]
    if remaining: raise ValueError('Unbound parameters '+repr(remaining))
    print('Bound original W4 linears',linears,flush=True)
