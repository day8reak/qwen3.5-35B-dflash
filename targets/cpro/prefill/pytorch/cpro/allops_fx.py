"""Public TorchAir lowering for the three private CPro W4 interfaces."""
import torch

def install_meta():
    import official_meta
    # Host definitions from the allops bundle. The generic torch_npu Meta rules
    # use different port dtypes for per-token scaling and QuantBatchMatmul.
    def dynamic(x,*,smooth_scales=None,group_index=None,dst_type=1,**opts):
        assert smooth_scales is None and group_index is None and x.dtype in (torch.float16,torch.float32)
        return x.new_empty(x.shape,dtype=torch.int8),x.new_empty(x.shape[:-1],dtype=torch.float16)
    def quant(x1,x2,scale,*,offset=None,pertoken_scale=None,bias=None,output_dtype=None,**opts):
        assert x1.ndim==2 and x1.dtype==torch.int8 and x2.ndim==2 and x2.dtype==torch.int32
        assert scale.dtype==torch.float16 and pertoken_scale.dtype in (torch.float16,torch.float32) and offset is None and bias is None
        assert scale.shape[-1]==x2.shape[-1]*8
        return x1.new_empty((x1.shape[0],scale.shape[-1]),dtype=torch.float16)
    def grouped(x,weight,*,scale,per_token_scale,group_list,split_item,output_dtype,group_type,group_list_type,act_type=0,**opts):
        assert (split_item,group_type,group_list_type,act_type)==(3,0,1,0)
        assert len(x)==len(weight)==len(scale)==len(per_token_scale)==1
        assert x[0].dtype==torch.int8 and weight[0].dtype==torch.int8 and scale[0].dtype==torch.int64
        assert per_token_scale[0].dtype in (torch.float16,torch.float32) and group_list.dtype in (torch.int64,torch.int32)
        assert scale[0].shape[-1]==weight[0].shape[-1]*2
        return [x[0].new_empty((x[0].shape[0],scale[0].shape[-1]),dtype=torch.float16)]
    original_route=official_meta.npu_moe_init_routing_v2_meta
    def routing(x, expert_idx, **kwargs):
        assert kwargs.get('quant_mode',-1)==-1 and kwargs.get('scale') is None
        expanded,rows,counts,scale=original_route(x,expert_idx,**kwargs)
        return expanded.to(torch.float16),rows.to(torch.int32),counts.to(torch.int32),scale.to(torch.float16)
    official_meta.npu_moe_init_routing_v2_meta=routing
    official_meta.npu_dynamic_quant=dynamic
    official_meta.npu_quant_matmul_meta=quant
    official_meta.npu_grouped_matmul_meta=grouped
    official_meta.register()

def install_converters():
    from torchair import ge,register_fx_node_ge_converter as register
    from torchair._ge_concrete_graph import ge_apis as api
    from torchair._ge_concrete_graph.compat_ir import ge_op
    def typed_cast(value, ge_dtype, torch_dtype):
        result=api.Cast(value,dst_type=ge_dtype)
        result.set_torch_dtype(torch_dtype)
        return result
    def emit(op_type, *, inputs, outputs, attrs=None, **kwargs):
        values=dict(inputs)
        if op_type=='ChunkGatedDeltaRule':
            attrs=dict(attrs)
            for key in ('output_final_state','use_qk_l2norm_in_kernel'):
                attrs[key]=ge.attr.Int(int(attrs[key].value))
        # These allops definitions accept FP16. The owner's final RMSNorm
        # converts its half result back to FP32 before the LM head consumes it.
        for port in {'DynamicQuant':('x',), 'MoeInitRoutingV3':('x',), 'RmsnormPatch':('x','gamma'),
                     'SoftplusPatch':('x',), 'SiluPatch':('x',)}.get(op_type,()):
            if values[port].dtype==ge.DataType.DT_FLOAT:
                values[port]=typed_cast(values[port],ge.DataType.DT_FLOAT16,torch.float16)
        return ge_op(op_type=op_type,inputs=values,outputs=outputs,attrs=attrs,**kwargs)
    ge.custom_op=emit
    @register(torch.ops.npu.npu_dynamic_quant.default)
    def dyn(x,*,smooth_scales=None,group_index=None,dst_type=1,meta_outputs=None,**opts):
        return ge.custom_op('DynamicQuant',inputs={'x':x},outputs=['y','scale'])
    @register(torch.ops.npu.npu_quant_matmul.default)
    def quant(x1,x2,scale,*,pertoken_scale=None,meta_outputs=None,**opts):
        if pertoken_scale.dtype==ge.DataType.DT_FLOAT:
            pertoken_scale=typed_cast(pertoken_scale,ge.DataType.DT_FLOAT16,torch.float16)
        return ge.custom_op('QuantBatchMatmulV4444',inputs={'x1':x1,'x2':x2,'scale':scale,'pertoken_scale':pertoken_scale},outputs=['y'])
    @register(torch.ops.npu.npu_grouped_matmul.default)
    def grouped(x,weight,*,scale,per_token_scale,group_list,meta_outputs=None,**opts):
        count=typed_cast(group_list,ge.DataType.DT_INT32,torch.int32)
        token_scale=per_token_scale[0]
        if token_scale.dtype==ge.DataType.DT_FLOAT:
            token_scale=typed_cast(token_scale,ge.DataType.DT_FLOAT16,torch.float16)
        y=ge.custom_op('GroupedMatmulV555',inputs={'x':x[0],'weight':weight[0],'scale':scale[0],
                        'group_list':count,'per_token_scale':token_scale},outputs=['y'])
        return [y]
    @register(torch.ops.npu.npu_moe_init_routing_v2.default)
    def routing(x,expert_idx,*,scale=None,offset=None,active_num=-1,expert_capacity=-1,expert_num=-1,
                drop_pad_mode=0,expert_tokens_num_type=0,expert_tokens_num_flag=False,
                quant_mode=-1,active_expert_range=None,row_idx_type=0,meta_outputs=None,**opts):
        assert quant_mode==-1 and scale is None and offset is None
        attrs=dict(active_num=ge.attr.Int(active_num),expert_capacity=ge.attr.Int(expert_capacity),
                   expert_num=ge.attr.Int(expert_num),drop_pad_mode=ge.attr.Int(drop_pad_mode),
                   expert_tokens_num_type=ge.attr.Int(expert_tokens_num_type),
                   expert_tokens_num_flag=ge.attr.Bool(expert_tokens_num_flag),
                   quant_mode=ge.attr.Int(quant_mode),active_expert_range=ge.attr.ListInt(active_expert_range or []),
                   row_idx_type=ge.attr.Int(row_idx_type))
        return ge.custom_op('MoeInitRoutingV3',inputs={'x':x,'expert_idx':expert_idx},attrs=attrs,
                            outputs=['expanded_x','expanded_row_idx','expert_tokens_count_or_cumsum','expanded_scale'])
