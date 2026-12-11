# AIR export script for Qwen3.5-MoE NPU
# GE converters for: CacheUpdate, AdnRmsNorm, AdnFusedInferAttention
# MoE ops (npu_moe_init_routing_v2, npu_moe_finalize_routing, npu_grouped_matmul, npu_swiglu)
# are handled by torchair's built-in converters.

import os
import sys
import shutil
import math

import torch
import torch_npu
import torchair
import numpy as np
import torch._dynamo
import yaml

from models.export_model_wrapper_qwen3_5_moe import (
    Qwen3_5MoeForCausalLMWrapper,
    Qwen3_5MoeForCausalLMCproWrapper
)
from utils import *
from typing import Optional, List, Any
from torch.library import impl, Library
from torchair import register_fx_node_ge_converter
from torchair.ge import Tensor, TensorSpec, DataType
from torchair._ge_concrete_graph import ge_apis as ge
from torchair._ge_concrete_graph.utils import dtype_promote

m = Library('npu', 'IMPL', 'Meta')

torch._dynamo.config.suppress_errors = True
torch._dynamo.config.capture_scalar_outputs = True

# ──────────────────────── GE Converters ────────────────────────

# CacheUpdate: npu_cache_update_ → CacheUpdate
@torch.library.impl(m, 'npu_cache_update_')
def npu_cache_update__meta(self, updates, target_block, offset_in_block):
    return self

m_fragment = Library('npu', 'FRAGMENT')
m_fragment.define('npu_cache_update__functional(Tensor self, Tensor updates, Tensor target_block, Tensor offset_in_block) -> Tensor')

@impl(m_fragment, 'npu_cache_update__functional', 'PrivateUse1')
def custom_scatter_npu(self, updates, target_block, offset_in_block):
    self_clone = self.clone()
    torch.ops.npu.my_inplace(self_clone, updates, target_block, offset_in_block)
    return self_clone

@impl(m, 'npu_cache_update__functional')
def npu_cache_update__functional_meta(self, updates, target_block, offset_in_block):
    return torch.empty_like(self)

@torch.library.impl(m_fragment, 'npu_cache_update_', 'Functionalize')
def npu_cache_update__functional_npu(self, updates, target_block, offset_in_block):
    self_out = torch.ops.npu.npu_cache_update__functional(self, updates, target_block, offset_in_block)
    self.copy_(self_out)

@register_fx_node_ge_converter(torch.ops.npu.npu_cache_update__functional.default)
def convert_npu_npu_cache_update_(self, updates, target_block, offset_in_block):
    return torchair.ge.custom_op(
        'CacheUpdate',
        inputs={'x': self, 'updates': updates, 'targetBlock': target_block, 'offsetInBlock': offset_in_block},
        outputs=['x'],
    )


# AdnRmsNorm
@torch.library.impl(m, 'adn_rms_norm')
def adn_rms_norm(self, gamma, epsilon=1e-6):
    rstd_dim = self.dim() - gamma.dim()
    ret = []
    for i in range(self.dim()):
        if i < rstd_dim:
            ret.append(self.size(i))
        else:
            ret.append(1)
    rstd = torch.empty(ret, dtype=torch.float32, device='meta')
    return (torch.empty_like(self, dtype=self.dtype), torch.empty_like(rstd))

@register_fx_node_ge_converter(torch.ops.npu.adn_rms_norm.default)
def convert_npu_rms_norm(x, gamma, epsilon=1e-6, meta_outputs=None):
    return torchair.ge.custom_op(
        'AdnRmsNorm',
        inputs={'self': x, 'gamma': gamma},
        attrs={'epsilon': torchair.ge.attr.Float(epsilon)},
        outputs=['y', 'rstd'],
    )


# AdnFusedInferAttention
@torch.library.impl(m, 'adn_fused_infer_attention')
def adn_fused_infer_attention_meta(
    query, key, value, pse_shift=None, atten_mask=None,
    actual_seq_lengths_q=None, actual_seq_lengths_kv=None,
    dequant_scale1=None, quant_scale1=None, dequant_scale2=None,
    quant_scale2=None, quant_offset2=None, antiquant_scale=None,
    antiquant_offset=None, block_table=None, kv_padding_size=None,
    all_seq_lengths_q=None, num_heads=1, scale_value=1.0, input_layout='BSH',
    num_key_value_heads=0, block_size=0, inner_precise=1,
):
    if query.dtype == torch.int8:
        return torch.empty_like(query, dtype=torch.half)
    return torch.empty_like(query)

@register_fx_node_ge_converter(torch.ops.npu.adn_fused_infer_attention.default)
def convert_npu_adn_fused_infer_attention(
    query, key, value, pse_shift=None, atten_mask=None,
    actual_seq_lengths_q=None, actual_seq_lengths_kv=None,
    dequant_scale1=None, quant_scale1=None, dequant_scale2=None,
    quant_scale2=None, quant_offset2=None, antiquant_scale=None,
    antiquant_offset=None, block_table=None, kv_padding_size=None,
    all_seq_lengths_q=None, actual_seq_lengths_q_back=None,
    num_heads=1, scale_value=1.0, input_layout='BSH',
    num_key_value_heads=0, block_size=0, inner_precise=1,
    meta_outputs=None,
):
    actual_seq_lengths_q = dtype_promote(actual_seq_lengths_q, target_dtype=DataType.DT_INT64)
    actual_seq_lengths_kv = dtype_promote(actual_seq_lengths_kv, target_dtype=DataType.DT_INT64)
    return torchair.ge.custom_op(
        'AdnFusedInferAttention',
        inputs={
            'query': query, 'key': key, 'value': value,
            'pse_shift': None, 'atten_mask': atten_mask,
            'actual_seq_lengths_q': actual_seq_lengths_q,
            'actual_seq_lengths_kv': actual_seq_lengths_kv,
            'dequant_scale1': dequant_scale1,
            'quant_scale1': quant_scale1,
            'dequant_scale2': dequant_scale2,
            'quant_scale2': quant_scale2,
            'quant_offset2': quant_offset2,
            'antiquant_scale': antiquant_scale,
            'antiquant_offset': antiquant_offset,
            'block_table': block_table,
            'kv_padding_size': kv_padding_size,
            'all_seq_lengths_q': pse_shift,
            'actual_seq_lengths_q_back': actual_seq_lengths_q_back,
        },
        attrs={
            'num_heads': torchair.ge.attr.Int(num_heads),
            'scale_value': torchair.ge.attr.Float(scale_value),
            'input_layout': torchair.ge.attr.Str(input_layout),
            'num_key_value_heads': torchair.ge.attr.Int(num_key_value_heads),
            'block_size': torchair.ge.attr.Int(block_size),
            'inner_precise': torchair.ge.attr.Int(inner_precise),
        },
        outputs=['attention_out'],
    )

if not hasattr(torch.ops.npu, "silu_patch"):
    m_fragment.define("silu_patch(Tensor x) -> Tensor")


@torch.library.impl(m, "silu_patch")
def silu_patch_meta(x):
    ret = x.size()
    z = torch.empty(ret, dtype=torch.float16, device='meta')
    return torch.empty_like(z)


@torchair.register_fx_node_ge_converter(torch.ops.npu.silu_patch.default)
def convert_silu_patch(x: Tensor):
    z = torchair.ge.custom_op("SiluPatch", inputs={"x": x}, outputs=["z"])
    # The AIR writer may omit intermediate shapes. Keep the converter's observation separately.
    trace = os.environ.get("QWEN35_SILU_SHAPES")
    if trace:
        with open(trace, "a", encoding="utf-8") as stream:
            print(z.node.name, *x.meta.shape, file=stream)
    return z


if not hasattr(torch.ops.npu, "rmsnorm_patch"):
    m_fragment.define("rmsnorm_patch(Tensor x, Tensor gamma) -> Tensor")


@torch.library.impl(m, "rmsnorm_patch")
def rmsnorm_patch_meta(x, gamma):
    if x.ndim < 1 or gamma.ndim != 1 or x.shape[-1] != gamma.shape[0]:
        raise ValueError("RmsnormPatch requires gamma to match the last dimension of x")
    return torch.empty_like(x, dtype=torch.float16)


@torchair.register_fx_node_ge_converter(torch.ops.npu.rmsnorm_patch.default)
def convert_rmsnorm_patch(x: Tensor, gamma: Tensor):
    return torchair.ge.custom_op("RmsnormPatch", inputs={"x": x, "gamma": gamma}, outputs=["z"])


if not hasattr(torch.ops.npu, "softplus_patch"):
    m_fragment.define("softplus_patch(Tensor x) -> Tensor")


@torch.library.impl(m, "softplus_patch")
def softplus_patch_meta(x):
    ret = x.size()
    z = torch.empty(ret, dtype=torch.float16, device='meta')
    return torch.empty_like(z)


@torchair.register_fx_node_ge_converter(torch.ops.npu.softplus_patch.default)
def convert_softplus_patch(x: Tensor):
    z = torchair.ge.custom_op("SoftplusPatch", inputs={"x": x}, outputs=["z"])
    # The AIR writer may omit intermediate shapes. Keep the converter's observation separately.
    trace = os.environ.get("QWEN35_SILU_SHAPES")
    if trace:
        with open(trace, "a", encoding="utf-8") as stream:
            print(z.node.name, *x.meta.shape, file=stream)
    return z


@torch.library.impl(m, "npu_chunk_gated_delta_rule")
def npu_chunk_gated_delta_rule_meta(query, key, value, g, beta, chunk_size=64, initial_state=None, effective_length=None, output_final_state=False, use_qk_l2norm_in_kernel=False):
    # import pdb;pdb.set_trace()
    ret = [query.size(0), query.size(2), query.size(3), value.size(3)]
    state = torch.empty(ret, dtype=torch.float32, device='meta')
    # import pdb;pdb.set_trace()
    return (torch.empty_like(value, dtype=value.dtype), torch.empty_like(state))


from cpro.export_contracts import cpro_export_contracts, validate_gdr_inputs, half_model_preserving_qlinear_scales
from models.modeling_qwen3_5_moe_hiai_cpro import QLinear as CproQLinear
@torchair.register_fx_node_ge_converter(torch.ops.npu.npu_chunk_gated_delta_rule.default)
def convert_npu_chunk_gated_delta_rule(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    g: Tensor,
    beta: Tensor,
    effective_length: Tensor,
    chunk_size: int = 64,
    initial_state: Tensor = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
):
    # import pdb;pdb.set_trace()
    validate_gdr_inputs(chunk_size, query, key, value, beta)
    return torchair.ge.custom_op(
        "ChunkGatedDeltaRule",
        inputs={"query": query, "key": key, "value": value,
                "g": g, "beta": beta,"initial_state": initial_state, "effective_length": effective_length,},
        attrs={"chunk_size": torchair.ge.attr.Int(chunk_size),
               "output_final_state": torchair.ge.attr.Int(output_final_state),  # cpro是int
               "use_qk_l2norm_in_kernel": torchair.ge.attr.Int(use_qk_l2norm_in_kernel)},
        outputs=["core_attn", "last_recurrent_state"],
    )


torch.library.define(
    "my_ops::linear_attention_convstate_update", 
    "(Tensor x1, Tensor x2, Tensor x3) -> (Tensor, Tensor)"
)

@torch.library.register_fake("my_ops::linear_attention_convstate_update")
def linear_attention_meta(x1, x2, x3):
    # import pdb;pdb.set_trace()
    seq_len = x1.shape[1]
    
    # output 1: y1 固定形状 [1, 8192, 4]
    y1 = x1.new_empty((1, 8192, 4))
    
    # output 2: y2 动态形状 [1, 8192, 1, seqLen + 3, seqLen + 3]
    y2_dim = seq_len + 3 if isinstance(seq_len, int) else 67
    y2 = x1.new_empty((1, 8192, y2_dim))
    # import pdb;pdb.set_trace()
    return y1, y2


# ==========================================
# 步骤 2：注册 TorchAir Converter 映射到底层算子
# ==========================================
@torchair.register_fx_node_ge_converter(torch.ops.my_ops.linear_attention_convstate_update.default)
def converter_linear_attention(x1: Tensor, x2: Tensor, x3: Tensor, meta_outputs=None):
    return torchair.ge.custom_op(
        "LinearAttentionConvstateUpdate",
        inputs={
            "x1": x1,
            "x2": x2,
            "x3": x3
        },
        outputs=["y1", "y2"]
    )


# @torch.library.impl(m, "npu_quant_matmul")
# def npu_quant_matmul_meta(x1, x2, scale, offset, bias, output_dtype=64):
#     import pdb;pdb.set_trace()
#     # ret = [query.size(0), query.size(2), query.size(3), value.size(3)]
#     # state = torch.empty(ret, dtype=torch.float32, device='meta')
#     # # import pdb;pdb.set_trace()
#     # return (torch.empty_like(value, dtype=value.dtype), torch.empty_like(state))

def quant_model_inplace(model, quant_weight_path, num_experts, start_layer_idx=0, device='cpu', quant_bits=8, qlinear_cls=None):
    """Load quant weights into model (same logic as utils.quant_model but
    avoids circular import and handles device properly).
    start_layer_idx: offset for mapping local layer index to global quant key."""
    safetensors_files = sorted(glob.glob(f'{quant_weight_path}/data*.safetensors'))
    quant_state_dict = {}
    print('Loading quant weights...')
    for file in tqdm(safetensors_files, total=len(safetensors_files)):
        with safe_open(file, framework='pt', device='cpu') as f:
            for key in f.keys():
                quant_state_dict[key] = f.get_tensor(key)
    replace_linear_to_QLinear(model, quant_state_dict, start_layer_idx=start_layer_idx, quant_bits=quant_bits, qlinear_cls=qlinear_cls)
    modules_list = list(model.named_parameters())
    with ThreadPoolExecutor(max_workers=48) as executor:
        list(tqdm(executor.map(lambda x: combined_experts_weight_quant_3d(x, num_experts, quant_state_dict, start_layer_idx=start_layer_idx), modules_list), total=len(modules_list)))

def check_and_delete_folder(folder_path):
    if os.path.exists(folder_path) and os.path.isdir(folder_path):
        shutil.rmtree(folder_path)


def create_past_key_values(num_layers, config, device, block_size=128):
    """Create dummy past_key_values for export.
    full_attn: (k_cache, v_cache) NZ block-table
    linear_attn: (conv_state, recurrent_state)"""
    max_len = config.kv_cache_max_len
    num_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
    max_blk = math.ceil(max_len / block_size)
    expand_len = num_kv_heads * head_dim // 16

    caches = []
    for layer_idx in range(num_layers):
        block_type = config.layer_types[layer_idx]
        if block_type == 'full_attention':
            k_cache = torch.zeros(max_blk, expand_len, block_size, 16, dtype=torch.float16, device=device)
            v_cache = torch.zeros(max_blk, expand_len, block_size, 16, dtype=torch.float16, device=device)
            caches.append((k_cache, v_cache))
        else:
            # linear_attn cache
            conv_dim = config.linear_num_key_heads * config.linear_key_head_dim * 2 + config.linear_num_value_heads * config.linear_value_head_dim
            conv_state = torch.zeros(1, conv_dim, config.linear_conv_kernel_dim, dtype=torch.float16, device=device)
            recurrent_state = torch.zeros(
                1, config.linear_num_value_heads,
                config.linear_key_head_dim, config.linear_value_head_dim,
                dtype=torch.float16, device=device,
            )
            caches.append((conv_state, recurrent_state))
    return caches


def export_air(
    hf_model_path, hf_model_device, hf_model_dtype,
    mode, quant_mode, num_hidden_layers, seq_len,
    embedding_config, segment='first', split_layer=20,
    quant_bits=8,
    **argv,
):
    if mode in ('compile', 'run'):
        print('Warning: using float16 for compile/run mode')
        hf_model_dtype = torch.float32

    if segment == 'cpro':
        model_wrapper = Qwen3_5MoeForCausalLMCproWrapper(
            model_path=hf_model_path, device=hf_model_device,
            dtype=hf_model_dtype, embedding_config=embedding_config,quant_enable=True
        )
    else:
        model_wrapper = Qwen3_5MoeForCausalLMWrapper(
            model_path=hf_model_path, device=hf_model_device,
            dtype=hf_model_dtype, embedding_config=embedding_config,
        )

    print('Model loaded:', type(model_wrapper).__name__)

    if quant_mode == 'enable':
        print('Quant mode enabled')
        vocab_size = config_data.get('vocab_size', 248320)
        quant_model_inplace(model_wrapper, argv.get('quanted_pth', ''), model_wrapper.model.config.num_experts, start_layer_idx=0, device='cpu', quant_bits=quant_bits, qlinear_cls=CproQLinear)
    from cpro.export_contracts import half_model_preserving_qlinear_scales
    from models.modeling_qwen3_5_moe_hiai_cpro import Qwen3_5MoeGatedDeltaNet
    half_model_preserving_qlinear_scales(model_wrapper.model.eval(), CproQLinear)
    if segment == 'cpro' and quant_mode == 'enable' and seq_len in (64, 128, 256):
        from cpro.expert_weight_view import bind_prefill_gate_up_scales
        bind_prefill_gate_up_scales(model_wrapper.model)
    for module in model_wrapper.model.modules():
        if isinstance(module, Qwen3_5MoeGatedDeltaNet):
            factor = -module.A_log.detach().float().exp()
            module.register_buffer("negative_exp_A", factor)
    config = model_wrapper.model.config
    config.num_hidden_layers = num_hidden_layers
    batch = 1
    max_seq_len = config.kv_cache_max_len
    kv_num_heads = config.num_key_value_heads
    head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)

    block_size = 32 if segment == 'cpro' else 128
    topK = 16

    # Create dummy inputs. Both Prefill (X90FlashGqaPrefill) and Decode (FlashDecodeCube) derive
    # causal/active bounds on-chip from allQLen (+ effective_length) and do not consume attention_mask.
    input_ids = torch.ones([batch, seq_len], dtype=torch.int32).to(hf_model_device)
    mask_cols = 1 if (segment == 'cpro' and seq_len in (1, 64, 128, 256)) else max_seq_len
    attention_mask = torch.ones([1, 1, seq_len, mask_cols], dtype=torch.float32).to(hf_model_device) * float('-inf')
    position_ids = torch.arange(0, seq_len, dtype=torch.int32).unsqueeze(0).to(hf_model_device)

    past_key_values = create_past_key_values(num_hidden_layers, config, hf_model_device, block_size=block_size)
    new_kv_cache_pos = torch.arange(0, seq_len, dtype=torch.int32).to(hf_model_device)

    embeddings = model_wrapper.model.model.embed_tokens
    with torch.no_grad():
        inputs_embeds = embeddings(input_ids).to(hf_model_device)
    embed_scale = None
    output_path = f'{config_data["model_name"]}_golden_data_{segment}/'
    export_path = f'./glm_export_air_{segment}_{num_hidden_layers}block_{seq_len}'
    if quant_mode == 'enable':
        export_path += '_quant'

    if mode == 'run':
        os.makedirs(output_path, exist_ok=True)
        out_type = np.float32
        input_ids.cpu().numpy().tofile(output_path + 'input_ids.bin')
        position_ids.cpu().numpy().tofile(output_path + 'position_ids.bin')
        attention_mask.cpu().numpy().tofile(output_path + 'attention_mask.bin')
        new_kv_cache_pos.cpu().numpy().tofile(output_path + 'new_kv_cache_pos.bin')
        inputs_embeds.cpu().numpy().tofile(output_path + 'inputs_embeds.bin')
        if embed_scale is not None:
            embed_scale.cpu().numpy().astype(out_type).tofile(output_path + 'embed_scale.bin')
        allQLen = torch.tensor([seq_len], dtype=torch.int64).to(hf_model_device)
        allQLen.cpu().numpy().tofile(output_path + 'allQLen.bin')
        for (i, (k, v)) in enumerate(past_key_values):
            k.cpu().numpy().tofile(output_path + f'past_k_{i}.bin')
            v.cpu().numpy().tofile(output_path + f'past_v_{i}.bin')
        with torch.no_grad():
            if segment == 'first':
                outputs = model_wrapper(input_ids=input_ids, attention_mask=attention_mask[:, :, :seq_len, :], position_ids=position_ids, past_key_values=past_key_values, new_kv_cache_pos=new_kv_cache_pos, use_cache=True, output_attentions=False, output_hidden_states=False, inputs_embeds=inputs_embeds, embed_scale=embed_scale, allQLen=allQLen, topK=topK)
            else:
                outputs = model_wrapper(hidden_states=inputs_embeds.to(torch.float16), new_kv_cache_pos=new_kv_cache_pos, position_ids=position_ids, attention_mask=attention_mask[:, :, :seq_len, :], past_key_values=past_key_values, use_cache=True, output_attentions=False, output_hidden_states=False, output_pos=-1, allQLen=allQLen, topK=topK)
        outputs[0].cpu().numpy().astype(out_type).tofile(output_path + 'golden_logits.bin')
        print('Golden data saved to', output_path)
    elif mode == 'export':
        check_and_delete_folder(export_path)
        allQLen = torch.tensor([seq_len], dtype=torch.int64)
        output_pos = torch.tensor([seq_len], dtype=torch.int32)
        print(model_wrapper)
        torchair.dynamo_export(model=model_wrapper, export_path=export_path, dynamic=False, input_ids=input_ids.to(torch.int32), attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, new_kv_cache_pos=new_kv_cache_pos, output_attentions=False, use_cache=True, inputs_embeds=None, embed_scale=None, output_pos=output_pos, allQLen=allQLen, topK=topK, export_flag=True, linear_update_tensor=torch.zeros([128], dtype=torch.int32), effective_length=torch.tensor([seq_len], dtype=torch.int16))
        print('AIR exported to', export_path)


if __name__ == '__main__':
    hf_model_device = 'cpu'
    hf_model_dtype = torch.float32
    params = sys.argv
    mode = params[1].split('mode=')[1]
    quant_mode = params[2].split('quant_mode=')[1]
    num_hidden_layers = int(params[3].split('num_hidden_layers=')[1])
    seq_len = int(params[4].split('seq_len=')[1])
    topK = int(params[5].split('topK=')[1])
    config_path = params[6].split('config=')[1]
    quant_bits = 8
    for p in params[7:]:
        if p.startswith('quant_bits='):
            quant_bits = int(p.split('quant_bits=')[1])
    with open(config_path, 'r', encoding='utf-8') as f:
        config_data = yaml.safe_load(f)
    hf_model_path = config_data['model_file']
    split_layer = config_data.get('segment_config', {}).get('split_layer', 20)
    argv = {'quanted_pth': config_data.get('quanted_pth', '')}
    embedding_config = {'embedding_in_omc': False, 'mul_twice': False}
    embedding_weight_path = config_data.get('embedding_weight_path')
    embedding_scale_path = config_data.get('embedding_scale_path')
    export_air(hf_model_path=hf_model_path, hf_model_device=hf_model_device, hf_model_dtype=hf_model_dtype, mode=mode, quant_mode=quant_mode, num_hidden_layers=num_hidden_layers, seq_len=seq_len, embedding_config=embedding_config, segment='cpro', split_layer=split_layer, quant_bits=quant_bits, **argv)

    # Export second segment (Cpro)
    # export_air(
    #     hf_model_path=hf_model_path,
    #     hf_model_device=hf_model_device,
    #     hf_model_dtype=hf_model_dtype,
    #     mode=mode,
    #     quant_mode=quant_mode,
    #     num_hidden_layers=num_hidden_layers,
    #     seq_len=seq_len,
    #     embedding_config=embedding_config,
    #     segment='second',
    #     split_layer=split_layer,
    #     quant_bits=quant_bits,
    #     **argv,
    # )
