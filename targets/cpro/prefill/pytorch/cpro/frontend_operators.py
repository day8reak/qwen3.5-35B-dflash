from pathlib import Path
import sys
from zipfile import ZipFile

import torch
import yaml

STANDARD = {'npu_dynamic_quant','npu_grouped_matmul','npu_moe_finalize_routing','npu_moe_gating_top_k_softmax','npu_moe_init_routing_v2','npu_quant_matmul','npu_swiglu'}
CUSTOM = [
    'npu_cache_update_(Tensor(a!) self, Tensor updates, Tensor target_block, Tensor offset_in_block) -> Tensor(a!)',
    'adn_rms_norm(Tensor self, Tensor gamma, float epsilon=1e-6) -> (Tensor, Tensor)',
    'adn_fused_infer_attention(Tensor query, Tensor[] key, Tensor[] value, *, Tensor? pse_shift=None, Tensor? atten_mask=None, int[]? actual_seq_lengths_q=None, int[]? actual_seq_lengths_kv=None, Tensor? dequant_scale1=None, Tensor? quant_scale1=None, Tensor? dequant_scale2=None, Tensor? quant_scale2=None, Tensor? quant_offset2=None, Tensor? antiquant_scale=None, Tensor? antiquant_offset=None, Tensor? block_table=None, Tensor? kv_padding_size=None, Tensor? all_seq_lengths_q=None, int num_heads=1, float scale_value=1., str input_layout="BSH", int num_key_value_heads=0, int block_size=0, int inner_precise=1) -> Tensor',
    'npu_chunk_gated_delta_rule(Tensor query, Tensor key, Tensor value, *, Tensor g, Tensor beta, int chunk_size=64, Tensor? initial_state=None, Tensor? effective_length=None, bool output_final_state=False, bool use_qk_l2norm_in_kernel=False) -> (Tensor, Tensor)'
]
def define_schemas():
    global library
    library=torch.library.Library('npu','FRAGMENT')
    import os
    wheel_path=Path(os.environ['TORCH_NPU_WHEEL'])
    with ZipFile(wheel_path) as wheel:
        doc=yaml.load(wheel.read('torch_npu/csrc/aten/npu_native_functions_by_codegen.yaml'), Loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader))
    standard=[r['func'] for r in doc['custom'] if r['func'].split('(')[0] in STANDARD]
    assert len(standard)==len(STANDARD)
    for schema in standard+CUSTOM:
        library.define(schema)
def bind_python_names():
    module=sys.modules['torch_npu']
    for name in STANDARD|{s.split('(')[0] for s in CUSTOM}:
        setattr(module,name,getattr(torch.ops.npu,name))
