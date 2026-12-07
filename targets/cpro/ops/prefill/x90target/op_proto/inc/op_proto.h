#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(AdnFusedInferAttention)
    .INPUT(query, ge::TensorType::ALL())
    .DYNAMIC_INPUT(key, ge::TensorType::ALL())
    .DYNAMIC_INPUT(value, ge::TensorType::ALL())
    .OPTIONAL_INPUT(pse_shift, ge::TensorType::ALL())
    .OPTIONAL_INPUT(atten_mask, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths_q, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths_kv, ge::TensorType::ALL())
    .OPTIONAL_INPUT(dequant_scale1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_scale1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(dequant_scale2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_scale2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(quant_offset2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(antiquant_scale, ge::TensorType::ALL())
    .OPTIONAL_INPUT(antiquant_offset, ge::TensorType::ALL())
    .OPTIONAL_INPUT(block_table, ge::TensorType::ALL())
    .OPTIONAL_INPUT(kv_padding_size, ge::TensorType::ALL())
    .OPTIONAL_INPUT(all_seq_lengths_q, ge::TensorType::ALL())
    .OPTIONAL_INPUT(actual_seq_lengths_q_back, ge::TensorType::ALL())
    .OUTPUT(attention_out, ge::TensorType::ALL())
    .REQUIRED_ATTR(num_heads, Int)
    .ATTR(scale_value, Float, 1)
    .ATTR(input_layout, String, "BSH")
    .ATTR(num_key_value_heads, Int, 0)
    .ATTR(block_size, Int, 0)
    .ATTR(inner_precise, Int, 1)
    .OP_END_FACTORY_REG(AdnFusedInferAttention);

REG_OP(Bitcast)
    .INPUT(x, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(Bitcast);

REG_OP(CacheUpdate)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(updates, ge::TensorType::ALL())
    .INPUT(targetBlock, ge::TensorType::ALL())
    .INPUT(offsetInBlock, ge::TensorType::ALL())
    .OUTPUT(x, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(CacheUpdate);

REG_OP(ChunkGatedDeltaRule)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .INPUT(g, ge::TensorType::ALL())
    .INPUT(beta, ge::TensorType::ALL())
    .INPUT(initial_state, ge::TensorType::ALL())
    .INPUT(effective_length, ge::TensorType::ALL())
    .OUTPUT(core_attn, ge::TensorType::ALL())
    .OUTPUT(last_recurrent_state, ge::TensorType::ALL())
    .REQUIRED_ATTR(chunk_size, Int)
    .REQUIRED_ATTR(output_final_state, Int)
    .REQUIRED_ATTR(use_qk_l2norm_in_kernel, Int)
    .OP_END_FACTORY_REG(ChunkGatedDeltaRule);

REG_OP(DynamicQuant)
    .INPUT(x, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OUTPUT(scale, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(DynamicQuant);

REG_OP(GroupedMatmulV555)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(weight, ge::TensorType::ALL())
    .INPUT(scale, ge::TensorType::ALL())
    .INPUT(group_list, ge::TensorType::ALL())
    .INPUT(per_token_scale, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(GroupedMatmulV555);

REG_OP(MoeFinalizeRoutingV2)
    .INPUT(expanded_x, ge::TensorType::ALL())
    .INPUT(expanded_row_idx, ge::TensorType::ALL())
    .OPTIONAL_INPUT(x1, ge::TensorType::ALL())
    .OPTIONAL_INPUT(x2, ge::TensorType::ALL())
    .OPTIONAL_INPUT(bias, ge::TensorType::ALL())
    .OPTIONAL_INPUT(scales, ge::TensorType::ALL())
    .OPTIONAL_INPUT(expert_idx, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .ATTR(drop_pad_mode, Int, 0)
    .OP_END_FACTORY_REG(MoeFinalizeRoutingV2);

REG_OP(MoeGatingTopKSoftmax)
    .INPUT(x, ge::TensorType::ALL())
    .OPTIONAL_INPUT(finished, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OUTPUT(expertIdx, ge::TensorType::ALL())
    .OUTPUT(rowIdx, ge::TensorType::ALL())
    .REQUIRED_ATTR(k, Int)
    .OP_END_FACTORY_REG(MoeGatingTopKSoftmax);

REG_OP(MoeInitRoutingV3)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(expert_idx, ge::TensorType::ALL())
    .OPTIONAL_INPUT(scale, ge::TensorType::ALL())
    .OPTIONAL_INPUT(offset, ge::TensorType::ALL())
    .OUTPUT(expanded_x, ge::TensorType::ALL())
    .OUTPUT(expanded_row_idx, ge::TensorType::ALL())
    .OUTPUT(expert_tokens_count_or_cumsum, ge::TensorType::ALL())
    .OUTPUT(expanded_scale, ge::TensorType::ALL())
    .ATTR(active_num, Int, -1)
    .ATTR(expert_capacity, Int, -1)
    .ATTR(expert_num, Int, -1)
    .ATTR(drop_pad_mode, Int, 0)
    .ATTR(expert_tokens_num_type, Int, 0)
    .ATTR(expert_tokens_num_flag, Bool, false)
    .ATTR(quant_mode, Int, -1)
    .ATTR(active_expert_range, ListInt, {0,0})
    .ATTR(row_idx_type, Int, 0)
    .OP_END_FACTORY_REG(MoeInitRoutingV3);

REG_OP(QuantBatchMatmulV4444)
    .INPUT(x1, ge::TensorType::ALL())
    .INPUT(x2, ge::TensorType::ALL())
    .INPUT(scale, ge::TensorType::ALL())
    .INPUT(pertoken_scale, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(QuantBatchMatmulV4444);

REG_OP(ReduceSumCpro)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(axes, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .REQUIRED_ATTR(keep_dims, Int)
    .OP_END_FACTORY_REG(ReduceSumCpro);

REG_OP(RmsnormPatch)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(gamma, ge::TensorType::ALL())
    .OUTPUT(z, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(RmsnormPatch);

REG_OP(SiluPatch)
    .INPUT(x, ge::TensorType::ALL())
    .OUTPUT(z, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(SiluPatch);

REG_OP(SoftplusPatch)
    .INPUT(x, ge::TensorType::ALL())
    .OUTPUT(z, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(SoftplusPatch);

}

#endif
