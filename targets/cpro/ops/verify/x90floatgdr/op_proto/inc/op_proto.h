#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90FloatGateGdr)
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
    .OP_END_FACTORY_REG(X90FloatGateGdr);

}

#endif
