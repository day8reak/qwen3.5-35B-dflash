#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90VerifyRoutedTop8)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(weight, ge::TensorType::ALL())
    .INPUT(scale, ge::TensorType::ALL())
    .INPUT(expert_ids, ge::TensorType::ALL())
    .INPUT(per_token_scale, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90VerifyRoutedTop8);

}

#endif
