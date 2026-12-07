#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90VerifyFlatAttention16)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .INPUT(mask, ge::TensorType::ALL())
    .INPUT(pages, ge::TensorType::ALL())
    .INPUT(length, ge::TensorType::ALL())
    .OUTPUT(context, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90VerifyFlatAttention16);

}

#endif
