#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90WeightedExpertSum)
    .INPUT(expanded, ge::TensorType::ALL())
    .INPUT(mapping, ge::TensorType::ALL())
    .INPUT(scales, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90WeightedExpertSum);

}

#endif
