#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(ConvStateWindow)
    .INPUT(joined, ge::TensorType::ALL())
    .INPUT(effective_length, ge::TensorType::ALL())
    .OUTPUT(state, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(ConvStateWindow);

}

#endif
