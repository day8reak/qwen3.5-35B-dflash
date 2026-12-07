#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90VerifyQueryGate16)
    .INPUT(projected, ge::TensorType::ALL())
    .OUTPUT(query, ge::TensorType::ALL())
    .OUTPUT(gate, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90VerifyQueryGate16);

}

#endif
