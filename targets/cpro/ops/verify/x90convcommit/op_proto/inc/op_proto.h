#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90VerifyConvCommit16)
    .INPUT(projected, ge::TensorType::ALL())
    .INPUT(history, ge::TensorType::ALL())
    .INPUT(count, ge::TensorType::ALL())
    .OUTPUT(committed, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90VerifyConvCommit16);

}

#endif
