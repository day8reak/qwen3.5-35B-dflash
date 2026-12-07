#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90GdrDecayFp32)
    .INPUT(a, ge::TensorType::ALL())
    .INPUT(dt_bias, ge::TensorType::ALL())
    .INPUT(negative_exp_A, ge::TensorType::ALL())
    .OUTPUT(g, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90GdrDecayFp32);

}

#endif
