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

REG_OP(X90QLinearSmallFp32Token)
    .INPUT(x1, ge::TensorType::ALL())
    .INPUT(x2, ge::TensorType::ALL())
    .INPUT(scale, ge::TensorType::ALL())
    .INPUT(pertoken_scale, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90QLinearSmallFp32Token);

REG_OP(X90SharedGateDot)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(w, ge::TensorType::ALL())
    .OUTPUT(y, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90SharedGateDot);

}

#endif
