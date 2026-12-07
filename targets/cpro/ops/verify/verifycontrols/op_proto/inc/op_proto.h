#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90VerifyAccept16)
    .INPUT(target_ids, ge::TensorType::ALL())
    .INPUT(input_ids, ge::TensorType::ALL())
    .INPUT(valid, ge::TensorType::ALL())
    .OUTPUT(accepted, ge::TensorType::ALL())
    .OUTPUT(following, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90VerifyAccept16);

REG_OP(X90VerifyRoute16)
    .INPUT(ids, ge::TensorType::ALL())
    .OUTPUT(counts, ge::TensorType::ALL())
    .OUTPUT(ranks, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90VerifyRoute16);

}

#endif
