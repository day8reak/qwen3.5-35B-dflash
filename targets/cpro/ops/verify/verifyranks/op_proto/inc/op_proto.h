#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(X90Chunk16PredictRanks)
    .INPUT(query, ge::TensorType::ALL())
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .INPUT(log_decay, ge::TensorType::ALL())
    .INPUT(beta, ge::TensorType::ALL())
    .INPUT(initial, ge::TensorType::ALL())
    .INPUT(count, ge::TensorType::ALL())
    .OUTPUT(core, ge::TensorType::ALL())
    .OUTPUT(ranks, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90Chunk16PredictRanks);

REG_OP(X90Chunk16ReplayRanks)
    .INPUT(key, ge::TensorType::ALL())
    .INPUT(value, ge::TensorType::ALL())
    .INPUT(log_decay, ge::TensorType::ALL())
    .INPUT(beta, ge::TensorType::ALL())
    .INPUT(initial, ge::TensorType::ALL())
    .INPUT(count, ge::TensorType::ALL())
    .INPUT(ranks, ge::TensorType::ALL())
    .OUTPUT(state, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(X90Chunk16ReplayRanks);

}

#endif
