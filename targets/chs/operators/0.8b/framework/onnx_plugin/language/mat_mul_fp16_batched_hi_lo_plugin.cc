#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16BatchedHiLo")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16BatchedHiLo")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
