#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16BatchedAccFp32")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16BatchedAccFp32")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
