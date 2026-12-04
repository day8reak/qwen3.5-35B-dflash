#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16BatchedExactFp32")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16BatchedExactFp32")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
