#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16AccFp32")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16AccFp32")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
