#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16NzTop1")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16NzTop1")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
