#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16NzTopK16")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16NzTopK16")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
