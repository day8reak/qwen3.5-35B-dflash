#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MulFp16")
    .FrameworkType(ONNX)
    .OriginOpType("MulFp16")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
