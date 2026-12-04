#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("MatMulFp16NzTop1Mapped")
    .FrameworkType(ONNX)
    .OriginOpType("MatMulFp16NzTop1Mapped")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
