#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("RepeatKvFp16")
    .FrameworkType(ONNX)
    .OriginOpType("RepeatKvFp16")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
