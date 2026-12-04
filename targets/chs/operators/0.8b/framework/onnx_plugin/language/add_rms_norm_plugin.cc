#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("AddRMSNorm")
    .FrameworkType(ONNX)
    .OriginOpType("AddRMSNorm")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
