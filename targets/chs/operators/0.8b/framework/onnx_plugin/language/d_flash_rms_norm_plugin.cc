#include "register/register.h"

namespace domi {
REGISTER_CUSTOM_OP("DFlashRMSNorm")
    .FrameworkType(ONNX)
    .OriginOpType("DFlashRMSNorm")
    .ParseParamsByOperatorFn(AutoMappingByOpFn);
}  // namespace domi
