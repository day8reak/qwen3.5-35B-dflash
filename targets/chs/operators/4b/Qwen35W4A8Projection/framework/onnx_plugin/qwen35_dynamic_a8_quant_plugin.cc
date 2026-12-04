#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35DynamicA8Quant(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35DynamicA8Quant")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35DynamicA8Quant")
    .ParseParamsByOperatorFn(ParseQwen35DynamicA8Quant);
}  // namespace domi
