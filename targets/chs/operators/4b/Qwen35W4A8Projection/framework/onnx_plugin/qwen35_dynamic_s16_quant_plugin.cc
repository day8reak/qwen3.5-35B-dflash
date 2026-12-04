#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35DynamicS16Quant(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35DynamicS16Quant")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35DynamicS16Quant")
    .ParseParamsByOperatorFn(ParseQwen35DynamicS16Quant);
}  // namespace domi
