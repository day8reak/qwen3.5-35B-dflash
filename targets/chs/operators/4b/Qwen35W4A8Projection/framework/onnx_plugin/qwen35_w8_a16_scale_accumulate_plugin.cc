#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35W8A16ScaleAccumulate(
    const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35W8A16ScaleAccumulate")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35W8A16ScaleAccumulate")
    .ParseParamsByOperatorFn(ParseQwen35W8A16ScaleAccumulate);
}  // namespace domi
