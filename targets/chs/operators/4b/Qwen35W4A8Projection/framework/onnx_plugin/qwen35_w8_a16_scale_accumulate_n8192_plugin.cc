#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35W8A16ScaleAccumulateN8192(
    const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35W8A16ScaleAccumulateN8192")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35W8A16ScaleAccumulateN8192")
    .ParseParamsByOperatorFn(ParseQwen35W8A16ScaleAccumulateN8192);
}  // namespace domi
