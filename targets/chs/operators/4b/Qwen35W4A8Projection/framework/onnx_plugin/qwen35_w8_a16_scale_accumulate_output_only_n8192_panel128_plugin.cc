#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35W8A16ScaleAccumulateOutputOnlyN8192Panel128(
    const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP(
    "Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel128")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel128")
    .ParseParamsByOperatorFn(
        ParseQwen35W8A16ScaleAccumulateOutputOnlyN8192Panel128);
}  // namespace domi
