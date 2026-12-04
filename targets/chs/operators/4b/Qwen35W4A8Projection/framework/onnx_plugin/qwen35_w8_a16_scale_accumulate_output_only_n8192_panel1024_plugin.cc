#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024(
    const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP(
    "Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024")
    .FrameworkType(ONNX)
    .OriginOpType(
        "Qwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024")
    .ParseParamsByOperatorFn(
        ParseQwen35W8A16ScaleAccumulateOutputOnlyN8192Panel1024);
}  // namespace domi
