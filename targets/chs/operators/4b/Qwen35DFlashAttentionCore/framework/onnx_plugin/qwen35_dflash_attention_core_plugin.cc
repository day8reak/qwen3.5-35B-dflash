#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35DFlashAttentionCore(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35DFlashAttentionCore")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35DFlashAttentionCore")
    .ParseParamsByOperatorFn(ParseQwen35DFlashAttentionCore);
}  // namespace domi
