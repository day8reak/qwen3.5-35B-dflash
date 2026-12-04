#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35DFlashQkvPrepare(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35DFlashQkvPrepare")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35DFlashQkvPrepare")
    .ParseParamsByOperatorFn(ParseQwen35DFlashQkvPrepare);
}  // namespace domi
