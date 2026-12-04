#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35GatedMlpSiluMul(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35GatedMlpSiluMul")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GatedMlpSiluMul")
    .ParseParamsByOperatorFn(ParseQwen35GatedMlpSiluMul);
}  // namespace domi
