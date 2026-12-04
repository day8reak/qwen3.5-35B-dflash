#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35Top1T16Vocab(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35Top1T16Vocab")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35Top1T16Vocab")
    .ParseParamsByOperatorFn(ParseQwen35Top1T16Vocab);
}  // namespace domi
