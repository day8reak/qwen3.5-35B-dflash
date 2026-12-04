#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35Top1M1Vocab(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35Top1M1Vocab")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35Top1M1Vocab")
    .ParseParamsByOperatorFn(ParseQwen35Top1M1Vocab);
}  // namespace domi
