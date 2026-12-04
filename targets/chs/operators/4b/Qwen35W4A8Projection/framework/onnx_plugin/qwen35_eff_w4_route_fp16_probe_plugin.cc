#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35EffW4RouteFp16Probe(
    const ge::Operator &, ge::Operator &destination)
{
    destination.SetAttr("npu_type", static_cast<int64_t>(1));
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35EffW4RouteFp16Probe")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35EffW4RouteFp16Probe")
    .ParseParamsByOperatorFn(ParseQwen35EffW4RouteFp16Probe);
}  // namespace domi
