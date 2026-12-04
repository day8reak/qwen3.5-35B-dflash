#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35EffS16S8RouteProbe(
    const ge::Operator &, ge::Operator &destination)
{
    destination.SetAttr("npu_type", static_cast<int64_t>(1));
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35EffS16S8RouteProbe")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35EffS16S8RouteProbe")
    .ParseParamsByOperatorFn(ParseQwen35EffS16S8RouteProbe);
}  // namespace domi
