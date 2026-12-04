#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35EffW4RouteProbe(
    const ge::Operator &, ge::Operator &destination)
{
    // FixpipeReadConfig::ReadPlatformConfig maps npu_type=1 to the efficient
    // core.  Keep the routing decision explicit so raw HIAI attribution can
    // distinguish this node from the DAV-L311 general core.
    destination.SetAttr("npu_type", static_cast<int64_t>(1));
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35EffW4RouteProbe")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35EffW4RouteProbe")
    .ParseParamsByOperatorFn(ParseQwen35EffW4RouteProbe);
}  // namespace domi
