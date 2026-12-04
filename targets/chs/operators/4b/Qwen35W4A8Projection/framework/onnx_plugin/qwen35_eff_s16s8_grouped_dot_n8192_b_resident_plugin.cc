#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35EffS16S8GroupedDotN8192BResident(
    const ge::Operator &, ge::Operator &destination)
{
    destination.SetAttr("npu_type", static_cast<int64_t>(1));
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35EffS16S8GroupedDotN8192BResident")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35EffS16S8GroupedDotN8192BResident")
    .ParseParamsByOperatorFn(
        ParseQwen35EffS16S8GroupedDotN8192BResident);
}  // namespace domi
