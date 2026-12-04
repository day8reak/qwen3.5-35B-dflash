#include "register/register.h"

namespace domi {
namespace {
Status ParseQwen35GdnPrefill(const ge::Operator &, ge::Operator &)
{
    // a_log and recurrent state use equal-byte FP16 carriers at the ONNX/OMG
    // boundary.  The custom kernel reinterprets their bytes as FP32.
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35GdnPrefill")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GdnPrefill")
    .ParseParamsByOperatorFn(ParseQwen35GdnPrefill);

REGISTER_CUSTOM_OP("Qwen35GdnPrefillPadded")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GdnPrefillPadded")
    .ParseParamsByOperatorFn(ParseQwen35GdnPrefill);

REGISTER_CUSTOM_OP("Qwen35RecurrentCarrierCopy")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35RecurrentCarrierCopy")
    .ParseParamsByOperatorFn(ParseQwen35GdnPrefill);
}  // namespace domi
