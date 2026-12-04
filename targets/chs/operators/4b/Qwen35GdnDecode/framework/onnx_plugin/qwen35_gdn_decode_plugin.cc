#include "register/register.h"

#include <cstdlib>
#include <string>

namespace domi {
namespace {
bool ParseIntegerAttribute(
    const std::string &attributes,
    const char *attributeName,
    int64_t defaultValue,
    int64_t &value)
{
    const std::string key = std::string("\"") + attributeName + "\"";
    const size_t name = attributes.find(key);
    if (name == std::string::npos) {
        value = defaultValue;
        return true;
    }
    const size_t objectBegin = attributes.rfind('{', name);
    const size_t objectEnd = attributes.find('}', name);
    if (objectBegin == std::string::npos || objectEnd == std::string::npos) {
        return false;
    }
    // ONNX's JSON printer places a non-default integer field before `name`
    // (for example {"i":2,"name":"recurrent_mode",...}). Search the whole
    // attribute object rather than only the suffix following the name.
    const size_t integerKey = attributes.find("\"i\"", objectBegin);
    if (integerKey == std::string::npos || integerKey > objectEnd) {
        value = defaultValue;
        return true;
    }
    const size_t colon = attributes.find(':', integerKey);
    if (colon == std::string::npos || colon > objectEnd) {
        return false;
    }
    const char *begin = attributes.c_str() + colon + 1;
    char *end = nullptr;
    const long long parsed = std::strtoll(begin, &end, 10);
    if (end == begin || end > attributes.c_str() + objectEnd) {
        return false;
    }
    value = static_cast<int64_t>(parsed);
    return true;
}

Status ParseQwen35GdnDecode(
    const ge::Operator &source,
    ge::Operator &destination)
{
    // This DDK's ONNX custom-node frontend fixes custom ports to FP16/NCHW.
    // The OMC wrapper therefore uses explicitly sized FP16 bit carriers for
    // the two FP32 buffers. Custom ONNX attributes arrive as one encoded JSON
    // string named "attribute" and must be copied explicitly into the GE op.
    ge::AscendString encoded;
    if (ge::GRAPH_SUCCESS != source.GetAttr("attribute", encoded)) {
        destination.SetAttr("core_scale_log2", static_cast<int64_t>(0));
        destination.SetAttr("recurrent_mode", static_cast<int64_t>(1));
        return domi::SUCCESS;
    }
    const std::string attributes(encoded.GetString());
    int64_t coreScaleLog2 = 0;
    int64_t recurrentMode = 1;
    if (!ParseIntegerAttribute(
            attributes, "core_scale_log2", 0, coreScaleLog2) ||
        !ParseIntegerAttribute(
            attributes, "recurrent_mode", 1, recurrentMode)) {
        return domi::FAILED;
    }
    if ((coreScaleLog2 != 0 && coreScaleLog2 != 10) ||
        recurrentMode < 0 || recurrentMode > 26 ||
        recurrentMode == 23 || recurrentMode == 24) {
        return domi::FAILED;
    }
    destination.SetAttr("core_scale_log2", coreScaleLog2);
    destination.SetAttr("recurrent_mode", recurrentMode);
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35GdnDecode")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GdnDecode")
    .ParseParamsByOperatorFn(ParseQwen35GdnDecode);

REGISTER_CUSTOM_OP("Qwen35GdnDecodePadded")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GdnDecodePadded")
    .ParseParamsByOperatorFn(ParseQwen35GdnDecode);

REGISTER_CUSTOM_OP("Qwen35GdnDecodeRmsNormGateH128")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GdnDecodeRmsNormGateH128")
    .ParseParamsByOperatorFn(ParseQwen35GdnDecode);
}  // namespace domi
