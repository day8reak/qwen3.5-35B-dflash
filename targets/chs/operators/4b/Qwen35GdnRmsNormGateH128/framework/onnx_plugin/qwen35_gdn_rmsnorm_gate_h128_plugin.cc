#include "register/register.h"

#include <cstdlib>
#include <string>

namespace domi {
namespace {
Status ParseQwen35GdnRmsNormGateH128(
    const ge::Operator &source,
    ge::Operator &destination)
{
    ge::AscendString encoded;
    if (ge::GRAPH_SUCCESS != source.GetAttr("attribute", encoded)) {
        destination.SetAttr("core_scale_log2", static_cast<int64_t>(0));
        return domi::SUCCESS;
    }
    const std::string attributes(encoded.GetString());
    const size_t name = attributes.find("\"core_scale_log2\"");
    if (name == std::string::npos) {
        destination.SetAttr("core_scale_log2", static_cast<int64_t>(0));
        return domi::SUCCESS;
    }
    const size_t objectBegin = attributes.rfind('{', name);
    const size_t objectEnd = attributes.find('}', name);
    if (objectBegin == std::string::npos || objectEnd == std::string::npos) {
        return domi::FAILED;
    }
    const size_t integerKey = attributes.find("\"i\"", objectBegin);
    int64_t value = 0;
    if (integerKey != std::string::npos && integerKey <= objectEnd) {
        const size_t colon = attributes.find(':', integerKey);
        if (colon == std::string::npos || colon > objectEnd) {
            return domi::FAILED;
        }
        const char *begin = attributes.c_str() + colon + 1;
        char *end = nullptr;
        const long long parsed = std::strtoll(begin, &end, 10);
        if (end == begin || end > attributes.c_str() + objectEnd) {
            return domi::FAILED;
        }
        value = static_cast<int64_t>(parsed);
    }
    if (value != 0 && value != 10) {
        return domi::FAILED;
    }
    destination.SetAttr("core_scale_log2", value);
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35GdnRmsNormGateH128")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35GdnRmsNormGateH128")
    .ParseParamsByOperatorFn(ParseQwen35GdnRmsNormGateH128);
}  // namespace domi
