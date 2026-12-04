#include "register/register.h"

#include <cstdlib>
#include <string>

namespace domi {
namespace {
constexpr int64_t kDefaultGroupSize = 128;

Status ParseQwen35W4A8Projection(const ge::Operator &source, ge::Operator &destination)
{
    // The locked Kirin OMG frontend serializes custom ONNX attributes into a
    // single JSON string named "attribute".  Preserve the public host knob
    // instead of silently relying on the OpDef default.
    ge::AscendString encoded;
    if (ge::GRAPH_SUCCESS != source.GetAttr("attribute", encoded)) {
        destination.SetAttr("group_size", kDefaultGroupSize);
        return domi::SUCCESS;
    }
    const std::string attributes(encoded.GetString());
    const size_t name = attributes.find("\"group_size\"");
    if (name == std::string::npos) {
        destination.SetAttr("group_size", kDefaultGroupSize);
        return domi::SUCCESS;
    }
    const size_t objectBegin = attributes.rfind('{', name);
    const size_t objectEnd = attributes.find('}', name);
    if (objectBegin == std::string::npos || objectEnd == std::string::npos) {
        return domi::FAILED;
    }
    const size_t integerKey = attributes.find("\"i\"", objectBegin);
    if (integerKey == std::string::npos || integerKey > objectEnd) {
        return domi::FAILED;
    }
    const size_t colon = attributes.find(':', integerKey);
    if (colon == std::string::npos || colon > objectEnd) {
        return domi::FAILED;
    }
    const char *begin = attributes.c_str() + colon + 1;
    char *end = nullptr;
    const long long parsed = std::strtoll(begin, &end, 10);
    if (end == begin || end > attributes.c_str() + objectEnd || parsed <= 0) {
        return domi::FAILED;
    }
    destination.SetAttr("group_size", static_cast<int64_t>(parsed));
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35W4A8Projection")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35W4A8Projection")
    .ParseParamsByOperatorFn(ParseQwen35W4A8Projection);

REGISTER_CUSTOM_OP("Qwen35W4A8ProjectionScaled")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35W4A8ProjectionScaled")
    .ParseParamsByOperatorFn(ParseQwen35W4A8Projection);
}  // namespace domi
