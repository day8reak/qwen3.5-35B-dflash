#include "register/register.h"

#include <cstdlib>
#include <string>

namespace domi {
namespace {
bool ParseOptionalIntAttribute(
    const std::string &attributes,
    const std::string &attributeName,
    int64_t defaultValue,
    int64_t &value)
{
    const std::string encodedName = "\"" + attributeName + "\"";
    const size_t name = attributes.find(encodedName);
    if (name == std::string::npos) {
        value = defaultValue;
        return true;
    }
    const size_t objectBegin = attributes.rfind('{', name);
    const size_t objectEnd = attributes.find('}', name);
    if (objectBegin == std::string::npos ||
        objectEnd == std::string::npos) {
        return false;
    }
    const size_t integerKey = attributes.find("\"i\"", objectBegin);
    if (integerKey == std::string::npos || integerKey > objectEnd) {
        // ONNX/proto3 omits the integer payload for an explicit zero.
        value = 0;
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

Status ParseQwen35FullAttentionCore(const ge::Operator &source, ge::Operator &destination)
{
    ge::AscendString encoded;
    if (ge::GRAPH_SUCCESS != source.GetAttr("attribute", encoded)) {
        return domi::FAILED;
    }
    const std::string attributes(encoded.GetString());
    const size_t name = attributes.find("\"logical_past_steps\"");
    if (name == std::string::npos) {
        return domi::FAILED;
    }
    const size_t objectBegin = attributes.rfind('{', name);
    const size_t objectEnd = attributes.find('}', name);
    if (objectBegin == std::string::npos || objectEnd == std::string::npos) {
        return domi::FAILED;
    }
    const size_t integerKey = attributes.find("\"i\"", objectBegin);
    if (integerKey == std::string::npos || integerKey > objectEnd) {
        // ONNX uses proto3: an explicitly supplied int64 value of zero is
        // omitted from its JSON representation.  The attribute name and
        // integer type remain present, so the protobuf default is exactly 0.
        destination.SetAttr("logical_past_steps", static_cast<int64_t>(0));
        return domi::SUCCESS;
    }
    const size_t colon = attributes.find(':', integerKey);
    if (colon == std::string::npos || colon > objectEnd) {
        return domi::FAILED;
    }
    const char *begin = attributes.c_str() + colon + 1;
    char *end = nullptr;
    const long long value = std::strtoll(begin, &end, 10);
    if (end == begin || end > attributes.c_str() + objectEnd) {
        return domi::FAILED;
    }
    destination.SetAttr("logical_past_steps", static_cast<int64_t>(value));
    return domi::SUCCESS;
}

Status ParseQwen35FullAttentionWindowCore(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}

Status ParseQwen35FullAttentionWindowDeltaCore(const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}

Status ParseQwen35FullAttentionWindowDeltaT16Core(
    const ge::Operator &, ge::Operator &)
{
    return domi::SUCCESS;
}

Status ParseQwen35FullAttentionWindowDeltaPaddedCore(
    const ge::Operator &source, ge::Operator &destination)
{
    ge::AscendString encoded;
    if (ge::GRAPH_SUCCESS != source.GetAttr("attribute", encoded)) {
        destination.SetAttr("query_head_start", static_cast<int64_t>(0));
        destination.SetAttr("query_head_count", static_cast<int64_t>(16));
        return domi::SUCCESS;
    }
    const std::string attributes(encoded.GetString());
    int64_t queryHeadStart = 0;
    int64_t queryHeadCount = 16;
    int64_t exactScheduleMode = 0;
    if (!ParseOptionalIntAttribute(
            attributes, "query_head_start", 0, queryHeadStart) ||
        !ParseOptionalIntAttribute(
            attributes, "query_head_count", 16, queryHeadCount) ||
        !ParseOptionalIntAttribute(
            attributes, "exact_schedule_mode", 0, exactScheduleMode)) {
        return domi::FAILED;
    }
    if ((exactScheduleMode != 0 && exactScheduleMode != 1) ||
        (exactScheduleMode == 1 &&
         (queryHeadStart != 0 || queryHeadCount != 16))) {
        return domi::FAILED;
    }
    destination.SetAttr("query_head_start", queryHeadStart);
    destination.SetAttr("query_head_count", queryHeadCount);
    destination.SetAttr("exact_schedule_mode", exactScheduleMode);
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35FullAttentionCore")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35FullAttentionCore")
    .ParseParamsByOperatorFn(ParseQwen35FullAttentionCore);

REGISTER_CUSTOM_OP("Qwen35FullAttentionWindowCore")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35FullAttentionWindowCore")
    .ParseParamsByOperatorFn(ParseQwen35FullAttentionWindowCore);

REGISTER_CUSTOM_OP("Qwen35FullAttentionWindowDeltaCore")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35FullAttentionWindowDeltaCore")
    .ParseParamsByOperatorFn(ParseQwen35FullAttentionWindowDeltaCore);

REGISTER_CUSTOM_OP("Qwen35FullAttentionWindowDeltaT16Core")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35FullAttentionWindowDeltaT16Core")
    .ParseParamsByOperatorFn(ParseQwen35FullAttentionWindowDeltaT16Core);

REGISTER_CUSTOM_OP("Qwen35FullAttentionWindowDeltaPaddedCore")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35FullAttentionWindowDeltaPaddedCore")
    .ParseParamsByOperatorFn(
        ParseQwen35FullAttentionWindowDeltaPaddedCore);
}  // namespace domi
