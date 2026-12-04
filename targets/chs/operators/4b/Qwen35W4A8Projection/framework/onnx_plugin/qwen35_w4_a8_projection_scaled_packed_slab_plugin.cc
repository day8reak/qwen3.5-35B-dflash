#include "register/register.h"

#include <cstdlib>
#include <string>

namespace domi {
namespace {
enum class ParseResult {
    kMissing,
    kInvalid,
    kPresent,
};

constexpr long long kOnnxAttributeTypeInt = 2;

bool ParseObjectIntegerField(const std::string &attributes,
                             size_t objectBegin, size_t objectEnd,
                             const char *fieldName, long long &value)
{
    const std::string key = std::string("\"") + fieldName + "\"";
    const size_t field = attributes.find(key, objectBegin);
    if (field == std::string::npos || field > objectEnd) {
        return false;
    }
    const size_t colon = attributes.find(':', field);
    if (colon == std::string::npos || colon > objectEnd) {
        return false;
    }
    const char *begin = attributes.c_str() + colon + 1U;
    char *end = nullptr;
    const long long parsed = std::strtoll(begin, &end, 10);
    if (end == begin || end > attributes.c_str() + objectEnd) {
        return false;
    }
    value = parsed;
    return true;
}

ParseResult ParseInteger(const std::string &attributes,
                         const char *attributeName, int64_t &value)
{
    const std::string key = std::string("\"") + attributeName + "\"";
    const size_t name = attributes.find(key);
    if (name == std::string::npos) {
        return ParseResult::kMissing;
    }
    const size_t objectBegin = attributes.rfind('{', name);
    const size_t objectEnd = attributes.find('}', name);
    if (objectBegin == std::string::npos || objectEnd == std::string::npos) {
        return ParseResult::kInvalid;
    }
    long long attributeType = 0;
    if (!ParseObjectIntegerField(attributes, objectBegin, objectEnd,
                                 "type", attributeType) ||
        attributeType != kOnnxAttributeTypeInt) {
        return ParseResult::kInvalid;
    }

    long long parsed = 0;
    if (!ParseObjectIntegerField(attributes, objectBegin, objectEnd,
                                 "i", parsed)) {
        // AttributeProto.i is an int64 proto3 scalar. Its valid zero value is
        // omitted by the ONNX-to-JSON bridge, while name and type=INT remain.
        // Decode only that typed omission as the protobuf default zero.
        value = 0;
        return ParseResult::kPresent;
    }
    value = static_cast<int64_t>(parsed);
    return ParseResult::kPresent;
}

Status ParseQwen35W4A8ProjectionScaledPackedSlab(
    const ge::Operator &source, ge::Operator &destination)
{
    ge::AscendString encoded;
    if (ge::GRAPH_SUCCESS != source.GetAttr("attribute", encoded)) {
        return domi::FAILED;
    }
    const std::string attributes(encoded.GetString());
    constexpr const char *kRequired[] = {
        "k", "n", "weight_offset_bytes", "bias_offset_bytes",
        "deq_offset_bytes"};
    for (const char *name : kRequired) {
        int64_t value = 0;
        if (ParseInteger(attributes, name, value) != ParseResult::kPresent) {
            return domi::FAILED;
        }
        destination.SetAttr(name, value);
    }
    int64_t groupSize = 128;
    const ParseResult groupResult =
        ParseInteger(attributes, "group_size", groupSize);
    if (groupResult == ParseResult::kInvalid) {
        return domi::FAILED;
    }
    destination.SetAttr("group_size", groupSize);
    return domi::SUCCESS;
}
}  // namespace

REGISTER_CUSTOM_OP("Qwen35W4A8ProjectionScaledPackedSlab")
    .FrameworkType(ONNX)
    .OriginOpType("Qwen35W4A8ProjectionScaledPackedSlab")
    .ParseParamsByOperatorFn(
        ParseQwen35W4A8ProjectionScaledPackedSlab);
}  // namespace domi
