#include "qwen3_5_35b_a3b_w4a8.h"
#include "core/component/sampler/sampler.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace model = qwen3_5_35b_a3b_w4a8;
namespace lm = cann_local_lm::engine;

static std::vector<int32_t> ReadPrompt(const char* path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size % sizeof(int32_t) || size > 131072 * static_cast<std::streamoff>(sizeof(int32_t)))
        throw std::invalid_argument("Expected 1..131072 little-endian int32 token IDs");
    std::vector<int32_t> ids(static_cast<std::size_t>(size) / sizeof(int32_t));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(ids.data()), size)) throw std::runtime_error("Cannot read prompt");
    if (std::any_of(ids.begin(), ids.end(), [](int32_t id) { return id < 0 || id >= model::kVocabulary; }))
        throw std::invalid_argument("Token ID out of vocabulary");
    return ids;
}

int main(int argc, char** argv)
{
    if (argc != 7) {
        std::cerr << "Usage: generate prefill.omc prefill-weights decode.omc decode-weights prompt.i32 max-new-tokens\n";
        return 2;
    }
    try {
        const auto prompt = ReadPrompt(argv[5]);
        const std::string requested(argv[6]);
        std::size_t parsed = 0;
        const int count = std::stoi(requested, &parsed);
        if (count < 1 || parsed != requested.size()) throw std::invalid_argument("Invalid max-new-tokens");
        std::size_t limit = static_cast<std::size_t>(count);
        lm::Sampler sampler(model::kVocabulary);
        lm::SamplingParams greedy;
        std::vector<lm::TokenId> output;
        model::RequestState state;
        auto sample = [&](model::TargetGraph& graph) {
            lm::TokenId token;
            if (!sampler.Sample(graph.Logits(), 0, greedy, output, &token).ok())
                throw std::runtime_error("Cannot sample logits");
            output.push_back(token);
            std::cout << "TOKEN " << token << std::endl;
            return output.size() >= limit || token == 248044 || token == 248046;
        };

        {
            model::TargetGraph prefill(argv[1], argv[2], model::kAutoRows, state);
            if (prompt.size() > static_cast<std::size_t>(prefill.Context()))
                throw std::invalid_argument("Prompt exceeds Prefill context length");
            limit = std::min<std::size_t>(count, static_cast<std::size_t>(prefill.Context()) - prompt.size() + 1);
            const std::size_t width = static_cast<std::size_t>(prefill.Rows());
            for (std::size_t offset = 0; offset < prompt.size(); offset += width) {
                const int valid = static_cast<int>(std::min<std::size_t>(width, prompt.size() - offset));
                const bool last_chunk = (offset + static_cast<std::size_t>(valid) >= prompt.size());
                prefill.Forward(prompt.data() + offset, valid, 1, last_chunk);
            }
            if (sample(prefill)) return 0;
        }
        model::TargetGraph decode(argv[3], argv[4], 1, state);
        limit = std::min<std::size_t>(limit, static_cast<std::size_t>(decode.Context()) - prompt.size() + 1);
        while (output.size() < limit) {
            const auto next_input = static_cast<int32_t>(output.back());
            decode.Forward(&next_input, 1);
            if (sample(decode)) break;
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
