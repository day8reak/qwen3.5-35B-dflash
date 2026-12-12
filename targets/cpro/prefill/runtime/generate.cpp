#include "qwen3_5_35b_a3b_w4a8.h"
#include "core/component/sampler/sampler.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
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

static int ReadCount(const char* value)
{
    const std::string requested(value);
    std::size_t parsed = 0;
    const int count = std::stoi(requested, &parsed);
    if (count < 1 || parsed != requested.size()) throw std::invalid_argument("Invalid max-new-tokens");
    return count;
}

int main(int argc, char** argv)
{
    const bool resident = argc > 1 && std::string(argv[1]) == "--resident";
    if ((resident && argc < 5) || (!resident && argc != 7)) {
        std::cerr << "Usage: generate prefill.omc prefill-weights decode.omc decode-weights prompt.i32 max-new-tokens\n"
                  << "       generate --resident paired-directory max-new-tokens prompt.i32 [prompt.i32 ...]\n";
        return 2;
    }
    try {
        const int count = ReadCount(resident ? argv[3] : argv[6]);
        const std::string directory = resident ? argv[2] : "";
        const std::string prePath = resident ? directory + "/prefill.omc" : argv[1];
        const std::string preWeights = resident ? directory + "/weight" : argv[2];
        const std::string decPath = resident ? directory + "/decode.omc" : argv[3];
        const std::string decWeights = resident ? preWeights : argv[4];
        if (resident && !std::ifstream(preWeights + "/weight_0.weight", std::ios::binary))
            throw std::runtime_error("Use a verified pair produced by check_shared_pair.py --deploy");

        // The borrower must be destroyed before its source, and both before the state.
        model::RequestState state;
        std::unique_ptr<model::TargetGraph> prefill, decode;
        const int first = resident ? 4 : 5;
        const int end = resident ? argc : 6;
        for (int index = first; index < end; ++index) {
            const auto prompt = ReadPrompt(argv[index]);
            if (!prefill) {
                prefill = std::make_unique<model::TargetGraph>(prePath, model::kAutoRows, state);
                if (resident) {
                    // HiAI checks each graph's declared footprint before shared weights are resolved.
                    decode = std::make_unique<model::TargetGraph>(decPath, 1, state, prefill->ShareSourceId());
                }
                prefill->LoadWeights(preWeights);
                if (resident) decode->LoadWeights(decWeights);
            } else {
                state.Reset();
            }
            if (prompt.size() > static_cast<std::size_t>(prefill->Context()))
                throw std::invalid_argument("Prompt exceeds Prefill context length");
            std::size_t limit = std::min<std::size_t>(count, prefill->Context() - prompt.size() + 1);
            if (end - first > 1) std::cout << "REQUEST " << index - first << std::endl;
            lm::Sampler sampler(model::kVocabulary);
            lm::SamplingParams greedy;
            std::vector<lm::TokenId> output;
            auto sample = [&](model::TargetGraph& graph) {
                lm::TokenId token;
                if (!sampler.Sample(graph.Logits(), 0, greedy, output, &token).ok())
                    throw std::runtime_error("Cannot sample logits");
                output.push_back(token);
                std::cout << "TOKEN " << token << std::endl;
                return output.size() >= limit || token == 248044 || token == 248046;
            };
            const auto width = static_cast<std::size_t>(prefill->Rows());
            for (std::size_t offset = 0; offset < prompt.size(); offset += width) {
                const int valid = static_cast<int>(std::min(width, prompt.size() - offset));
                prefill->Forward(prompt.data() + offset, valid, 1, offset + valid == prompt.size());
            }
            if (sample(*prefill)) continue;
            if (!resident) {
                prefill.reset();
                decode = std::make_unique<model::TargetGraph>(decPath, decWeights, 1, state);
            }
            if (prompt.size() >= static_cast<std::size_t>(decode->Context())) continue;
            limit = std::min<std::size_t>(limit, decode->Context() - prompt.size() + 1);
            while (output.size() < limit) {
                const auto next = static_cast<int32_t>(output.back());
                decode->Forward(&next, 1);
                if (sample(*decode)) break;
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
