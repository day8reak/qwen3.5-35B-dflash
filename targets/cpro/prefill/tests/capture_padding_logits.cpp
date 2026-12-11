// Capture four complete logit vectors for the 64+1 tail regression. Run the
// same prompt with two pad IDs and compare both captures against a known run.
#include "qwen3_5_35b_a3b_w4a8.h"
#include "core/component/sampler/sampler.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace model = qwen3_5_35b_a3b_w4a8;
namespace lm = cann_local_lm::engine;

int main(int argc, char** argv)
{
    if (argc != 7) {
        std::cerr << "Usage: capture_padding_logits prefill.omc prefill-weights decode.omc decode-weights prompt65.i32 pad-id\n";
        return 2;
    }
    try {
        std::array<int32_t, 65> prompt;
        std::ifstream input(argv[5], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(prompt.data()), sizeof(prompt)) || input.peek() != EOF)
            throw std::runtime_error("Expected exactly 65 prompt tokens");
        const auto pad = std::stoi(argv[6]);
        if (pad < 0 || pad >= model::kVocabulary) throw std::invalid_argument("Invalid pad token");
        model::RequestState request;
        lm::Sampler sampler(model::kVocabulary);
        std::vector<lm::TokenId> ids;
        auto capture = [&](model::TargetGraph& graph) {
            auto& logits = graph.Logits();
            std::ofstream dump("step-" + std::to_string(ids.size()) + ".f32", std::ios::binary);
            if (!dump.write(static_cast<const char*>(logits.GetData()), logits.GetSize()))
                throw std::runtime_error("Cannot write logits");
            lm::TokenId token;
            if (!sampler.Sample(logits, 0, {}, ids, &token).ok()) throw std::runtime_error("Sampling failed");
            ids.push_back(token);
            std::cout << "TOKEN " << token << std::endl;
        };
        {
            model::TargetGraph prefill(argv[1], argv[2], model::kAutoRows, request);
            const std::size_t width = static_cast<std::size_t>(prefill.Rows());
            for (std::size_t off = 0; off < prompt.size(); off += width) {
                const int valid = static_cast<int>(std::min<std::size_t>(width, prompt.size() - off));
                const bool last_chunk = (off + static_cast<std::size_t>(valid) >= prompt.size());
                prefill.Forward(prompt.data() + off, valid, pad, last_chunk);
            }
            capture(prefill);
        }
        model::TargetGraph decode(argv[3], argv[4], 1, request);
        for (int step = 0; step < 3; ++step) {
            const int32_t value = static_cast<int32_t>(ids.back());
            decode.Forward(&value, 1);
            capture(decode);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
