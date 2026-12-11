// Measure an actual greedy request on the model adapter. Graph loading and the
// Prefill-to-Decode transition are reported separately from model execution.
#include "qwen3_5_35b_a3b_w4a8.h"
#include "core/component/sampler/sampler.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace model = qwen3_5_35b_a3b_w4a8;
namespace lm = cann_local_lm::engine;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

int main(int argc, char** argv)
{
    if (argc < 6 || argc > 8) {
        std::cerr << "Usage: measure_target_latency prefill.omc prefill-weights decode.omc decode-weights prompt.i32 [prompt_len] [max_new_tokens]\n";
        return 2;
    }
    try {
        std::ifstream input(argv[5], std::ios::binary | std::ios::ate);
        const auto bytes = input.tellg();
        if (bytes <= 0 || (bytes % static_cast<std::streamoff>(sizeof(int32_t))) != 0)
            throw std::runtime_error("Expected little-endian int32 prompt tokens");
        std::vector<int32_t> seed(static_cast<std::size_t>(bytes) / sizeof(int32_t));
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(seed.data()), bytes))
            throw std::runtime_error("Cannot read prompt tokens");
        const std::size_t prompt_len = (argc >= 7) ? static_cast<std::size_t>(std::stoul(argv[6])) : seed.size();
        const std::size_t max_new = (argc >= 8) ? static_cast<std::size_t>(std::stoul(argv[7])) : 200;
        std::vector<int32_t> prompt(prompt_len);
        for (std::size_t i = 0; i < prompt_len; ++i) prompt[i] = seed[i % seed.size()];
        lm::Sampler sampler(model::kVocabulary);
        std::vector<lm::TokenId> output;
        std::vector<Clock::time_point> emitted;
        auto sample = [&](model::TargetGraph& graph) {
            lm::TokenId token;
            if (!sampler.Sample(graph.Logits(), 0, {}, output, &token).ok())
                throw std::runtime_error("Cannot sample logits");
            output.push_back(token);
            emitted.push_back(Clock::now());
        };
        auto ended = [&] { return output.back() == 248044 || output.back() == 248046; };
        const auto request_start = Clock::now();
        model::RequestState request;
        Clock::time_point prefill_ready, decode_ready;
        {
            model::TargetGraph prefill(argv[1], argv[2], model::kAutoRows, request);
            const std::size_t width = static_cast<std::size_t>(prefill.Rows());
            prefill_ready = Clock::now();
            for (std::size_t off = 0; off < prompt.size(); off += width) {
                const int valid = static_cast<int>(std::min<std::size_t>(width, prompt.size() - off));
                const bool last_chunk = (off + static_cast<std::size_t>(valid) >= prompt.size());
                prefill.Forward(prompt.data() + off, valid, 1, last_chunk);
            }
            sample(prefill);
        }
        if (!ended() && output.size() < max_new) {
            model::TargetGraph decode(argv[3], argv[4], 1, request);
            decode_ready = Clock::now();
            const std::size_t limit = std::min<std::size_t>(
                max_new, static_cast<std::size_t>(decode.Context()) - prompt.size() + 1);
            while (output.size() < limit && !ended()) {
                const auto token = static_cast<int32_t>(output.back());
                decode.Forward(&token, 1);
                sample(decode);
            }
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "OUTPUT_TOKENS " << output.size() << "\n"
                  << "PREFILL_LOAD_MS " << Ms(request_start, prefill_ready) << "\n"
                  << "PREFILL_READY_TO_FIRST_TOKEN_MS " << Ms(prefill_ready, emitted.front()) << "\n"
                  << "REQUEST_TO_FIRST_TOKEN_MS " << Ms(request_start, emitted.front()) << "\n";
        if (output.size() > 1) {
            const auto steps = output.size() - 1;
            const auto decode_ms = Ms(decode_ready, emitted.back());
            std::cout << "GRAPH_SWITCH_MS " << Ms(emitted.front(), decode_ready) << "\n"
                      << "DECODE_TOTAL_MS " << decode_ms << "\n"
                      << "DECODE_MS_PER_TOKEN " << decode_ms / steps << "\n"
                      << "DECODE_TOKENS_PER_SEC " << steps * 1000 / decode_ms << "\n"
                      << "DECODE_WITH_SWITCH_TOKENS_PER_SEC " << steps * 1000 / Ms(emitted.front(), emitted.back()) << "\n";
        }
        std::cout << "GENERATED_IDS";
        for (auto token : output) std::cout << ' ' << token;
        std::cout << std::endl;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
