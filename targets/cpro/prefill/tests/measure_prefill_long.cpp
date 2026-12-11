// Benchmark and accuracy/determinism harness for arbitrary-length Prefill (1K..128K, 4L or 40L).
#include "qwen3_5_35b_a3b_w4a8.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace model = qwen3_5_35b_a3b_w4a8;
using Clock = std::chrono::steady_clock;

static double Ms(Clock::time_point a, Clock::time_point b)
{
    return std::chrono::duration<double, std::milli>(b - a).count();
}

static size_t ReadMemAvailableKb()
{
    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    size_t kb = 0;
    while (mem >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb;
    }
    return 0;
}

static std::vector<int32_t> LoadPrompt(const std::string& path, std::size_t target_len)
{
    std::vector<int32_t> seed;
    if (path != "-") {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open prompt file: " + path);
        f.seekg(0, std::ios::end);
        const std::streamoff bytes = f.tellg();
        f.seekg(0, std::ios::beg);
        if (bytes <= 0 || (bytes % sizeof(int32_t)) != 0)
            throw std::runtime_error("Invalid int32 prompt file: " + path);
        seed.resize(static_cast<std::size_t>(bytes) / sizeof(int32_t));
        if (!f.read(reinterpret_cast<char*>(seed.data()), bytes))
            throw std::runtime_error("Failed reading prompt file: " + path);
    } else {
        // Deterministic synthetic prompt when no seed file is supplied.
        seed.resize(1024);
        uint32_t s = 0x12345678u;
        for (auto& tok : seed) {
            s = s * 1664525u + 1013904223u;
            tok = static_cast<int32_t>((s >> 8) % 100000u) + 100;
        }
    }
    std::vector<int32_t> out(target_len);
    for (std::size_t i = 0; i < target_len; ++i) out[i] = seed[i % seed.size()];
    return out;
}

int main(int argc, char** argv)
{
    if (argc < 4 || argc > 7) {
        std::cerr << "Usage: measure_prefill_long prefill.omc prefill-weights prompt_len "
                     "[prompt.i32|-] [dump_logits.f32|-] [dump_states_dir|-]\n";
        return 2;
    }
    try {
        const std::size_t prompt_len = static_cast<std::size_t>(std::stoul(argv[3]));
        const std::string prompt_path = (argc >= 5) ? argv[4] : "-";
        const std::string logits_path = (argc >= 6) ? argv[5] : "-";
        const std::string states_dir = (argc >= 7) ? argv[6] : "-";
        const auto prompt = LoadPrompt(prompt_path, prompt_len);

        const size_t mem_before = ReadMemAvailableKb();
        size_t min_mem = mem_before;
        const auto t0 = Clock::now();
        model::RequestState request;
        model::TargetGraph prefill(argv[1], argv[2], model::kAutoRows, request);
        const auto t_ready = Clock::now();
        const size_t mem_after_load = ReadMemAvailableKb();
        min_mem = std::min(min_mem, mem_after_load);

        const std::size_t width = static_cast<std::size_t>(prefill.Rows());
        const char* pad_env = std::getenv("CPRO_PAD_TOKEN");
        const int32_t pad_token = (pad_env && *pad_env) ? static_cast<int32_t>(std::stoi(pad_env)) : 1;
        std::vector<double> chunk_ms;
        for (std::size_t off = 0; off < prompt.size(); off += width) {
            const int valid = static_cast<int>(std::min<std::size_t>(width, prompt.size() - off));
            const auto cs = Clock::now();
            const bool sync_cpu = (states_dir != "-") && (off + static_cast<std::size_t>(valid) >= prompt.size());
            prefill.Forward(prompt.data() + off, valid, pad_token, sync_cpu);
            const auto ce = Clock::now();
            chunk_ms.push_back(Ms(cs, ce));
            const size_t cur_mem = ReadMemAvailableKb();
            if (cur_mem > 0) min_mem = std::min(min_mem, cur_mem);
        }
        const auto t_done = Clock::now();
        const double prefill_ms = Ms(t_ready, t_done);

        const auto* logits = static_cast<const float*>(prefill.Logits().GetData());
        int top1_id = 0;
        float top1_val = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < model::kVocabulary; ++i) {
            if (logits[i] > top1_val) {
                top1_val = logits[i];
                top1_id = i;
            }
        }
        if (logits_path != "-") {
            std::ofstream out(logits_path, std::ios::binary);
            if (!out) throw std::runtime_error("Cannot open logits output: " + logits_path);
            out.write(reinterpret_cast<const char*>(logits),
                      static_cast<std::streamsize>(model::kVocabulary * sizeof(float)));
        }
        if (states_dir != "-") {
            const auto& bank = request.banks[request.committed];
            for (std::size_t i = 0; i < bank.size(); ++i) {
                std::ofstream out(states_dir + "/state_" + std::to_string(i) + ".bin", std::ios::binary);
                if (!out) throw std::runtime_error("Cannot open state output in " + states_dir);
                // For GQA states, write only live prefix pages + 1 guard page to keep disk fast on 128K!
                const auto desc = bank[i]->GetTensorDesc();
                std::size_t bytes = bank[i]->GetSize();
                if (((i / 2) % 4) == 3 && desc.dims.size() == 4) {
                    const std::size_t page_bytes = 32ULL * 32ULL * 16ULL * sizeof(uint16_t);
                    const std::size_t live_pages = std::min<std::size_t>(
                        static_cast<std::size_t>(desc.dims[0]), (prompt_len + 31) / 32);
                    bytes = live_pages * page_bytes;
                }
                if (bytes > 0) {
                    out.write(static_cast<const char*>(bank[i]->GetData()), static_cast<std::streamsize>(bytes));
                }
            }
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "PROMPT_LEN " << prompt_len << "\n"
                  << "BLOCK_WIDTH " << prefill.Rows() << "\n"
                  << "CONTEXT_LEN " << prefill.Context() << "\n"
                  << "LAYERS " << prefill.Layers() << "\n"
                  << "INPLACE_GQA_KV " << (request.inplace_gqa_kv ? 1 : 0) << "\n"
                  << "CHUNKS " << chunk_ms.size() << "\n"
                  << "PREFILL_LOAD_MS " << Ms(t0, t_ready) << "\n"
                  << "PREFILL_READY_TO_FIRST_TOKEN_MS " << prefill_ms << "\n"
                  << "PREFILL_TOKENS_PER_SEC " << (prompt_len * 1000.0 / prefill_ms) << "\n"
                  << "CHUNK_FIRST_MS " << chunk_ms.front() << "\n"
                  << "CHUNK_LAST_MS " << chunk_ms.back() << "\n"
                  << "TOP1_TOKEN " << top1_id << "\n"
                  << "TOP1_LOGIT " << std::setprecision(6) << top1_val << "\n"
                  << "MEM_BEFORE_KB " << mem_before << "\n"
                  << "MEM_AFTER_LOAD_KB " << mem_after_load << "\n"
                  << "MIN_MEM_AVAILABLE_KB " << min_mem << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
