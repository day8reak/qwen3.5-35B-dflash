// Run the same adapter in serial, independent-resident and shared-resident modes.
// Accuracy runs synchronize all outputs, timing runs follow generate.cpp.
#include "qwen3_5_35b_a3b_w4a8.h"
#include "core/component/sampler/sampler.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace model = qwen3_5_35b_a3b_w4a8;
namespace lm = cann_local_lm::engine;
using Graph = model::TargetGraph;
using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;

static double Ms(Time from, Time to)
{
    return std::chrono::duration<double, std::milli>(to - from).count();
}

static size_t ReadKB(const char* file, const std::string& field)
{
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(field, 0) == 0) return std::stoull(line.substr(field.size()));
    }
    throw std::runtime_error("Cannot read " + field);
}

static void Memory(const char* at)
{
    std::cout << "MEM " << at << " avail_kib=" << ReadKB("/proc/meminfo", "MemAvailable:")
              << " rss_kib=" << ReadKB("/proc/self/status", "VmRSS:")
              << " hwm_kib=" << ReadKB("/proc/self/status", "VmHWM:") << std::endl;
}

static void LoadReport(const char* phase, const Graph& graph, double load_ms, uint32_t donor)
{
    std::cout << "LOAD " << phase << " id=" << graph.ModelId() << " donor=" << donor
              << " rows=" << graph.Rows() << " layers=" << graph.Layers()
              << " context=" << graph.Context() << " load_ms=" << load_ms
              << " init_weights_ms=" << graph.WeightLoadMs() << " wait_ms=" << graph.ReclaimWaitMs()
              << std::endl;
}

static void Check(const std::string& path, hiai::INDTensorBuffer& tensor, bool write)
{
    auto* data = static_cast<const char*>(tensor.GetData());
    const auto bytes = tensor.GetSize();
    if (!data || !bytes) throw std::runtime_error("Empty tensor " + path);
    if (write) {
        std::ofstream out(path, std::ios::binary);
        out.write(data, bytes);
        out.close();
        if (!out) throw std::runtime_error("Cannot save " + path);
        return;
    }
    std::ifstream ref(path, std::ios::binary);
    std::vector<char> block(1 << 20);
    for (size_t offset = 0; offset < bytes; offset += block.size()) {
        size_t n = std::min(bytes - offset, block.size());
        if (!ref.read(block.data(), n)) throw std::runtime_error("Short reference " + path);
        if (std::memcmp(data + offset, block.data(), n) != 0) {
            size_t i = 0;
            while (i < n && data[offset + i] == block[i]) ++i;
            std::ofstream(path + ".actual", std::ios::binary).write(data, bytes);
            throw std::runtime_error("Mismatch " + path + " byte=" + std::to_string(offset + i));
        }
    }
    if (ref.peek() != EOF) throw std::runtime_error("Long reference " + path);
}

int main(int argc, char** argv)
{
    if (argc != 13) {
        std::cerr << "usage: measure_shared_weights serial|independent|shared pre.omc pre_dir decode.omc dec_dir "
                     "prompt.i32 length pad generated repeats none|save|compare reference_dir\n";
        return 2;
    }
    try {
        const std::string mode = argv[1], check = argv[11];
        const bool serial = mode == "serial";
        const bool verify = check != "none";
        const int length = std::stoi(argv[7]), pad = std::stoi(argv[8]);
        const int count = std::stoi(argv[9]), reps = std::stoi(argv[10]);
        if ((!serial && mode != "independent" && mode != "shared") ||
            (verify && check != "save" && check != "compare") ||
            (check == "save" && reps != 1) || length <= 0 || length > 65536 ||
            count < 2 || reps < 1 || pad < 0 || pad >= model::kVocabulary)
            throw std::invalid_argument("Invalid benchmark arguments");
        std::vector<int32_t> prompt(length);
        std::ifstream in(argv[6], std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(prompt.data()), length * sizeof(int32_t)))
            throw std::runtime_error("Short prompt");
        std::cout << std::fixed << std::setprecision(5);
        lm::Sampler sampler(model::kVocabulary);
        model::RequestState state;
        std::unique_ptr<Graph> pre, dec;
        Memory("initial");
        for (int iteration = 0; iteration < reps; ++iteration) {
            double pre_ms = 0, unload_ms = 0, dec_ms = 0;
            auto setup = Clock::now();
            uint32_t donor = 0;
            if (!pre) {
                pre = std::make_unique<Graph>(argv[2], model::kAutoRows, state);
                if (!serial) {
                    if (mode == "shared") donor = pre->ShareSourceId();
                    auto start = Clock::now();
                    dec = std::make_unique<Graph>(argv[4], 1, state, donor);
                    dec_ms = Ms(start, Clock::now());
                }
                pre->LoadWeights(argv[3]);
                pre_ms = Ms(setup, Clock::now()) - dec_ms;
                LoadReport("prefill", *pre, pre_ms, 0);
                Memory("prefill_ready");
                if (length + count - 1 > pre->Context()) throw std::runtime_error("Context overflow");
                if (!serial) {
                    auto start = Clock::now();
                    dec->LoadWeights(argv[5]);
                    dec_ms += Ms(start, Clock::now());
                    LoadReport("decode", *dec, dec_ms, donor);
                    if (dec->Context() != pre->Context() || dec->Layers() != pre->Layers())
                        throw std::runtime_error("Resident graphs must match");
                    Memory("decode_ready");
                }
            } else {
                state.Reset();
            }
            std::vector<lm::TokenId> ids;
            ids.reserve(count);
            const int layers = pre->Layers();
            auto emit = [&](Graph& graph) {
                lm::TokenId token;
                if (!sampler.Sample(graph.Logits(), 0, {}, ids, &token).ok())
                    throw std::runtime_error("Sampler failed");
                ids.push_back(token);
                if (!verify) return;
                const std::string prefix = std::string(argv[12]) + "/step-" + std::to_string(ids.size() - 1);
                if (graph.Logits().GetSize() != sizeof(float) * model::kVocabulary)
                    throw std::runtime_error("Wrong logits length");
                Check(prefix + ".f32", graph.Logits(), check == "save");
                if (layers == 4) {
                    const auto& states = state.banks[state.committed];
                    if (states.size() != 8) throw std::runtime_error("Wrong 4L state count");
                    for (size_t i = 0; i < states.size(); ++i)
                        Check(prefix + "-state-" + std::to_string(i) + ".bin", *states[i], check == "save");
                }
            };
            const int width = pre->Rows();
            const auto start = Clock::now();
            for (int pos = 0; pos < length; pos += width) {
                int valid = std::min(width, length - pos);
                pre->Forward(prompt.data() + pos, valid, pad, pos + valid == length);
            }
            emit(*pre);
            const auto first = Clock::now();
            if (serial) {
                pre.reset();
                const auto freed = Clock::now();
                unload_ms = Ms(first, freed);
                dec = std::make_unique<Graph>(argv[4], argv[5], 1, state);
                dec_ms = Ms(freed, Clock::now());
            }
            const auto ready = Clock::now();
            Time second;
            for (int step = 1; step < count; ++step) {
                int32_t next = ids.back();
                dec->Forward(&next, 1, pad, verify);
                emit(*dec);
                if (step == 1) second = Clock::now();
            }
            const auto last = Clock::now();
            if (serial) LoadReport("decode", *dec, dec_ms, 0);
            Memory("after_decode");
            std::cout << "RESULT " << mode << " rep=" << iteration << " tokens=" << length
                      << " pad=" << pad << " steps=" << count << " check=" << check
                      << " prefill_ms=" << Ms(start, first) << " setup_ms=" << Ms(setup, start)
                      << " unload_ms=" << unload_ms << " switch_ms=" << Ms(first, ready)
                      << " first_gap_ms=" << Ms(first, second) << " decode_ms=" << Ms(ready, last)
                      << " first_to_last_ms=" << Ms(first, last)
                      << " states_checked=" << ((verify && layers == 4) ? 8 * count : 0) << std::endl;
            std::cout << "IDS";
            for (auto id : ids) std::cout << ' ' << id;
            std::cout << std::endl;
            if (serial) {
                dec.reset();
                state = model::RequestState{};
            }
        }
        dec.reset();
        pre.reset();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << std::endl;
        return 1;
    }
}
