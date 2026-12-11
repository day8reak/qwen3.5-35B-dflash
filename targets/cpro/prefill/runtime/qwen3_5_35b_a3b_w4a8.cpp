#include "qwen3_5_35b_a3b_w4a8.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <fstream>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace qwen3_5_35b_a3b_w4a8 {
namespace {
using Type = hiai::DataType;
using Desc = hiai::NDTensorDesc;
using Dims = std::vector<int32_t>;
constexpr std::size_t kStates = 40 * 2;

void Require(bool ok, const std::string& message)
{
    if (!ok) throw std::runtime_error(message);
}

Tensor Allocate(const Desc& desc)
{
    auto tensor = hiai::CreateNDTensorBuffer(desc);
    Require(tensor && tensor->GetData(), "Cannot allocate " + desc.tensorName);
    return tensor;
}

bool SameLayout(const Desc& a, const Desc& b)
{
    return a.dims == b.dims && a.dataType == b.dataType && a.format == b.format;
}

Dims ExpectedState(std::size_t index)
{
    if ((index / 2) % 4 == 3) return {64, 32, 32, 16};
    return index % 2 == 0 ? Dims{1, 1, 8192, 4} : Dims{1, 32, 128, 128};
}
bool IsSupportedRows(int rows)
{
    return rows == 1 || rows == 64 || rows == 128 || rows == 256;
}
} // namespace

TargetGraph::TargetGraph(const std::string& path, const std::string& weights, int rows, RequestState& request)
    : rows_(rows), request_(request), model_(hiai::CreateBuiltModel()), manager_(hiai::CreateModelManager())
{
    Require(rows == kAutoRows || IsSupportedRows(rows), "Unsupported Target block size");
    Require(model_ && manager_, "Cannot create cann-local-lm backend");
    Require(model_->RestoreFromFile(path.c_str()) == hiai::SUCCESS, "Cannot restore " + path);
    model_->SetName(path.substr(path.find_last_of('/') + 1));
    hiai::ModelInitOptions options;
    options.perfMode = hiai::PerfMode::EXTREME_HIGH;
    options.bandMode = hiai::PerfMode::UNSET;
    if (rows == 1 && request.length > 0) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            std::ifstream mem("/proc/meminfo");
            std::string key, unit;
            size_t kb;
            bool ready = false;
            while (mem >> key >> kb >> unit) {
                if (key == "MemAvailable:") { ready = kb >= 22000000; break; }
            }
            if (ready) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }
    Require(manager_->Init(options, model_, nullptr) == hiai::SUCCESS, "Cannot initialize " + path);
    const auto ins = model_->GetInputTensorDescs();
    const auto outs = model_->GetOutputTensorDescs();
    Require(ins.size() == 7 + kStates && outs.size() == 1 + kStates, "Unexpected Target I/O count in " + path + ": " + std::to_string(ins.size()) + "/" + std::to_string(outs.size()));
    Require(outs[0].dims == Dims{1, 1, 1, kVocabulary} && outs[0].dataType == Type::FLOAT32,
            "Expected FP32 next-token logits");

    std::unordered_map<std::string, std::size_t> controls;
    for (std::size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].tensorName.rfind("RefData_", 0) == 0) state_inputs_.push_back(i);
        else Require(controls.emplace(ins[i].tensorName, i).second, "Duplicate Target control " + ins[i].tensorName);
    }
    Require(controls.size() == 7 && state_inputs_.size() == kStates, "Unexpected Target control/state names");
    if (rows_ == kAutoRows) {
        const auto it = controls.find("input_ids");
        Require(it != controls.end() && ins[it->second].dims.size() >= 2, "Cannot detect Target block size from input_ids");
        rows_ = ins[it->second].dims[1];
        Require(IsSupportedRows(rows_), "Unsupported detected Target block size: " + std::to_string(rows_));
    }
    inputs_.resize(ins.size());
    outputs_.resize(outs.size());
    auto control = [&](const char* name, Type type, Dims dims) {
        const auto it = controls.find(name);
        Require(it != controls.end(), std::string("Missing Target control ") + name);
        const auto index = it->second;
        Require(ins[index].dataType == type && ins[index].dims == dims, std::string("Unexpected type/shape for ") + name);
        inputs_[index] = Allocate(ins[index]);
        return inputs_[index];
    };
    ids_ = control("input_ids", Type::INT32, {1, rows_, 1, 1});
    positions_ = control("position_ids", Type::INT32, {1, rows_, 1, 1});
    kv_positions_ = control("new_kv_cache_pos", Type::INT32, {rows_, 1, 1, 1});
    mask_ = control("attention_mask", Type::FLOAT32, {1, 1, rows_, kContext});
    valid_length_ = control("effective_length", Type::INT16, {1, 1, 1, 1});
    total_length_ = control("allQLen", Type::INT64, {1, 1, 1, 1});
    output_position_ = control("output_pos", Type::INT32, {1, 1, 1, 1});
    outputs_[0] = Allocate(outs[0]);

    const bool first_graph = request.banks[0].empty() && request.banks[1].empty();
    if (!first_graph)
        Require(request.banks[0].size() == kStates && request.banks[1].size() == kStates,
                "Incomplete request state");
    std::array<std::vector<Tensor>, 2> fresh;
    for (std::size_t i = 0; i < kStates; ++i) {
        const Desc& in = ins[state_inputs_[i]];
        Require(in.dataType == Type::FLOAT16 && in.dims == ExpectedState(i) && SameLayout(in, outs[i + 1]),
                "Incompatible Target state at layer " + std::to_string(i / 2));
        for (std::size_t bank = 0; bank < 2; ++bank) {
            if (first_graph) {
                auto t = Allocate(in);
                if (bank == 0) std::memset(t->GetData(), 0, t->GetSize());
                fresh[bank].push_back(std::move(t));
            } else {
                Require(SameLayout(request.banks[bank][i]->GetTensorDesc(), in), "Prefill/Decode state mismatch");
            }
        }
    }
    Require(manager_->InitWeights(weights) == hiai::SUCCESS, "Cannot load weights from " + weights);
    if (first_graph) request.banks = std::move(fresh);
}

TargetGraph::~TargetGraph()
{
    manager_->DeinitWeights();
    manager_->DeInit();
}

void TargetGraph::Forward(const int32_t* tokens, int valid, int32_t pad_token)
{
    const int start = request_.length;
    Require(tokens && valid >= 1 && valid <= rows_ && start >= 0 && valid <= kContext - start,
            "Invalid Target block or context length");
    auto* ids = static_cast<int32_t*>(ids_->GetData());
    std::copy_n(tokens, valid, ids);
    std::fill(ids + valid, ids + rows_, pad_token);
    *static_cast<int16_t*>(valid_length_->GetData()) = static_cast<int16_t>(valid);
    *static_cast<int64_t*>(total_length_->GetData()) = start + valid;
    *static_cast<int32_t*>(output_position_->GetData()) = valid - 1;
    auto* positions = static_cast<int32_t*>(positions_->GetData());
    auto* kv = static_cast<int32_t*>(kv_positions_->GetData());
    auto* mask = static_cast<float*>(mask_->GetData());
    for (int row = 0; row < rows_; ++row) {
        positions[row] = kv[row] = std::min(start + row, kContext - 1);
        const int attended = row < valid ? start + row + 1 : 0;
        auto* begin = mask + row * kContext;
        std::fill_n(begin, attended, 0.0f);
        std::fill(begin + attended, begin + kContext, -std::numeric_limits<float>::infinity());
    }
    const auto next = 1 - request_.committed;
    for (std::size_t i = 0; i < state_inputs_.size(); ++i) {
        inputs_[state_inputs_[i]] = request_.banks[request_.committed][i];
        outputs_[i + 1] = request_.banks[next][i];
    }
    Require(manager_->Run(inputs_, outputs_) == hiai::SUCCESS, "Target forward failed at token " + std::to_string(start));
    request_.committed = next;
    request_.length += valid;
}
} // namespace qwen3_5_35b_a3b_w4a8
