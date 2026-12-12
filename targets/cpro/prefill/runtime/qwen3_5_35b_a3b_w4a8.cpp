#include "qwen3_5_35b_a3b_w4a8.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace qwen3_5_35b_a3b_w4a8 {
namespace {
using Type = hiai::DataType;
using Desc = hiai::NDTensorDesc;
using Dims = std::vector<int32_t>;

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

bool IsGqaState(std::size_t index)
{
    return ((index / 2) % 4) == 3;
}

Dims ExpectedState(std::size_t index, int max_pages)
{
    if (IsGqaState(index)) return {max_pages, 32, 32, 16};
    return index % 2 == 0 ? Dims{1, 1, 8192, 4} : Dims{1, 32, 128, 128};
}

bool IsSupportedRows(int rows)
{
    return rows == 1 || rows == 64 || rows == 128 || rows == 256;
}

bool ResolveInplaceGqaKv(bool fallback)
{
    const char* env = std::getenv("CPRO_INPLACE_GQA_KV");
    if (!env || !*env) return fallback;
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0;
}

int ResolveStateCacheStatus()
{
    // On KirinX90 HiAI Foundation, SetCacheStatus(4) marks persistent RefData state buffers as
    // NPU-resident (skipping full-buffer CPU cache maintenance cleanly while preserving NPU-to-NPU
    // coherency on BOTH Prefill and Decode; note status=2 breaks consecutive Decode steps!).
    // Set CPRO_STATE_CACHE_STATUS=-1 to disable (revert to default cache_status=0).
    const char* env = std::getenv("CPRO_STATE_CACHE_STATUS");
    if (!env || !*env) return 4;
    return std::stoi(env);
}

bool ResolveCacheStatusFromChunk0()
{
    const char* env = std::getenv("CPRO_STATE_CACHE_STATUS_FROM0");
    if (!env || !*env) return false;
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 && std::strcmp(env, "FALSE") != 0;
}
} // namespace

void RequestState::Reset()
{
    Require(!banks[0].empty() && banks[0].size() == banks[1].size(), "Incomplete request state");
    for (std::size_t i = 0; i < banks[0].size(); ++i) {
        for (int bank = 0; bank < 2; ++bank) {
            auto& tensor = banks[bank][i];
            if (bank && tensor == banks[0][i]) continue;
            tensor->SetCacheStatus(0);
            std::memset(tensor->GetData(), 0, tensor->GetSize());
        }
    }
    length = 0;
    committed = 0;
    cpu_dirty = true;
}

uint32_t TargetGraph::ShareSourceId() const
{
    const uint32_t id = ModelId();
    Require(rows_ > 1 && id != 0, "Cannot share weights without a live Prefill model ID");
    return id;
}

TargetGraph::TargetGraph(const std::string& path, const std::string& weights, int rows, RequestState& request)
    : TargetGraph(path, rows, request)
{
    LoadWeights(weights);
}

TargetGraph::TargetGraph(const std::string& path, int rows, RequestState& request, uint32_t donor_id)
    : rows_(rows), request_(request), model_(hiai::CreateBuiltModel()), manager_(hiai::CreateModelManager())
{
    Require(rows == kAutoRows || IsSupportedRows(rows), "Unsupported Target block size");
    Require(model_ && manager_, "Cannot create cann-local-lm backend");
    Require(model_->RestoreFromFile(path.c_str()) == hiai::SUCCESS, "Cannot restore " + path);
    model_->SetName(path.substr(path.find_last_of('/') + 1));

    // When transitioning from a large-context 40L Prefill to 2K Decode, shrink/release oversized GQA
    // buffers only after reading descriptors, BEFORE InitWeights (Init itself uses negligible RAM).
    hiai::ModelInitOptions options;
    options.perfMode = hiai::PerfMode::EXTREME_HIGH;
    options.bandMode = hiai::PerfMode::UNSET;
    options.shareWeightsModelId = donor_id;
    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    if (!donor_id && rows_ == 1 && request.length > 0 && request.banks[0].size() >= 80) {
        auto start = Clock::now();
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (std::chrono::steady_clock::now() < deadline) {
            std::ifstream mem("/proc/meminfo");
            std::string key, unit;
            size_t kb = 0;
            bool ready = false;
            while (mem >> key >> kb >> unit) {
                if (key == "MemAvailable:") { ready = kb >= 19000000; break; }
            }
            if (ready) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        reclaim_wait_ms_ = Milliseconds(Clock::now() - start).count();
    }
    Require(manager_->Init(options, model_, nullptr) == hiai::SUCCESS, "Cannot initialize " + path);

    const auto ins = model_->GetInputTensorDescs();
    const auto outs = model_->GetOutputTensorDescs();
    std::unordered_map<std::string, std::size_t> controls;
    for (std::size_t i = 0; i < ins.size(); ++i) {
        if (ins[i].tensorName.rfind("RefData_", 0) == 0) state_inputs_.push_back(i);
        else Require(controls.emplace(ins[i].tensorName, i).second, "Duplicate Target control " + ins[i].tensorName);
    }
    const std::size_t state_count = state_inputs_.size();
    Require(state_count > 0 && (state_count % 8) == 0, "Unexpected Target state count: " + std::to_string(state_count));
    layers_ = static_cast<int>(state_count / 2);
    Require(outs.size() == 1 + state_count, "Unexpected Target output count in " + path);
    Require(outs[0].dims == Dims{1, 1, 1, kVocabulary} && outs[0].dataType == Type::FLOAT32,
            "Expected FP32 next-token logits");
    Require(controls.size() == 6 || controls.size() == 7,
            "Unexpected Target control count: " + std::to_string(controls.size()));

    if (rows_ == kAutoRows) {
        const auto it = controls.find("input_ids");
        Require(it != controls.end() && ins[it->second].dims.size() >= 2, "Cannot detect Target block size from input_ids");
        rows_ = ins[it->second].dims[1];
        Require(IsSupportedRows(rows_), "Unsupported detected Target block size: " + std::to_string(rows_));
    }

    // Auto-detect max KV context from the first GQA layer (layer 3 -> state index 6).
    const Desc& gqa_desc = ins[state_inputs_[6]];
    Require(gqa_desc.dims.size() == 4 && gqa_desc.dims[0] > 0 && gqa_desc.dims[0] <= 4096 &&
            gqa_desc.dims[1] == 32 && gqa_desc.dims[2] == 32 && gqa_desc.dims[3] == 16,
            "Unexpected GQA KV state descriptor in " + path);
    const int max_pages = gqa_desc.dims[0];
    context_ = max_pages * 32;

    const bool first_graph = request.banks[0].empty() && request.banks[1].empty();
    if (donor_id) {
        Require(!first_graph && rows_ == 1 && request.length == 0 && request.context == context_,
                "Resident Decode requires an unused Prefill state with matching context");
    }
    if (first_graph) {
        request.inplace_gqa_kv = ResolveInplaceGqaKv(request.inplace_gqa_kv);
    } else {
        Require(request.banks[0].size() == state_count && request.banks[1].size() == state_count,
                "Incomplete request state");
        // Shrink/adapt GQA KV buffers BEFORE InitWeights when transitioning e.g. 128K Prefill -> 2K Decode.
        for (std::size_t i = 0; i < state_count; ++i) {
            const Desc& dst_desc = ins[state_inputs_[i]];
            const Desc& src_desc = request.banks[request.committed][i]->GetTensorDesc();
            if (SameLayout(src_desc, dst_desc)) continue;
            Require(!donor_id, "Resident graphs must have identical state layouts");
            Require(IsGqaState(i) && dst_desc.dataType == Type::FLOAT16 && src_desc.dataType == Type::FLOAT16 &&
                    src_desc.dims.size() == 4 && dst_desc.dims.size() == 4 &&
                    src_desc.dims[1] == 32 && src_desc.dims[2] == 32 && src_desc.dims[3] == 16 &&
                    dst_desc.dims == ExpectedState(i, max_pages),
                    "Incompatible Prefill/Decode state layout at index " + std::to_string(i));
            Require(request.length <= context_,
                    "Request length " + std::to_string(request.length) +
                    " exceeds target graph context " + std::to_string(context_));
            const int src_pages = src_desc.dims[0];
            const int live_pages = std::min({src_pages, max_pages, (request.length + 31) / 32});
            const std::size_t page_bytes = 32ULL * 32ULL * 16ULL * sizeof(uint16_t);
            const std::size_t copy_bytes = static_cast<std::size_t>(live_pages) * page_bytes;
            auto old_src = request.banks[request.committed][i];
            auto dst0 = Allocate(dst_desc);
            std::memset(dst0->GetData(), 0, dst0->GetSize());
            if (copy_bytes > 0) std::memcpy(dst0->GetData(), old_src->GetData(), copy_bytes);
            Tensor dst1;
            if (request.inplace_gqa_kv && (rows_ > 1 || max_pages > 64)) {
                dst1 = dst0;
            } else {
                dst1 = Allocate(dst_desc);
                std::memset(dst1->GetData(), 0, dst1->GetSize());
                if (copy_bytes > 0) std::memcpy(dst1->GetData(), old_src->GetData(), copy_bytes);
            }
            request.banks[0][i] = std::move(dst0);
            request.banks[1][i] = std::move(dst1);
        }
        request.context = context_;
        request.cpu_dirty = true;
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
    if (const auto it = controls.find("attention_mask"); it != controls.end()) {
        const Desc& mdesc = ins[it->second];
        Require(mdesc.dataType == Type::FLOAT32 && mdesc.dims.size() == 4 &&
                mdesc.dims[0] == 1 && mdesc.dims[1] == 1 && mdesc.dims[2] == rows_ &&
                (mdesc.dims[3] == context_ || mdesc.dims[3] == 1),
                "Unexpected type/shape for attention_mask");
        mask_cols_ = mdesc.dims[3];
        mask_ = Allocate(mdesc);
        inputs_[it->second] = mask_;
    }
    valid_length_ = control("effective_length", Type::INT16, {1, 1, 1, 1});
    total_length_ = control("allQLen", Type::INT64, {1, 1, 1, 1});
    output_position_ = control("output_pos", Type::INT32, {1, 1, 1, 1});
    outputs_[0] = Allocate(outs[0]);

    std::array<std::vector<Tensor>, 2> fresh;
    for (std::size_t i = 0; i < state_count; ++i) {
        const Desc& in = ins[state_inputs_[i]];
        Require(in.dataType == Type::FLOAT16 && in.dims == ExpectedState(i, max_pages) && SameLayout(in, outs[i + 1]),
                "Incompatible Target state at layer " + std::to_string(i / 2));
        if (first_graph) {
            if (IsGqaState(i) && request.inplace_gqa_kv && (rows_ > 1 || max_pages > 64)) {
                auto t = Allocate(in);
                std::memset(t->GetData(), 0, t->GetSize());
                fresh[0].push_back(t);
                fresh[1].push_back(std::move(t));
            } else {
                for (std::size_t bank = 0; bank < 2; ++bank) {
                    auto t = Allocate(in);
                    std::memset(t->GetData(), 0, t->GetSize());
                    fresh[bank].push_back(std::move(t));
                }
            }
        } else {
            for (std::size_t bank = 0; bank < 2; ++bank) {
                Require(SameLayout(request.banks[bank][i]->GetTensorDesc(), in), "Prefill/Decode state mismatch");
            }
        }
    }
    if (first_graph) {
        request.banks = std::move(fresh);
        request.context = context_;
        request.cpu_dirty = true;
    }
}

void TargetGraph::LoadWeights(const std::string& directory)
{
    Require(!weights_ready_, "Weights already loaded");
    const auto start = std::chrono::steady_clock::now();
    Require(manager_->InitWeights(directory) == hiai::SUCCESS, "Cannot load weights from " + directory);
    weights_ready_ = true;
    weight_load_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

TargetGraph::~TargetGraph()
{
    if (weights_ready_) manager_->DeinitWeights();
    manager_->DeInit();
}

void TargetGraph::Forward(const int32_t* tokens, int valid, int32_t pad_token, bool sync_states_to_cpu)
{
    Require(weights_ready_, "Load graph weights before inference");
    const int start = request_.length;
    Require(tokens && valid >= 1 && valid <= rows_ && start >= 0 && valid <= context_ - start,
            "Invalid Target block or context length");
    auto* ids = static_cast<int32_t*>(ids_->GetData());
    std::copy_n(tokens, valid, ids);
    std::fill(ids + valid, ids + rows_, pad_token);
    *static_cast<int16_t*>(valid_length_->GetData()) = static_cast<int16_t>(valid);
    *static_cast<int64_t*>(total_length_->GetData()) = start + valid;
    *static_cast<int32_t*>(output_position_->GetData()) = valid - 1;
    auto* positions = static_cast<int32_t*>(positions_->GetData());
    auto* kv = static_cast<int32_t*>(kv_positions_->GetData());
    for (int row = 0; row < rows_; ++row) {
        positions[row] = kv[row] = std::min(start + row, context_ - 1);
    }
    if (mask_) {
        auto* mask = static_cast<float*>(mask_->GetData());
        if (mask_cols_ == context_) {
            for (int row = 0; row < rows_; ++row) {
                const int attended = row < valid ? start + row + 1 : 0;
                auto* begin = mask + static_cast<std::size_t>(row) * context_;
                std::fill_n(begin, attended, 0.0f);
                std::fill(begin + attended, begin + context_, -std::numeric_limits<float>::infinity());
            }
        } else {
            std::fill_n(mask, static_cast<std::size_t>(rows_) * mask_cols_, 0.0f);
        }
    }
    const auto next = 1 - request_.committed;
    const int state_cs = ResolveStateCacheStatus();
    const bool allow_phase_cs = (rows_ > 1) || (context_ > 2048);
    const bool use_fast_in = allow_phase_cs && (state_cs >= 0) && (!request_.cpu_dirty || ResolveCacheStatusFromChunk0());
    const bool use_fast_out = allow_phase_cs && (state_cs >= 0) && (!request_.cpu_dirty || ResolveCacheStatusFromChunk0()) && !sync_states_to_cpu;
    for (std::size_t i = 0; i < state_inputs_.size(); ++i) {
        inputs_[state_inputs_[i]] = request_.banks[request_.committed][i];
        outputs_[i + 1] = request_.banks[next][i];
        if (state_cs >= 0) {
            inputs_[state_inputs_[i]]->SetCacheStatus(use_fast_in ? static_cast<uint8_t>(state_cs) : static_cast<uint8_t>(0));
            outputs_[i + 1]->SetCacheStatus(use_fast_out ? static_cast<uint8_t>(state_cs) : static_cast<uint8_t>(0));
        }
    }
    Require(manager_->Run(inputs_, outputs_) == hiai::SUCCESS, "Target forward failed at token " + std::to_string(start));
    request_.committed = next;
    request_.length += valid;
    request_.cpu_dirty = false;
}
} // namespace qwen3_5_35b_a3b_w4a8
