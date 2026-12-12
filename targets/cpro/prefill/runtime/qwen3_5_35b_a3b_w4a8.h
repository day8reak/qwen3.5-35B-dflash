#pragma once
#include "model_manager/model_manager.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace qwen3_5_35b_a3b_w4a8 {
using Tensor = std::shared_ptr<hiai::INDTensorBuffer>;
constexpr int kVocabulary = 248320;
constexpr int kContext = 2048;
constexpr int kPrefillWidth = 64;
constexpr int kAutoRows = 0;

// One request owns state banks across graph loads. Only a successful Run commits a bank.
// GQA KV caches may alias bank 0 into bank 1 (in-place paged update, controlled by
// RequestState::inplace_gqa_kv or env CPRO_INPLACE_GQA_KV=0|1) to halve KV RAM and skip copies.
struct RequestState {
    std::array<std::vector<Tensor>, 2> banks;
    std::size_t committed = 0;
    int length = 0;
    int context = 0;
    bool inplace_gqa_kv = true;
    // Flush CPU writes once before returning to the configured NPU-resident cache status.
    bool cpu_dirty = true;
    // Start an independent request after all operations on the previous one have finished.
    // The graph managers and allocated buffers remain alive.
    void Reset();
};

class TargetGraph {
public:
    // Pass rows == kAutoRows (0) to detect T in {1, 64, 128, 256} from the OMC input_ids shape.
    TargetGraph(const std::string& path, const std::string& weights, int rows, RequestState& request);
    // For resident pairs, initialize both managers before loading either weight set.
    // Keep the donor alive until the borrowing graph and its weights are released.
    TargetGraph(const std::string& path, int rows, RequestState& request, uint32_t donor_id = 0);
    void LoadWeights(const std::string& directory);
    ~TargetGraph();
    TargetGraph(const TargetGraph&) = delete;
    TargetGraph& operator=(const TargetGraph&) = delete;
    int Rows() const { return rows_; }
    int Context() const { return context_; }
    int Layers() const { return layers_; }
    uint32_t ModelId() const { return manager_->GetModelID(); }
    uint32_t ShareSourceId() const;
    double WeightLoadMs() const { return weight_load_ms_; }
    double ReclaimWaitMs() const { return reclaim_wait_ms_; }
    void Forward(const int32_t* tokens, int valid, int32_t pad_token = 1, bool sync_states_to_cpu = false);
    hiai::INDTensorBuffer& Logits() const { return *outputs_.front(); }

private:
    int rows_;
    int context_ = kContext;
    int layers_ = 40;
    int mask_cols_ = 0;
    double weight_load_ms_ = 0;
    double reclaim_wait_ms_ = 0;
    bool weights_ready_ = false;
    RequestState& request_;
    std::shared_ptr<hiai::IBuiltModel> model_;
    std::shared_ptr<hiai::IModelManager> manager_;
    std::vector<Tensor> inputs_, outputs_;
    std::vector<std::size_t> state_inputs_;
    Tensor ids_, positions_, kv_positions_, mask_, valid_length_, total_length_, output_position_;
};
} // namespace qwen3_5_35b_a3b_w4a8
