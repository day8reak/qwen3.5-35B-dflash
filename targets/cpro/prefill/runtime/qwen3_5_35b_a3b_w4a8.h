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
    // Set true whenever CPU writes state buffers (initial memset or cross-context memcpy)
    // so the next Forward() runs with cache_status=0 (flush CPU -> DDR) before switching to
    // NPU-resident cache_status=2 on subsequent runs.
    bool cpu_dirty = true;
};

class TargetGraph {
public:
    // Pass rows == kAutoRows (0) to detect T in {1, 64, 128, 256} from the OMC input_ids shape.
    TargetGraph(const std::string& path, const std::string& weights, int rows, RequestState& request);
    ~TargetGraph();
    TargetGraph(const TargetGraph&) = delete;
    TargetGraph& operator=(const TargetGraph&) = delete;
    int Rows() const { return rows_; }
    int Context() const { return context_; }
    int Layers() const { return layers_; }
    void Forward(const int32_t* tokens, int valid, int32_t pad_token = 1, bool sync_states_to_cpu = false);
    hiai::INDTensorBuffer& Logits() const { return *outputs_.front(); }

private:
    int rows_;
    int context_ = kContext;
    int layers_ = 40;
    int mask_cols_ = 0;
    RequestState& request_;
    std::shared_ptr<hiai::IBuiltModel> model_;
    std::shared_ptr<hiai::IModelManager> manager_;
    std::vector<Tensor> inputs_, outputs_;
    std::vector<std::size_t> state_inputs_;
    Tensor ids_, positions_, kv_positions_, mask_, valid_length_, total_length_, output_position_;
};
} // namespace qwen3_5_35b_a3b_w4a8
