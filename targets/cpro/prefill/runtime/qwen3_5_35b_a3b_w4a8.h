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

// One request owns both banks across graph loads. Only a successful Run commits a bank.
struct RequestState {
    std::array<std::vector<Tensor>, 2> banks;
    std::size_t committed = 0;
    int length = 0;
};

class TargetGraph {
public:
    // Pass rows == kAutoRows (0) to detect T in {1, 64, 128, 256} from the OMC input_ids shape.
    TargetGraph(const std::string& path, const std::string& weights, int rows, RequestState& request);
    ~TargetGraph();
    TargetGraph(const TargetGraph&) = delete;
    TargetGraph& operator=(const TargetGraph&) = delete;
    int Rows() const { return rows_; }
    void Forward(const int32_t* tokens, int valid, int32_t pad_token = 1);
    hiai::INDTensorBuffer& Logits() const { return *outputs_.front(); }

private:
    int rows_;
    RequestState& request_;
    std::shared_ptr<hiai::IBuiltModel> model_;
    std::shared_ptr<hiai::IModelManager> manager_;
    std::vector<Tensor> inputs_, outputs_;
    std::vector<std::size_t> state_inputs_;
    Tensor ids_, positions_, kv_positions_, mask_, valid_length_, total_length_, output_position_;
};
} // namespace qwen3_5_35b_a3b_w4a8
