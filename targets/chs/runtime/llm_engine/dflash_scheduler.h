#pragma once

#include <array>
#include <cstdint>

namespace llm::engine {

constexpr int32_t kDFlashBlockSize = 16;
constexpr int32_t kDFlashDraftCount = kDFlashBlockSize - 1;
constexpr int32_t kDFlashRefinementPrefix = 4;

struct DFlashDecision {
  int32_t accepted_draft_tokens = 0;
  int32_t correction_token = -1;
  bool all_drafts_accepted = false;
};

// Greedy speculative verification. target_tokens[i] is the target-model token
// after consuming block_ids[i], where block_ids is [base, draft_0, ...].
DFlashDecision VerifyDFlashDrafts(
    const std::array<int32_t, kDFlashDraftCount>& draft_tokens,
    const std::array<int32_t, kDFlashBlockSize>& target_tokens);

}  // namespace llm::engine
