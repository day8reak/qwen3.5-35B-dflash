#include "llm_engine/dflash_scheduler.h"

namespace llm::engine {

DFlashDecision VerifyDFlashDrafts(
    const std::array<int32_t, kDFlashDraftCount>& draft_tokens,
    const std::array<int32_t, kDFlashBlockSize>& target_tokens) {
  DFlashDecision result;
  while (result.accepted_draft_tokens < kDFlashDraftCount &&
         draft_tokens[result.accepted_draft_tokens] ==
             target_tokens[result.accepted_draft_tokens]) {
    ++result.accepted_draft_tokens;
  }
  result.all_drafts_accepted =
      result.accepted_draft_tokens == kDFlashDraftCount;
  result.correction_token = target_tokens[result.accepted_draft_tokens];
  return result;
}

}  // namespace llm::engine
