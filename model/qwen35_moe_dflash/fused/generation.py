"""Batch-one strict-greedy generation with a DraftGraph and stateful Target."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from qwen35_moe_dflash.fused.session import BlockVerification, FusedTargetSession, _token, _tokens


@dataclass(frozen=True)
class BlockGenerationResult:
    tokens: tuple[int, ...]
    rounds: tuple[BlockVerification, ...]


@torch.inference_mode()
def generate_blockwise(model, draft_graph, prompt, *, max_new_tokens,
                       max_draft_tokens=None, eos_token_ids=()) -> BlockGenerationResult:
    """Return newly emitted tokens and the verification record for each round.

    The Draft consumes the committed Target feature history and one clean anchor.
    The anchor has no Target features yet. DraftGraph masks its placeholder row.
    """
    history = _tokens(prompt)
    eos = frozenset(_token(token) for token in eos_token_ids)
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    width = draft_graph.draft.config.block_size - 1
    if max_draft_tokens is None:
        max_draft_tokens = width
    if type(max_draft_tokens) is not int or max_draft_tokens < 0:
        raise ValueError("max_draft_tokens must be a nonnegative integer")
    if len(history) + max(0, max_new_tokens - 1) > model.cache_capacity:
        raise ValueError("prompt and generation exceed Target cache capacity")
    if max_new_tokens == 0:
        return BlockGenerationResult((), ())

    session = FusedTargetSession(model)
    features = session.prefill(history).features
    generated = [session.next_token]
    rounds = []
    while len(generated) < max_new_tokens and generated[-1] not in eos:
        remaining = max_new_tokens - len(generated)
        count = min(width, max_draft_tokens, remaining - 1)
        proposals = ()
        if count:
            # Include the pending anchor in input IDs for its embedding and RoPE
            # position. Only preceding rows contribute to Draft cross-attention.
            ids = torch.tensor([history + [session.next_token]],
                               dtype=torch.int32, device=features.device)
            context = torch.nn.functional.pad(features, (0, 0, 0, 1))
            predictions = draft_graph(context, ids, torch.ones_like(ids))
            if tuple(predictions.shape) != (1, width):
                raise ValueError("DraftGraph output must have one row per proposal slot")
            proposals = predictions[0, :count].tolist()

        result = session.verify_block(proposals, remaining=remaining, eos_token_ids=eos)
        rounds.append(result)
        generated.extend(result.emitted)
        if generated[-1] not in eos and len(generated) < max_new_tokens:
            history.append(result.anchor)
            history.extend(result.proposals[:result.accepted])
            features = torch.cat((features, result.features), dim=1)
    return BlockGenerationResult(tuple(generated), tuple(rounds))
