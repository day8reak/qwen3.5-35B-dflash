"""Run a four-layer Target and a two-layer Draft through stateful block Verify.

From the repository root, with CPU PyTorch installed:
    PYTHONPATH=model OMP_NUM_THREADS=1 python reference/block_verify_example.py
"""
import torch
from torch import nn

import fused_ops
from qwen35_moe_dflash.config import Qwen35DFlashConfig
from qwen35_moe_dflash.fused import FusedTargetModel, FusedTargetSession, ModuleFusedOps
from qwen35_moe_dflash.fused.generation import generate_blockwise
from qwen35_moe_dflash.graph.export import configurations
from qwen35_moe_dflash.model import DFlashDraftModel
from qwen35_moe_dflash.reference.graphs import DraftGraph
from qwen35_moe_dflash.target.weight_shapes import required_weight_shapes


def tiny_models():
    target_config, raw_draft = configurations(tiny=True)
    draft_config = Qwen35DFlashConfig.from_dict(raw_draft)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(17)
        weights = {name: (torch.randn(shape) * 0.05).half()
                   for name, shape in required_weight_shapes(target_config).items()}
        target = FusedTargetModel(target_config, weights, feature_layers=draft_config.target_layer_ids,
                                  ops=ModuleFusedOps(fused_ops, allow_reference=True)).eval()
        draft = DFlashDraftModel(draft_config, dtype=torch.float16)
        # Independent seed picked to exercise acceptance and rejection with this prompt.
        torch.manual_seed(0)
        for name, parameter in draft.named_parameters():
            if "norm.weight" in name:
                parameter.fill_(1)
            else:
                parameter.normal_(std=0.04)
        embedding = nn.Embedding.from_pretrained(target.weight("target.embed_tokens.weight"))
        head = nn.Linear(draft_config.hidden_size, draft_config.vocab_size, bias=False, dtype=torch.float16)
        head.weight = nn.Parameter(target.weight("target.lm_head.weight"), requires_grad=False)
        return target, DraftGraph(draft, embedding, head).eval()


def main():
    target, draft = tiny_models()
    prompt = [1, 2, 3]
    budget = 8
    result = generate_blockwise(target, draft, prompt, max_new_tokens=budget, max_draft_tokens=3)
    ordinary = FusedTargetSession(target)
    ordinary.prefill(prompt)
    greedy = [ordinary.next_token]
    while len(greedy) < budget:
        ordinary.step(greedy[-1])
        greedy.append(ordinary.next_token)

    for number, item in enumerate(result.rounds, start=1):
        print(f"round {number}  anchor={item.anchor}  proposals={item.proposals}  "
              f"top1={item.top1}  accepted={item.accepted}  emitted={item.emitted}")
    print("Block Verify", list(result.tokens))
    print("T1 greedy  ", greedy)
    if list(result.tokens) != greedy:
        raise RuntimeError("Block Verify and ordinary greedy diverged")

    # Replay one round with the second greedy proposal intentionally changed.
    replay = FusedTargetSession(target)
    replay.prefill(prompt)
    proposals = greedy[1:4]
    proposals[1] = (proposals[1] + 1) % target.config["vocab_size"]
    partial = replay.verify_block(proposals, remaining=4)
    print("Controlled partial acceptance")
    print(f"anchor={partial.anchor}  proposals={tuple(proposals)}  top1={partial.top1}")
    print(f"accepted={partial.accepted}  emitted={partial.emitted}  next_anchor={replay.next_token}")
    if partial.accepted != 1 or partial.emitted != tuple(greedy[1:3]) or replay.next_token != greedy[2]:
        raise RuntimeError("Partial acceptance failed to preserve the greedy prefix")


if __name__ == "__main__":
    main()
