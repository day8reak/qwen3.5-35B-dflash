"""CPU example and regressions for the stateful 35B block verifier.

From the repository root, with CPU PyTorch installed:
    PYTHONPATH=model:reference OMP_NUM_THREADS=1 python reference/test_block_verify.py -v
"""
import unittest
from unittest.mock import patch

import torch

from block_verify_example import tiny_models
from qwen35_moe_dflash.fused import FusedTargetSession
from qwen35_moe_dflash.fused.generation import generate_blockwise


class BlockVerifyTest(unittest.TestCase):
    prompt = (1, 2, 3)

    @classmethod
    def setUpClass(cls):
        cls.model, cls.draft = tiny_models()

    def session(self):
        session = FusedTargetSession(self.model)
        session.prefill(self.prompt)
        return session

    def greedy(self, count):
        session = self.session()
        tokens = []
        for _ in range(count):
            tokens.append(session.next_token)
            session.step(tokens[-1])
        return tokens

    def assert_round(self, proposals, accepted, emitted, *, remaining=4, eos=()):
        session = self.session()
        initial = session.state
        anchor = session.next_token
        result = session.verify_block(proposals, remaining=remaining, eos_token_ids=eos)
        self.assertEqual(result.anchor, anchor)
        self.assertEqual(result.accepted, accepted)
        self.assertEqual(tuple(result.emitted), tuple(emitted))

        consumed = [anchor, *proposals[:accepted]]
        serial = self.session()
        rows = [serial.step(token) for token in consumed]
        self.assertEqual(session.state.position, len(self.prompt) + len(consumed))
        self.assertEqual(session.next_token, serial.next_token)
        self.assertEqual(tuple(result.top1[:len(emitted)]), tuple(emitted))
        expected_features = torch.cat([out.features for out in rows], dim=1)
        torch.testing.assert_close(result.features, expected_features, rtol=1e-3, atol=2e-5)
        torch.testing.assert_close(session.last_features, rows[-1].features, rtol=1e-3, atol=2e-5)

        # Rejected rows must leave no trace. Compare the published state to an
        # independent forward containing only the exact committed input prefix.
        prefix_state = self.model(torch.tensor([consumed], dtype=torch.int32), state=initial).state
        for layer, (actual, prefix, t1) in enumerate(zip(session.state.layers, prefix_state.layers,
                                                          serial.state.layers, strict=True)):
            for field in ("conv", "recurrent", "key", "value"):
                with self.subTest(layer=layer, field=field):
                    tensor = getattr(actual, field)
                    reference = getattr(prefix, field)
                    if reference is None:
                        self.assertIsNone(tensor)
                        continue
                    torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
                    # The FP16 recurrent output is rounded at every T1 call,
                    # while this CPU block kernel accumulates in FP32.
                    torch.testing.assert_close(tensor, getattr(t1, field), rtol=1e-3,
                                               atol=5e-6 if field == "recurrent" else 2e-5)

    def test_every_accepted_prefix(self):
        _, *predicted = self.greedy(5)
        for accepted in range(4):
            proposals = predicted[:3]
            if accepted < len(proposals):
                proposals[accepted] = (proposals[accepted] + 1) % self.model.config["vocab_size"]
            with self.subTest(accepted=accepted):
                self.assert_round(proposals, accepted, predicted[:accepted + 1])

    def test_budget_ends_on_a_matching_proposal(self):
        _, first, second, third = self.greedy(4)
        self.assert_round([first, second, third], 2, [first, second], remaining=2)

    def test_empty_proposal_consumes_only_anchor(self):
        _, correction = self.greedy(2)
        self.assert_round([], 0, [correction], remaining=1)

    def test_block_commit_invalidates_older_tokenwise_verification(self):
        session = self.session()
        branch = session.verify([session.next_token])
        result = session.verify_block([], remaining=1)
        with self.assertRaisesRegex(RuntimeError, "stale"):
            branch.commit(1)
        self.assertEqual(session.next_token, result.emitted[-1])

    def test_partial_acceptance_evaluates_one_moe_block(self):
        session = self.session()
        _, first, second, third = self.greedy(4)
        proposals = [first, (second + 1) % self.model.config["vocab_size"], third]
        serial = self.session()
        expected = [int(serial.step(token).top1.item()) for token in [session.next_token, *proposals]]
        with patch.object(self.model.ops, "moe", wraps=self.model.ops.moe) as moe:
            result = session.verify_block(proposals, remaining=4)
        self.assertEqual(tuple(result.top1), tuple(expected))
        self.assertEqual([call.args[0].shape[1] for call in moe.call_args_list],
                         [4] * self.model.config["num_hidden_layers"])

    def test_eos_as_accepted_proposal_correction_or_bonus(self):
        _, first, second, third = self.greedy(4)
        wrong = (second + 1) % self.model.config["vocab_size"]
        self.assert_round([first, second, third], 2, [first, second], eos=(second,))
        self.assert_round([first, wrong], 1, [first, second], eos=(second,))
        self.assert_round([first], 1, [first, second], eos=(second,))
        self.assert_round([first, wrong], 1, [first, second], eos=(wrong,))

    def test_real_draft_end_to_end(self):
        expected = self.greedy(8)
        calls = []
        hook = self.draft.register_forward_hook(lambda _module, _args, output: calls.append(output.tolist()))
        try:
            result = generate_blockwise(self.model, self.draft, self.prompt,
                                        max_new_tokens=len(expected), max_draft_tokens=3)
        finally:
            hook.remove()
        proposed_rounds = [row for row in result.rounds if row.proposals]
        for row, draft in zip(proposed_rounds, calls, strict=True):
            self.assertEqual(row.proposals, tuple(draft[0][:len(row.proposals)]))
        self.assertTrue(any(0 < row.accepted < len(row.proposals) for row in proposed_rounds))
        self.assertEqual(list(result.tokens), expected)

        for limit, eos, wanted in ((0, (), []), (1, (), expected[:1]), (8, (expected[0],), expected[:1]),
                                   (8, (expected[1],), expected[:2])):
            with self.subTest(limit=limit, eos=eos):
                result = generate_blockwise(self.model, self.draft, self.prompt, max_new_tokens=limit,
                                            max_draft_tokens=3, eos_token_ids=eos)
                self.assertEqual(list(result.tokens), wanted)


if __name__ == "__main__":
    unittest.main()
