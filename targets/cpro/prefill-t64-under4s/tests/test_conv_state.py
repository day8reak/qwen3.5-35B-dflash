"""A partial Prefill must save four real projections for the next block or Decode."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pytorch"))
from models.conv_state import last_conv_state


class ConvStateTest(unittest.TestCase):
    def test_right_padding_preserves_real_history(self):
        width = 4
        block_size = 64
        for history_length in (0, 1, 2, 3, 4):
            # Cold requests have leading zero history. Later blocks inherit real values.
            history = torch.zeros(1, 2, width)
            if history_length:
                history[..., -history_length:] = torch.arange(1, history_length + 1)
            original = torch.arange(2 * block_size).reshape(1, 2, block_size) + 10
            for valid in range(1, block_size + 1):
                expected = torch.cat((history, original[..., :valid]), dim=-1)[..., -width:]
                length = torch.tensor([valid], dtype=torch.int16)
                for pad in (-23, 901):
                    with self.subTest(history=history_length, valid=valid, pad=pad):
                        padded = original.clone()
                        padded[..., valid:] = pad
                        joined = torch.cat((history, padded), dim=-1)
                        self.assertTrue(torch.equal(last_conv_state(joined, width, length), expected))


if __name__ == "__main__":
    unittest.main()
