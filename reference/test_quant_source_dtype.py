"""Check original FP32 GDN parameters and their resume identity."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from qwen35_moe_dflash.graph.quant_plan import target_tensor_quantization
from qwen35_moe_dflash.graph.quant_prepare import _source_hash
from qwen35_moe_dflash.graph.quant_weights import write_fp16
from qwen35_moe_dflash.graph.weights import SafeTensorFiles


class OriginalSourceDtypeTest(unittest.TestCase):
    def test_fp32_gdn_conversion_and_full_source_hash(self):
        spec = target_tensor_quantization('target.layers.0.linear_attn.A_log', (4,))
        values = np.array([0.125, -1.0001, 2.75, 3.1415927], dtype='<f4')
        payload = values.tobytes()
        header = json.dumps({spec['source_tensor']: {
            'dtype': 'F32', 'shape': [4], 'data_offsets': [0, len(payload)]}}).encode()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + payload)
            reader = SafeTensorFiles(root)
            result = write_fp16(reader, spec['source_tensor'], [4], root / 'half.bin', require_bf16=False)
            np.testing.assert_array_equal(np.fromfile(root / 'half.bin', dtype='<f2'), values.astype('<f2'))
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(result['source']['sha256'], expected)
            self.assertEqual(result['source']['bytes'], 16)
            self.assertEqual(_source_hash(reader, spec), expected)
            # A BF16 declaration must not silently accept FP32 payloads.
            with self.assertRaisesRegex(ValueError, 'expected locked BF16'):
                _source_hash(reader, dict(spec, source_expected_dtype='BF16'))

    def test_locked_gdn_dtype_roles(self):
        expected = {'A_log': 'F32', 'norm.weight': 'F32', 'dt_bias': 'BF16'}
        for suffix, dtype in expected.items():
            with self.subTest(suffix=suffix):
                spec = target_tensor_quantization('target.layers.0.linear_attn.' + suffix, (32,))
                self.assertEqual(spec['source_expected_dtype'], dtype)
                self.assertEqual(spec['kind'], 'float16')


if __name__ == '__main__':
    unittest.main()
