"""Regression checks for the Target expert scale and GE layout contracts."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(ROOT / "pytorch"))
from audit_omc import deployment_offsets
from check_shared_pair import io_contract


class ResidentContractTest(unittest.TestCase):
    def test_all_cache_slots(self):
        def data(name, dtype, dims):
            node = op(name, "Data")
            node.output_desc = [SimpleNamespace(dtype=dtype,shape=SimpleNamespace(dim=dims))]
            return node

        for width in (1,64):
            nodes = {"input_ids":data("input_ids",7,(1,width))}
            for layer in range(40):
                for slot in (0,1):
                    dims = (2048,32,32,16) if layer%4==3 else ((1,8192,4) if slot==0 else (1,32,128,128))
                    name = f"RefData_layer_{layer}_{slot}"
                    nodes[name] = data(name,2,dims)
            self.assertEqual(io_contract(nodes,40),dict(rows=width,layers=40,context=65536,state_count=80))
            nodes["RefData_layer_39_1"].output_desc[0].shape.dim = (1024,32,32,16)
            with self.assertRaises(ValueError):
                io_contract(nodes,40)
            del nodes["RefData_layer_39_1"]
            with self.assertRaises(ValueError):
                io_contract(nodes,40)

    def test_request_boundaries(self):
        from decode_output import requests
        self.assertEqual(list(requests(["TOKEN 11","TOKEN 12"])), [[11,12]])
        self.assertEqual(list(requests(["GENERATED_IDS 14 15"])), [[14,15]])
        lines = ["REQUEST 0","TOKEN 13","REQUEST 1","TOKEN 2","TOKEN 3"]
        self.assertEqual(list(requests(lines)), [[13],[2,3]])
        for bad in (["REQUEST 1","TOKEN 4"],["REQUEST 0","REQUEST 1","TOKEN 5"],
                    ["TOKEN 2","REQUEST 0","TOKEN 4"]):
            with self.assertRaises(ValueError):
                list(requests(bad))


def op(name, kind, *inputs, **attrs):
    return SimpleNamespace(name=name, type=kind, input=inputs,
                           attr={k: SimpleNamespace(i=v) for k, v in attrs.items()})


class PartitionTest(unittest.TestCase):
    def setUp(self):
        # The same offset can be referenced by different FileConstant nodes.
        self.nodes = {n.name: n for n in (
            op("w", "FileConstant", offset=0, length=800),
            op("alias", "FileConstant", offset=0, length=800),
            op("bias", "FileConstant", offset=1024, length=1024),
            op("scale", "FileConstant", offset=2048, length=128),
            op("expert", "X90DecodeRoutedGmmFp32", "x:0", "alias:0", "scale:0"),
            op("other", "GatherV2", "bias:0"),
            op("root", "GraphOp", graphop_special_share_weight_size=1536,
               graphop_special_share_weight_offset=4096, graphop_weight_size=5632),
        )}

    def test_shared(self):
        offsets, part = deployment_offsets(self.nodes)
        self.assertEqual(offsets, {"w":4096, "alias":4096, "bias":0, "scale":5120})
        self.assertEqual(part, {"offset":4096, "size":1536, "shared_constants":2})

    def test_original(self):
        del self.nodes["root"]
        offsets, part = deployment_offsets(self.nodes)
        self.assertIsNone(part)
        self.assertEqual(offsets, {"w":0, "alias":0, "bias":1024, "scale":2048})

    def test_wrong_size(self):
        self.nodes["root"].attr["graphop_special_share_weight_size"].i = 512
        with self.assertRaises(ValueError):
            deployment_offsets(self.nodes)


class ScaleTest(unittest.TestCase):
    def test_low_word(self):
        import torch
        from cpro.expert_weight_view import compact_expert_scales
        # Include negative zero and a payload whose bits would change on conversion.
        low = torch.tensor([0, -(2**31), 0x3f800001, 0x7fc00001], dtype=torch.int32)
        high = torch.tensor([1, 0, -1, 2], dtype=torch.int32)
        encoded = torch.stack([low, high], dim=1).view(torch.int64).reshape(1, 2, 2)
        decoded = compact_expert_scales(encoded)
        self.assertEqual(decoded.dtype, torch.float32)
        self.assertTrue(decoded.is_contiguous())
        self.assertTrue(torch.equal(decoded.view(torch.int32).flatten(), low))
        with self.assertRaises(ValueError):
            compact_expert_scales(decoded)

    def test_projections(self):
        import torch
        from models.target_ops import ops
        def tensor(shape, dtype):
            return torch.empty(shape, dtype=dtype, device="meta")
        for rows, project in ((8, ops.decode_experts), (512, ops.prefill_experts)):
            for k, n in ((2048, 1024), (512, 2048)):
                x = tensor((rows, k), torch.int8)
                w = tensor((256, k, n//2), torch.int8)
                scales = tensor((256, k//256, n), torch.float32)
                counts = tensor((256,), torch.int32)
                per_token = tensor((rows,), torch.float32)
                y = project(x, w, scales, counts, per_token)
                self.assertEqual(tuple(y.shape), (rows, n))
                self.assertEqual(y.dtype, torch.float16)
                with self.assertRaises(ValueError):
                    project(x, w, scales.long(), counts, per_token)


if __name__ == "__main__":
    unittest.main()
