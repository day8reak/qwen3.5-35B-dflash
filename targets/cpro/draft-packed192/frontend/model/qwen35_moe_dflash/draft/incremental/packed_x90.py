"""KirinX90 inputs for the six-layer packed incremental Draft."""


import torch
from torch.nn import functional as F

from .torch_model import IncrementalDraft


def pack_target_features(features):
    """Place each of the 16 token feature vectors in its own 4 × 4 image tile."""
    if tuple(features.shape) != (1, 16, 16384):
        raise ValueError("Expected 16 rows of eight 2048-wide Target features")
    return (features.reshape(4, 4, 1024, 4, 4).permute(2, 0, 3, 1, 4)
            .reshape(1, 1024, 16, 16).contiguous())


@torch.library.custom_op("qwen35_x90::packed_swiglu", mutates_args=(), device_types="cpu")
def packed_swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, dim=-1)
    return F.silu(gate) * up


@packed_swiglu.register_fake
def _packed_swiglu_meta(x):
    if x.shape[-1] % 2 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("SwiGlu requires paired gate/up rows of a supported dtype")
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


def register_packed_swiglu(torchair):
    from torchair._ge_concrete_graph import ge_apis as ge

    @torchair.register_fx_node_ge_converter(torch.ops.qwen35_x90.packed_swiglu.default)
    def lower(x, meta_outputs=None):
        return ge.SwiGlu(x, dim=-1)


class PackedX90Draft(IncrementalDraft):
    """Use spatially packed FP16 features and precomputed RoPE coefficients."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.host_embedding or self.context_rows != 16 or self.k != 15:
            raise ValueError("PackedX90Draft requires packed host embeddings, C16 and K15")
        self.register_buffer("cos_table", self.rope_phases.cos().half(), persistent=False)
        self.register_buffer("sin_table", self.rope_phases.sin().half(), persistent=False)

    @staticmethod
    def gate_activation(gate_up):
        return packed_swiglu(gate_up)

    def project_features(self, features):
        fc = self.draft.fc
        weight = fc.weight.reshape(fc.out_features, fc.in_features // 16, 4, 4)
        projected = F.conv2d(features, weight, stride=4)
        return projected.permute(0, 2, 3, 1).reshape(1, self.context_rows, fc.out_features)

    def control_rope(self, positions, dtype):
        cosine = F.embedding(positions.int(), self.cos_table)
        sine = F.embedding(positions.int(), self.sin_table)
        return torch.cat((cosine, cosine), -1).to(dtype), torch.cat((sine, sine), -1).to(dtype)

    def abi(self):
        contract = super().abi()
        contract["inputs"][0] = dict(name="packed_features", dtype="float16", shape=[1, 1024, 16, 16])
        return contract


class AbsolutePositionPackedDraft(PackedX90Draft):
    """Accept absolute RoPE coefficients independently of the physical cache row."""

    def abi(self):
        contract = super().abi()
        for name in ("position_cos", "position_sin"):
            contract["inputs"].append(dict(name=name, dtype="float16", shape=[1, 32, self.config.head_dim]))
        return contract

    def example_inputs(self):
        values = super().example_inputs()
        values[-2].fill_(1)
        return values
