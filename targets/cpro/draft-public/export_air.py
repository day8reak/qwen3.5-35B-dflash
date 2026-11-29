"""Export the fixed 16-context, 16-draft-position CPro graph and its tiled LM head."""
import argparse
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch_delegate import LiteConfig, lite_export_context

from qwen35_moe_dflash.draft.incremental.torch_weight_export import external_weight_export
from qwen35_moe_dflash.model import DFlashDraftModel
from qwen35_moe_dflash.ops import TorchDFlashOps


@torch.library.custom_op("x90draft::swiglu", mutates_args=())
def swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


@swiglu.register_fake
def swiglu_shape(x):
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


@torch.library.custom_op("x90draft::linear", mutates_args=())
def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return F.linear(x, w)


@linear.register_fake
def linear_shape(x, w):
    return x.new_empty((x.shape[0], w.shape[0]))


@torch.library.custom_op("x90draft::group_attention", mutates_args=())
def group_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    mask: torch.Tensor, causal: bool) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(4, 1),
        v.transpose(1, 2).repeat_interleave(4, 1), attn_mask=~mask if causal else None
    ).transpose(1, 2).contiguous()


@group_attention.register_fake
def attention_shape(q, k, v, mask, causal):
    return q.new_empty(q.shape)


class KirinOps(TorchDFlashOps):
    def linear(self, x, w):
        return linear(x.reshape(-1, w.shape[1]), w).reshape(*x.shape[:-1], w.shape[0])

    def swiglu(self, gate, up):
        return swiglu(torch.cat((gate, up), -1))

    def rms_norm(self, x, weight, eps):
        return torch.ops.cann_local_lm.rms_norm(x, weight, eps)[0]


class DraftCore(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.model = DFlashDraftModel.from_pretrained(checkpoint, ops=KirinOps(), dtype=torch.float16)
        layers = self.model.layers
        if len(layers) != 6 or [layer.self_attn.is_causal for layer in layers] != [True] * 5 + [False]:
            raise ValueError("Expected five causal layers and one full-attention layer")

    def forward(self, x, n, co, si, blocked):
        m = self.model
        context = m.hidden_norm(m.fc(x))
        for layer in m.layers:
            attn = layer.self_attn
            normalized = layer.input_layernorm(n)
            q = attn.q_norm(attn.q_proj(normalized).reshape(1, 16, 32, 128))
            kv = torch.cat((context, normalized), dim=1)
            k = attn.k_norm(attn.k_proj(kv).reshape(1, 32, 8, 128))
            v = attn.v_proj(kv).reshape(1, 32, 8, 128)
            rotary = torch.ops.cann_local_lm.rotary_mul
            q = rotary(q, co[:, 16:].unsqueeze(2), si[:, 16:].unsqueeze(2))
            k = rotary(k, co.unsqueeze(2), si.unsqueeze(2))
            mixed = group_attention(q, k, v, blocked, attn.is_causal)
            n = n + attn.o_proj(mixed.reshape(1, 16, 4096))
            n = n + layer.mlp(layer.post_attention_layernorm(n))
        return m.norm(n)


class HeadTile(nn.Module):
    def forward(self, x, w):
        return linear(x, w)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["core", "head_tile"])
    parser.add_argument("--draft", type=Path, required=True)
    args = parser.parse_args()
    core = args.kind == "core"
    if core:
        model = DraftCore(args.draft)
        inputs = [torch.zeros(1,16,16384).half(), torch.zeros(1,16,2048).half(),
                  torch.ones(1,32,128).half(), torch.zeros(1,32,128).half(),
                  torch.zeros(1,1,16,32,dtype=torch.bool)]
    else:
        model = HeadTile()
        inputs = [torch.zeros(16,2048).half(), torch.zeros(512,2048).half()]
    model.eval().requires_grad_(False)
    torch.utils.rename_privateuse1_backend("npu")
    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True, for_module=False, for_packed_sequence=False)
    with lite_export_context(LiteConfig(target_soc="KirinX90")):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        import torchair
        from torchair.core import _torchair
        from torchair._ge_concrete_graph import ge_apis as ge
        from torchair._ge_concrete_graph.compat_ir import ge_op
        from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef
        from torchair.ge import attr
        from cann_local_lm.converter.export.ge_converters import register_ge_converters
        register_ge_converters()

        @torchair.register_fx_node_ge_converter(torch.ops.x90draft.swiglu.default)
        def ge_swiglu(x, meta_outputs=None):
            return ge.SwiGlu(x, dim=-1)

        @torchair.register_fx_node_ge_converter(torch.ops.x90draft.linear.default)
        def ge_linear(x, w, meta_outputs=None):
            return ge_op(op_type="MatMulV3", inputs={"x1": x, "x2": w}, outputs=["y"],
                         attrs={"transpose_x1": attr.Bool(False), "transpose_x2": attr.Bool(True)})

        @torchair.register_fx_node_ge_converter(torch.ops.x90draft.group_attention.default)
        def ge_attention(q, k, v, mask, causal, meta_outputs=None):
            from torchair.ge import DataType
            # Layer 5 attends to all 32 keys. A literal avoids FakeTensor storage
            # access when TorchAir creates the constant inside Dynamo tracing.
            blocked = mask if causal else ge.Const([[[[False] * 32 for _ in range(16)]]],
                                                   dtype=DataType.DT_BOOL)
            return ge_op(op_type="DraftAttention", inputs={"q": q, "k": k, "v": v,
                         "blocked": blocked}, outputs=["y"])

        def write_air(data, options):
            graph = ModelDef.FromString(data).graph[0]
            ops = Counter(op.type for op in graph.op)
            expected = ({"MatMulV3":43, "SwiGlu":6, "DraftAttention":6,
                         "FileConstant":69, "Data":5} if core else {"MatMulV3":1, "Data":2})
            if any(ops[name] != count for name, count in expected.items()):
                raise ValueError(f"Unexpected Draft AIR operator inventory: {ops}")
            (Path(options["export_path_dir"]) / options["export_name"]).write_bytes(data)
            print(dict(ops))

        cfg = torchair.CompilerConfig()
        cfg.experimental_config.pattern_fusion_pass = False
        with patch.object(_torchair, "export", write_air, create=True), (
                external_weight_export() if core else nullcontext()):
            torchair.dynamo_export(*inputs, model=model, config=cfg, export_path="weight",
                                   export_name=args.kind, dynamic=False)


if __name__ == "__main__":
    main()
