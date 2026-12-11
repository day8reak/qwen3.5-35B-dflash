"""Export ultra-fast W8A8 6-layer Incremental DFlash Draft using native INT8xINT8 X90DraftW8Linear
+ batched M=32 kv_proj([context, normed]) -> [k, v] (4x less KV weight DRAM!)
+ Cube FP16 FlashAttention + 1-core double-buffered CacheWrite. Exact same 21-in / 13-out ABI!"""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
import os
import torch
from torch import nn
from torch.nn import functional as F
from torch_delegate import LiteConfig, lite_export_context
from qwen35_moe_dflash.draft.incremental.torch_weight_export import external_weight_export
from qwen35_moe_dflash.model import DFlashDraftModel
from qwen35_moe_dflash.ops import TorchDFlashOps


def quantize_pack_w8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-K=2048-chunk per-channel symmetric INT8 quantization + X90DraftW8Linear L0B fractal packing.
    Weight layout: [K/2048, N/512, 32 kSub, 2 k32, 32 n16, 16 n, 32 k] reshaped to [N, K] INT8.
    Scale layout:  [K/2048, N] FP32.
    """
    w = weight.detach().to(torch.float32).contiguous()
    n, k = w.shape
    assert k % 2048 == 0 and n % 512 == 0, f"Unsupported W8 shape ({n}, {k})"
    k_chunks = k // 2048
    n_tiles = n // 512
    w_chunks = w.reshape(n, k_chunks, 2048)
    amax = w_chunks.abs().amax(dim=-1)
    scales = (amax / 127.0).clamp(min=1e-12)
    q = torch.round(w_chunks / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    scales_out = scales.transpose(0, 1).contiguous().to(torch.float32)
    q = q.reshape(n_tiles, 32, 16, k_chunks, 32, 2, 32)
    q_pack = q.permute(3, 0, 4, 5, 1, 2, 6).contiguous().reshape(n, k)
    return q_pack, scales_out


@torch.library.custom_op("x90draftfast::swiglu", mutates_args=())
def swiglu(x: torch.Tensor) -> torch.Tensor:
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


@swiglu.register_fake
def swiglu_shape(x):
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


@torch.library.custom_op("x90draftfast::draft_w8_linear", mutates_args=())
def draft_w8_linear(x: torch.Tensor, packed_w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x.new_empty((x.shape[0], packed_w.shape[0]), dtype=torch.float16)


@draft_w8_linear.register_fake
def draft_w8_linear_shape(x, packed_w, scale):
    return x.new_empty((x.shape[0], packed_w.shape[0]), dtype=torch.float16)


@torch.library.custom_op("x90draftfast::cache_write", mutates_args=())
def cache_write(k_in: torch.Tensor, v_in: torch.Tensor, k_new: torch.Tensor, v_new: torch.Tensor,
                start: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return k_in.clone(), v_in.clone()


@cache_write.register_fake
def cache_write_shape(k_in, v_in, k_new, v_new, start, valid):
    return k_in.new_empty(k_in.shape), v_in.new_empty(v_in.shape)


@torch.library.custom_op("x90draftfast::inc_attention", mutates_args=())
def inc_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                  k_noise: torch.Tensor, v_noise: torch.Tensor,
                  total_ctx: torch.Tensor, causal: torch.Tensor) -> torch.Tensor:
    return q.new_empty(q.shape)


@inc_attention.register_fake
def inc_attention_shape(q, k_cache, v_cache, k_noise, v_noise, total_ctx, causal):
    return q.new_empty(q.shape)


@torch.library.custom_op("x90draftfast::rms_norm", mutates_args=())
def draft_rms_norm(x: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    return x.new_empty(x.shape)


@draft_rms_norm.register_fake
def draft_rms_norm_shape(x, gamma):
    return x.new_empty(x.shape)


class PackedW8Linear(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        n, k = weight.shape
        self.out_features = n
        self.in_features = k
        qw, sc = quantize_pack_w8(weight)
        self.register_buffer("w", qw)
        self.register_buffer("scale", sc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape_prefix = x.shape[:-1]
        out = draft_w8_linear(x.reshape(-1, self.in_features), self.w, self.scale)
        return out.reshape(*shape_prefix, self.out_features)


class KirinFastOps(TorchDFlashOps):
    def rms_norm(self, x, weight, eps):
        orig_shape = x.shape
        out = draft_rms_norm(x.reshape(-1, orig_shape[-1]), weight)
        return out.reshape(orig_shape)


class DraftW8Fast6(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        base = DFlashDraftModel.from_pretrained(checkpoint, ops=KirinFastOps(), dtype=torch.float16)
        assert len(base.layers) == 6 and [l.self_attn.is_causal for l in base.layers] == [True] * 5 + [False]
        self.fc = PackedW8Linear(base.fc.weight)
        self.hidden_norm = base.hidden_norm
        self.norm = base.norm
        self.is_causal = [l.self_attn.is_causal for l in base.layers]
        self.layers = nn.ModuleList()
        for l in base.layers:
            mod = nn.Module()
            mod.input_layernorm = l.input_layernorm
            mod.post_attention_layernorm = l.post_attention_layernorm
            mod.q_norm = l.self_attn.q_norm
            mod.k_norm = l.self_attn.k_norm
            mod.q_proj = PackedW8Linear(l.self_attn.q_proj.weight)
            # Batch k_proj + v_proj into ONE [2048, 2048] W8 GEMM called with M=32 ([context, normed]) = 4x less KV DRAM!
            mod.kv_proj = PackedW8Linear(torch.cat((l.self_attn.k_proj.weight, l.self_attn.v_proj.weight), dim=0))
            mod.o_proj = PackedW8Linear(l.self_attn.o_proj.weight)
            mod.gate_up_proj = PackedW8Linear(torch.cat((l.mlp.gate_proj.weight, l.mlp.up_proj.weight), dim=0))
            mod.down_proj = PackedW8Linear(l.mlp.down_proj.weight)
            self.layers.append(mod)
        self.register_buffer("causal_one", torch.tensor([1], dtype=torch.int32))
        self.register_buffer("causal_zero", torch.tensor([0], dtype=torch.int32))

    def forward(self, new_ctx, noise_emb, ctx_cos, ctx_sin, noise_cos, noise_sin,
                ctx_start, ctx_valid, total_ctx,
                kc0, vc0, kc1, vc1, kc2, vc2, kc3, vc3, kc4, vc4, kc5, vc5):
        context = self.hidden_norm(self.fc(new_ctx))  # [1, 16, 2048]
        ctx2d = context.reshape(16, 2048)
        n = noise_emb                                 # [1, 16, 2048]
        caches_in = [(kc0, vc0), (kc1, vc1), (kc2, vc2), (kc3, vc3), (kc4, vc4), (kc5, vc5)]
        caches_out = []
        rotary = torch.ops.cann_local_lm.rotary_mul
        cc = ctx_cos.unsqueeze(2)
        cs = ctx_sin.unsqueeze(2)
        nc = noise_cos.unsqueeze(2)
        ns = noise_sin.unsqueeze(2)
        for idx, layer in enumerate(self.layers):
            kc, vc = caches_in[idx]
            normed = layer.input_layernorm(n)
            # Single M=32 x K=2048 x N=2048 W8 GEMM produces k_ctx, v_ctx, k_noise, v_noise at once!
            kv_in = torch.cat((ctx2d, normed.reshape(16, 2048)), dim=0)
            kv_all = layer.kv_proj(kv_in)  # [32, 2048]
            k_ctx_raw = kv_all[:16, :1024].reshape(1, 16, 8, 128)
            v_new = kv_all[:16, 1024:].reshape(1, 16, 8, 128)
            k_noise_raw = kv_all[16:, :1024].reshape(1, 16, 8, 128)
            v_noise = kv_all[16:, 1024:].reshape(1, 16, 8, 128)

            k_new = rotary(layer.k_norm(k_ctx_raw), cc, cs)
            kc_next, vc_next = cache_write(kc, vc, k_new, v_new, ctx_start, ctx_valid)
            caches_out.extend((kc_next, vc_next))

            q = rotary(layer.q_norm(layer.q_proj(normed).reshape(1, 16, 32, 128)), nc, ns)
            k_noise = rotary(layer.k_norm(k_noise_raw), nc, ns)

            causal_flag = self.causal_one if self.is_causal[idx] else self.causal_zero
            mixed = inc_attention(q, kc_next, vc_next, k_noise, v_noise, total_ctx, causal_flag)
            n = n + layer.o_proj(mixed.reshape(1, 16, 4096))
            n = n + layer.down_proj(swiglu(layer.gate_up_proj(layer.post_attention_layernorm(n))))
        hidden = self.norm(n).reshape(16, 2048)
        return (hidden, *caches_out)


def main():
    ckpt_str = os.environ.get("QWEN35_DRAFT_CKPT", "")
    if not ckpt_str:
        raise SystemExit("Please set QWEN35_DRAFT_CKPT to the Qwen3.5-35B-A3B-DFlash checkpoint directory.")
    ckpt = Path(ckpt_str)
    model = DraftW8Fast6(ckpt).eval().requires_grad_(False)
    inputs = [
        torch.zeros(1, 16, 16384, dtype=torch.float16),
        torch.zeros(1, 16, 2048, dtype=torch.float16),
        torch.ones(1, 16, 128, dtype=torch.float16),
        torch.zeros(1, 16, 128, dtype=torch.float16),
        torch.ones(1, 16, 128, dtype=torch.float16),
        torch.zeros(1, 16, 128, dtype=torch.float16),
        torch.zeros(1, dtype=torch.int32),
        torch.full((1,), 16, dtype=torch.int32),
        torch.full((1,), 16, dtype=torch.int32),
    ]
    for _ in range(12):
        inputs.append(torch.zeros(1, 2048, 8, 128, dtype=torch.float16))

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
        from cann_local_lm.converter.export.ge_converters import register_ge_converters
        register_ge_converters()

        @torchair.register_fx_node_ge_converter(torch.ops.x90draftfast.swiglu.default)
        def ge_swiglu(x, meta_outputs=None):
            return ge.SwiGlu(x, dim=-1)

        @torchair.register_fx_node_ge_converter(torch.ops.x90draftfast.draft_w8_linear.default)
        def ge_draft_w8_linear(x, packed_w, scale, meta_outputs=None):
            return ge_op(op_type="X90DraftW8Linear",
                         inputs={"x": x, "w": packed_w, "scale": scale},
                         outputs=["y"])

        @torchair.register_fx_node_ge_converter(torch.ops.x90draftfast.cache_write.default)
        def ge_cache_write(k_in, v_in, k_new, v_new, start, valid, meta_outputs=None):
            return ge_op(op_type="X90DraftCacheWrite",
                         inputs={"k_in": k_in, "v_in": v_in, "k_new": k_new, "v_new": v_new,
                                 "start": start, "valid": valid},
                         outputs=["k_out", "v_out"])

        @torchair.register_fx_node_ge_converter(torch.ops.x90draftfast.inc_attention.default)
        def ge_inc_attention(q, k_cache, v_cache, k_noise, v_noise, total_ctx, causal, meta_outputs=None):
            return ge_op(op_type="X90DraftIncAttention",
                         inputs={"q": q, "k_cache": k_cache, "v_cache": v_cache,
                                 "k_noise": k_noise, "v_noise": v_noise,
                                 "total_ctx": total_ctx, "causal": causal},
                         outputs=["y"])

        @torchair.register_fx_node_ge_converter(torch.ops.x90draftfast.rms_norm.default)
        def ge_rms_norm(x, gamma, meta_outputs=None):
            return ge_op(op_type="X90DraftRmsNorm",
                         inputs={"x": x, "gamma": gamma},
                         outputs=["y"])

        def write_air(data, options):
            graph = ModelDef.FromString(data).graph[0]
            ops = Counter(op.type for op in graph.op)
            print("DRAFT6_W8_OPS:", json.dumps(dict(sorted(ops.items())), indent=2), flush=True)
            assert ops["X90DraftCacheWrite"] == 6 and ops["X90DraftIncAttention"] == 6 and ops["X90DraftW8Linear"] == 31
            (Path(options["export_path_dir"]) / options["export_name"]).write_bytes(data)

        cfg = torchair.CompilerConfig()
        cfg.experimental_config.pattern_fusion_pass = False
        with patch.object(_torchair, "export", write_air, create=True), external_weight_export() as ev:
            torchair.dynamo_export(*inputs, model=model, config=cfg, export_path="weight",
                                   export_name="draft6_inc", dynamic=False)
        Path("external-weights.json").write_text(json.dumps(ev, indent=2) + "\n")
        print("DRAFT6_W8_EXPORTED_OK")


if __name__ == "__main__":
    main()
