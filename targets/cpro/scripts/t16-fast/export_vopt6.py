"""Self-contained vopt6 Verify + Commit + Draft-W4-Head exporter supporting BOTH M=16 and M=8!

Targets:
  - commit_gdn30  (--rows 16|8): 30 GDN layers in 1 zero-weight OMC using ReplayV3 (152 in / 30 out)
  - draft_w4_head (--rows 16):   2-op fused Draft LM Head: DynamicQuant -> X90VerifyLmHeadArgMax (0 StableArgMax!)
  - verify_block  (--block 0..9, --rows 16|8): 4L smoke-test block
  - verify_half0  (--rows 16|8): embed + L0..19 (20L, ~8.5 GiB, 45 in / 90 out, compact FP32 expert scales!)
  - verify_half1  (--rows 16|8): L20..39 + norm + X90VerifyLmHeadArgMax + Accept (20L, ~8.5 GiB, 46 in / 91 out!)
"""
import argparse
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch_delegate import LiteConfig, lite_export_context
from qwen35_moe_dflash.draft.incremental.torch_weight_export import external_weight_export

R = Path(os.environ.get("DFLASH_WORK_DIR", "."))
ORIG = os.environ.get("QWEN35_TARGET_CKPT", "")
PACKED = Path(os.environ.get("DFLASH_PACKED_WEIGHTS", str(R / "weights-forty-board-aligned")))
DT = {name: getattr(torch, name) for name in ("float16", "float32", "int8", "int32", "int64")}
FEATURE_LAYERS = {1, 6, 11, 16, 22, 27, 32, 37}

LIB = torch.library.Library("vopt6", "DEF")
LIB.define("entry(Tensor[] xs) -> Tensor[]")
LIB.impl("entry", lambda xs: [torch.empty_like(x) for x in xs], "Meta")

# Define every custom op used in vopt6 (exact input/output names matching verify40vopt / stock op_host)
OP_SPECS = [
    ("X90FirstInt32", [("x",)], [("y", torch.int32, lambda a: [1])]),
    ("X90EmbedDequant", [("weight",), ("scale",), ("ids",)], [("out", torch.float16, lambda a: [a[2].shape[0], 2048])]),
    ("DynamicQuant", [("x",)], [
        ("y", torch.int8, lambda a: list(a[0].shape)),
        ("scale", torch.float32, lambda a: [a[0].shape[0]]),
    ]),
    ("X90Sigmoid", [("x",)], [("y", torch.float16, lambda a: list(a[0].shape))]),
    ("X90GdrDecayFp32", [("a",), ("bias",), ("factor",)], [("y", torch.float32, lambda a: list(a[0].shape))]),
    ("X90DflashBlockLinear", [("x1",), ("x2",), ("scale",), ("pertoken_scale",)],
     [("y", torch.float16, lambda a: [a[0].shape[0], a[2].shape[-1]])]),
    ("X90QLinearSmallFp32Token", [("x1",), ("x2",), ("scale",), ("pertoken_scale",)],
     [("y", torch.float16, lambda a: [a[0].shape[0], a[2].shape[-1]])]),
    ("X90QLinearSmallFp32Group", [("x1",), ("x2",), ("scale",), ("pertoken_scale",)],
     [("y", torch.float16, lambda a: [a[0].shape[0], a[2].shape[-1]])]),
    ("X90VerifyRmsNormQuant", [("x",), ("delta",)], [
        ("codes", torch.int8, lambda a: list(a[0].shape)),
        ("scales", torch.float32, lambda a: [a[0].shape[0]]),
    ]),
    ("X90VerifyRmsNormQuantGate", [("x",), ("delta",), ("gate_weight",)], [
        ("codes", torch.int8, lambda a: list(a[0].shape)),
        ("scales", torch.float32, lambda a: [a[0].shape[0]]),
        ("shared_gate", torch.float16, lambda a: [a[0].shape[0]]),
    ]),
    ("X90VerifyConvSiluQkv", [("projected",), ("prior",), ("filter",)], [
        ("query", torch.float16, lambda a: [a[0].shape[0], 2048]),
        ("key", torch.float16, lambda a: [a[0].shape[0], 2048]),
        ("value", torch.float16, lambda a: [a[0].shape[0], 4096]),
    ]),
    ("X90Chunk16PredictRanks", [("query",), ("key",), ("value",), ("log_decay",), ("beta",), ("initial",), ("count",)], [
        ("core", torch.float16, lambda a: [a[0].shape[0], 4096]),
        ("ranks", torch.float32, lambda a: [32, a[0].shape[0], 128]),
    ]),
    ("X90Chunk16ReplayRanks", [("key",), ("value",), ("log_decay",), ("beta",), ("initial",), ("count",), ("ranks",)], [
        ("state", torch.float16, lambda a: [32, 128, 128]),
    ]),
    ("X90Chunk16ReplayAndPredictRanks", [
        ("query",), ("key",), ("value",), ("log_decay",), ("beta",), ("initial",), ("count",),
        ("prev_key",), ("prev_log_decay",), ("prev_ranks",), ("prev_count",)], [
        ("core", torch.float16, lambda a: [a[0].shape[0], 4096]),
        ("ranks", torch.float32, lambda a: [32, a[0].shape[0], 128]),
        ("state_out", torch.float16, lambda a: [32, 128, 128]),
    ]),
    ("X90VerifyGdnGateQuant", [("core",), ("gamma",), ("gate",)], [
        ("codes", torch.int8, lambda a: list(a[0].shape)),
        ("scales", torch.float32, lambda a: [a[0].shape[0]]),
    ]),
    ("X90VerifyQueryGateNormRope", [("projected",), ("gamma",), ("pos",), ("cos_tbl",), ("sin_tbl",)], [
        ("query", torch.float16, lambda a: [a[0].shape[0], 16, 256]),
        ("gate", torch.float16, lambda a: [a[0].shape[0], 4096]),
    ]),
    ("X90VerifyHeadNormRope", [("x",), ("gamma",), ("pos",), ("cos_tbl",), ("sin_tbl",)], [
        ("y", torch.float16, lambda a: [a[0].shape[0], 512]),
    ]),
    ("X90VerifyFlatAttentionV3", [
        ("query",), ("key_cache",), ("val_cache",), ("k_new",), ("v_new",),
        ("mask",), ("pages",), ("start",), ("valid",), ("length",)],
     [("context", torch.float16, lambda a: [a[0].shape[0], 4096])]),
    ("X90VerifyGateMulQuant", [("ctx",), ("gate",)], [
        ("codes", torch.int8, lambda a: list(a[0].shape)),
        ("scales", torch.float32, lambda a: [a[0].shape[0]]),
    ]),
    ("X90VerifyMoeInputProj", [
        ("x",), ("token_scale",), ("gate_weight",), ("gate_scale",),
        ("up_weight",), ("up_scale",), ("router_weight",), ("router_scale",)], [
        ("shared_codes", torch.int8, lambda a: [a[0].shape[0], 512]),
        ("shared_scales", torch.float32, lambda a: [a[0].shape[0]]),
        ("router", torch.float16, lambda a: [a[0].shape[0], 256]),
    ]),
    ("X90MainRouter", [("x",)], [
        ("y", torch.float16, lambda a: [a[0].shape[0], 8]),
        ("ids", torch.int32, lambda a: [a[0].shape[0], 8]),
    ]),
    ("X90VerifyRoutedUpQuant", [("x",), ("w",), ("scale",), ("expert_ids",), ("per_token_scale",)], [
        ("out_codes", torch.int8, lambda a: [a[0].shape[0] * 8, 512]),
        ("out_scales", torch.float32, lambda a: [a[0].shape[0] * 8]),
    ]),
    ("X90VerifyRoutedDownSum", [
        ("x",), ("w",), ("scale",), ("expert_ids",), ("per_token_scale",),
        ("router_scores",), ("shared_out",), ("shared_gate",), ("residual",)],
     [("y", torch.float16, lambda a: [a[3].shape[0], 2048])]),
    ("X90VerifyLmHeadArgMax", [("x1",), ("x2",), ("scale",), ("pertoken_scale",)],
     [("top1", torch.int32, lambda a: [a[0].shape[0]])]),
    ("X90VerifyAccept16", [("target_ids",), ("input_ids",), ("valid",)], [
        ("accepted", torch.int32, lambda a: [1]),
        ("following", torch.int32, lambda a: [1]),
    ]),
]

for _op_name, _ins, _outs in OP_SPECS:
    _ret = "Tensor" if len(_outs) == 1 else "(" + ", ".join(["Tensor"] * len(_outs)) + ")"
    LIB.define(f"{_op_name}(" + ", ".join(f"Tensor {x[0]}" for x in _ins) + f") -> {_ret}")

    def _make_meta(outs):
        def _meta(*args):
            res = tuple(args[0].new_empty(sh(args), dtype=dt) for _, dt, sh in outs)
            return res[0] if len(res) == 1 else res
        return _meta

    LIB.impl(_op_name, _make_meta(_outs), "Meta")

ops = torch.ops.vopt6


def register_vopt6_converters():
    import torchair
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @torchair.register_fx_node_ge_converter(torch.ops.vopt6.entry.default)
    def _entry_ge(xs, meta_outputs=None):
        return list(xs)

    for op_name, ins, outs in OP_SPECS:
        in_names = [x[0] for x in ins]
        out_names = [x[0] for x in outs]
        params = ", ".join(in_names)
        in_dict = ", ".join(f"{n!r}: {n}" for n in in_names)
        code = (
            f"def _conv({params}, meta_outputs=None):\n"
            f"    return ge_op(op_type={op_name!r}, inputs={{{in_dict}}}, outputs={out_names!r})\n"
        )
        ns = {"ge_op": ge_op}
        exec(code, ns)
        torchair.register_fx_node_ge_converter(getattr(torch.ops.vopt6, op_name).default)(ns["_conv"])


def load_subset_params_vopt6(module, packed_dir: Path, original_dir: Path, keep_fn):
    """Load packed parameters, compacting expert_int4 scales int64 -> low-word FP32 (matching pack_t64_zero_delta COMPACT)."""
    manifest = json.loads((packed_dir / "manifest.json").read_text())
    module.weight_names = {}
    module.scale_names = {}
    module.mapped_sources = {}
    from safetensors import safe_open

    for record in manifest["tensors"]:
        key = record["key"]
        if not keep_fn(key):
            continue
        folder = packed_dir / Path(record["source_record"]).stem
        for role, names in (("weights", module.weight_names), ("scales", module.scale_names)):
            spec = record.get(role)
            if spec is None:
                continue
            path = folder / spec["path"]
            shape = spec["shape"]
            if role == "scales" and record["kind"] == "expert_int4":
                # Compact int64 [256, G, N] -> low-word FP32 [256, G, N] (2x smaller, zero-delta COMPACT on board!)
                raw = np.fromfile(path, dtype=np.int64)
                comp = np.ascontiguousarray(raw.view(np.uint32)[::2]).view(np.float32).reshape(shape)
                value = torch.from_numpy(comp)
            else:
                dtype = DT[spec["dtype"]]
                if role == "weights" and record["kind"] == "expert_int4":
                    experts, n, k = record["logical_shape"]
                    dtype = torch.int8
                    shape = [experts, k // 64, n * 32]
                size = math.prod(shape)
                assert path.stat().st_size == size * torch.empty((), dtype=dtype).element_size(), key
                value = torch.from_file(str(path), shared=False, size=size, dtype=dtype).reshape(shape)
                module.mapped_sources[value.data_ptr()] = (path, path.stat().st_size)
            pname = f"p_{len(module.weight_names) + len(module.scale_names)}"
            module.register_parameter(pname, torch.nn.Parameter(value, requires_grad=False))
            names[key] = pname
        if key.endswith(".A_log"):
            source = json.loads(Path(record["source_record"]).read_text())["converted"]["source"]
            with safe_open(str(original_dir / source["shard"]), framework="pt", device="cpu") as f:
                a = f.get_tensor(source["tensor"]).float()
            module.register_buffer("negative_exp_a_" + key.split(".")[2], -torch.exp(a))


class VerifyLayersBase(torch.nn.Module):
    def __init__(self, l0: int, l1: int, rows: int, with_embed: bool, with_head: bool, max_ctx: int = 2048):
        super().__init__()
        assert max_ctx % 32 == 0 and 1 <= (max_ctx // 32) <= 4096, f"Unsupported max_ctx={max_ctx}"
        self.l0, self.l1, self.rows = l0, l1, rows
        self.with_embed, self.with_head = with_embed, with_head
        self.max_ctx = max_ctx
        self.num_pages = max_ctx // 32
        self.dynamic_rope = (max_ctx > 2048)

        def keep(k: str) -> bool:
            if with_embed and k == "target.embed_tokens.weight":
                return True
            if with_head and k in ("target.norm.weight", "target.lm_head.weight"):
                return True
            if k.startswith("target.layers."):
                li = int(k.split(".")[2])
                return l0 <= li < l1
            return False

        load_subset_params_vopt6(self, PACKED, Path(ORIG), keep)
        self.register_buffer("pages", torch.arange(self.num_pages, dtype=torch.int32))
        if self.dynamic_rope:
            # Causal mask is generated on-the-fly in UB by X90VerifyFlatAttentionV3 (zero 2MiB mask traffic at 64K!)
            self.register_buffer("dummy_mask", torch.zeros(rows, 32, dtype=torch.float16))
        else:
            freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
            phase = torch.arange(max_ctx, dtype=torch.float32).reshape(-1, 1) * freq.reshape(1, 32)
            phase = torch.cat((phase, phase), -1)
            self.register_buffer("rope_cosine", phase.cos().half())
            self.register_buffer("rope_sine", phase.sin().half())

    def w(self, key): return getattr(self, self.weight_names[key])
    def s(self, key): return getattr(self, self.scale_names[key])

    def run_layers(self, hidden, position_ids, valid, start, mask, allqlen, states):
        M = self.rows
        bundles = []
        feat_outs = []
        for idx, layer in enumerate(range(self.l0, self.l1)):
            prefix = f"target.layers.{layer}"
            old0, old1 = states[2 * idx], states[2 * idx + 1]
            qx, scx = ops.X90VerifyRmsNormQuant(hidden, self.w(prefix + ".input_layernorm.weight"))
            if layer % 4 != 3:
                p = prefix + ".linear_attn"
                proj = ops.X90DflashBlockLinear(qx, self.w(p + ".in_proj_qkv.weight"), self.s(p + ".in_proj_qkv.weight"), scx)
                q, k, v = ops.X90VerifyConvSiluQkv(proj, old0.reshape(8192, 4), self.w(p + ".conv1d.weight").reshape(8192, 4))
                b_lin = ops.X90QLinearSmallFp32Token(qx, self.w(p + ".in_proj_b.weight"), self.s(p + ".in_proj_b.weight"), scx)
                beta = ops.X90Sigmoid(b_lin)
                a_lin = ops.X90QLinearSmallFp32Group(qx, self.w(p + ".in_proj_a.weight"), self.s(p + ".in_proj_a.weight"), scx)
                decay = ops.X90GdrDecayFp32(a_lin, self.w(p + ".dt_bias"), getattr(self, f"negative_exp_a_{layer}"))
                core, ranks = ops.X90Chunk16PredictRanks(q, k, v, decay, beta, old1.reshape(32, 128, 128), valid)
                gate = ops.X90DflashBlockLinear(qx, self.w(p + ".in_proj_z.weight"), self.s(p + ".in_proj_z.weight"), scx)
                qg, scg = ops.X90VerifyGdnGateQuant(core, self.w(p + ".norm.weight"), gate)
                mixed = ops.X90DflashBlockLinear(qg, self.w(p + ".out_proj.weight"), self.s(p + ".out_proj.weight"), scg)
                bundles.extend((proj, k, decay, beta, ranks))
            else:
                p = prefix + ".self_attn"
                qg_proj = ops.X90DflashBlockLinear(qx, self.w(p + ".q_proj.weight"), self.s(p + ".q_proj.weight"), scx)
                q, gate = ops.X90VerifyQueryGateNormRope(qg_proj, self.w(p + ".q_norm.weight"), position_ids, self.rope_cosine, self.rope_sine)
                k_raw = ops.X90QLinearSmallFp32Token(qx, self.w(p + ".k_proj.weight"), self.s(p + ".k_proj.weight"), scx)
                k = ops.X90VerifyHeadNormRope(k_raw, self.w(p + ".k_norm.weight"), position_ids, self.rope_cosine, self.rope_sine)
                v = ops.X90QLinearSmallFp32Token(qx, self.w(p + ".v_proj.weight"), self.s(p + ".v_proj.weight"), scx)
                ctx = ops.X90VerifyFlatAttentionV3(q, old0, old1, k, v, mask, self.pages, start, valid, allqlen)
                qc, scc = ops.X90VerifyGateMulQuant(ctx, gate)
                mixed = ops.X90DflashBlockLinear(qc, self.w(p + ".o_proj.weight"), self.s(p + ".o_proj.weight"), scc)
                bundles.extend((k, v))

            hidden = hidden + mixed

            # Fused MoE: RmsNormQuantGate + MoeInputProj + Router + RoutedUpQuant + SharedDown + RoutedDownSum(with residual!)
            mp = prefix + ".mlp"
            mq, msc, sh_gate = ops.X90VerifyRmsNormQuantGate(
                hidden, self.w(prefix + ".post_attention_layernorm.weight"), self.w(mp + ".shared_expert_gate.weight").reshape(2048))
            sh_q, sh_sc, r_logits = ops.X90VerifyMoeInputProj(
                mq, msc,
                self.w(mp + ".shared_expert.gate_proj.weight"), self.s(mp + ".shared_expert.gate_proj.weight"),
                self.w(mp + ".shared_expert.up_proj.weight"), self.s(mp + ".shared_expert.up_proj.weight"),
                self.w(mp + ".gate.weight"), self.s(mp + ".gate.weight"))
            r_scores, r_ids = ops.X90MainRouter(r_logits)
            eq, esc = ops.X90VerifyRoutedUpQuant(
                mq, self.w(mp + ".experts.gate_up_proj"), self.s(mp + ".experts.gate_up_proj"), r_ids, msc)
            sh_out = ops.X90QLinearSmallFp32Token(
                sh_q, self.w(mp + ".shared_expert.down_proj.weight"), self.s(mp + ".shared_expert.down_proj.weight"), sh_sc)
            hidden = ops.X90VerifyRoutedDownSum(
                eq, self.w(mp + ".experts.down_proj"), self.s(mp + ".experts.down_proj"),
                r_ids, esc, r_scores, sh_out, sh_gate, hidden)
            if layer in FEATURE_LAYERS:
                feat_outs.append(hidden)
        return hidden, feat_outs, bundles

    def run_layers_v7(self, hidden, position_ids, valid, prev_valid, start, mask, allqlen, states,
                      rope_cos=None, rope_sin=None):
        """Inline fused GDN commit + predict (X90Chunk16ReplayAndPredictRanks): zero commit_gdn30 OMC!
        Per GDN layer:
          inputs[5]  = (conv_in[1,1,8192,4], state_in[1,32,128,128], prev_k[M,2048], prev_decay[M,32], prev_ranks[32,M,128])
          outputs[5] = (proj[M,8192], state_out[1,32,128,128], cur_k[M,2048], cur_decay[M,32], cur_ranks[32,M,128])
        Per GQA layer:
          inputs[2]  = (k_cache[num_pages,32,32,16], v_cache[num_pages,32,32,16])  # 64 pages=2K, 2048 pages=64K
          outputs[2] = (k_new[M,512], v_new[M,512])
        """
        M = self.rows
        rc = rope_cos if rope_cos is not None else self.rope_cosine
        rs = rope_sin if rope_sin is not None else self.rope_sine
        mk = mask if mask is not None else self.dummy_mask
        bundles = []
        feat_outs = []
        off = 0
        for layer in range(self.l0, self.l1):
            prefix = f"target.layers.{layer}"
            qx, scx = ops.X90VerifyRmsNormQuant(hidden, self.w(prefix + ".input_layernorm.weight"))
            if layer % 4 != 3:
                old_conv, old_state, prev_k, prev_d, prev_r = states[off:off + 5]
                off += 5
                p = prefix + ".linear_attn"
                proj = ops.X90DflashBlockLinear(qx, self.w(p + ".in_proj_qkv.weight"), self.s(p + ".in_proj_qkv.weight"), scx)
                q, k, v = ops.X90VerifyConvSiluQkv(proj, old_conv.reshape(8192, 4), self.w(p + ".conv1d.weight").reshape(8192, 4))
                b_lin = ops.X90QLinearSmallFp32Token(qx, self.w(p + ".in_proj_b.weight"), self.s(p + ".in_proj_b.weight"), scx)
                beta = ops.X90Sigmoid(b_lin)
                a_lin = ops.X90QLinearSmallFp32Group(qx, self.w(p + ".in_proj_a.weight"), self.s(p + ".in_proj_a.weight"), scx)
                decay = ops.X90GdrDecayFp32(a_lin, self.w(p + ".dt_bias"), getattr(self, f"negative_exp_a_{layer}"))
                core, ranks, new_state = ops.X90Chunk16ReplayAndPredictRanks(
                    q, k, v, decay, beta, old_state.reshape(32, 128, 128), valid,
                    prev_k.reshape(M, 2048), prev_d.reshape(M, 32), prev_r.reshape(32, M, 128), prev_valid)
                gate = ops.X90DflashBlockLinear(qx, self.w(p + ".in_proj_z.weight"), self.s(p + ".in_proj_z.weight"), scx)
                qg, scg = ops.X90VerifyGdnGateQuant(core, self.w(p + ".norm.weight"), gate)
                mixed = ops.X90DflashBlockLinear(qg, self.w(p + ".out_proj.weight"), self.s(p + ".out_proj.weight"), scg)
                bundles.extend((proj, new_state.reshape(1, 32, 128, 128), k, decay, ranks))
            else:
                p = prefix + ".self_attn"
                qg_proj = ops.X90DflashBlockLinear(qx, self.w(p + ".q_proj.weight"), self.s(p + ".q_proj.weight"), scx)
                q, gate = ops.X90VerifyQueryGateNormRope(qg_proj, self.w(p + ".q_norm.weight"), position_ids, rc, rs)
                k_raw = ops.X90QLinearSmallFp32Token(qx, self.w(p + ".k_proj.weight"), self.s(p + ".k_proj.weight"), scx)
                k = ops.X90VerifyHeadNormRope(k_raw, self.w(p + ".k_norm.weight"), position_ids, rc, rs)
                v = ops.X90QLinearSmallFp32Token(qx, self.w(p + ".v_proj.weight"), self.s(p + ".v_proj.weight"), scx)
                old0, old1 = states[off:off + 2]
                off += 2
                ctx = ops.X90VerifyFlatAttentionV3(q, old0, old1, k, v, mk, self.pages, start, valid, allqlen)
                qc, scc = ops.X90VerifyGateMulQuant(ctx, gate)
                mixed = ops.X90DflashBlockLinear(qc, self.w(p + ".o_proj.weight"), self.s(p + ".o_proj.weight"), scc)
                bundles.extend((k, v))

            hidden = hidden + mixed
            mp = prefix + ".mlp"
            mq, msc, sh_gate = ops.X90VerifyRmsNormQuantGate(
                hidden, self.w(prefix + ".post_attention_layernorm.weight"), self.w(mp + ".shared_expert_gate.weight").reshape(2048))
            sh_q, sh_sc, r_logits = ops.X90VerifyMoeInputProj(
                mq, msc,
                self.w(mp + ".shared_expert.gate_proj.weight"), self.s(mp + ".shared_expert.gate_proj.weight"),
                self.w(mp + ".shared_expert.up_proj.weight"), self.s(mp + ".shared_expert.up_proj.weight"),
                self.w(mp + ".gate.weight"), self.s(mp + ".gate.weight"))
            r_scores, r_ids = ops.X90MainRouter(r_logits)
            eq, esc = ops.X90VerifyRoutedUpQuant(
                mq, self.w(mp + ".experts.gate_up_proj"), self.s(mp + ".experts.gate_up_proj"), r_ids, msc)
            sh_out = ops.X90QLinearSmallFp32Token(
                sh_q, self.w(mp + ".shared_expert.down_proj.weight"), self.s(mp + ".shared_expert.down_proj.weight"), sh_sc)
            hidden = ops.X90VerifyRoutedDownSum(
                eq, self.w(mp + ".experts.down_proj"), self.s(mp + ".experts.down_proj"),
                r_ids, esc, r_scores, sh_out, sh_gate, hidden)
            if layer in FEATURE_LAYERS:
                feat_outs.append(hidden)
        return hidden, feat_outs, bundles


def make_v7_state_inputs(l0: int, l1: int, M: int, num_pages: int = 64):
    ins = []
    for layer in range(l0, l1):
        if layer % 4 != 3:
            ins.extend([
                torch.zeros(1, 1, 8192, 4, dtype=torch.float16),
                torch.zeros(1, 32, 128, 128, dtype=torch.float16),
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.zeros(M, 32, dtype=torch.float32),
                torch.zeros(32, M, 128, dtype=torch.float32),
            ])
        else:
            ins.extend([
                torch.zeros(num_pages, 32, 32, 16, dtype=torch.float16),
                torch.zeros(num_pages, 32, 32, 16, dtype=torch.float16),
            ])
    return ins


def make_state_inputs(l0: int, l1: int):
    ins = []
    for layer in range(l0, l1):
        if layer % 4 != 3:
            ins.extend([
                torch.zeros(1, 1, 8192, 4, dtype=torch.float16),
                torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            ])
        else:
            ins.extend([
                torch.zeros(64, 32, 32, 16, dtype=torch.float16),
                torch.zeros(64, 32, 32, 16, dtype=torch.float16),
            ])
    return ins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=[
        "commit_gdn30", "draft_w4_head", "verify_block", "verify_half0", "verify_half1",
        "verify_block_v7", "verify_part0", "verify_part1", "verify_part2",
    ])
    ap.add_argument("--rows", type=int, default=16, choices=[8, 16])
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--block", type=int, default=0)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    M = args.rows
    MAX_CTX = args.max_ctx
    NUM_PAGES = MAX_CTX // 32
    assert MAX_CTX % 32 == 0 and 1 <= NUM_PAGES <= 4096, f"Invalid --max-ctx {MAX_CTX}"
    tag = f"t{M}"
    if args.name:
        name = args.name
    elif args.kind == "commit_gdn30":
        name = "commit_gdn30" if M == 16 else f"commit_gdn30_{tag}"
    elif args.kind == "draft_w4_head":
        name = "draft_w4_head"
    elif args.kind == "verify_block":
        name = f"{tag}_block{args.block}"
    elif args.kind == "verify_block_v7":
        name = f"{tag}_block{args.block}_v7"
    elif args.kind == "verify_half0":
        name = f"{tag}_half0"
    elif args.kind == "verify_half1":
        name = f"{tag}_half1"
    elif args.kind == "verify_part0":
        name = f"{tag}_part0"
    elif args.kind == "verify_part1":
        name = f"{tag}_part1"
    else:
        name = f"{tag}_part2"

    torch.utils.rename_privateuse1_backend("npu")
    torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=False, for_packed_sequence=False)

    if args.kind == "commit_gdn30":
        class CommitGdn30(torch.nn.Module):
            def forward(self, count, dummy_v, *per_layer):
                xs = ops.entry([count, dummy_v, *per_layer])
                cnt = xs[0].reshape(1)
                dv = xs[1].reshape(M, 4096)
                outs = []
                for g in range(30):
                    off = 2 + g * 5
                    old_r, k, d, b, rk = xs[off:off + 5]
                    nr = ops.X90Chunk16ReplayRanks(k.reshape(M, 2048), dv, d.reshape(M, 32), b.reshape(M, 32),
                                                   old_r.reshape(32, 128, 128), cnt, rk.reshape(32, M, 128))
                    outs.append(nr.reshape(1, 32, 128, 128))
                return tuple(outs)

        model = CommitGdn30().eval()
        inputs = [torch.full((1,), M, dtype=torch.int32), torch.zeros(M, 4096, dtype=torch.float16)]
        for _ in range(30):
            inputs.extend([
                torch.zeros(1, 32, 128, 128, dtype=torch.float16),
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.zeros(M, 32, dtype=torch.float32),
                torch.zeros(M, 32, dtype=torch.float16),
                torch.zeros(32, M, 128, dtype=torch.float32),
            ])
        use_ext = False

    elif args.kind == "draft_w4_head":
        class DraftW4HeadArgMax(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params_vopt6(self, PACKED, Path(ORIG), lambda k: k == "target.lm_head.weight")

            def forward(self, hidden):
                q, tok = ops.DynamicQuant(hidden.reshape(16, 2048))
                w = getattr(self, self.weight_names["target.lm_head.weight"])
                s = getattr(self, self.scale_names["target.lm_head.weight"])
                return ops.X90VerifyLmHeadArgMax(q, w, s, tok).reshape(16)

        model = DraftW4HeadArgMax().eval()
        inputs = [torch.zeros(16, 2048, dtype=torch.float16)]
        use_ext = True

    elif args.kind == "verify_block":
        l0, l1 = args.block * 4, args.block * 4 + 4

        class VerifyBlock(VerifyLayersBase):
            def __init__(self):
                super().__init__(l0, l1, M, with_embed=False, with_head=False)

            def forward(self, hidden, position_ids, effective_length, mask, allqlen, *in_states):
                xs = ops.entry([hidden, position_ids, effective_length, mask, allqlen, *in_states])
                hidden, position_ids, effective_length, mask, allqlen = xs[:5]
                valid = effective_length.reshape(1).to(torch.int32)
                pos = position_ids.reshape(M)
                start = ops.X90FirstInt32(pos)
                hidden, feat_outs, bundles = self.run_layers(
                    hidden.reshape(M, 2048), pos, valid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[5:])
                return (hidden, *feat_outs, *bundles)

        model = VerifyBlock().eval()
        inputs = [
            torch.zeros(M, 2048, dtype=torch.float16),
            torch.arange(1024, 1024 + M, dtype=torch.int32),
            torch.full((1,), M, dtype=torch.int16),
            torch.zeros(M, 2048, dtype=torch.float16),
            torch.full((1,), 1024 + M, dtype=torch.int64),
            *make_state_inputs(l0, l1),
        ]
        use_ext = True

    elif args.kind == "verify_half0":
        class VerifyHalf0(VerifyLayersBase):
            def __init__(self):
                super().__init__(0, 20, M, with_embed=True, with_head=False)

            def forward(self, input_ids, position_ids, effective_length, mask, allqlen, *in_states):
                xs = ops.entry([input_ids, position_ids, effective_length, mask, allqlen, *in_states])
                input_ids, position_ids, effective_length, mask, allqlen = xs[:5]
                valid = effective_length.reshape(1).to(torch.int32)
                pos = position_ids.reshape(M)
                start = ops.X90FirstInt32(pos)
                hidden = ops.X90EmbedDequant(
                    self.w("target.embed_tokens.weight"),
                    self.s("target.embed_tokens.weight"),
                    input_ids.reshape(M),
                ).reshape(M, 2048)
                hidden, feat_outs, bundles = self.run_layers(
                    hidden, pos, valid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[5:])
                # Outputs: 1 hidden + 4 feats (L1,6,11,16) + 5*(3*5+2) = 90 outputs
                return (hidden, *feat_outs, *bundles)

        model = VerifyHalf0().eval()
        inputs = [
            torch.zeros(M, dtype=torch.int32),
            torch.arange(1024, 1024 + M, dtype=torch.int32),
            torch.full((1,), M, dtype=torch.int16),
            torch.zeros(M, 2048, dtype=torch.float16),
            torch.full((1,), 1024 + M, dtype=torch.int64),
            *make_state_inputs(0, 20),
        ]
        use_ext = True

    elif args.kind == "verify_half1":
        class VerifyHalf1(VerifyLayersBase):
            def __init__(self):
                super().__init__(20, 40, M, with_embed=False, with_head=True)

            def forward(self, hidden, input_ids, position_ids, effective_length, mask, allqlen, *in_states):
                xs = ops.entry([hidden, input_ids, position_ids, effective_length, mask, allqlen, *in_states])
                hidden, input_ids, position_ids, effective_length, mask, allqlen = xs[:6]
                valid = effective_length.reshape(1).to(torch.int32)
                pos = position_ids.reshape(M)
                start = ops.X90FirstInt32(pos)
                hidden, feat_outs, bundles = self.run_layers(
                    hidden.reshape(M, 2048), pos, valid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[6:])
                qh, tokh = ops.X90VerifyRmsNormQuant(hidden, self.w("target.norm.weight"))
                top1 = ops.X90VerifyLmHeadArgMax(
                    qh, self.w("target.lm_head.weight"), self.s("target.lm_head.weight"), tokh)
                consumed, following = ops.X90VerifyAccept16(top1, input_ids.reshape(M), valid)
                # Outputs: 2 (consumed, following) + 4 feats (L22,27,32,37) + 5*(3*5+2) = 91 outputs
                return (consumed.reshape(1), following.reshape(1), *feat_outs, *bundles)

        model = VerifyHalf1().eval()
        inputs = [
            torch.zeros(M, 2048, dtype=torch.float16),
            torch.zeros(M, dtype=torch.int32),
            torch.arange(1024, 1024 + M, dtype=torch.int32),
            torch.full((1,), M, dtype=torch.int16),
            torch.zeros(M, 2048, dtype=torch.float16),
            torch.full((1,), 1024 + M, dtype=torch.int64),
            *make_state_inputs(20, 40),
        ]
        use_ext = True

    elif args.kind == "verify_block_v7":
        l0, l1 = args.block * 4, args.block * 4 + 4
        if MAX_CTX > 2048:
            class VerifyBlockV7Dyn(VerifyLayersBase):
                def __init__(self):
                    super().__init__(l0, l1, M, with_embed=False, with_head=False, max_ctx=MAX_CTX)

                def forward(self, hidden, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states):
                    xs = ops.entry([hidden, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states])
                    hidden, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count = xs[:7]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden.reshape(M, 2048), pos, valid, pvalid, start, None, allqlen.reshape(1), xs[7:],
                        rope_cos=rope_cos.reshape(M, 64), rope_sin=rope_sin.reshape(M, 64))
                    return (hidden, *feat_outs, *bundles)

            model = VerifyBlockV7Dyn().eval()
            inputs = [
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.ones(M, 64, dtype=torch.float16),
                torch.zeros(M, 64, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(l0, l1, M, NUM_PAGES),
            ]
        else:
            class VerifyBlockV7(VerifyLayersBase):
                def __init__(self):
                    super().__init__(l0, l1, M, with_embed=False, with_head=False, max_ctx=MAX_CTX)

                def forward(self, hidden, position_ids, effective_length, mask, allqlen, prev_count, *in_states):
                    xs = ops.entry([hidden, position_ids, effective_length, mask, allqlen, prev_count, *in_states])
                    hidden, position_ids, effective_length, mask, allqlen, prev_count = xs[:6]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden.reshape(M, 2048), pos, valid, pvalid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[6:])
                    return (hidden, *feat_outs, *bundles)

            model = VerifyBlockV7().eval()
            inputs = [
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(l0, l1, M, NUM_PAGES),
            ]
        use_ext = True

    elif args.kind == "verify_part0":
        if MAX_CTX > 2048:
            class VerifyPart0Dyn(VerifyLayersBase):
                def __init__(self):
                    super().__init__(0, 12, M, with_embed=True, with_head=False, max_ctx=MAX_CTX)

                def forward(self, input_ids, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states):
                    xs = ops.entry([input_ids, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states])
                    input_ids, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count = xs[:7]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden = ops.X90EmbedDequant(
                        self.w("target.embed_tokens.weight"),
                        self.s("target.embed_tokens.weight"),
                        input_ids.reshape(M),
                    ).reshape(M, 2048)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden, pos, valid, pvalid, start, None, allqlen.reshape(1), xs[7:],
                        rope_cos=rope_cos.reshape(M, 64), rope_sin=rope_sin.reshape(M, 64))
                    # 58 in / 54 out (GE deduplicates feat_L11 == hidden)
                    return (hidden, *feat_outs, *bundles)

            model = VerifyPart0Dyn().eval()
            inputs = [
                torch.zeros(M, dtype=torch.int32),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.ones(M, 64, dtype=torch.float16),
                torch.zeros(M, 64, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(0, 12, M, NUM_PAGES),
            ]
        else:
            class VerifyPart0(VerifyLayersBase):
                def __init__(self):
                    super().__init__(0, 12, M, with_embed=True, with_head=False, max_ctx=MAX_CTX)

                def forward(self, input_ids, position_ids, effective_length, mask, allqlen, prev_count, *in_states):
                    xs = ops.entry([input_ids, position_ids, effective_length, mask, allqlen, prev_count, *in_states])
                    input_ids, position_ids, effective_length, mask, allqlen, prev_count = xs[:6]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden = ops.X90EmbedDequant(
                        self.w("target.embed_tokens.weight"),
                        self.s("target.embed_tokens.weight"),
                        input_ids.reshape(M),
                    ).reshape(M, 2048)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden, pos, valid, pvalid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[6:])
                    return (hidden, *feat_outs, *bundles)

            model = VerifyPart0().eval()
            inputs = [
                torch.zeros(M, dtype=torch.int32),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(0, 12, M, NUM_PAGES),
            ]
        use_ext = True

    elif args.kind == "verify_part1":
        if MAX_CTX > 2048:
            class VerifyPart1Dyn(VerifyLayersBase):
                def __init__(self):
                    super().__init__(12, 28, M, with_embed=False, with_head=False, max_ctx=MAX_CTX)

                def forward(self, hidden, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states):
                    xs = ops.entry([hidden, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states])
                    hidden, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count = xs[:7]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden.reshape(M, 2048), pos, valid, pvalid, start, None, allqlen.reshape(1), xs[7:],
                        rope_cos=rope_cos.reshape(M, 64), rope_sin=rope_sin.reshape(M, 64))
                    # 75 in / 71 out (GE deduplicates feat_L27 == hidden)
                    return (hidden, *feat_outs, *bundles)

            model = VerifyPart1Dyn().eval()
            inputs = [
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.ones(M, 64, dtype=torch.float16),
                torch.zeros(M, 64, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(12, 28, M, NUM_PAGES),
            ]
        else:
            class VerifyPart1(VerifyLayersBase):
                def __init__(self):
                    super().__init__(12, 28, M, with_embed=False, with_head=False, max_ctx=MAX_CTX)

                def forward(self, hidden, position_ids, effective_length, mask, allqlen, prev_count, *in_states):
                    xs = ops.entry([hidden, position_ids, effective_length, mask, allqlen, prev_count, *in_states])
                    hidden, position_ids, effective_length, mask, allqlen, prev_count = xs[:6]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden.reshape(M, 2048), pos, valid, pvalid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[6:])
                    return (hidden, *feat_outs, *bundles)

            model = VerifyPart1().eval()
            inputs = [
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(12, 28, M, NUM_PAGES),
            ]
        use_ext = True

    else:  # verify_part2
        if MAX_CTX > 2048:
            class VerifyPart2Dyn(VerifyLayersBase):
                def __init__(self):
                    super().__init__(28, 40, M, with_embed=False, with_head=True, max_ctx=MAX_CTX)

                def forward(self, hidden, input_ids, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states):
                    xs = ops.entry([hidden, input_ids, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count, *in_states])
                    hidden, input_ids, position_ids, effective_length, rope_cos, rope_sin, allqlen, prev_count = xs[:8]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden.reshape(M, 2048), pos, valid, pvalid, start, None, allqlen.reshape(1), xs[8:],
                        rope_cos=rope_cos.reshape(M, 64), rope_sin=rope_sin.reshape(M, 64))
                    qh, tokh = ops.X90VerifyRmsNormQuant(hidden, self.w("target.norm.weight"))
                    top1 = ops.X90VerifyLmHeadArgMax(
                        qh, self.w("target.lm_head.weight"), self.s("target.lm_head.weight"), tokh)
                    consumed, following = ops.X90VerifyAccept16(top1, input_ids.reshape(M), valid)
                    # 59 in / 55 out
                    return (consumed.reshape(1), following.reshape(1), *feat_outs, *bundles)

            model = VerifyPart2Dyn().eval()
            inputs = [
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.zeros(M, dtype=torch.int32),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.ones(M, 64, dtype=torch.float16),
                torch.zeros(M, 64, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(28, 40, M, NUM_PAGES),
            ]
        else:
            class VerifyPart2(VerifyLayersBase):
                def __init__(self):
                    super().__init__(28, 40, M, with_embed=False, with_head=True, max_ctx=MAX_CTX)

                def forward(self, hidden, input_ids, position_ids, effective_length, mask, allqlen, prev_count, *in_states):
                    xs = ops.entry([hidden, input_ids, position_ids, effective_length, mask, allqlen, prev_count, *in_states])
                    hidden, input_ids, position_ids, effective_length, mask, allqlen, prev_count = xs[:7]
                    valid = effective_length.reshape(1).to(torch.int32)
                    pvalid = prev_count.reshape(1)
                    pos = position_ids.reshape(M)
                    start = ops.X90FirstInt32(pos)
                    hidden, feat_outs, bundles = self.run_layers_v7(
                        hidden.reshape(M, 2048), pos, valid, pvalid, start, mask.reshape(M, 2048), allqlen.reshape(1), xs[7:])
                    qh, tokh = ops.X90VerifyRmsNormQuant(hidden, self.w("target.norm.weight"))
                    top1 = ops.X90VerifyLmHeadArgMax(
                        qh, self.w("target.lm_head.weight"), self.s("target.lm_head.weight"), tokh)
                    consumed, following = ops.X90VerifyAccept16(top1, input_ids.reshape(M), valid)
                    return (consumed.reshape(1), following.reshape(1), *feat_outs, *bundles)

            model = VerifyPart2().eval()
            inputs = [
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.zeros(M, dtype=torch.int32),
                torch.arange(1024, 1024 + M, dtype=torch.int32),
                torch.full((1,), M, dtype=torch.int16),
                torch.zeros(M, 2048, dtype=torch.float16),
                torch.full((1,), 1024 + M, dtype=torch.int64),
                torch.zeros(1, dtype=torch.int32),
                *make_v7_state_inputs(28, 40, M, NUM_PAGES),
            ]
        use_ext = True

    with lite_export_context(LiteConfig(target_soc="KirinX90")):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        import torchair
        from torchair.core import _torchair
        from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef
        from torchair._utils import export_utils

        register_vopt6_converters()

        def save(data, options):
            graph = ModelDef.FromString(data).graph[0]
            nodes = list(graph.op)
            counts = {k: sum(x.type == k for x in nodes) for k in sorted({x.type for x in nodes})}
            assert counts.get("GatherV2", 0) == 0, counts
            assert counts.get("StableArgMax", 0) == 0, counts
            assert counts.get("X90VerifyPagedCommit16", 0) == 0, counts
            (Path(options["export_path_dir"]) / options["export_name"]).write_bytes(data)
            Path("export-graph.json").write_text(json.dumps(dict(name=name, node_count=len(nodes), ops=counts), indent=2) + "\n")
            print("EXPORT_OPS:", name, "total_nodes=", len(nodes), json.dumps(counts), flush=True)

        mapped_sources = getattr(model, "mapped_sources", {})

        def fast_save_weights(ws_inputs, file_path, weight_name, used_weight_num):
            linked_b, written_b, saved = 0, 0, 0
            for param in ws_inputs:
                wname = weight_name.get(id(param))
                if wname is None:
                    continue
                target = Path(file_path) / wname.replace(".", "_")
                length = param.numel() * param.element_size()
                src_info = mapped_sources.get(param.data_ptr())
                if src_info is not None and src_info[1] == length and src_info[0].is_file():
                    if target.exists() or target.is_symlink():
                        target.unlink()
                    try:
                        os.link(src_info[0], target)
                    except OSError:
                        os.symlink(src_info[0].resolve(), target)
                    linked_b += length
                    saved += 1
                    continue
                raw = param.detach().reshape(-1).view(torch.uint8).numpy()
                assert raw.nbytes == length
                raw.tofile(target)
                written_b += length
                saved += 1
            assert saved == used_weight_num, (saved, used_weight_num)
            print(f"FAST_SAVED {saved} weights (linked={linked_b/(1<<30):.2f}GiB written={written_b/(1<<20):.1f}MiB)", flush=True)

        cfg = torchair.CompilerConfig()
        cfg.experimental_config.pattern_fusion_pass = False
        with (external_weight_export() if use_ext else nullcontext()) as ev, \
             patch.object(export_utils, "_save_weight2file", fast_save_weights), \
             patch.object(_torchair, "export", save, create=True):
            torchair.dynamo_export(*inputs, model=model, config=cfg, export_path="weight", export_name=name, dynamic=False)
        if use_ext:
            Path("external-weights.json").write_text(json.dumps(ev, indent=2) + "\n")
        print("EXPORT_DONE", name, flush=True)


if __name__ == "__main__":
    main()
