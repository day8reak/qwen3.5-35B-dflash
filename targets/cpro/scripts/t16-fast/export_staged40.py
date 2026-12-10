"""Export modular 40-layer staged models (10 x 4-layer blocks + shared embed/head/commit) safe for 6.6 GB RAM host."""
import argparse, json, math, os
from pathlib import Path
from unittest.mock import patch
import torch
from torch_delegate import LiteConfig, lite_export_context
from qwen35_moe_dflash.draft.incremental.torch_weight_export import external_weight_export

R = Path(os.environ.get('DFLASH_WORK_DIR', '.'))
ORIG = os.environ.get('QWEN35_TARGET_CKPT', '')
PACKED = Path(os.environ.get('DFLASH_PACKED_WEIGHTS', str(R / 'weights-forty-board-aligned')))
DT = {name: getattr(torch, name) for name in ('float16', 'float32', 'int8', 'int32', 'int64')}
FEATURE_LAYERS = {1, 6, 11, 16, 22, 27, 32, 37}

def load_subset_params(module, packed_dir: Path, original_dir: Path, keep_fn):
    manifest = json.loads((packed_dir / 'manifest.json').read_text())
    module.weight_names = {}
    module.scale_names = {}
    module.mapped_sources = {}
    from safetensors import safe_open
    for record in manifest['tensors']:
        key = record['key']
        if not keep_fn(key):
            continue
        folder = packed_dir / Path(record['source_record']).stem
        for role, names in (('weights', module.weight_names), ('scales', module.scale_names)):
            spec = record.get(role)
            if spec is None:
                continue
            dtype = DT[spec['dtype']]
            shape = spec['shape']
            if role == 'weights' and record['kind'] == 'expert_int4':
                experts, n, k = record['logical_shape']
                dtype = torch.int8
                shape = [experts, k // 64, n * 32]
            path = folder / spec['path']
            size = math.prod(shape)
            assert path.stat().st_size == size * torch.empty((), dtype=dtype).element_size(), key
            value = torch.from_file(str(path), shared=False, size=size, dtype=dtype).reshape(shape)
            module.mapped_sources[value.data_ptr()] = (path, path.stat().st_size)
            pname = f'p_{len(module.weight_names) + len(module.scale_names)}'
            module.register_parameter(pname, torch.nn.Parameter(value, requires_grad=False))
            names[key] = pname
        if key.endswith('.A_log'):
            source = json.loads(Path(record['source_record']).read_text())['converted']['source']
            with safe_open(str(original_dir / source['shard']), framework='pt', device='cpu') as f:
                a = f.get_tensor(source['tensor']).float()
            module.register_buffer('negative_exp_a_' + key.split('.')[2], -torch.exp(a))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['embed16', 'embed1', 'lm_head_accept16', 'lm_head1', 'commit4', 't16_block', 't16_full40', 't1_block'])
    ap.add_argument('--block', type=int, default=0, help='4-layer block index 0..9')
    ap.add_argument('--vopt', action='store_true', help='Use Transpose-free X90VerifyFlatAttention16V2')
    args = ap.parse_args()

    torch.utils.rename_privateuse1_backend('npu')
    torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=False, for_packed_sequence=False)

    is_t1 = args.kind in ('embed1', 'lm_head1', 't1_block')
    if is_t1:
        from target_t1 import ops, register_t1_converters as reg_fn
    else:
        from target_t16 import ops, register_converters as reg_fn, LIB
        if args.vopt and not hasattr(ops, 'X90VerifyFlatAttention16V2'):
            LIB.define('X90VerifyFlatAttention16V2(Tensor query, Tensor key, Tensor value, Tensor mask, Tensor pages, Tensor length) -> Tensor')
            LIB.impl('X90VerifyFlatAttention16V2', lambda q, k, v, m, p, l: q.new_empty([16, 4096], dtype=torch.float16), 'Meta')

    name = f'{args.kind}{args.block}' if args.kind in ('t16_block', 't1_block') else args.kind

    if args.kind in ('embed16', 'embed1'):
        rows = 16 if args.kind == 'embed16' else 1
        class EmbedMod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params(self, PACKED, Path(ORIG), lambda k: k == 'target.embed_tokens.weight')
            def forward(self, ids):
                w = getattr(self, self.weight_names['target.embed_tokens.weight'])
                s = getattr(self, self.scale_names['target.embed_tokens.weight'])
                return ops.X90EmbedDequant(w, s, ids.reshape(rows))
        model = EmbedMod().eval()
        inputs = [torch.zeros(rows, dtype=torch.int32)]

    elif args.kind == 'lm_head_accept16':
        class HeadAccept16(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params(self, PACKED, Path(ORIG), lambda k: k in ('target.norm.weight', 'target.lm_head.weight'))
            def forward(self, hidden, input_ids, effective_length):
                ordered = ops.entry([hidden, input_ids, effective_length])
                hidden, input_ids, effective_length = ordered
                nw = getattr(self, self.weight_names['target.norm.weight'])
                hw = getattr(self, self.weight_names['target.lm_head.weight'])
                hs = getattr(self, self.scale_names['target.lm_head.weight'])
                x = ops.X90TargetNorm16x2048(hidden.reshape(16, 2048), nw)
                q, tok = ops.DynamicQuant(x)
                logits = ops.X90VerifyLmHead(q, hw, hs, tok)
                top1 = ops.StableArgMax(logits)
                valid = effective_length.reshape(1).to(torch.int32)
                consumed, following = ops.X90VerifyAccept16(top1, input_ids.reshape(16), valid)
                return consumed.reshape(1), following.reshape(1), top1.reshape(16)
        model = HeadAccept16().eval()
        inputs = [
            torch.zeros(16, 2048, dtype=torch.float16),
            torch.zeros(16, dtype=torch.int32),
            torch.full((1,), 16, dtype=torch.int16),
        ]

    elif args.kind == 'lm_head1':
        class Head1(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params(self, PACKED, Path(ORIG), lambda k: k in ('target.norm.weight', 'target.lm_head.weight'))
            def forward(self, hidden):
                nw = getattr(self, self.weight_names['target.norm.weight'])
                hw = getattr(self, self.weight_names['target.lm_head.weight'])
                hs = getattr(self, self.scale_names['target.lm_head.weight'])
                x = ops.X90OffsetRmsnorm(hidden.reshape(1, 2048), nw)
                q, tok = ops.DynamicQuant(x)
                logits = ops.X90ExactLmHead(q, hw, hs, tok)
                return ops.StableArgMax(logits).reshape(1)
        model = Head1().eval()
        inputs = [torch.zeros(1, 2048, dtype=torch.float16)]

    elif args.kind == 'commit4':
        # Zero-weight shared commit stage for ANY 4-layer T16 block (3 GDN + 1 Full-Attn)
        class Commit4(torch.nn.Module):
            def forward(self, start, count,
                        c0, r0, c1, r1, c2, r2, ak, av,
                        p0, k0, v0, d0, b0, rk0,
                        p1, k1, v1, d1, b1, rk1,
                        p2, k2, v2, d2, b2, rk2,
                        att_k, att_v):
                xs = ops.entry([start, count,
                                c0, r0, c1, r1, c2, r2, ak, av,
                                p0, k0, v0, d0, b0, rk0,
                                p1, k1, v1, d1, b1, rk1,
                                p2, k2, v2, d2, b2, rk2,
                                att_k, att_v])
                start, count = xs[0].reshape(1), xs[1].reshape(1)
                c0, r0, c1, r1, c2, r2, ak, av = xs[2:10]
                g0 = xs[10:16]; g1 = xs[16:22]; g2 = xs[22:28]
                att_k, att_v = xs[28], xs[29]
                outs = []
                for old_c, old_r, (proj, k, v, d, b, rk) in ((c0, r0, g0), (c1, r1, g1), (c2, r2, g2)):
                    nc = ops.X90VerifyConvCommit16(proj, old_c.reshape(8192, 4), count)
                    nr = ops.X90Chunk16ReplayRanks(k, v, d, b, old_r.reshape(32, 128, 128), count, rk)
                    outs.extend((nc.reshape(1, 1, 8192, 4), nr.reshape(1, 32, 128, 128)))
                nk = ops.X90VerifyPagedCommit16(ak, att_k, start, count)
                nv = ops.X90VerifyPagedCommit16(av, att_v, start, count)
                outs.extend((nk, nv))
                return tuple(outs)
        model = Commit4().eval()
        inputs = [
            torch.zeros(1, dtype=torch.int32),
            torch.full((1,), 16, dtype=torch.int32),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(64, 32, 32, 16, dtype=torch.float16), torch.zeros(64, 32, 32, 16, dtype=torch.float16),
        ]
        for _ in range(3):
            inputs.extend([
                torch.zeros(16, 8192, dtype=torch.float16),
                torch.zeros(16, 2048, dtype=torch.float16),
                torch.zeros(16, 4096, dtype=torch.float16),
                torch.zeros(16, 32, dtype=torch.float32),
                torch.zeros(16, 32, dtype=torch.float16),
                torch.zeros(32, 16, 128, dtype=torch.float32),
            ])
        inputs.extend([
            torch.zeros(16, 512, dtype=torch.float16),
            torch.zeros(16, 512, dtype=torch.float16),
        ])

    elif args.kind == 't16_block':
        b = args.block
        l0, l1 = b * 4, b * 4 + 4
        feat_layer = next((l for l in range(l0, l1) if l in FEATURE_LAYERS), None)
        class T16Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params(self, PACKED, Path(ORIG),
                                   lambda k: k.startswith('target.layers.') and l0 <= int(k.split('.')[2]) < l1)
                self.register_buffer('pages', torch.arange(64, dtype=torch.int32))
                self.register_buffer('expanded_rows', torch.arange(128, dtype=torch.int32).reshape(16, 8))
                freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
                phase = torch.arange(2048, dtype=torch.float32).reshape(-1, 1) * freq.reshape(1, 32)
                phase = torch.cat((phase, phase), -1)
                self.register_buffer('rope_cosine', phase.cos().half())
                self.register_buffer('rope_sine', phase.sin().half())

            def w(self, key): return getattr(self, self.weight_names[key])
            def s(self, key): return getattr(self, self.scale_names[key])
            def linear_q(self, q, tok, k, key):
                weight, scale = self.w(key), self.s(key)
                n = scale.shape[-1]
                if scale.dtype == torch.float32: return ops.X90QLinearSmallFp32Group(q, weight, scale, tok)
                if n in (32, 256, 512) or k == 512: return ops.X90QLinearSmallFp32Token(q, weight, scale, tok)
                return ops.X90DflashBlockLinear(q, weight, scale, tok)
            def linear(self, x, key):
                q, tok = ops.DynamicQuant(x.half())
                return self.linear_q(q, tok, x.shape[-1], key)
            def norm(self, x, key):
                w = x.shape[-1]; rows = x.numel() // w
                return getattr(ops, f'X90TargetNorm{rows}x{w}')(x.reshape(rows, w), self.w(key)).reshape(x.shape)
            def rope(self, x, pos):
                return getattr(ops, 'X90TargetRope' + str(x.shape[1]))(x, pos.reshape(16), self.rope_cosine, self.rope_sine)
            def moe(self, x, prefix):
                if args.vopt:
                    qx, scx = ops.DynamicQuant(x.half())
                    score, ids = ops.X90MainRouter(self.linear_q(qx, scx, 2048, prefix + '.gate.weight'))
                    w13 = prefix + '.experts.gate_up_proj'; w2 = prefix + '.experts.down_proj'
                    e = ops.X90VerifyRoutedTop8(qx, self.w(w13), self.s(w13), ids, scx)
                    e = ops.TargetExpertSwiglu(e)
                    qe, sce = ops.DynamicQuant(e)
                    e = ops.X90VerifyRoutedTop8(qe, self.w(w2), self.s(w2), ids, sce)
                    routed = ops.X90WeightedExpertSum(e, self.expanded_rows, score)
                    sh = ops.X90TargetSilu512(self.linear_q(qx, scx, 2048, prefix + '.shared_expert.gate_proj.weight')) * self.linear_q(qx, scx, 2048, prefix + '.shared_expert.up_proj.weight')
                    sh = self.linear(sh, prefix + '.shared_expert.down_proj.weight')
                    sg = ops.X90SharedGateDot(x, self.w(prefix + '.shared_expert_gate.weight').reshape(2048))
                    return routed + sh * ops.X90TargetSigmoid1(sg)
                score, ids = ops.X90MainRouter(self.linear(x, prefix + '.gate.weight'))
                q, sc = ops.DynamicQuant(x)
                w13 = prefix + '.experts.gate_up_proj'; w2 = prefix + '.experts.down_proj'
                e = ops.X90VerifyRoutedTop8(q, self.w(w13), self.s(w13), ids, sc)
                e = ops.TargetExpertSwiglu(e)
                q, sc = ops.DynamicQuant(e)
                e = ops.X90VerifyRoutedTop8(q, self.w(w2), self.s(w2), ids, sc)
                routed = ops.X90WeightedExpertSum(e, self.expanded_rows, score)
                sh = ops.X90TargetSilu512(self.linear(x, prefix + '.shared_expert.gate_proj.weight')) * self.linear(x, prefix + '.shared_expert.up_proj.weight')
                sh = self.linear(sh, prefix + '.shared_expert.down_proj.weight')
                sg = ops.X90SharedGateDot(x, self.w(prefix + '.shared_expert_gate.weight').reshape(2048))
                return routed + sh * ops.X90TargetSigmoid1(sg)

            def forward(self, hidden, position_ids, effective_length, mask, allqlen,
                        c0, r0, c1, r1, c2, r2, ak, av):
                xs = ops.entry([hidden, position_ids, effective_length, mask, allqlen,
                                c0, r0, c1, r1, c2, r2, ak, av])
                hidden, position_ids, effective_length, mask, allqlen = xs[:5]
                states = xs[5:]
                valid = effective_length.reshape(1).to(torch.int32)
                start = ops.X90FirstInt32(position_ids.reshape(16))
                hidden = hidden.reshape(16, 2048)
                bundles = []
                feat_out = None
                for idx, layer in enumerate(range(l0, l1)):
                    prefix = f'target.layers.{layer}'
                    old0, old1 = states[2 * idx], states[2 * idx + 1]
                    x = self.norm(hidden, prefix + '.input_layernorm.weight')
                    if layer % 4 != 3:
                        p = prefix + '.linear_attn'
                        if args.vopt:
                            qx, scx = ops.DynamicQuant(x.half())
                            proj = self.linear_q(qx, scx, 2048, p + '.in_proj_qkv.weight')
                            conv = ops.X90VerifyConv16(proj, old0.reshape(8192, 4), self.w(p + '.conv1d.weight').reshape(8192, 4))
                            q, k, v = ops.X90VerifyQkv16(ops.X90TargetSilu8192(conv))
                            beta = ops.X90Sigmoid(self.linear_q(qx, scx, 2048, p + '.in_proj_b.weight'))
                            decay = ops.X90GdrDecayFp32(self.linear_q(qx, scx, 2048, p + '.in_proj_a.weight'), self.w(p + '.dt_bias'), getattr(self, f'negative_exp_a_{layer}'))
                            core, ranks = ops.X90Chunk16PredictRanks(q, k, v, decay, beta, old1.reshape(32, 128, 128), valid)
                            gate = self.linear_q(qx, scx, 2048, p + '.in_proj_z.weight')
                        else:
                            proj = self.linear(x, p + '.in_proj_qkv.weight')
                            conv = ops.X90VerifyConv16(proj, old0.reshape(8192, 4), self.w(p + '.conv1d.weight').reshape(8192, 4))
                            q, k, v = ops.X90VerifyQkv16(ops.X90TargetSilu8192(conv))
                            beta = ops.X90Sigmoid(self.linear(x, p + '.in_proj_b.weight'))
                            decay = ops.X90GdrDecayFp32(self.linear(x, p + '.in_proj_a.weight'), self.w(p + '.dt_bias'), getattr(self, f'negative_exp_a_{layer}'))
                            core, ranks = ops.X90Chunk16PredictRanks(q, k, v, decay, beta, old1.reshape(32, 128, 128), valid)
                            gate = self.linear(x, p + '.in_proj_z.weight')
                        mixed = self.linear(ops.TargetGdnGate(core, self.w(p + '.norm.weight'), gate), p + '.out_proj.weight')
                        bundles.extend((proj, k, v, decay, beta, ranks))
                    else:
                        p = prefix + '.self_attn'
                        if args.vopt:
                            qx, scx = ops.DynamicQuant(x.half())
                            q, gate = ops.X90VerifyQueryGate16(self.linear_q(qx, scx, 2048, p + '.q_proj.weight'))
                            q = self.rope(self.norm(q.reshape(16, 16, 256), p + '.q_norm.weight'), position_ids)
                            k = self.rope(self.norm(self.linear_q(qx, scx, 2048, p + '.k_proj.weight').reshape(16, 2, 256), p + '.k_norm.weight'), position_ids).reshape(16, 512)
                            v = self.linear_q(qx, scx, 2048, p + '.v_proj.weight')
                        else:
                            q, gate = ops.X90VerifyQueryGate16(self.linear(x, p + '.q_proj.weight'))
                            q = self.rope(self.norm(q.reshape(16, 16, 256), p + '.q_norm.weight'), position_ids)
                            k = self.rope(self.norm(self.linear(x, p + '.k_proj.weight').reshape(16, 2, 256), p + '.k_norm.weight'), position_ids).reshape(16, 512)
                            v = self.linear(x, p + '.v_proj.weight')
                        tk = ops.X90VerifyPagedCommit16(old0, k, start, valid)
                        tv = ops.X90VerifyPagedCommit16(old1, v, start, valid)
                        if args.vopt:
                            ctx = ops.X90VerifyFlatAttention16V2(q.reshape(16, 16, 256), tk, tv, mask.reshape(16, 2048).half(), self.pages, allqlen.reshape(1))
                        else:
                            packed = q.reshape(16, 16, 16, 16).permute(1, 2, 0, 3).contiguous()
                            ctx = ops.X90VerifyFlatAttention16(packed, tk, tv, mask.reshape(16, 2048).half(), self.pages, allqlen.reshape(1))
                            ctx = ctx.permute(2, 0, 1, 3).contiguous().reshape(16, 4096)
                        mixed = self.linear(ctx * ops.X90TargetSigmoid4096(gate), p + '.o_proj.weight')
                        bundles.extend((k, v))
                    hidden = hidden + mixed
                    hidden = hidden + self.moe(self.norm(hidden, prefix + '.post_attention_layernorm.weight'), prefix + '.mlp')
                    if feat_layer is not None and layer == feat_layer:
                        feat_out = hidden
                if feat_out is not None:
                    return (hidden, feat_out, *bundles)
                return (hidden, *bundles)
        model = T16Block().eval()
        inputs = [
            torch.zeros(16, 2048, dtype=torch.float16),
            torch.arange(1024, 1040, dtype=torch.int32),
            torch.full((1,), 16, dtype=torch.int16),
            torch.zeros(16, 2048, dtype=torch.float32),
            torch.full((1,), 1040, dtype=torch.int64),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(64, 32, 32, 16, dtype=torch.float16), torch.zeros(64, 32, 32, 16, dtype=torch.float16),
        ]

    elif args.kind == 't16_full40':
        # Single-graph 40-layer T16 Verify: embed16 + 40L vopt5d + lm_head_accept16 (replaces 12 OMCs -> 1 OMC)
        class T16Full40(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params(
                    self, PACKED, Path(ORIG),
                    lambda k: k in ('target.embed_tokens.weight', 'target.norm.weight', 'target.lm_head.weight')
                              or (k.startswith('target.layers.') and 0 <= int(k.split('.')[2]) < 40),
                )
                self.register_buffer('pages', torch.arange(64, dtype=torch.int32))
                self.register_buffer('expanded_rows', torch.arange(128, dtype=torch.int32).reshape(16, 8))
                freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
                phase = torch.arange(2048, dtype=torch.float32).reshape(-1, 1) * freq.reshape(1, 32)
                phase = torch.cat((phase, phase), -1)
                self.register_buffer('rope_cosine', phase.cos().half())
                self.register_buffer('rope_sine', phase.sin().half())

            def w(self, key): return getattr(self, self.weight_names[key])
            def s(self, key): return getattr(self, self.scale_names[key])
            def linear_q(self, q, tok, k, key):
                weight, scale = self.w(key), self.s(key)
                n = scale.shape[-1]
                if scale.dtype == torch.float32: return ops.X90QLinearSmallFp32Group(q, weight, scale, tok)
                if n in (32, 256, 512) or k == 512: return ops.X90QLinearSmallFp32Token(q, weight, scale, tok)
                return ops.X90DflashBlockLinear(q, weight, scale, tok)
            def linear(self, x, key):
                q, tok = ops.DynamicQuant(x.half())
                return self.linear_q(q, tok, x.shape[-1], key)
            def norm(self, x, key):
                w = x.shape[-1]; rows = x.numel() // w
                return getattr(ops, f'X90TargetNorm{rows}x{w}')(x.reshape(rows, w), self.w(key)).reshape(x.shape)
            def rope(self, x, pos):
                return getattr(ops, 'X90TargetRope' + str(x.shape[1]))(x, pos.reshape(16), self.rope_cosine, self.rope_sine)
            def moe(self, x, prefix):
                qx, scx = ops.DynamicQuant(x.half())
                score, ids = ops.X90MainRouter(self.linear_q(qx, scx, 2048, prefix + '.gate.weight'))
                w13 = prefix + '.experts.gate_up_proj'; w2 = prefix + '.experts.down_proj'
                e = ops.X90VerifyRoutedTop8(qx, self.w(w13), self.s(w13), ids, scx)
                e = ops.TargetExpertSwiglu(e)
                qe, sce = ops.DynamicQuant(e)
                e = ops.X90VerifyRoutedTop8(qe, self.w(w2), self.s(w2), ids, sce)
                routed = ops.X90WeightedExpertSum(e, self.expanded_rows, score)
                sh = ops.X90TargetSilu512(self.linear_q(qx, scx, 2048, prefix + '.shared_expert.gate_proj.weight')) * self.linear_q(qx, scx, 2048, prefix + '.shared_expert.up_proj.weight')
                sh = self.linear(sh, prefix + '.shared_expert.down_proj.weight')
                sg = ops.X90SharedGateDot(x, self.w(prefix + '.shared_expert_gate.weight').reshape(2048))
                return routed + sh * ops.X90TargetSigmoid1(sg)

            def forward(self, input_ids, position_ids, effective_length, mask, allqlen, *in_states):
                xs = ops.entry([input_ids, position_ids, effective_length, mask, allqlen, *in_states])
                input_ids, position_ids, effective_length, mask, allqlen = xs[:5]
                states = xs[5:]
                valid = effective_length.reshape(1).to(torch.int32)
                start = ops.X90FirstInt32(position_ids.reshape(16))
                hidden = ops.X90EmbedDequant(
                    self.w('target.embed_tokens.weight'),
                    self.s('target.embed_tokens.weight'),
                    input_ids.reshape(16),
                ).reshape(16, 2048)
                bundles = []
                feat_outs = []
                for layer in range(40):
                    prefix = f'target.layers.{layer}'
                    old0, old1 = states[2 * layer], states[2 * layer + 1]
                    x = self.norm(hidden, prefix + '.input_layernorm.weight')
                    if layer % 4 != 3:
                        p = prefix + '.linear_attn'
                        qx, scx = ops.DynamicQuant(x.half())
                        proj = self.linear_q(qx, scx, 2048, p + '.in_proj_qkv.weight')
                        conv = ops.X90VerifyConv16(proj, old0.reshape(8192, 4), self.w(p + '.conv1d.weight').reshape(8192, 4))
                        q, k, v = ops.X90VerifyQkv16(ops.X90TargetSilu8192(conv))
                        beta = ops.X90Sigmoid(self.linear_q(qx, scx, 2048, p + '.in_proj_b.weight'))
                        decay = ops.X90GdrDecayFp32(self.linear_q(qx, scx, 2048, p + '.in_proj_a.weight'), self.w(p + '.dt_bias'), getattr(self, f'negative_exp_a_{layer}'))
                        core, ranks = ops.X90Chunk16PredictRanks(q, k, v, decay, beta, old1.reshape(32, 128, 128), valid)
                        gate = self.linear_q(qx, scx, 2048, p + '.in_proj_z.weight')
                        mixed = self.linear(ops.TargetGdnGate(core, self.w(p + '.norm.weight'), gate), p + '.out_proj.weight')
                        # Drop unused GDN `v` (not needed by commit_gdn20) to keep NetOutput <= 200 (180 total) and save 3.84 MB/round DDR writes
                        bundles.extend((proj, k, decay, beta, ranks))
                    else:
                        p = prefix + '.self_attn'
                        qx, scx = ops.DynamicQuant(x.half())
                        q, gate = ops.X90VerifyQueryGate16(self.linear_q(qx, scx, 2048, p + '.q_proj.weight'))
                        q = self.rope(self.norm(q.reshape(16, 16, 256), p + '.q_norm.weight'), position_ids)
                        k = self.rope(self.norm(self.linear_q(qx, scx, 2048, p + '.k_proj.weight').reshape(16, 2, 256), p + '.k_norm.weight'), position_ids).reshape(16, 512)
                        v = self.linear_q(qx, scx, 2048, p + '.v_proj.weight')
                        tk = ops.X90VerifyPagedCommit16(old0, k, start, valid)
                        tv = ops.X90VerifyPagedCommit16(old1, v, start, valid)
                        ctx = ops.X90VerifyFlatAttention16V2(q.reshape(16, 16, 256), tk, tv, mask.reshape(16, 2048).half(), self.pages, allqlen.reshape(1))
                        mixed = self.linear(ctx * ops.X90TargetSigmoid4096(gate), p + '.o_proj.weight')
                        bundles.extend((k, v))
                    hidden = hidden + mixed
                    hidden = hidden + self.moe(self.norm(hidden, prefix + '.post_attention_layernorm.weight'), prefix + '.mlp')
                    if layer in FEATURE_LAYERS:
                        feat_outs.append(hidden)
                xh = ops.X90TargetNorm16x2048(hidden.reshape(16, 2048), self.w('target.norm.weight'))
                qh, tokh = ops.DynamicQuant(xh)
                logits = ops.X90VerifyLmHead(qh, self.w('target.lm_head.weight'), self.s('target.lm_head.weight'), tokh)
                top1 = ops.StableArgMax(logits)
                consumed, following = ops.X90VerifyAccept16(top1, input_ids.reshape(16), valid)
                # Total outputs = 2 (consumed, following) + 8 (feats) + 10*(3*5 + 2) = 180 (<= NNRt 200 limit)
                return (consumed.reshape(1), following.reshape(1), *feat_outs, *bundles)
        model = T16Full40().eval()
        inputs = [
            torch.zeros(16, dtype=torch.int32),
            torch.arange(1024, 1040, dtype=torch.int32),
            torch.full((1,), 16, dtype=torch.int16),
            torch.zeros(16, 2048, dtype=torch.float32),
            torch.full((1,), 1040, dtype=torch.int64),
        ]
        for layer in range(40):
            if layer % 4 != 3:
                inputs.extend([
                    torch.zeros(1, 1, 8192, 4, dtype=torch.float16),
                    torch.zeros(1, 32, 128, 128, dtype=torch.float16),
                ])
            else:
                inputs.extend([
                    torch.zeros(64, 32, 32, 16, dtype=torch.float16),
                    torch.zeros(64, 32, 32, 16, dtype=torch.float16),
                ])

    elif args.kind == 't1_block':
        b = args.block
        l0, l1 = b * 4, b * 4 + 4
        class T1Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                load_subset_params(self, PACKED, Path(ORIG),
                                   lambda k: k.startswith('target.layers.') and l0 <= int(k.split('.')[2]) < l1)
                self.register_buffer('expanded_rows', torch.arange(8, dtype=torch.int32).reshape(1, 8))
                freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
                phase = torch.arange(2048, dtype=torch.float32).reshape(-1, 1) * freq.reshape(1, 32)
                phase = torch.cat((phase, phase), -1)
                self.register_buffer('rope_cosine', phase.cos().half())
                self.register_buffer('rope_sine', phase.sin().half())

            def w(self, key): return getattr(self, self.weight_names[key])
            def s(self, key): return getattr(self, self.scale_names[key])
            def linear(self, x, key):
                q, tok = ops.DynamicQuant(x.half())
                weight, scale = self.w(key), self.s(key)
                k = x.shape[-1]; n = scale.shape[-1]
                if scale.dtype == torch.float32: return ops.X90QLinearSmallFp32Group(q, weight, scale, tok)
                if n in (32, 256, 512) or k == 512: return ops.X90QLinearSmallFp32Token(q, weight, scale, tok)
                return ops.X90DecodeQLinear(q, weight, scale, tok)
            def norm(self, x, key): return ops.X90OffsetRmsnorm(x, self.w(key))
            def moe(self, x, prefix):
                score, ids = ops.X90MainRouter(self.linear(x, prefix + '.gate.weight'))
                q, sc = ops.DynamicQuant(x)
                w13 = prefix + '.experts.gate_up_proj'; w2 = prefix + '.experts.down_proj'
                e = ops.X90DecodeRoutedTop8(q, self.w(w13), self.s(w13), ids, sc)
                e = ops.TargetExpertSwiglu(e)
                q, sc = ops.DynamicQuant(e)
                e = ops.X90DecodeRoutedTop8(q, self.w(w2), self.s(w2), ids, sc)
                routed = ops.X90WeightedExpertSum(e, self.expanded_rows, score)
                sh = ops.SiluPatch(self.linear(x, prefix + '.shared_expert.gate_proj.weight')) * self.linear(x, prefix + '.shared_expert.up_proj.weight')
                sh = self.linear(sh, prefix + '.shared_expert.down_proj.weight')
                sg = ops.X90SharedGateDot(x, self.w(prefix + '.shared_expert_gate.weight').reshape(2048))
                return routed + sh * ops.X90Sigmoid(sg)

            def forward(self, hidden, position_id, allqlen, c0, r0, c1, r1, c2, r2, ak, av):
                xs = ops.entry([hidden, position_id, allqlen, c0, r0, c1, r1, c2, r2, ak, av])
                hidden, pos, qlen = xs[0].reshape(1, 2048), xs[1].reshape(1), xs[2].reshape(1)
                states = xs[3:]
                next_states = []
                for idx, layer in enumerate(range(l0, l1)):
                    prefix = f'target.layers.{layer}'
                    old0, old1 = states[2 * idx], states[2 * idx + 1]
                    x = self.norm(hidden, prefix + '.input_layernorm.weight')
                    if layer % 4 != 3:
                        p = prefix + '.linear_attn'
                        proj = self.linear(x, p + '.in_proj_qkv.weight')
                        conv, nc = ops.X90DecodeConv1(proj, old0.reshape(8192, 4), self.w(p + '.conv1d.weight').reshape(8192, 4))
                        q, k, v = ops.X90DecodeQkv1(ops.SiluPatch(conv))
                        beta = ops.X90Sigmoid(self.linear(x, p + '.in_proj_b.weight'))
                        decay = ops.X90GdrDecayFp32(self.linear(x, p + '.in_proj_a.weight'), self.w(p + '.dt_bias'), getattr(self, f'negative_exp_a_{layer}'))
                        core, nr = ops.X90DecodeGdr1(q, k, v, decay, beta, old1.reshape(32, 128, 128))
                        gate = self.linear(x, p + '.in_proj_z.weight')
                        mixed = self.linear(ops.TargetGdnGate(core, self.w(p + '.norm.weight'), gate), p + '.out_proj.weight')
                        next_states.extend((nc.reshape(1, 1, 8192, 4), nr.reshape(1, 32, 128, 128)))
                    else:
                        p = prefix + '.self_attn'
                        q, gate = ops.X90DecodeQueryGate1(self.linear(x, p + '.q_proj.weight'))
                        q = ops.X90DecodeRope1(self.norm(q, p + '.q_norm.weight'), pos, self.rope_cosine, self.rope_sine)
                        k = ops.X90DecodeRope1(self.norm(self.linear(x, p + '.k_proj.weight').reshape(2, 256), p + '.k_norm.weight'), pos, self.rope_cosine, self.rope_sine).reshape(1, 512)
                        v = self.linear(x, p + '.v_proj.weight')
                        nk = ops.X90DecodePagedWrite1(old0, k, pos)
                        nv = ops.X90DecodePagedWrite1(old1, v, pos)
                        ctx = ops.X90DecodeFlatAttention1(q, nk, nv, qlen)
                        mixed = self.linear(ctx * ops.X90Sigmoid(gate), p + '.o_proj.weight')
                        next_states.extend((nk, nv))
                    hidden = hidden + mixed
                    hidden = hidden + self.moe(self.norm(hidden, prefix + '.post_attention_layernorm.weight'), prefix + '.mlp')
                return (hidden, *next_states)
        model = T1Block().eval()
        inputs = [
            torch.zeros(1, 2048, dtype=torch.float16),
            torch.full((1,), 1024, dtype=torch.int32),
            torch.full((1,), 1025, dtype=torch.int64),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(1, 1, 8192, 4, dtype=torch.float16), torch.zeros(1, 32, 128, 128, dtype=torch.float16),
            torch.zeros(64, 32, 32, 16, dtype=torch.float16), torch.zeros(64, 32, 32, 16, dtype=torch.float16),
        ]

    with lite_export_context(LiteConfig(target_soc='KirinX90')):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        import torchair
        from torchair.core import _torchair
        from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef
        reg_fn()
        if args.vopt and not is_t1:
            from torchair._ge_concrete_graph.compat_ir import ge_op
            @torchair.register_fx_node_ge_converter(torch.ops.verify40target.X90VerifyFlatAttention16V2.default)
            def conv_attn_v2(query, key, value, mask, pages, length, meta_outputs=None):
                return ge_op(op_type='X90VerifyFlatAttention16V2',
                             inputs={'query': query, 'key': key, 'value': value, 'mask': mask, 'pages': pages, 'length': length},
                             outputs=['context'])
        def save(data, options):
            graph = ModelDef.FromString(data).graph[0]
            nodes = list(graph.op)
            counts = {k: sum(x.type == k for x in nodes) for k in sorted({x.type for x in nodes})}
            assert counts.get('GatherV2', 0) == 0, counts
            (Path(options['export_path_dir']) / options['export_name']).write_bytes(data)
            Path('export-graph.json').write_text(json.dumps(dict(name=name, node_count=len(nodes), ops=counts), indent=2) + '\n')
            print('EXPORT_OPS:', name, json.dumps(counts), flush=True)
        cfg = torchair.CompilerConfig()
        cfg.experimental_config.pattern_fusion_pass = False
        use_ext = (args.kind != 'commit4')
        from contextlib import nullcontext
        from torchair._utils import export_utils
        mapped_sources = getattr(model, 'mapped_sources', {})
        def fast_save_weights(ws_inputs, file_path, weight_name, used_weight_num):
            import os
            linked_b, written_b, saved = 0, 0, 0
            for param in ws_inputs:
                wname = weight_name.get(id(param))
                if wname is None:
                    continue
                target = Path(file_path) / wname.replace('.', '_')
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
            print(f'FAST_SAVED {saved} weights (linked={linked_b/(1<<30):.2f}GiB written={written_b/(1<<20):.1f}MiB)', flush=True)
        with (external_weight_export() if use_ext else nullcontext()) as ev, \
             patch.object(export_utils, '_save_weight2file', fast_save_weights), \
             patch.object(_torchair, 'export', save, create=True):
            torchair.dynamo_export(*inputs, model=model, config=cfg, export_path='weight', export_name=name, dynamic=False)
        if use_ext:
            Path('external-weights.json').write_text(json.dumps(ev, indent=2) + '\n')
        print('EXPORT_DONE', name, flush=True)

if __name__ == '__main__':
    main()
