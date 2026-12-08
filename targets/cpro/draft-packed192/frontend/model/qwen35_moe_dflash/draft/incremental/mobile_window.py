"""Lower the 192-row Draft window directly to KirinX90 NPU operations."""
import torch
from torch import Tensor
from .channel_layout import key_and_value_channels, rotary_partner
from qwen35_moe_dflash.draft.incremental.projections_x90 import CustomProjectionDraft

CAPACITY, BLOCK, KV_HEADS, GROUP, HEAD_DIM = 192, 16, 8, 4, 128


@torch.library.custom_op('qwen35_x90::draft_cache_indices', mutates_args=(), device_types='cpu')
def cache_indices(start: Tensor, valid: Tensor) -> Tensor:
    pos = torch.arange(CAPACITY, dtype=torch.int32, device=start.device)
    return torch.where((pos >= start) & (pos < start + valid), CAPACITY + pos - start, pos)


@cache_indices.register_fake
def _indices_meta(start, valid):
    return start.new_empty((CAPACITY,))


@torch.library.custom_op('qwen35_x90::draft_window_softmax', mutates_args=(), device_types='cpu')
def window_softmax(scores: Tensor, start: Tensor, valid: Tensor, count: Tensor, causal: Tensor) -> Tensor:
    query = torch.arange(BLOCK, device=scores.device).repeat(GROUP).unsqueeze(-1)
    col = torch.arange(CAPACITY + BLOCK, device=scores.device)
    last = torch.where(causal.bool(), torch.minimum(query, count), count)
    visible = (col < start + valid) | ((col >= CAPACITY) & (col <= CAPACITY + last))
    return torch.softmax((scores.float() * HEAD_DIM**-0.5).masked_fill(~visible, -torch.inf), dim=-1).half()


@window_softmax.register_fake
def _softmax_meta(scores, start, valid, count, causal):
    if scores.shape != (1, KV_HEADS, GROUP * BLOCK, CAPACITY + BLOCK) or scores.dtype != torch.float16:
        raise ValueError('DraftWindowSoftmax requires [1,8,64,208] FP16 scores')
    return torch.empty_like(scores)


def register_mobile_window(torchair, ge_op):
    @torchair.register_fx_node_ge_converter(torch.ops.qwen35_x90.draft_cache_indices.default)
    def indices_ge(start, valid, meta_outputs=None):
        return ge_op(op_type='DraftCacheIndices', inputs={'start': start, 'valid': valid}, attrs={}, outputs=['indices'])

    @torchair.register_fx_node_ge_converter(torch.ops.qwen35_x90.draft_window_softmax.default)
    def softmax_ge(scores, start, valid, count, causal, meta_outputs=None):
        return ge_op(op_type='DraftWindowSoftmax', inputs=dict(scores=scores, start=start, valid=valid,
                     count=count, causal=causal), attrs={}, outputs=['probabilities'])


class MobileWindowDraft(CustomProjectionDraft):
    """Same 19-input/14-output boundary with finite, chronological committed cache rows."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contiguous_cache = False
        self.sliced_channels = False
        c = self.config
        if (self.context_rows, self.capacity, self.k+1, c.num_key_value_heads, c.num_key_value_groups,
                c.head_dim) != (BLOCK, CAPACITY, BLOCK, KV_HEADS, GROUP, HEAD_DIM):
            raise ValueError('Unsupported packed Draft geometry')
        if c.use_sliding_window and c.sliding_window < CAPACITY + BLOCK:
            raise ValueError('Window smaller than retained cache')
        for key, value in {
            'qroll': torch.cat((torch.arange(64,128), torch.arange(64))).int(),
            'rope_sign': torch.cat((-torch.ones(64), torch.ones(64))).half(),
            'new_rows': torch.arange(0,BLOCK,dtype=torch.int32),
            'block_rows': torch.arange(BLOCK,2*BLOCK,dtype=torch.int32),
            'key_channels': torch.arange(c.key_value_width,dtype=torch.int32),
            'value_channels': torch.arange(c.key_value_width,2*c.key_value_width,dtype=torch.int32),
            'causal_on': torch.ones(1,dtype=torch.int32), 'causal_off': torch.zeros(1,dtype=torch.int32),
        }.items():
            self.register_buffer(key,value,persistent=False)

    @staticmethod
    def score_product(query, key):
        return torch.matmul(query, key.transpose(-1, -2))

    @staticmethod
    def value_product(probabilities, value):
        return torch.matmul(probabilities, value)

    def rotate(self, x, cs, signed_sine):
        partner = rotary_partner(x) if self.sliced_channels else x.index_select(-1,self.qroll)
        return x * cs + partner * signed_sine

    def forward(self, target_features, start_position, valid_rows, anchor, proposal_count,
                past_k_0, past_v_0, past_k_1, past_v_1, past_k_2, past_v_2,
                past_k_3, past_v_3, past_k_4, past_v_4, past_k_5, past_v_5, position_cos, position_sin):
        h, g, d, b = KV_HEADS, GROUP, HEAD_DIM, BLOCK
        indices = None if self.contiguous_cache else cache_indices(start_position, valid_rows)
        cs = position_cos.unsqueeze(1)
        signed_sine = (position_sin * self.rope_sign).unsqueeze(1)
        block_cs, block_sn = cs.index_select(2,self.block_rows), signed_sine.index_select(2,self.block_rows)
        context = self.norm(self.project_features(target_features),self.draft.hidden_norm)
        hidden = anchor
        previous = ((past_k_0,past_v_0),(past_k_1,past_v_1),(past_k_2,past_v_2),
                    (past_k_3,past_v_3),(past_k_4,past_v_4),(past_k_5,past_v_5))
        updated = []
        for i, layer in enumerate(self.draft.layers):
            sa = layer.self_attn
            x = self.norm(hidden,layer.input_layernorm)
            query = self.norm(sa.q_proj(x).reshape(1,b,h*g,d),sa.q_norm).transpose(1,2)
            query = self.rotate(query,block_cs,block_sn).reshape(1,h,g*b,d)
            kv = sa.kv_proj(torch.cat((context,x),dim=1))
            if self.sliced_channels:
                key_part, value_part = key_and_value_channels(kv)
            else:
                key_part = kv.index_select(-1,self.key_channels)
                value_part = kv.index_select(-1,self.value_channels)
            keys = key_part.reshape(1,2*b,h,d)
            keys = self.rotate(self.norm(keys,sa.k_norm).transpose(1,2),cs,signed_sine)
            values = value_part.reshape(1,2*b,h,d).transpose(1,2)
            if self.contiguous_cache:
                present_k, key = torch.ops.qwen35_x90.draft_cache_splice.default(
                    previous[i][0], keys, start_position, valid_rows)
                present_v, value = torch.ops.qwen35_x90.draft_cache_splice.default(
                    previous[i][1], values, start_position, valid_rows)
            else:
                new_k, new_v = keys.index_select(2,self.new_rows), values.index_select(2,self.new_rows)
                present_k = torch.cat((previous[i][0],new_k),dim=2).index_select(2,indices)
                present_v = torch.cat((previous[i][1],new_v),dim=2).index_select(2,indices)
                key = torch.cat((present_k,keys.index_select(2,self.block_rows)),dim=2)
                value = torch.cat((present_v,values.index_select(2,self.block_rows)),dim=2)
            updated.extend((present_k,present_v))
            scores = self.score_product(query, key)
            causal = self.causal_on if self.config.layer_types[i]=='sliding_attention' else self.causal_off
            probabilities = window_softmax(scores,start_position,valid_rows,proposal_count,causal)
            attn = self.value_product(probabilities, value).reshape(1,h*g,b,d).transpose(1,2).reshape(1,b,h*g*d)
            hidden = (hidden.float() + sa.o_proj(attn).float()).half()
            x = self.norm(hidden,layer.post_attention_layernorm)
            hidden = (hidden.float() + layer.mlp.down_proj(self.gate_activation(layer.mlp.gate_up_proj(x))).float()).half()
        hidden = self.norm(hidden,self.draft.norm)[:,1:,:]
        return self.top1_kernel(self.head(hidden)), hidden, *updated

class HeadProductDraft(MobileWindowDraft):
    """Apply each attention product independently to the eight KV heads."""

    @staticmethod
    def score_product(query, key):
        scores = [torch.mm(query[0, head], key[0, head].T) for head in range(KV_HEADS)]
        return torch.stack(scores).unsqueeze(0)

    @staticmethod
    def value_product(probabilities, value):
        contexts = [torch.mm(probabilities[0, head], value[0, head]) for head in range(KV_HEADS)]
        return torch.stack(contexts).unsqueeze(0)
