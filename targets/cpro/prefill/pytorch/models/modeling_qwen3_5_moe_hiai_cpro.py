# Qwen3.5-MoE NPU adaptation (NZ variant, 310P)
# Adapted from qwen3_moe/models/modeling_qwen3_moe_hiai_nz.py
# Key differences from qwen3_moe:
#   - Qwen3_5MoeAttention: q_proj outputs 2x hidden for sigmoid gate
#   - Qwen3_5MoeGatedDeltaNet: linear attention, CPU fallback
#   - Qwen3_5MoeRMSNorm: zero-centered (weight=zeros, output *= 1+weight)
#   - Qwen3_5MoeSparseMoeBlock: has shared_expert + shared_expert_gate
#   - All 40 layers are MoE (not sparse_step)
#   - Experts are 3D nn.Parameter (not nn.ModuleList[nn.Linear])

from typing import Optional, Tuple, Union
import math

import torch
import torch.nn.functional as F
from torch import nn
import torch_npu

from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.utils.import_utils import is_causal_conv1d_available
from enum import Enum

if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
else:
    causal_conv1d_update, causal_conv1d_fn = None, None


# ──────────────────────── Helpers ────────────────────────

from .target_ops import ops
from .paged_gqa import prefill_paged_gqa, prefill_paged_gqa_gate_quant
from .prefill_partial_rope import prefill_partial_rope


from .quantized_linear import QLinear, apply_projection, prepare_prefill_projections


def last_dim_slice(x, start, width):
    """Select a compile-time interval along the last physical dimension."""
    if width == 0 or x.dtype not in (torch.float16, torch.float32):
        return x.narrow(-1, start, width).contiguous()
    return ops.slice_last_dim(x, start, width)


def rotate_half(x):
    width = x.shape[-1] // 2
    # Use Mul(-1.0) rather than unary Neg: KirinX90 has no AICore Neg kernel and rejects AICPU Neg at OMC Init.
    return ops.concat(last_dim_slice(x, width, width) * (-1.0), last_dim_slice(x, 0, width), -1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Partial-rotary apply_rotary_pos_emb (torch version, NOT npu_apply_rotary_pos_emb
    which does not handle partial rotary).

    q, k: (batch, heads, seq_len, head_dim)
    cos, sin: (batch, seq_len, rotary_dim)  where rotary_dim = head_dim * partial_rotary_factor
    """
    q_dtype = torch.promote_types(torch.promote_types(q.dtype, cos.dtype), sin.dtype)
    k_dtype = torch.promote_types(torch.promote_types(k.dtype, cos.dtype), sin.dtype)
    (q, k) = (q.float(), k.float())
    cos = cos.float().unsqueeze(unsqueeze_dim)
    sin = sin.float().unsqueeze(unsqueeze_dim)
   
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = last_dim_slice(q, 0, rotary_dim), last_dim_slice(q, rotary_dim, q.shape[-1] - rotary_dim)
    k_rot, k_pass = last_dim_slice(k, 0, rotary_dim), last_dim_slice(k, rotary_dim, k.shape[-1] - rotary_dim)

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    q_embed = ops.concat(q_embed, q_pass, -1)
    k_embed = ops.concat(k_embed, k_pass, -1)
    return (q_embed.to(q_dtype), k_embed.to(k_dtype))


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


# ──────────────────────── RMSNorm (zero-centered) ────────────────────────

class Qwen3_5MoeRMSNorm(nn.Module):
    """Zero-centered RMSNorm: weight=zeros, output *= (1+weight).
    We store gamma = 1 + weight so adn_rms_norm can be used directly."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        rms_x = hidden_states
        output = ops.offset_rms(rms_x.half().contiguous(), self.weight.contiguous())
        return output.type_as(hidden_states)


class Qwen3_5MoeRMSNormGated(nn.Module):
    """Gated RMSNorm used inside Qwen3_5MoeGatedDeltaNet (silu(gate) * RMSNorm(x))."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        if hasattr(self, "silu_table"):
            return ops.gdn_gate_table(hidden_states, self.weight, gate, self.silu_table)
        return ops.gdn_gate(hidden_states, self.weight, gate)



# ──────────────────────── Rotary Embedding ────────────────────────

class Qwen3_5MoeRotaryEmbedding(nn.Module):
    def __init__(self, config: object, device=None):
        super().__init__()
        kv_max = getattr(config, 'kv_cache_max_len', None)
        self.max_seq_len_cached = min(config.max_position_embeddings, kv_max) if kv_max else config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        # Determine rope_type: from rope_scaling or rope_parameters
        self.rope_type = 'default'
        if hasattr(config, 'rope_scaling') and config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get('rope_type',
                              config.rope_scaling.get('type', 'default'))
        elif hasattr(config, 'rope_parameters') and config.rope_parameters is not None:
            self.rope_type = config.rope_parameters.get('rope_type', 'default')

        # Get init function
        if self.rope_type in ROPE_INIT_FUNCTIONS:
            self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        else:
            self.rope_init_fn = self._compute_default_rope_parameters
            self.rope_type = 'default'

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq
        self._init_rope_cache()

    @staticmethod
    def _compute_default_rope_parameters(config, device=None):
        base = getattr(config, 'rope_parameters', {}).get('rope_theta', 10000.0)
        if base == 10000.0 and hasattr(config, 'rope_scaling'):
            base = config.rope_scaling.get('rope_theta', 10000.0)
        partial_rotary_factor = getattr(config, 'rope_parameters', {}).get(
            'partial_rotary_factor', 1.0)
        if partial_rotary_factor == 1.0 and hasattr(config, 'partial_rotary_factor'):
            partial_rotary_factor = config.partial_rotary_factor
        head_dim = getattr(config, 'head_dim', None) or config.hidden_size // config.num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        attention_factor = 1.0
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, attention_factor

    def _init_rope_cache(self):
        position_ids = torch.arange(self.max_seq_len_cached, device=self.inv_freq.device).unsqueeze(0)
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(1, -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = (
            self.inv_freq.device.type
            if isinstance(self.inv_freq.device.type, str) and self.inv_freq.device.type != 'mps'
            else 'cpu'
        )
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        self.register_buffer('cos_cached', cos, persistent=False)
        self.register_buffer('sin_cached', sin, persistent=False)

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        position_ids = position_ids.squeeze(0).int()
        # Gather along dim=0 on a 2D FP16 table so TorchAir lowers to fast axis-0 GatherV2.
        cos = torch.index_select(self.cos_cached.squeeze(0).to(dtype=x.dtype), 0, position_ids).unsqueeze(0)
        sin = torch.index_select(self.sin_cached.squeeze(0).to(dtype=x.dtype), 0, position_ids).unsqueeze(0)
        return cos, sin


# ──────────────────────── Attention (full, NPU) ────────────────────────

class Qwen3_5MoeAttention(nn.Module):
    """Full attention with NPU paged-attention.
    Key difference from qwen3_moe: q_proj outputs 2x for sigmoid gate."""

    def __init__(self, config: object, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout

        # q_proj outputs 2x for sigmoid gate
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim * 2,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3_5MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3_5MoeRotaryEmbedding(config=config)

        self.block_size = 32
        self.kv_max_len = self.config.kv_cache_max_len
        self.expandLen = self.num_key_value_heads * self.head_dim // 16
        self.kv_block_table = self.generate_random_blocktable(
            [self.config.kv_cache_max_len], self.block_size
        )
        self.register_buffer('block_table', torch.tensor(self.kv_block_table, dtype=torch.int32))
        positions = torch.arange(self.block_table.numel() * self.block_size, dtype=torch.int32)
        self.register_buffer("cache_first_index", torch.zeros(1, dtype=torch.int32), persistent=False)
        self.register_buffer("cache_page_indices", positions // self.block_size, persistent=False)
        self.register_buffer("cache_page_offsets", positions % self.block_size, persistent=False)

    def generate_random_blocktable(self, kv_seq_len_list, kv_block_size):
        batch_size = len(kv_seq_len_list)
        max_context_len = max(kv_seq_len_list)
        max_blk_num = math.ceil(max_context_len / kv_block_size)
        blk_table_result = []
        acc_cur_blk_num = 0
        for b_idx in range(batch_size):
            blk_num_cur_batch = math.ceil(kv_seq_len_list[b_idx] / kv_block_size)
            blk_table_cur_batch = list(range(acc_cur_blk_num, blk_num_cur_batch + acc_cur_blk_num))
            padding_num = max_blk_num - blk_num_cur_batch
            blk_table_cur_batch += [0] * padding_num
            blk_table_result.append(blk_table_cur_batch)
            acc_cur_blk_num += blk_num_cur_batch
        return blk_table_result

    def transform_nz_2_nd(self, input_matrix):
        b, n, s, d = input_matrix.shape
        return input_matrix.reshape(b, n, d // 16, s, 16).transpose(2, 3).contiguous().reshape(b, n, s, d)

    def transform_nd_2_nz(self, input_matrix):
        b, n, s, d = input_matrix.shape
        return input_matrix.reshape(b, n, s, d // 16, 16).transpose(2, 3).contiguous().reshape(b, n, s, d)

    def cache_address(self, cache_position):
        # Both projections update the same physical page and row.
        first_position = cache_position.reshape(-1).index_select(0, self.cache_first_index)
        logical_page = self.cache_page_indices.index_select(0, first_position)
        target_block = self.block_table.reshape(-1).index_select(0, logical_page)
        offset = self.cache_page_offsets.index_select(0, first_position)
        return target_block, offset


    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        new_kv_cache_pos=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        layer_idx=None,
        allQLen=0,
        token_count=0,
        export_flag=False,
        prepared=None,
        position_embeddings=None,
        cache_addr=None,
        effective_length: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # q_proj outputs 2x → split into query and gate
        if prepared is None:
            prepared = prepare_prefill_projections(hidden_states, self.q_proj, self.k_proj, self.v_proj)
        q_gate = apply_projection(self.q_proj, hidden_states, prepared).view(*input_shape, -1, self.head_dim * 2)
        query_states = last_dim_slice(q_gate, 0, self.head_dim)
        gate = last_dim_slice(q_gate, self.head_dim, self.head_dim)
        gate = gate.reshape(*input_shape, -1)  # [B, S, num_heads * head_dim]

        if (len(input_shape) == 2 and input_shape[0] == 1 and input_shape[1] in (1, 64, 128, 256)
                and self.num_heads == 16 and self.num_key_value_heads == 2
                and self.head_dim == 256 and hidden_states.dtype == torch.float16):
            query_states = self.q_norm(query_states.view(hidden_shape))
            key_states = self.k_norm(apply_projection(self.k_proj, hidden_states, prepared).view(hidden_shape))
            value_states = apply_projection(self.v_proj, hidden_states, prepared).view(hidden_shape)
            cos, sin = position_embeddings if position_embeddings is not None else self.rotary_emb(hidden_states, position_ids)
            query_states, key_states = prefill_partial_rope(query_states, key_states, cos, sin)
        else:
            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(apply_projection(self.k_proj, hidden_states, prepared).view(hidden_shape)).transpose(1, 2)
            value_states = apply_projection(self.v_proj, hidden_states, prepared).view(hidden_shape)

            if position_embeddings is None:
                position_embeddings = self.rotary_emb(hidden_states, position_ids)
            cos, sin = position_embeddings
            t_rope = hidden_states.shape[1]
            if (t_rope in (64, 128, 256) and query_states.shape == (1, 16, t_rope, 256) and key_states.shape == (1, 2, t_rope, 256) and cos.shape == sin.shape == (1, t_rope, 64)
                    and query_states.dtype == key_states.dtype == cos.dtype == sin.dtype == hidden_states.dtype == torch.float16):
                query_states, key_states = prefill_partial_rope(query_states.transpose(1, 2), key_states.transpose(1, 2), cos, sin)
            else:
                query_states, key_states = apply_rotary_pos_emb(query_states.float(), key_states.float(), cos.float(), sin.float())
                query_states = query_states.to(hidden_states.dtype).transpose(1, 2)
                key_states = key_states.to(hidden_states.dtype).transpose(1, 2)

        target_block, cache_offset = cache_addr if cache_addr is not None else self.cache_address(new_kv_cache_pos)
        rows = hidden_states.shape[1]
        key_update = key_states.reshape(rows, -1, 16).half()
        value_update = value_states.reshape(rows, -1, 16).half()
        key_states = ops.paged_update(past_key_values[0], key_update, target_block, cache_offset).to(query_states.device)
        value_states = ops.paged_update(past_key_values[1], value_update, target_block, cache_offset).to(query_states.device)

        present_key_value = (key_states, value_states)

        k2 = key_states
        v2 = value_states

        if rows in (64, 128, 256):
            if effective_length is None:
                effective_length = torch.full((1,), rows, dtype=torch.int16, device=query_states.device)
            if isinstance(self.o_proj, QLinear):
                o_codes, o_scales = prefill_paged_gqa_gate_quant(
                    query_states, k2, v2, self.block_table, allQLen, effective_length, gate.half().contiguous()
                )
                attn_output = self.o_proj.project(o_codes, o_scales, (*input_shape, 4096))
                return attn_output, None, present_key_value
            attn_output = prefill_paged_gqa(query_states, k2, v2, self.block_table, allQLen, effective_length)
            attn_output = attn_output.reshape(*input_shape, -1)
        else:
            query_states = query_states.transpose(1, 2)
            q_origin_shape = query_states.shape
            q_seq_len = query_states.shape[2]
            actual_seq_len_q = [q_seq_len]
            actual_seq_len_kv = [self.kv_max_len]

            q1 = self.transform_nd_2_nz(
                query_states.reshape(-1, self.num_heads, q_seq_len, self.head_dim)
            )
            q2 = q1.reshape(-1, self.num_heads * self.head_dim // 16, q_seq_len, 16)
            attn_params = {
                'query': q2,
                'key': [k2],
                'value': [v2],
                'actual_seq_lengths_q': actual_seq_len_q,
                'actual_seq_lengths_kv': actual_seq_len_kv,
                'block_table': self.block_table,
                'num_heads': self.num_heads,
                'num_key_value_heads': self.num_key_value_heads,
                'block_size': 32,
                'input_layout': 'BNSD',
                'scale_value': self.scaling,
                'inner_precise': 2,
            }
            if export_flag:
                attn_params['pse_shift'] = allQLen
            else:
                attn_params['all_seq_lengths_q'] = allQLen
            attn_output = torch_npu.adn_fused_infer_attention(**attn_params)

            attn_output = attn_output.reshape(q_origin_shape)
            attn_output = self.transform_nz_2_nd(attn_output).transpose(1, 2)
            attn_output = attn_output.reshape(*input_shape, -1)

        # Apply sigmoid gate
        attn_output = attn_output * ops.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output, None, present_key_value


# ──────────────────────── Linear Attention (CPU fallback) ────────────────────────

from .conv_state import last_conv_state


def torch_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = torch.ops.npu.silu_patch(out[:, :, -seq_len:].contiguous())
    out = out.to(hidden_states.dtype)
    return out


def l2norm(x, dim=-1, eps=1e-6):
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query, key, value, g, beta,
    chunk_size=64, initial_state=None, output_final_state=False,
    use_qk_l2norm_in_kernel=False, **kwargs,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(
        torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0
    )
    g_cumsum = g.cumsum(dim=-1)
    decay_mask = ((g_cumsum.unsqueeze(-1) - g_cumsum.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))

    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn_i = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_i @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(
        core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1]
    )
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query, key, value, g, beta, initial_state, output_final_state,
    use_qk_l2norm_in_kernel=False,
):
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)
        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state

def repeat_qk(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    hidden_states:
        [batch, seqlen, num_key_value_heads, head_dim]

    return:
        [batch, seqlen, num_key_value_heads * n_rep, head_dim]
    """
    batch, slen, num_key_value_heads, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    # [B, S, H, D]
    # -> [B*S*H, 1, D]
    hidden_states = hidden_states.reshape(
        -1,
        1,
        head_dim,
    )
    if n_rep == 2:
        hidden_states = ops.concat(hidden_states, hidden_states, 1)
    else:
        hidden_states = torch.cat([hidden_states] * n_rep, dim=1)
    # -> [B, S, H*n_rep, D]
    hidden_states = hidden_states.view(
        batch,
        -1,
        num_key_value_heads * n_rep,
        head_dim,
    )
    return hidden_states

class Qwen3_5MoeGatedDeltaNet(nn.Module):
    """NPU-adapted linear attention (gated delta rule). Ported from
    Qwen3_5GatedDeltaNet (qwen3_5/models/modeling_qwen3_5_hiai_nd.py:703).

    Key differences vs. previous CPU-fallback version:
    - Uses torch_npu.npu_chunk_gated_delta_rule for the core delta-rule compute.
    - Uses causal_conv1d_update for both prefill and decode (no branch on seq_len).
    - Updates conv_state and recurrent_state in-place.
    - Returns (output, cache_params) so the wrapper can collect state uniformly.
    """

    def __init__(self, config: object, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = config.hidden_act
        self.act = ACT2FN[config.hidden_act]
        self.layer_norm_epsilon = config.rms_norm_eps

        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))

        self.norm = Qwen3_5MoeRMSNormGated(self.head_v_dim, eps=self.layer_norm_epsilon)
        self.out_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.causal_conv1d_fn = causal_conv1d_fn
        self.causal_conv1d_update = causal_conv1d_update or torch_causal_conv1d_update

        # Qwen3.5 separate projections
        self.in_proj_qkv = nn.Linear(self.hidden_size, self.key_dim * 2 + self.value_dim, bias=False)
        self.in_proj_z = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        self.layer_type = config.layer_types[layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        past_key_values=None,
        new_kv_cache_pos=None,
        use_cache=True,
        export_flag=False,
        linear_update_tensor: Optional[torch.Tensor] = None,
        effective_length: Optional[torch.Tensor] = None,
        prepared=None,
        **kwargs,
    ):
        batch_size, seq_len, _ = hidden_states.shape

        conv_state = past_key_values[0]
        recurrent_state = past_key_values[1]

        if prepared is None:
            prepared = prepare_prefill_projections(
                hidden_states, self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a
            )
        mixed_qkv = apply_projection(self.in_proj_qkv, hidden_states, prepared)
        z = apply_projection(self.in_proj_z, hidden_states, prepared)
        b = apply_projection(self.in_proj_b, hidden_states, prepared)
        a = apply_projection(self.in_proj_a, hidden_states, prepared)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)
        conv_width = conv_state.shape[2]
        if seq_len in (64, 128, 256) and conv_width == 4 and effective_length is not None:
            query, key, value, new_conv_state = ops.prefill_gdn_qkv(
                mixed_qkv, conv_state, self.conv1d.weight, effective_length
            )
        else:
            joined = ops.concat(conv_state, mixed_qkv.transpose(1, 2), 2)
            new_conv_state = last_conv_state(joined, conv_width, effective_length)
            padded = last_dim_slice(joined, 1, seq_len + conv_width - 1)
            conv_out = ops.depthwise_conv4(padded.reshape(batch_size, self.conv_dim, 1, -1), self.conv1d.weight.unsqueeze(2)).squeeze(2)
            qkv_conv = torch.ops.npu.silu_patch(conv_out.contiguous())

            mixed_qkv = qkv_conv.transpose(1, 2)

            query = last_dim_slice(mixed_qkv, 0, self.key_dim)
            key = last_dim_slice(mixed_qkv, self.key_dim, self.key_dim)
            value = last_dim_slice(mixed_qkv, 2 * self.key_dim, self.value_dim)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        heads_per_key = self.num_v_heads // self.num_k_heads
        # The prefill GDR reads one Q/K head for each adjacent pair of value heads (T64/T128/T256).
        # The decode operator still expects one physical Q/K row per value head.
        compact_qk = seq_len in (64, 128, 256) and self.num_k_heads == 16 and self.num_v_heads == 32
        if heads_per_key > 1 and not compact_qk:
            query = repeat_qk(query, heads_per_key)
            key = repeat_qk(key, heads_per_key)
        if effective_length is None:
            effective_length = torch.full((1,), seq_len, dtype=torch.int16, device=query.device)
        if seq_len == 1:
            core_attn_out, last_recurrent_state = ops.decode_gdr(
                query, key, value.contiguous(), a, b, recurrent_state, effective_length, self.dt_bias, self.negative_exp_A
            )
        else:
            if seq_len in (64, 128, 256):
                g, beta = ops.prefill_gdn_gates(a, b, self.dt_bias, self.negative_exp_A)
            else:
                g = ops.gdn_decay(a, self.dt_bias, self.negative_exp_A)
                beta = ops.sigmoid(b)
            core_attn_out, last_recurrent_state = ops.prefill_gdr(
                query, key, value.contiguous(), g, beta, recurrent_state, effective_length
            )

        if (batch_size == 1 and seq_len in (64, 128, 256) and self.num_v_heads == 32
                and self.head_v_dim == 128 and isinstance(self.out_proj, QLinear)
                and not hasattr(self.norm, "silu_table")):
            gdn_codes, gdn_scales = ops.prefill_gdn_gate_quant(
                core_attn_out.reshape(seq_len, 32, 128).half().contiguous(),
                self.norm.weight.half().contiguous(),
                z.reshape(seq_len, 32, 128).half().contiguous(),
            )
            output = self.out_proj.project(gdn_codes, gdn_scales, (batch_size, seq_len, 4096))
            return output, (new_conv_state, last_recurrent_state)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return output, (new_conv_state, last_recurrent_state)


# ──────────────────────── MLP (shared expert) ────────────────────────

class Qwen3_5MoeMLP(nn.Module):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.moe_intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = None if config.hidden_act in ('silu', 'swish') else ACT2FN[config.hidden_act]

    def forward(self, x, prepared=None):
        gate = apply_projection(self.gate_proj, x, prepared)
        up = apply_projection(self.up_proj, x, prepared)
        if self.act_fn is None:
            gate = torch.ops.npu.silu_patch(gate.contiguous())
        else:
            gate = self.act_fn(gate)
        return self.down_proj(gate * up)


# ──────────────────────── MoE Expert GMM ────────────────────────

class FusedMoeWeightScaleSupported(Enum):
    TENSOR = 'tensor'
    CHANNEL = 'channel'
    GROUP = 'group'
    BLOCK = 'block'


class CompressedTensorW4A8Int8MoEGMMMethod:
    def __init__(self):
        STORAGE_BITS_NPU = 32
        WEIGHT_BITS = 4
        self.group_size = 256
        self.pack_factor = STORAGE_BITS_NPU // WEIGHT_BITS
        self.act_fn = ACT2FN['silu']

    def create_weights(
        self, layer, num_experts, hidden_size,
        intermediate_size_per_partition, params_dtype, **extra_weight_attrs,
    ):
        w13_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size,
                        2 * intermediate_size_per_partition // self.pack_factor,
                        dtype=torch.int32),
            requires_grad=False,
        )
 
        layer.register_parameter('w13_weight', w13_weight)

        w2_weight = nn.Parameter(
            torch.empty(num_experts, intermediate_size_per_partition,
                        hidden_size // self.pack_factor,
                        dtype=torch.int32),
            requires_grad=False,
        )
        layer.register_parameter('w2_weight', w2_weight)

        w13_bias = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size_per_partition, dtype=torch.float),
            requires_grad=False,
        )
        layer.register_parameter('w13_bias', w13_bias)

        w2_bias = nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.float),
            requires_grad=False,
        )
        layer.register_parameter('w2_bias', w2_bias)

        extra_weight_attrs.update(
            {'quant_method': FusedMoeWeightScaleSupported.CHANNEL.value}
        )

        w13_scale = nn.Parameter(
            torch.ones(num_experts, hidden_size // self.group_size,
                       2 * intermediate_size_per_partition, dtype=torch.int64),
            requires_grad=False,
        )
        layer.register_parameter('w13_scale', w13_scale)

        w2_scale = nn.Parameter(
            torch.ones(num_experts, intermediate_size_per_partition // self.group_size,
                       hidden_size, dtype=torch.int64),
            requires_grad=False,
        )
        layer.register_parameter('w2_scale', w2_scale)

    def apply(
        self, layer, x, expert_tokens, group_list_type,
        pertoken_scale=None, final_output_dtype=torch.float16,
    ):
        if group_list_type != 1 or final_output_dtype != torch.float16:
            raise ValueError("CPro routed experts require counts per expert and FP16 output")
        if pertoken_scale is None:
            x, pertoken_scale = ops.dynamic_quant(x)
        experts = ops.decode_experts if x.shape[0] == 8 else ops.prefill_experts
        counts = expert_tokens.int()
        if x.shape[0] in (512, 1024, 2048):
            codes, scale = ops.prefill_expert_up_quant(
                x, layer.w13_weight, layer.w13_scale, counts, pertoken_scale.reshape(-1))
        else:
            gate_up = experts(x, layer.w13_weight, layer.w13_scale, counts, pertoken_scale.reshape(-1))
            codes, scale = ops.dynamic_quant(ops.expert_swiglu(gate_up))
        return experts(codes, layer.w2_weight, layer.w2_scale, counts, scale)


class UnquantizedFusedMoEGMMMethod:
    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **extra_weight_attrs):
        w13_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size,
                        2 * intermediate_size_per_partition, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter('w13_weight', w13_weight)

        w2_weight = nn.Parameter(
            torch.empty(num_experts, intermediate_size_per_partition,
                        hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter('w2_weight', w2_weight)

    def apply(self, layer, x, expert_tokens, group_list_type, **kargs):
        mm1_mm3 = torch_npu.npu_grouped_matmul(
            [x], [layer.w13_weight],
            group_list=expert_tokens, group_type=0,
            group_list_type=group_list_type, split_item=3,
            output_dtype=torch.float16,
        )[0]
        mm1_mm3 = torch_npu.npu_swiglu(mm1_mm3)

        out = torch_npu.npu_grouped_matmul(
            [mm1_mm3], [layer.w2_weight],
            group_list=expert_tokens, group_type=0,
            group_list_type=group_list_type, split_item=3,
            output_dtype=torch.float16,
        )[0]
        return out


class FusedMoEGMM(nn.Module):
    def __init__(
        self, num_experts, hidden_size, intermediate_size,
        bias=True, gather_output=False, skip_bias_add=False,
        params_dtype=None, quant_enable=None, prefix='',
    ):
        super().__init__()
        self.num_experts = num_experts
        self.intermediate_size_per_partition = intermediate_size
        self.quant_method = (
            UnquantizedFusedMoEGMMMethod()
            if not quant_enable
            else CompressedTensorW4A8Int8MoEGMMMethod()
        )
        self.quant_method.create_weights(
            layer=self, num_experts=self.num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            params_dtype=params_dtype,
        )

    def forward(self, x, expert_tokens, group_list_type=0,
                pertoken_scale=None, final_output_dtype=torch.float16):
        if self.quant_method is None:
            raise RuntimeError('self.quant_method must not be None')
        return self.quant_method.apply(
            layer=self, x=x, expert_tokens=expert_tokens,
            group_list_type=group_list_type,
            pertoken_scale=pertoken_scale,
            final_output_dtype=final_output_dtype,
        )


# ──────────────────────── Sparse MoE Block ────────────────────────

class Qwen3_5MoeSparseMoeBlock(nn.Module):
    """MoE block with shared expert + shared_expert_gate.
    All 40 layers use this (not sparse_step gated)."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = getattr(config, 'norm_topk_prob', True)

        # Router: nn.Linear (not 2D nn.Parameter)
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)

        # Expert GMM
        self.experts = FusedMoEGMM(
            num_experts=self.num_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            bias=False,
            prefix='experts',
            quant_enable=config.mode_quant_enable,
        )

        # Shared expert + gate
        self.shared_expert = Qwen3_5MoeMLP(
            config, intermediate_size=config.shared_expert_intermediate_size,
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def routed_expert_rows(self, batch_size, sequence_length, hidden_states, topk_idx, prepared=None):
        if prepared is not None and isinstance(self.experts.quant_method, CompressedTensorW4A8Int8MoEGMMMethod):
            codes, scales = prepared
            if (sequence_length in (64, 128, 256) and codes.shape == (sequence_length, 2048)
                    and topk_idx.shape == (sequence_length, 8)
                    and self.num_experts == 256 and batch_size == 1):
                expanded, mapping, counts, routed_scales = ops.route_quantized_rows(
                    codes, scales.reshape(sequence_length), topk_idx.to(torch.int32),
                )
                outputs = self.experts(expanded, counts, group_list_type=1, pertoken_scale=routed_scales)
                return outputs, mapping

        routing_args = {
            'expert_idx': topk_idx.to(torch.int32),
            'active_num': batch_size * sequence_length * self.top_k,
            'expert_num': self.num_experts,
            'expert_tokens_num_type': 1,
            'expert_tokens_num_flag': True,
            'active_expert_range': [0, self.num_experts],
            'quant_mode': -1,
            # 'row_idx_type': 1,
        }
        # 310P: first call dispatches to MoeInitRoutingV3 which has no binary;
        # retry after synchronize() falls back to V2 which works.
        # import pdb;pdb.set_trace()
        expanded_x, expanded_row_idx, tokens_per_expert, pertoken_scale = torch_npu.npu_moe_init_routing_v2(
                    hidden_states, **routing_args
        )

        tokens_per_expert = tokens_per_expert.to(torch.int64)
        moe_args = {'group_list_type': 1}

        hidden_states_ordered_by_experts = self.experts(expanded_x, tokens_per_expert, **moe_args)
        return hidden_states_ordered_by_experts, expanded_row_idx

    def moe_infer_tp(self, batch_size, sequence_length, hidden_states, topk_idx, topk_weight):
        expert_rows, row_ids = self.routed_expert_rows(batch_size, sequence_length, hidden_states, topk_idx)
        return ops.weighted_sum(expert_rows, row_ids, topk_weight.half())

    def forward(self, hidden_states, residual=None, prepared=None, shared_gate=None, next_norm_weight=None):
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_dim)

        # Shared expert with gate
        if prepared is None:
            prepared = prepare_prefill_projections(
                hidden_states_flat, self.shared_expert.gate_proj, self.shared_expert.up_proj, self.gate
            )
        shared = self.shared_expert
        fuse_moe_proj = (
            prepared is not None
            and sequence_length in (64, 128, 256)
            and hidden_states_flat.shape == (sequence_length, 2048)
            and isinstance(shared.gate_proj, QLinear)
            and isinstance(shared.up_proj, QLinear)
            and isinstance(shared.down_proj, QLinear)
            and isinstance(self.gate, QLinear)
            and shared.act_fn is None
            and tuple(layer.scale.shape for layer in (shared.gate_proj, shared.up_proj, self.gate))
            == ((8, 512), (8, 512), (8, 256))
        )
        if fuse_moe_proj:
            codes, scale = prepared
            shared_codes, shared_scales, router_logits = ops.prefill_moe_input_projections(
                codes, scale,
                shared.gate_proj.W_q, shared.gate_proj.scale,
                shared.up_proj.W_q, shared.up_proj.scale,
                self.gate.W_q, self.gate.scale,
            )
            shared_expert_output = shared.down_proj.project(shared_codes, shared_scales, (sequence_length, 512))
        else:
            shared_expert_output = shared(hidden_states_flat, prepared)
            router_input = hidden_states_flat.to(self.gate.weight.dtype) if isinstance(self.gate, nn.Linear) else hidden_states_flat
            router_logits = apply_projection(self.gate, router_input, prepared)

        fuse_gated_residual = (
            shared_gate is not None
            and residual is not None
            and batch_size == 1 and sequence_length in (64, 128, 256) and hidden_dim == 2048
            and residual.dtype == shared_expert_output.dtype == torch.float16
        )
        if not fuse_gated_residual:
            if shared_gate is not None:
                gate_factor = shared_gate.reshape(-1, 1).to(shared_expert_output.dtype)
            else:
                gate_factor = ops.sigmoid(
                    ops.shared_dot(hidden_states_flat.half(), self.shared_expert_gate.weight.reshape(-1, 1).half())
                ).to(shared_expert_output.dtype)
            shared_expert_output = gate_factor * shared_expert_output

        if self.top_k != 8 or not self.norm_topk_prob:
            raise ValueError("CPro routing requires eight normalized experts")
        routing_weights, selected_experts = ops.route_top8(router_logits)

        expert_rows, row_ids = self.routed_expert_rows(
            batch_size, sequence_length, hidden_states_flat, selected_experts, prepared,
        )
        scores = routing_weights.half()
        if fuse_gated_residual:
            if next_norm_weight is not None:
                output, next_codes, next_scales = ops.expert_sum_gated_residual_rms_quant(
                    expert_rows, row_ids, scores, shared_expert_output, shared_gate,
                    residual.reshape(sequence_length, 2048),
                    next_norm_weight.half().contiguous(),
                )
                return output.reshape(batch_size, sequence_length, hidden_dim), (next_codes, next_scales)
            output = ops.expert_sum_gated_residual(
                expert_rows, row_ids, scores, shared_expert_output, shared_gate, residual.reshape(sequence_length, 2048)
            )
            return output.reshape(batch_size, sequence_length, hidden_dim)
        if (residual is not None and (batch_size, sequence_length, hidden_dim) == (1, 64, 2048)
                and residual.dtype == shared_expert_output.dtype == torch.float16):
            output = ops.expert_sum_residual(expert_rows, row_ids, scores, shared_expert_output,
                                             residual.reshape(64, 2048))
            return output.reshape(batch_size, sequence_length, hidden_dim)
        expert_output = ops.weighted_sum(expert_rows, row_ids, scores)
        combined = expert_output.reshape(batch_size, sequence_length, hidden_dim) + shared_expert_output.reshape(batch_size, sequence_length, hidden_dim)
        return combined if residual is None else residual + combined


# ──────────────────────── Decoder Layer ────────────────────────

class Qwen3_5MoeDecoderLayer(nn.Module):
    def __init__(self, config: object, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        # breakpoint()
        self.block_type = config.layer_types[layer_idx]

        if self.block_type == 'linear_attention':
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(config, layer_idx)
        elif self.block_type == 'full_attention':
            self.self_attn = Qwen3_5MoeAttention(config, layer_idx)

        self.mlp = Qwen3_5MoeSparseMoeBlock(config)
        self.input_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def can_use_prepared_input(self):
        if self.block_type == 'linear_attention':
            return all(
                isinstance(m, QLinear)
                for m in (self.linear_attn.in_proj_qkv, self.linear_attn.in_proj_z,
                          self.linear_attn.in_proj_b, self.linear_attn.in_proj_a)
            )
        if self.block_type == 'full_attention':
            return all(
                isinstance(m, QLinear)
                for m in (self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj)
            )
        return False

    def forward(
        self,
        hidden_states,
        past_residual=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        new_kv_cache_pos=None,
        output_attentions=False,
        use_cache=True,
        layer_idx=None,
        allQLen=0,
        token_count=0,
        export_flag=False,
        linear_update_tensor: Optional[torch.Tensor] = None,
        effective_length: Optional[torch.Tensor] = None,
        position_embeddings=None,
        cache_addr=None,
        attn_prepared=None,
        next_input_layernorm_weight=None,
        **kwargs,
    ):
        residual = hidden_states
        is_prefill_block = (
            hidden_states.ndim == 3
            and hidden_states.shape[0] == 1
            and hidden_states.shape[1] in (64, 128, 256)
            and hidden_states.shape[2] == 2048
            and hidden_states.dtype == torch.float16
        )
        rows = hidden_states.shape[1] if hidden_states.ndim == 3 else 0
        # Token Mixer
        if self.block_type == 'linear_attention':
            fuse_in = is_prefill_block and self.can_use_prepared_input()
            if fuse_in:
                if attn_prepared is None:
                    attn_prepared = ops.prefill_rms_quant(
                        hidden_states.reshape(rows, 2048).contiguous(), self.input_layernorm.weight.half().contiguous()
                    )
                attn_in = hidden_states
            else:
                attn_prepared = None
                attn_in = self.input_layernorm(hidden_states)
            hidden_states, present_key_value = self.linear_attn(
                hidden_states=attn_in,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                new_kv_cache_pos=new_kv_cache_pos,
                use_cache=use_cache,
                export_flag=export_flag,
                linear_update_tensor=linear_update_tensor,
                effective_length=effective_length,
                prepared=attn_prepared,
                **kwargs,
            )
        elif self.block_type == 'full_attention':
            fuse_in = is_prefill_block and self.can_use_prepared_input()
            if fuse_in:
                if attn_prepared is None:
                    attn_prepared = ops.prefill_rms_quant(
                        hidden_states.reshape(rows, 2048).contiguous(), self.input_layernorm.weight.half().contiguous()
                    )
                attn_in = hidden_states
            else:
                attn_prepared = None
                attn_in = self.input_layernorm(hidden_states)
            hidden_states, _, present_key_value = self.self_attn(
                hidden_states=attn_in,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                new_kv_cache_pos=new_kv_cache_pos,
                allQLen=allQLen,
                export_flag=export_flag,
                prepared=attn_prepared,
                position_embeddings=position_embeddings,
                cache_addr=cache_addr,
                effective_length=effective_length,
                **kwargs,
            )

        # MoE MLP (fuses residual + attn_out with post_attention_layernorm + DynamicQuant + shared_gate,
        # and optionally fuses next layer's input_layernorm + DynamicQuant into the MoE residual writeback).
        fuse_post = (
            is_prefill_block
            and hidden_states.dtype == torch.float16
            and all(
                isinstance(m, QLinear)
                for m in (self.mlp.shared_expert.gate_proj, self.mlp.shared_expert.up_proj, self.mlp.gate)
            )
        )
        next_prepared = None
        if fuse_post:
            merged_hidden, codes, scales, shared_gate = ops.prefill_add_rms_quant_gate(
                residual.reshape(rows, 2048).contiguous(),
                hidden_states.reshape(rows, 2048).contiguous(),
                self.post_attention_layernorm.weight.half().contiguous(),
                self.mlp.shared_expert_gate.weight.reshape(2048).half().contiguous(),
            )
            merged_3d = merged_hidden.reshape(1, rows, 2048)
            mlp_out = self.mlp(
                merged_3d,
                residual=merged_3d,
                prepared=(codes, scales),
                shared_gate=shared_gate,
                next_norm_weight=next_input_layernorm_weight,
            )
            if isinstance(mlp_out, tuple):
                hidden_states, next_prepared = mlp_out
            else:
                hidden_states = mlp_out
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states, residual=residual)

        if next_input_layernorm_weight is not None:
            return hidden_states, present_key_value, next_prepared
        return hidden_states, present_key_value


# ──────────────────────── Text Model ────────────────────────

class Qwen3_5MoeTextModel(nn.Module):
    def __init__(self, config: object, num_layers=None, start_layer_idx=0):
        super().__init__()
        self.config = config
        n = num_layers if num_layers is not None else config.num_hidden_layers
        # breakpoint()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [Qwen3_5MoeDecoderLayer(config, start_layer_idx + i) for i in range(n)]
        )
        self.norm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.start_layer_idx = start_layer_idx


# ──────────────────────── Causal LM ────────────────────────

class Qwen3_5MoeForCausalLM(nn.Module):
    """NPU-adapted Qwen3.5-MoE Causal LM (NZ variant)."""

    def __init__(self, config: object, num_layers=None, start_layer_idx=0):
        super().__init__()
        self.config = config
        self.start_layer_idx = start_layer_idx
        self.model = Qwen3_5MoeTextModel(config, num_layers=num_layers, start_layer_idx=start_layer_idx)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
