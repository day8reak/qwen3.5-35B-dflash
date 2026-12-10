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

from transformers.activations import ACT2FN
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.utils.import_utils import is_causal_conv1d_available
from enum import Enum

if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
else:
    causal_conv1d_update, causal_conv1d_fn = None, None


# ──────────────────────── Helpers ────────────────────────

class QLinear(nn.Module):
    def __init__(self, W_q, scale, idx):
        super().__init__()
        self.register_buffer('W_q', W_q)
        self.register_buffer('scale', scale)

    def forward(self, x):
        # Flatten 3D input (bs, seq, hidden) -> (M, hidden) for A8W4 matmul.
        # The npu_quant_matmul fake meta impl for A8W4 only uses x.shape[0]
        # as the M dimension, producing wrong output shape for 3D+ inputs.
        import torch_npu
        orig_shape = x.shape
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])

        x_quant, pertoken_scale = torch_npu.npu_dynamic_quant(x)
        pertoken_scale = pertoken_scale.reshape(-1, 1)

        npu_out = torch_npu.npu_quant_matmul(
            x_quant, self.W_q.to(x.device), self.scale.to(torch.float32).to(x.device),
            pertoken_scale=pertoken_scale, output_dtype=torch.float16,
        )
        npu_out = npu_out.to(torch.float16)

        if len(orig_shape) > 2:
            npu_out = npu_out.reshape(*orig_shape[:-1], -1)
        return npu_out


class PseudoQuantLinear(nn.Module):
    """Pseudo-quantization Linear for precision comparison.

    Uses the RAW quant weights (before int4 packing and ZN conversion):
      - quant_weight: [N, K] int8 (stores int4 values -7~7)
      - quant_scale:  [N, K//256, 1] float16/float32 (group_size=256 along K)
                     or scalar float (global quant, group_size=None)

    Dequantizes weight to float, then does standard matmul:
      dequant_weight[n, k] = quant_weight[n, k].to(float) * scale[n, k//256]
      output = x.to(float) @ dequant_weight.T
    """

    def __init__(self, quant_weight, quant_scale, idx):
        super().__init__()
        # quant_weight: [N, K] int8 (raw, before packing/ZN)
        # quant_scale:  [N, K//256, 1] float (raw, before squeeze/t)
        self.register_buffer('quant_weight', quant_weight)
        self.register_buffer('quant_scale', quant_scale)
        self.idx = idx

    def forward(self, x):
        import torch_npu
        orig_shape = x.shape
        if x.dim() > 2:
            x = x.reshape(-1, x.shape[-1])  # [M, K]

        # Quantize x per-token to match the real QLinear path
        x_quant, pertoken_scale = torch_npu.npu_dynamic_quant(x)

        pertoken_scale = pertoken_scale.reshape(-1, 1)   # [M, 1]
        x_quant = x_quant.to(torch.float32)               # [M, K]

        M, K = x_quant.shape
        N = self.quant_weight.shape[0]

        if self.quant_scale.dim() == 3:
            s = self.quant_scale.squeeze(-1).to(torch.float32)  # [N, G]
            group_size = K // s.shape[1]
            num_groups = s.shape[1]

            # Only chunk for very large N (e.g. lm_head N=248320)
            # to avoid OOM. Most layers have N <= 16384 and can do full matmul.
            OOM_THRESHOLD = 32768
            if N <= OOM_THRESHOLD:
                # Full dequant + matmul on device
                w_int = self.quant_weight.to(torch.float32).to(x.device)  # [N, K]
                w_deq = w_int * s.to(x.device).repeat_interleave(group_size, dim=1)  # [N, K]
                out = torch.matmul(x_quant, w_deq.t())  # [M, N]
                del w_int, w_deq
            else:
                # Chunk over N to avoid OOM
                chunk_n = 4096
                out_chunks = []
                for n_start in range(0, N, chunk_n):
                    n_end = min(n_start + chunk_n, N)
                    w_chunk = self.quant_weight[n_start:n_end].to(torch.float32).to(x.device)
                    s_chunk = s[n_start:n_end].to(x.device)
                    w_deq = w_chunk * s_chunk.repeat_interleave(group_size, dim=1)
                    out_chunk = torch.matmul(x_quant, w_deq.t())
                    out_chunks.append(out_chunk)
                    del w_chunk, s_chunk, w_deq
                out = torch.cat(out_chunks, dim=1)  # [M, N]

        elif self.quant_scale.dim() == 0 or self.quant_scale.dim() == 1:
            s = self.quant_scale.squeeze()
            OOM_THRESHOLD = 32768
            if N <= OOM_THRESHOLD:
                w_int = self.quant_weight.to(torch.float32).to(x.device)
                out = torch.matmul(x_quant, w_int.t()) * s
                del w_int
            else:
                chunk_n = 4096
                out_chunks = []
                for n_start in range(0, N, chunk_n):
                    n_end = min(n_start + chunk_n, N)
                    w_chunk = self.quant_weight[n_start:n_end].to(torch.float32).to(x.device)
                    out_chunk = torch.matmul(x_quant, w_chunk.t()) * s
                    out_chunks.append(out_chunk)
                    del w_chunk
                out = torch.cat(out_chunks, dim=1)

        # Apply per-token scale
        out = out * pertoken_scale                             # [M, N]
        out = out.to(torch.float16)

        if len(orig_shape) > 2:
            out = out.reshape(*orig_shape[:-1], -1)
        return out


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Partial-rotary apply_rotary_pos_emb (torch version, NOT npu_apply_rotary_pos_emb
    which does not handle partial rotary).

    q, k: (batch, heads, seq_len, head_dim)
    cos, sin: (batch, seq_len, rotary_dim)  where rotary_dim = head_dim * partial_rotary_factor
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
   
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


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
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float16))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        import torch_npu
        input_dtype = hidden_states.dtype
        return torch_npu.npu_rms_norm(hidden_states.to(torch.float32), 1.0 + self.weight.float(), self.variance_epsilon)[0].to(input_dtype)


class Qwen3_5MoeRMSNormGated(nn.Module):
    """Gated RMSNorm used inside Qwen3_5MoeGatedDeltaNet (silu(gate) * RMSNorm(x))."""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate=None):
        import torch_npu
        input_dtype = hidden_states.dtype
        hidden_states = torch_npu.npu_rms_norm(
            hidden_states.to(torch.float32), self.weight.float(), self.variance_epsilon
        )[0]
        out = hidden_states * F.silu(gate.to(torch.float32))
        return out.to(input_dtype)
        # input_dtype = hidden_states.dtype
        # hidden_states = hidden_states.to(torch.float32)
        # variance = hidden_states.pow(2).mean(-1, keepdim=True)
        # # Norm before gate
        # hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        # hidden_states = self.weight * hidden_states.to(input_dtype)
        # hidden_states = hidden_states * F.silu(gate.to(torch.float32))

        # return hidden_states.to(input_dtype)


# ──────────────────────── Rotary Embedding ────────────────────────

class Qwen3_5MoeRotaryEmbedding(nn.Module):
    def __init__(self, config: object, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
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
        position_ids = position_ids.squeeze(0)
        cos = self.cos_cached[:, position_ids, :].to(dtype=x.dtype)
        sin = self.sin_cached[:, position_ids, :].to(dtype=x.dtype)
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
        self.inv_block_size = 1.0 / self.block_size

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

    def update(self, new_k, cache_position, past_key_value):
        import torch_npu
        b, s, n, d = new_k.shape
        block_idx = cache_position[0] // self.block_size
        offset_in_block = cache_position[0] % self.block_size
        offset_in_block = offset_in_block.to(torch.int32)
        target_blocks = self.block_table[:, block_idx].reshape(-1)
        k_flattened = new_k.reshape(b, s, -1, 16)

        # import pdb;pdb.set_trace()
        torch_npu.npu_cache_update_(
            past_key_value.to(new_k.device),
            k_flattened[0, :, :, :].to(torch.float16),
            target_blocks,
            offset_in_block,
        )
        return past_key_value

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
        **kwargs,
    ):
        import torch_npu
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        # q_proj outputs 2x → split into query and gate
        q_gate = self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2)
        query_states, gate = torch.chunk(q_gate, 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)  # [B, S, num_heads * head_dim]

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape)

        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        cos, sin = position_embeddings
        # import pdb;pdb.set_trace()
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)

        
        key_states = self.update(key_states, new_kv_cache_pos, past_key_values[0]).to(query_states.device)
        value_states = self.update(value_states, new_kv_cache_pos, past_key_values[1]).to(query_states.device)

        present_key_value = (key_states, value_states)
        attention_mask = attention_mask.to(torch.float16)

        query_states = query_states.transpose(1, 2)
        q_origin_shape = query_states.shape
        q_seq_len = query_states.shape[2]
        actual_seq_len_q = [q_seq_len]
        actual_seq_len_kv = [self.kv_max_len]

        q1 = self.transform_nd_2_nz(
            query_states.reshape(-1, self.num_heads, q_seq_len, self.head_dim)
        )
        q2 = q1.reshape(-1, self.num_heads * self.head_dim // 16, q_seq_len, 16)
        k2 = key_states
        v2 = value_states
        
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
            'atten_mask': attention_mask,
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
        attn_output = attn_output * torch.sigmoid(gate)

        attn_output = self.o_proj(attn_output)
        return attn_output, None, present_key_value


# ──────────────────────── Linear Attention (CPU fallback) ────────────────────────

def torch_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    _, hidden_size, seq_len = hidden_states.shape
    state_len = conv_state.shape[-1]
    hidden_states_new = torch.cat([conv_state, hidden_states], dim=-1).to(weight.dtype)
    conv_state.copy_(hidden_states_new[:, :, -state_len:])
    out = F.conv1d(hidden_states_new, weight.unsqueeze(1), bias, padding=0, groups=hidden_size)
    out = F.silu(out[:, :, -seq_len:])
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
        effective_length: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        import torch_npu
        batch_size, seq_len, _ = hidden_states.shape

        conv_state = past_key_values[0]
        recurrent_state = past_key_values[1]

        mixed_qkv = self.in_proj_qkv(hidden_states)
        mixed_qkv = mixed_qkv.transpose(1, 2)
        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        
        mixed_qkv = self.causal_conv1d_update(
            mixed_qkv,
            conv_state,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.activation,
        )

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        core_attn_out, last_recurrent_state = torch_npu.npu_chunk_gated_delta_rule(
            query,
            key,
            value.contiguous(),
            g=g,
            beta=beta,
            initial_state=recurrent_state.to(torch.float32),
            chunk_size=1 if seq_len == 1 else 64,
            effective_length=effective_length,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )

        last_recurrent_state = last_recurrent_state.to(torch.float16)
        recurrent_state.copy_(last_recurrent_state)

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        
        return output, past_key_values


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
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


# ──────────────────────── MoE Expert GMM ────────────────────────

class FusedMoeWeightScaleSupported(Enum):
    TENSOR = 'tensor'
    CHANNEL = 'channel'
    GROUP = 'group'
    BLOCK = 'block'


class PseudoQuantMoEGMMMethod:
    """Pseudo-quant MoE: stores raw int8 quant weights + float scales,
    dequantizes to float on-the-fly and uses torch.matmul per expert.
    Avoids npu_grouped_matmul quant ops that fail on 310P."""

    def __init__(self):
        self.group_size = 256

    def create_weights(
        self, layer, num_experts, hidden_size,
        intermediate_size_per_partition, params_dtype, **extra_weight_attrs,
    ):
        # Store raw int8 weights (not I4ZN packed) for easy dequant
        w13_weight = nn.Parameter(
            torch.empty(num_experts, hidden_size,
                        2 * intermediate_size_per_partition, dtype=torch.int8),
            requires_grad=False,
        )
        layer.register_parameter('w13_weight', w13_weight)

        w2_weight = nn.Parameter(
            torch.empty(num_experts, intermediate_size_per_partition,
                        hidden_size, dtype=torch.int8),
            requires_grad=False,
        )
        layer.register_parameter('w2_weight', w2_weight)

        # Store float scales (NOT NPU trans int64)
        w13_scale = nn.Parameter(
            torch.ones(num_experts, hidden_size // self.group_size,
                       2 * intermediate_size_per_partition, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter('w13_scale', w13_scale)

        w2_scale = nn.Parameter(
            torch.ones(num_experts, intermediate_size_per_partition // self.group_size,
                       hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter('w2_scale', w2_scale)

    def _dequant_weight_single(self, int8_weight_e, scale_e):
        """Dequantize one expert's int8 weight to float16.
        int8_weight_e: [K, N] int8
        scale_e: [K//group_size, N] float32
        Returns: [K, N] float16"""
        K, N = int8_weight_e.shape
        num_groups = scale_e.shape[0]
        group_size = K // num_groups
        w = int8_weight_e.to(torch.float32).reshape(num_groups, group_size, N)
        dequant = w * scale_e.unsqueeze(1)  # [num_groups, group_size, N]
        return dequant.reshape(K, N).to(torch.float16)

    def apply(
        self, layer, x, expert_tokens, group_list_type,
        pertoken_scale=None, final_output_dtype=torch.float16,
    ):
        """Pseudo-quant MoE forward: dequant per expert, torch.matmul.
        Quantizes input per-token to match the real A8W4 quantized path."""
        # x: [num_tokens, hidden] (already expanded by moe_init_routing)
        # expert_tokens: [num_experts] — number of tokens per expert
        import torch_npu
        num_tokens, hidden = x.shape
        E = layer.w13_weight.shape[0]
        original_num_tokens = num_tokens  # preserve for finalize_routing padding

        # Quantize x per-token to match the real quantized MoE path
        x_quant, x_pertoken_scale = torch_npu.npu_dynamic_quant(x.to(torch.float16))
        x_quant = x_quant.to(torch.float32)            # [num_tokens, hidden]
        x_pertoken_scale = x_pertoken_scale.reshape(-1, 1)  # [num_tokens, 1]

        # Process per-expert groups — dequant one expert at a time to avoid OOM
        outputs = []
        token_idx = 0
        expert_tokens_list = expert_tokens.tolist() if hasattr(expert_tokens, 'tolist') else list(expert_tokens)

        # group_list_type=0: expert_tokens is cumulative (cumsum) → convert to per-expert counts
        # group_list_type=1: expert_tokens is already per-expert counts (raw counts)
        if group_list_type == 0:
            prev = 0
            counts = []
            for val in expert_tokens_list:
                counts.append(val - prev)
                prev = val
            expert_tokens_list = counts

        for e in range(E):
            count = expert_tokens_list[e] if e < len(expert_tokens_list) else 0
            if count == 0:
                continue
            xe = x_quant[token_idx:token_idx + count]  # [count, hidden] float32
            xps = x_pertoken_scale[token_idx:token_idx + count]  # [count, 1]
            token_idx += count

            # Dequantize this expert's weights on-the-fly
            w13e = self._dequant_weight_single(
                layer.w13_weight[e], layer.w13_scale[e],
            ).to(torch.float32)  # [hidden, 2*inter]
            mm1 = torch.matmul(xe, w13e)  # [count, 2*inter]
            # Apply per-token scale from input quantization
            mm1 = mm1 * xps
            # SwiGLU: split into gate and up
            gate, up = mm1.chunk(2, dim=-1)
            mm1 = torch.nn.functional.silu(gate) * up  # [count, inter]

            # Quantize intermediate for w2 matmul (match real path)
            mm1_q, mm1_ps = torch_npu.npu_dynamic_quant(mm1.to(torch.float16))
            mm1_q = mm1_q.to(torch.float32)
            mm1_ps = mm1_ps.reshape(-1, 1)

            w2e = self._dequant_weight_single(
                layer.w2_weight[e], layer.w2_scale[e],
            ).to(torch.float32)  # [inter, hidden]
            out = torch.matmul(mm1_q, w2e)  # [count, hidden]
            out = out * mm1_ps  # apply per-token scale

            outputs.append(out.to(torch.float16))

            # Free per-expert temporaries
            del w13e, w2e, mm1, mm1_q, mm1_ps

        if outputs:
            out = torch.cat(outputs, dim=0).to(final_output_dtype)
        else:
            out = torch.zeros(0, hidden, dtype=final_output_dtype, device=x.device)

        # Pad to original num_tokens: npu_moe_finalize_routing with drop_pad_mode=2
        # expects dim 0 == expanded_x.shape[0] from moe_init_routing_v2.
        if out.shape[0] < original_num_tokens:
            pad = torch.zeros(original_num_tokens - out.shape[0], hidden,
                              dtype=final_output_dtype, device=out.device)
            out = torch.cat([out, pad], dim=0)
        return out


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
        import torch_npu
        hidden_size = x.size(-1)

        if pertoken_scale is None:
            x_quant, pertoken_scale = torch_npu.npu_dynamic_quant(x)

        if pertoken_scale.dim() > 1:
            pertoken_scale = pertoken_scale.reshape(-1)
            x_quant = x.view(-1, hidden_size)
        # import pdb;pdb.set_trace()
        mm1_mm3 = torch_npu.npu_grouped_matmul(
            [x_quant], [layer.w13_weight], bias=[layer.w13_bias.to(torch.float32)],
            scale=[layer.w13_scale], per_token_scale=[pertoken_scale],
            group_list=expert_tokens, split_item=3,
            output_dtype=final_output_dtype, group_type=0,
            group_list_type=group_list_type, act_type=0,
        )[0]
        mm1_mm3 = torch_npu.npu_swiglu(mm1_mm3)

        hidden_size = mm1_mm3.size(-1)
        mm1_mm3, pertoken_scale = torch_npu.npu_dynamic_quant(mm1_mm3)

        if pertoken_scale.dim() > 1:
            pertoken_scale = pertoken_scale.reshape(-1)
            mm1_mm3 = mm1_mm3.view(-1, hidden_size)

        out_hidden = torch_npu.npu_grouped_matmul(
            [mm1_mm3], [layer.w2_weight], bias=[layer.w2_bias.to(torch.float32)],
            scale=[layer.w2_scale], per_token_scale=[pertoken_scale],
            group_list=expert_tokens, split_item=3,
            output_dtype=final_output_dtype, group_type=0,
            group_list_type=group_list_type, act_type=0,
        )[0]
        return out_hidden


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
        import torch_npu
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
        params_dtype=None, quant_enable=None, prefix='', pseudo_quant=False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.intermediate_size_per_partition = intermediate_size
        # pseudo_quant only applies to non-MoE Linears (QLinear → PseudoQuantLinear).
        # MoE grouped matmul always uses the real quant path (CompressedTensorW4A8Int8MoEGMMMethod).
        if quant_enable or pseudo_quant:
            self.quant_method = CompressedTensorW4A8Int8MoEGMMMethod()
        else:
            self.quant_method = UnquantizedFusedMoEGMMMethod()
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
            pseudo_quant=getattr(config, 'pseudo_quant_enable', False),
        )

        # Shared expert + gate
        self.shared_expert = Qwen3_5MoeMLP(
            config, intermediate_size=config.shared_expert_intermediate_size,
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def moe_infer_tp(self, batch_size, sequence_length, hidden_states, topk_idx, topk_weight):
        import torch_npu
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

        hidden_states = torch_npu.npu_moe_finalize_routing(
            hidden_states_ordered_by_experts,
            skip1=None, skip2=None,
            bias=None,
            scales=topk_weight.to(hidden_states_ordered_by_experts.dtype),
            expanded_src_to_dst_row=expanded_row_idx,
            export_for_source_row=None,
            drop_pad_mode=2,
        )
        return hidden_states

    def forward(self, hidden_states):

        # breakpoint()
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_dim)

        # Shared expert with gate
        shared_expert_output = self.shared_expert(hidden_states_flat)
        shared_expert_output = F.sigmoid(self.shared_expert_gate(hidden_states_flat)) * shared_expert_output

        # Router
        router_logits = self.gate(hidden_states_flat)
        routing_weights = F.softmax(router_logits, dim=1, dtype=torch.float)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)

        # MoE experts
        expert_output = self.moe_infer_tp(
            batch_size, sequence_length, hidden_states_flat, selected_experts, routing_weights,
        )

        # Combine
        final_hidden_states = expert_output.reshape(batch_size, sequence_length, hidden_dim) \
            + shared_expert_output.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states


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
        effective_length: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # breakpoint()
        # Token Mixer
        if self.block_type == 'linear_attention':
            hidden_states, present_key_value = self.linear_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                new_kv_cache_pos=new_kv_cache_pos,
                use_cache=use_cache,
                export_flag=export_flag,
                effective_length=effective_length,
                **kwargs,
            )
        elif self.block_type == 'full_attention':
            hidden_states, _, present_key_value = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                new_kv_cache_pos=new_kv_cache_pos,
                allQLen=allQLen,
                export_flag=export_flag,
                **kwargs,
            )

        hidden_states = residual + hidden_states

        # MoE MLP
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states
        hidden_states = residual + hidden_states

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
