# Export wrappers for Qwen3.5-MoE NPU inference / AIR export
# 4 classes: Full (NZ), Cpro, First, Second
# Key difference from qwen3_moe: hybrid linear_attn/full_attn cache handling
#   - full_attn layers: (k_cache, v_cache) NZ block-table
#   - linear_attn layers: (conv_state, recurrent_state)

import numpy as np
from torch import nn
import torch
import json
import os
import glob
from safetensors import safe_open
from tqdm import tqdm


def _load_text_config(model_path):
    """Load text_config from config.json manually.
    Avoids AutoConfig which doesn't recognize qwen3_5_moe in older transformers."""
    config_path = os.path.join(model_path, 'config.json')
    with open(config_path, 'r') as f:
        raw_cfg = json.load(f)

    text_cfg = raw_cfg.get('text_config', raw_cfg)

    class TextConfig:
        pass

    tc = TextConfig()
    for k, v in text_cfg.items():
        setattr(tc, k, v)

    defaults = {
        'pad_token_id': None,
        'kv_cache_max_len': 2048,
        'mode_quant_enable': False,
        'rope_scaling': None,
        'rope_parameters': None,
        'partial_rotary_factor': 1.0,
        'rope_theta': 1000000.0,
        'max_position_embeddings': 262144,
        'rms_norm_eps': 1e-6,
        'attention_dropout': 0.0,
        'attention_bias': False,
        'mlp_only_layers': [],
        'mamba_ssm_dtype': 'float32',
    }
    for k, v in defaults.items():
        if not hasattr(tc, k):
            setattr(tc, k, v)

    tc._raw_config = raw_cfg
    return tc


def _load_hf_state_dict(model_path, device='cpu'):
    """Load HF weights from safetensors files directly.
    Returns dict with keys stripped of 'model.language_model.' prefix."""
    safetensors_files = sorted(glob.glob(os.path.join(model_path, 'model*.safetensors')))
    state_dict = {}
    print(f'Loading HF weights from {len(safetensors_files)} safetensors files...')
    for file in tqdm(safetensors_files, total=len(safetensors_files)):
        with safe_open(file, framework='pt', device=device) as f:
            for key in f.keys():
                # Strip 'model.language_model.' prefix → get 'layers.0.xxx'
                # Also strip 'model.' prefix for embed_tokens/norm
                # lm_head.weight stays as-is
                clean_key = key
                if clean_key.startswith('model.language_model.'):
                    clean_key = clean_key[len('model.language_model.'):]
                elif clean_key.startswith('model.visual.'):
                    # Skip visual encoder weights
                    continue
                elif clean_key.startswith('model.'):
                    clean_key = clean_key[len('model.'):]
                # mtp.* keys are multi-token prediction, skip
                if clean_key.startswith('mtp.'):
                    continue
                state_dict[clean_key] = f.get_tensor(key)
    return state_dict


def load_npu_model(model_path, device, dtype, variant='nz', layer_num=None,
                   start_layer_idx=0, quant_enable=False, pseudo_quant=False):
    """Load HF model and convert to NPU-adapted model.

    Args:
        layer_num: Number of layers to build. None = all layers.
        start_layer_idx: Index offset for layer_types lookup and weight mapping.
                         e.g. start_layer_idx=20 means NPU layers.0 maps to HF layers.20.

    HF key → NPU key mapping (with start_layer_idx offset):
      - NPU 'layers.{j}.xxx' (j=0..layer_num-1) maps to HF 'layers.{j+start_layer_idx}.xxx'
      - 'embed_tokens.weight' → same
      - 'norm.weight' → same (1+w)
      - 'lm_head.weight' → same
    """
    if variant == 'nz':
        from .modeling_qwen3_5_moe_hiai_nz import Qwen3_5MoeForCausalLM
    elif variant == 'nd':
        from .modeling_qwen3_5_moe_hiai_nd import Qwen3_5MoeForCausalLM
    else:
        from .modeling_qwen3_5_moe_hiai_cpro import Qwen3_5MoeForCausalLM

    # Load config manually
    text_config = _load_text_config(model_path)
    text_config.kv_cache_max_len = int(os.environ.get('KV_CACHE_MAX_LEN', '2048'))
    text_config.mode_quant_enable = quant_enable
    text_config.pseudo_quant_enable = pseudo_quant

    # Build NPU model from config — only the requested layers
    npu_model = Qwen3_5MoeForCausalLM(
        text_config, num_layers=layer_num, start_layer_idx=start_layer_idx,
    )

    # Load HF weights from safetensors
    hf_state = _load_hf_state_dict(model_path, device='cpu')

    copied = 0
    missing = []

    def _npu_to_hf_key(npu_key, start_idx):
        """Map NPU parameter name to HF state_dict key.
        NPU param names from model.model.named_parameters() include 'model.' prefix:
          'model.layers.{j}.xxx' where j=0..layer_num-1
        HF keys use: 'layers.{j+start_idx}.xxx'
        Also handle bare 'layers.{j}.xxx' (without model. prefix)."""
        import re
        m = re.search(r'((?:model\.)?layers\.)(\d+)(\..*)', npu_key)
        if m:
            local_idx = int(m.group(2))
            rest = m.group(3)
            return f'layers.{local_idx + start_idx}{rest}'
        return npu_key  # non-layer params (embed_tokens, norm) stay the same

    # Copy model.model (TextModel) parameters
    for name, param in npu_model.model.named_parameters():
        npu_key = name  # e.g. 'layers.0.input_layernorm.weight'

        # Expert quant params: will be loaded later by combined_experts_weight_quant_3d
        if quant_enable and any(x in name for x in [
            'mlp.experts.w13_weight', 'mlp.experts.w2_weight',
            'mlp.experts.w13_scale', 'mlp.experts.w2_scale',
            'mlp.experts.w13_bias', 'mlp.experts.w2_bias',
        ]):
            continue

        # Map NPU key → HF key (offset layer indices)
        hf_key = _npu_to_hf_key(npu_key, start_layer_idx)

        # Map expert weight names: HF gate_up_proj/down_proj → NPU w13_weight/w2_weight
        if 'mlp.experts.w13_weight' in hf_key:
            hf_key = hf_key.replace('mlp.experts.w13_weight', 'mlp.experts.gate_up_proj')
        elif 'mlp.experts.w2_weight' in hf_key:
            hf_key = hf_key.replace('mlp.experts.w2_weight', 'mlp.experts.down_proj')

        if hf_key in hf_state:
            hf_val = hf_state[hf_key]

            # RMSNorm weights: load HF value directly.
            # Qwen3_5MoeRMSNorm (zero-centered) applies 1.0+weight in forward.
            # Qwen3_5MoeRMSNormGated uses weight directly (not zero-centered).
            if 'layernorm.weight' in name or name.endswith('norm.weight'):
                param.data.copy_(hf_val.to(param.dtype))
            # Expert 3D weights: transpose
            elif 'mlp.experts.w13_weight' in name:
                # HF: [E, 2*inter, hidden] → NPU: [E, hidden, 2*inter]
                # breakpoint()
                param.data.copy_(hf_val.transpose(1, 2).contiguous())
            elif 'mlp.experts.w2_weight' in name:
                # HF: [E, hidden, inter] → NPU: [E, inter, hidden]
                param.data.copy_(hf_val.transpose(1, 2).contiguous())
            else:
                if hf_val.shape == param.data.shape:
                    param.data.copy_(hf_val)
                else:
                    print(f'Shape mismatch: {name} NPU={param.shape} HF={hf_val.shape}')
                    missing.append(name)
                    continue
            copied += 1
        else:
            # Skip internal params that will be loaded during quant or are initialized
            skip_prefixes = ['mlp.experts.w13_', 'mlp.experts.w2_']
            if any(name.startswith(p) or p in name for p in skip_prefixes):
                pass  # These are quant params, will be loaded later
            else:
                missing.append(name)

    # Copy lm_head
    if 'lm_head.weight' in hf_state:
        npu_model.lm_head.weight.data.copy_(hf_state['lm_head.weight'])
        copied += 1

    # Copy embed_tokens (already in model.model, but verify)
    if 'embed_tokens.weight' in hf_state:
        if npu_model.model.embed_tokens.weight.shape == hf_state['embed_tokens.weight'].shape:
            npu_model.model.embed_tokens.weight.data.copy_(hf_state['embed_tokens.weight'])

    print(f'Copied {copied} parameters from HF state_dict to NPU model '
          f'(layers {start_layer_idx}..{start_layer_idx + (layer_num or text_config.num_hidden_layers) - 1})')
    if missing:
        print(f'Missing {len(missing)} keys. Examples: {missing[:15]}')

    # Free HF state dict
    del hf_state
    import gc
    gc.collect()

    return npu_model


class Qwen3_5MoeForCausalLMWrapper(nn.Module):
    """Full model wrapper for NZ variant NPU inference / AIR export."""

    def __init__(self, model_path, device, dtype, embedding_config, quant_enable=False):
        super().__init__()
        self.model = load_npu_model(
            model_path, device, dtype, variant='nz',
            layer_num=None, start_layer_idx=0,
            quant_enable=quant_enable,
        ).to(device)
        self.model.eval()
        self.embedding_in_omc = embedding_config.get('embedding_in_omc', False)
        self.mul_twice = embedding_config.get('mul_twice', False)
        self.scales = None
        self.vocab_size = getattr(self.model.config, 'vocab_size', 248320)

    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        new_kv_cache_pos=None,
        embed_scale=None,
        output_pos=-1,
        output_attentions=False,
        output_hidden_states=False,
        use_cache=True,
        inputs_embeds=None,
        topK=None,
        allQLen=0,
        token_count=0,
        export_flag=False,
        effective_length=None
    ):
        if not self.embedding_in_omc and embed_scale is not None:
            inputs_embeds = inputs_embeds * embed_scale
            if self.mul_twice:
                inputs_embeds = inputs_embeds * embed_scale
        else:
            inputs_embeds = self.model.model.embed_tokens(
                input_ids.to(self.model.model.embed_tokens.weight.device)
            )

        new_kv_cache_pos = new_kv_cache_pos.unsqueeze(1)
        hidden_states = inputs_embeds.to(torch.float16)

        kv_caches_out = []
        for idx, decoder_layer in enumerate(self.model.model.layers):
            if idx >= len(past_key_values):
                break
            past_key_value = past_key_values[idx]

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                output_attentions=output_attentions,
                new_kv_cache_pos=new_kv_cache_pos,
                use_cache=use_cache,
                layer_idx=idx,
                allQLen=allQLen,
                token_count=token_count,
                export_flag=export_flag,
                effective_length=effective_length
            )

            hidden_states = layer_outputs[0]
            present_key_value = layer_outputs[1]

            if use_cache:
                if isinstance(present_key_value, tuple):
                    kv_caches_out.extend(present_key_value)

        bsz, q_len, hidden_state_len = hidden_states.size()
        # if output_pos is not None:
        hidden_states = hidden_states[:, -1, :]

        hidden_states = hidden_states.view(-1, hidden_state_len).to(torch.float16)
        hidden_states = self.model.model.norm(hidden_states)
     
        lm_logits = self.model.lm_head(hidden_states).view(
            bsz, -1, self.vocab_size,
        ).to(torch.float32)

        if topK is not None:
            topk_values, topk_indices = torch.topk(lm_logits, k=topK, dim=-1)
            return topk_values, topk_indices.to(torch.int32), *kv_caches_out

        return lm_logits, *kv_caches_out


class Qwen3_5MoeForCausalLMCproWrapper(nn.Module):
    """Cpro variant wrapper. Same as NZ but loads Cpro model and
    does float32 conversion before norm+lm_head."""

    def __init__(self, model_path, device, dtype, embedding_config, quant_enable=False):
        super().__init__()
        self.model = load_npu_model(
            model_path, device, dtype, variant='cpro',
            layer_num=None, start_layer_idx=0,
            quant_enable=quant_enable,
        )
        self.model.eval()
        self.embedding_in_omc = embedding_config.get('embedding_in_omc', False)
        self.mul_twice = embedding_config.get('mul_twice', False)
        self.scales = None
        self.vocab_size = getattr(self.model.config, 'vocab_size', 248320)

    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        new_kv_cache_pos=None,
        embed_scale=None,
        output_pos=-1,
        output_attentions=False,
        output_hidden_states=False,
        use_cache=True,
        inputs_embeds=None,
        topK=None,
        allQLen=0,
        token_count=0,
        export_flag=False,
        linear_update_tensor=None,
        effective_length=None
    ):
        
        if not self.embedding_in_omc and embed_scale is not None:
            inputs_embeds = inputs_embeds * embed_scale
            if self.mul_twice:
                inputs_embeds = inputs_embeds * embed_scale
        else:
            inputs_embeds = self.model.model.embed_tokens(
                input_ids.to(self.model.model.embed_tokens.weight.device)
            )

        new_kv_cache_pos = new_kv_cache_pos.unsqueeze(1)
        hidden_states = inputs_embeds

        # Compute shared RoPE (cos, sin) and KV cache page address once for all full-attention layers.
        shared_rotary = None
        shared_cache_addr = None
        for idx, decoder_layer in enumerate(self.model.model.layers):
            if idx >= len(past_key_values):
                break
            if decoder_layer.block_type == 'full_attention':
                shared_rotary = decoder_layer.self_attn.rotary_emb(hidden_states, position_ids)
                shared_cache_addr = decoder_layer.self_attn.cache_address(new_kv_cache_pos)
                break

        kv_caches_out = []
        num_active = min(len(self.model.model.layers), len(past_key_values))
        next_attn_prepared = None
        for idx in range(num_active):
            decoder_layer = self.model.model.layers[idx]
            past_key_value = past_key_values[idx]
            next_layer = self.model.model.layers[idx + 1] if idx + 1 < num_active else None
            next_norm_weight = (
                next_layer.input_layernorm.weight
                if next_layer is not None and next_layer.can_use_prepared_input()
                else None
            )

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                output_attentions=output_attentions,
                new_kv_cache_pos=new_kv_cache_pos,
                use_cache=use_cache,
                layer_idx=idx,
                allQLen=allQLen,
                token_count=token_count,
                export_flag=export_flag,
                linear_update_tensor=linear_update_tensor,
                effective_length=effective_length,
                position_embeddings=shared_rotary,
                cache_addr=shared_cache_addr,
                attn_prepared=next_attn_prepared,
                next_input_layernorm_weight=next_norm_weight,
            )

            hidden_states = layer_outputs[0]
            present_key_value = layer_outputs[1]
            next_attn_prepared = layer_outputs[2] if len(layer_outputs) > 2 else None

            if use_cache:
                if isinstance(present_key_value, tuple):
                    kv_caches_out.extend(present_key_value)

        bsz, q_len, hidden_state_len = hidden_states.size()
        hidden_states = hidden_states.to(torch.float32)
        if output_pos is not None:
            if isinstance(output_pos, torch.Tensor):
                hidden_states = torch.index_select(
                    hidden_states.squeeze(0), 0, output_pos.reshape(-1).int()
                ).unsqueeze(0)
            else:
                hidden_states = hidden_states[:, output_pos, :]

        hidden_states = hidden_states.view(-1, hidden_state_len)
        hidden_states = self.model.model.norm(hidden_states)

        lm_logits = self.model.lm_head(hidden_states).view(
            bsz, -1, self.vocab_size,
        ).to(torch.float32)

        # if topK is not None:
        #     topk_values, topk_indices = torch.topk(lm_logits, k=topK, dim=-1)
        #     return topk_values, topk_indices.to(torch.int32), *kv_caches_out

        return lm_logits, *kv_caches_out


class Qwen3_5MoeForCausalLMFirstWrapper(nn.Module):
    """First-segment wrapper for 2-segment split.
    Processes layers[:layer_num], returns hidden_states + kv_caches.
    Only builds the first layer_num layers to save NPU memory."""

    def __init__(self, model_path, device, dtype, embedding_config, layer_num,
                 quant_enable=False, pseudo_quant=False):
        super().__init__()
        self.model = load_npu_model(
            model_path, device, dtype, variant='nz',
            layer_num=layer_num, start_layer_idx=0,
            quant_enable=quant_enable, pseudo_quant=pseudo_quant,
        )
        self.model.eval()
        self.embedding_in_omc = embedding_config.get('embedding_in_omc', False)
        self.mul_twice = embedding_config.get('mul_twice', False)
        self.scales = None
        self.layer_num = layer_num

    def forward(
        self,
        input_ids,
        attention_mask,
        position_ids,
        past_key_values,
        new_kv_cache_pos=None,
        embed_scale=None,
        output_pos=-1,
        output_attentions=False,
        output_hidden_states=False,
        use_cache=True,
        inputs_embeds=None,
        topK=None,
        allQLen=0,
        token_count=0,
        export_flag=False,
        effective_length=None,
    ):
        if not self.embedding_in_omc and embed_scale is not None:
            inputs_embeds = inputs_embeds * embed_scale
            if self.mul_twice:
                inputs_embeds = inputs_embeds * embed_scale
        else:
            inputs_embeds = self.model.model.embed_tokens(input_ids)

        new_kv_cache_pos = new_kv_cache_pos.unsqueeze(1)
        hidden_states = inputs_embeds.to(torch.float16)
    
        kv_caches_out = []
        for idx, decoder_layer in enumerate(self.model.model.layers):
            if idx >= len(past_key_values):
                break
            past_key_value = past_key_values[idx]

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                output_attentions=output_attentions,
                new_kv_cache_pos=new_kv_cache_pos,
                use_cache=use_cache,
                layer_idx=idx,
                allQLen=allQLen,
                token_count=token_count,
                export_flag=export_flag,
                effective_length=effective_length
            )

            hidden_states = layer_outputs[0]
            present_key_value = layer_outputs[1]

            if use_cache:
                if isinstance(present_key_value, tuple):
                    kv_caches_out.extend(present_key_value)

        return hidden_states, *kv_caches_out


class Qwen3_5MoeForCausalLMSecondWrapper(nn.Module):
    """Second-segment wrapper for 2-segment split (NZ).
    Receives hidden_states and processes layers[layer_num:],
    then applies norm + lm_head.
    Only builds layers from start_layer_idx to save NPU memory."""

    def __init__(self, model_path, device, dtype, embedding_config, layer_num,
                 quant_enable=False, pseudo_quant=False):
        super().__init__()
        # Determine total layers from config
        text_config = _load_text_config(model_path)
        total_layers = text_config.num_hidden_layers
        self.num_layers_second = total_layers - layer_num

        self.model = load_npu_model(
            model_path, device, dtype, variant='nz',
            layer_num=self.num_layers_second, start_layer_idx=layer_num,
            quant_enable=quant_enable, pseudo_quant=pseudo_quant,
        ).to(device)
        self.model.eval()
        self.scales = None
        self.layer_num = layer_num
        self.vocab_size = getattr(self.model.config, 'vocab_size', 248320)
        self.embedding_in_omc = embedding_config.get('embedding_in_omc', False)
        self.mul_twice = embedding_config.get('mul_twice', False)

    def forward(
        self,
        hidden_states,
        new_kv_cache_pos,
        position_ids,
        attention_mask,
        past_key_values=None,
        embed_scale=None,
        output_pos=None,
        output_attentions=False,
        output_hidden_states=False,
        use_cache=True,
        inputs_embeds=None,
        topK=16,
        allQLen=0,
        token_count=0,
        export_flag=False,
        effective_length=None
    ):
        new_kv_cache_pos = new_kv_cache_pos.unsqueeze(1)
        kv_caches_out = []

        for idx, decoder_layer in enumerate(self.model.model.layers):
            if idx >= len(past_key_values):
                break
            past_key_value = past_key_values[idx]

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                output_attentions=output_attentions,
                new_kv_cache_pos=new_kv_cache_pos,
                use_cache=use_cache,
                layer_idx=idx,  # local idx; DecoderLayer already has correct block_type via start_layer_idx
                allQLen=allQLen,
                token_count=token_count,
                export_flag=export_flag,
                effective_length=effective_length
            )

            hidden_states = layer_outputs[0]
            present_key_value = layer_outputs[1]

            if use_cache:
                if isinstance(present_key_value, tuple):
                    kv_caches_out.extend(present_key_value)

        bsz, q_len, hidden_state_len = hidden_states.size()
        if output_pos is not None:
            hidden_states = hidden_states[:, output_pos, :]

        hidden_states = hidden_states.view(-1, hidden_state_len).to(torch.float16)
        hidden_states = self.model.model.norm(hidden_states)
        # hidden_states = hidden_states.to(torch.float32)
        lm_logits = self.model.lm_head(hidden_states).view(
            bsz, -1, self.vocab_size,
        ).to(torch.float32)

        if topK is not None:
            topk_values, topk_indices = torch.topk(lm_logits, k=topK, dim=-1)
            return topk_values, topk_indices.to(torch.int32), *kv_caches_out

        return lm_logits, *kv_caches_out


if __name__ == '__main__':
    pass
