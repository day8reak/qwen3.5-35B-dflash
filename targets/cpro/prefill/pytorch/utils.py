# Qwen3.5-MoE weight conversion/merge/quant loading utilities
# Key differences from qwen3_moe/utils.py:
#   - HF model experts are 3D nn.Parameter (not nn.ModuleList[nn.Linear])
#     gate_up_proj: [E, 2*inter, hidden], down_proj: [E, hidden, inter]
#   - Router is nn.Parameter [num_experts, hidden] (not nn.Linear)
#   - Combined experts: direct transpose instead of loop+merge
#   - RMSNorm: zero-centered, weight = 1 + weight on load

import torch
import torch_npu
from cpro.x90_qparam import trans_quant_param_cpu
from tqdm import tqdm
import torch.nn as nn
from models.modeling_qwen3_5_moe_hiai_nz import QLinear, PseudoQuantLinear
from concurrent.futures import ThreadPoolExecutor
import glob
from safetensors import safe_open


def nd_to_packed_zn(weight_int32, unsigned=False):
    """Convert ND-packed int4 weights to ZN (or UZN) packed int4 weights."""
    E, K, N_packed = weight_int32.shape
    N = N_packed * 8
    KB = K // 32
    CG = N // 32

    assert K % 32 == 0, f"K={K} must be multiple of 32"
    assert N % 32 == 0, f"N={N} must be multiple of 32"

    w_bytes = weight_int32.contiguous().view(torch.uint8).reshape(E, K, N // 2)
    lo = w_bytes & 0x0F
    hi = (w_bytes >> 4) & 0x0F
    int8_nd = torch.stack([lo, hi], dim=-1).reshape(E, K, N)

    if unsigned:
        int8_nd = int8_nd ^ 8

    zn = int8_nd.reshape(E, KB, 32, CG, 2, 16).permute(0, 1, 3, 4, 5, 2)
    zn = zn.reshape(E, KB, CG, 2, 16, 16, 2)
    packed = ((zn[..., 1] & 0xF) << 4) | (zn[..., 0] & 0xF)

    return packed.to(torch.uint8).reshape(E, -1).view(torch.int32).reshape(E, K, N_packed)


def nd_to_packed_i4zn(weight_int32):
    """Convert ND-packed int4 weights to I4ZN format for direct int4b_t Mmad."""
    E, K, N_packed = weight_int32.shape
    N = N_packed * 8
    KF = K // 64
    NG = N // 16

    assert K % 64 == 0, f"K={K} must be multiple of 64"
    assert N % 16 == 0, f"N={N} must be multiple of 16"

    w_bytes = weight_int32.contiguous().view(torch.uint8).reshape(E, K, N // 2)
    lo = (w_bytes & 0x0F).to(torch.uint8)
    hi = ((w_bytes >> 4) & 0x0F).to(torch.uint8)
    nd = torch.stack([lo, hi], dim=-1).reshape(E, K, N)

    i4zn = nd.reshape(E, KF, 64, NG, 16).permute(0, 1, 3, 4, 2)
    i4zn = i4zn.reshape(E, KF, NG, 16, 32, 2)
    packed = (i4zn[..., 1] << 4) | i4zn[..., 0]

    return packed.to(torch.uint8).reshape(E, -1).view(torch.int32).reshape(E, K, N_packed)


def nd_to_zn_int8(weight_nd):
    """Convert int8 weight from ND to ZN fractal layout."""
    if weight_nd.ndim == 2:
        K, N = weight_nd.shape
        batch = False
    elif weight_nd.ndim == 3:
        B, K, N = weight_nd.shape
        batch = True
    else:
        raise ValueError(f"Expected 2D or 3D, got {weight_nd.ndim}D")

    assert K % 32 == 0, f"K={K} must be multiple of 32"
    assert N % 16 == 0, f"N={N} must be multiple of 16"

    if batch:
        w = weight_nd.reshape(B, K // 32, 32, N // 16, 16)
        w_zn = w.permute(0, 1, 3, 4, 2)
    else:
        w = weight_nd.reshape(K // 32, 32, N // 16, 16)
        w_zn = w.permute(0, 2, 3, 1)

    return w_zn.reshape(K, N)


def nd_to_blocked_zn_int8(weight_nd):
    """Convert ND int8 weight to blocked ZN for large N."""
    max_n_per_block = 65280

    if weight_nd.ndim == 2:
        K, N = weight_nd.shape
    elif weight_nd.ndim == 3:
        B, K, N = weight_nd.shape
    else:
        raise ValueError(f"Expected 2D or 3D, got {weight_nd.ndim}D")
    if N <= max_n_per_block:
        return nd_to_zn_int8(weight_nd)
    blocks = []
    for col in range(0, N, max_n_per_block):
        end = min(col + max_n_per_block, N)
        if weight_nd.ndim == 2:
            block = weight_nd[:, col:end]
        else:
            block = weight_nd[:, :, col:end]
        blocks.append(nd_to_zn_int8(block).flatten())
    return torch.cat(blocks).reshape(weight_nd.shape)

def convert_int4_to_qbm_zn(x, layout='2d-n-half'):
    """Return contiguous INT8 packed bytes; two adjacent K values per byte.

    Despite INT8 storage, each nibble is a signed four-bit weight. The low
    nibble is the even K value; the high nibble is the odd K value.
    The default 2D shape is a storage descriptor, not a logical matrix.
    Batched inputs flatten B into the carrier's first dimension; x1 still
    supplies the batch dimensions to this custom QBM implementation.
    """
    if layout not in ('2d', '2d-n-half', 'native'):
        raise ValueError('layout must be 2d, 2d-n-half or native')
    if not isinstance(x, torch.Tensor) or x.dtype != torch.int8:
        raise ValueError('Expected torch.int8 containing logical W4 values')
    if x.ndim not in (2, 3):
        raise ValueError('Expected ND [K,N] or [B,K,N]')
    x = x.detach().cpu()
    k, n = x.shape[-2:]
    batch = 1 if x.ndim == 2 else x.shape[0]
    if batch <= 0 or k <= 0 or n <= 0 or k % 64 or n % 16:
        raise ValueError('Require positive B, K%64==0, N%16==0')
    shape = (batch, k // 64, n // 16, 16, 32)
    result = torch.empty(shape, dtype=torch.int8)
    source = x.unsqueeze(0) if x.ndim == 2 else x
    # Bound temporary memory to one K64 slab, including for vocabulary heads.
    for b in range(batch):
        for kf in range(k // 64):
            slab = source[b, kf * 64:(kf + 1) * 64]
            if bool(torch.any(slab < -8)) or bool(torch.any(slab > 7)):
                raise ValueError('Input is not W4 in [-8,7]; quantize W8 separately')
            tile = slab.reshape(64, n // 16, 16).permute(1, 2, 0)
            nibble = tile.to(torch.uint8) & 15
            packed = nibble[..., 0::2] | (nibble[..., 1::2] << 4)
            result[b, kf].copy_(packed.view(torch.int8))
    if layout == '2d':
        return result.reshape(batch * k // 2, n)
    if layout == '2d-n-half':
        return result.reshape(batch * k, n // 2)
    return result[0] if x.ndim == 2 else result


def pack_int4_to_int32_simple(int8_tensor):
    """Pack int4 values into int32. Supports 2D [K, N] and 3D [E, K, N]."""
    uint4_tensor = int8_tensor.to(torch.uint8) & 0x0F
    if int8_tensor.ndim == 3:
        E, K, N = uint4_tensor.shape
        assert N % 8 == 0, f"N={N} must be multiple of 8 for int4 packing"
        reshaped = uint4_tensor.reshape(E, K, N // 8, 8)
    else:
        K, N = uint4_tensor.shape
        assert N % 8 == 0, f"N={N} must be multiple of 8 for int4 packing"
        reshaped = uint4_tensor.reshape(K, N // 8, 8)
    shift_mask = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28],
                              dtype=torch.int32, device=int8_tensor.device)
    return torch.sum(reshaped.to(torch.int32) << shift_mask, dim=-1).to(torch.int32)

def nd_to_i4zn(weight_int4):
    """[K, N] int64 -> [K, N // 8] int32 in I4ZN layout (K % 64 == 0, N % 16 == 0).

    I4ZN layout: [KF, NG, bc(16), fi(2), row(32)], KF = K/64, NG = N/16.
    Byte packing: two consecutive row values (row[2i] low, row[2i+1] high).
    """
    K, N = weight_int4.shape
    assert K % 64 == 0, f"I4ZN layout requires K % 64 == 0, got K={K}"
    assert N % 16 == 0, f"I4ZN layout requires N % 16 == 0, got N={N}"

    w_bytes = (weight_int4.contiguous() & 0xF).to(torch.uint8)
    w_bytes = w_bytes.reshape(K, N // 2, 2)
    int8_nd = torch.stack([w_bytes[..., 0], w_bytes[..., 1]], dim=-1).reshape(K, N)

    KF, NG = K // 64, N // 16
    i4zn = int8_nd.reshape(KF, 2, 32, NG, 16).permute(0, 3, 4, 1, 2).contiguous()
    i4zn = i4zn.reshape(*i4zn.shape[:-1], i4zn.shape[-1] // 2, 2)
    packed = ((i4zn[..., 1] & 0xF) << 4) | (i4zn[..., 0] & 0xF)
    return packed.reshape(-1).view(torch.int32).reshape(K, N // 8)


def replace_module_by_names(model, modules_to_replace):
    def helper(child: torch.nn.Module):
        for n, c in child.named_children():
            is_replaced = False
            for full_name, m in model.named_modules():
                if full_name not in modules_to_replace:
                    continue
                if c is m:
                    child.add_module(n, modules_to_replace.pop(full_name))
                    is_replaced = True
                    break
            if not is_replaced:
                helper(c)
    helper(model)
    return model


def replace_linear_to_QLinear(model, quant_state_dict, start_layer_idx=0, quant_bits=8, qlinear_cls=None):
    """Replace nn.Linear with QLinear for quantized layers.
    Skips: mlp.experts (3D nn.Parameter), mlp.gate (2D nn.Parameter router),
    mlp.shared_expert_gate (Linear(hidden,1), N=1 too small for ZN fractal),
    linear_attn (CPU fallback, no NPU quant needed).

    Args:
        start_layer_idx: offset for local→global layer index mapping.
    """
    import re
    print('replace Linear to QLinear........')
    replace_modules = dict()
    modules_list = list(model.named_modules())
    idx = 0
    for (name, m) in tqdm(model.named_modules(), total=len(modules_list)):
        if isinstance(m, nn.Linear):
            if 'mlp.experts' in name:
                continue
            if 'shared_expert_gate' in name:
                continue
            global_name = name
            m_layer = re.search('((?:model\\.)?layers\\.)(\\d+)(\\..*)', name)
            if m_layer:
                local_idx = int(m_layer.group(2))
                global_idx = local_idx + start_layer_idx
                global_name = f'layers.{global_idx}{m_layer.group(3)}'
            quant_weight_name = f'model.{global_name}_quant_weight'
            quant_scale_name = f'model.{global_name}_quant_scale'
            if 'lm_head' in name:
                quant_weight_name = 'lm_head_quant_weight'
                quant_scale_name = 'lm_head_quant_scale'
            if quant_weight_name not in quant_state_dict:
                print(f'ERROR:{quant_weight_name} not in quant_state_dict')
                continue
            weight = quant_state_dict.pop(quant_weight_name).t()
            if quant_bits == 4:
                weight = nd_to_i4zn(weight)
                scale = quant_state_dict.pop(quant_scale_name).to(torch.float32).squeeze(2).t()
            else:
                weight = nd_to_blocked_zn_int8(weight)
                scale = quant_state_dict.pop(quant_scale_name).to(torch.float32)
            if scale.dim() == 0:
                scale = scale.unsqueeze(0)
            q_layer = (QLinear if qlinear_cls is None else qlinear_cls)(W_q=weight, scale=scale.contiguous(), idx=idx)
            idx += 1
            replace_modules[name] = q_layer
    if replace_modules:
        model = replace_module_by_names(model, replace_modules)


def replace_linear_to_PseudoQuantLinear(model, quant_state_dict, start_layer_idx=0):
    """Replace nn.Linear with PseudoQuantLinear for precision comparison.

    Uses RAW quant weights directly (no .t(), no ZN conversion):
      - quant_weight: [N, K] int8 (group-quantized, group_size=256 along K)
      - quant_scale:  [N, K//256, 1] float16 (per-group scale)

    Args:
        start_layer_idx: offset for local→global layer index mapping.
    """
    import re
    print("replace Linear to PseudoQuantLinear........")
    replace_modules = dict()
    modules_list = list(model.named_modules())

    idx = 0
    for name, m in tqdm(model.named_modules(), total=len(modules_list)):
        if isinstance(m, nn.Linear):
            # Skip expert-related modules handled by combined_experts_weight_quant
            if 'mlp.experts' in name:
                continue

            # Map local layer index to global for quant key lookup
            global_name = name
            m_layer = re.search(r'((?:model\.)?layers\.)(\d+)(\..*)', name)
            if m_layer:
                local_idx = int(m_layer.group(2))
                global_idx = local_idx + start_layer_idx
                global_name = f"layers.{global_idx}{m_layer.group(3)}"

            quant_weight_name = f"model.{global_name}_quant_weight"
            quant_scale_name = f"model.{global_name}_quant_scale"
            if "lm_head" in name:
                quant_weight_name = "lm_head_quant_weight"
                quant_scale_name = "lm_head_quant_scale"
            if quant_weight_name not in quant_state_dict:
                print(f"ERROR:{quant_weight_name} not in quant_state_dict")
                continue
            weight = quant_state_dict.pop(quant_weight_name)  # [N, K] int8, raw
            scale = quant_state_dict.pop(quant_scale_name)    # [N, K//256, 1] float16

            q_layer = PseudoQuantLinear(quant_weight=weight, quant_scale=scale, idx=idx)
            idx += 1
            replace_modules[name] = q_layer
    if replace_modules:
        model = replace_module_by_names(model, replace_modules)


def combined_experts_weight_quant_3d(item, num_experts, state_dict, start_layer_idx=0):
    """Handle MoE expert weight loading for qwen3_5_moe.

    qwen3_5_moe HF stores experts as:
      mlp.experts.gate_up_proj  [E, 2*inter, hidden]  3D nn.Parameter
      mlp.experts.down_proj      [E, hidden, inter]    3D nn.Parameter

    quant.py saves:
      mlp.experts.gate_up_proj_quant_weight  [E, 2*inter, hidden]  int8
      mlp.experts.gate_up_proj_quant_scale   [E, 2*inter, hidden//256]  float
      mlp.experts.down_proj_quant_weight     [E, hidden, inter]    int8
      mlp.experts.down_proj_quant_scale      [E, hidden, inter//256]     float

    NPU model expects:
      w13_weight  [E, hidden, 2*inter//8]  int32 (packed int4, I4ZN fractal)
      w2_weight   [E, inter, hidden//8]    int32 (packed int4, I4ZN fractal)
      w13_scale   [E, hidden//256, 2*inter]  int64
      w2_scale    [E, inter//256, hidden]     int64
      w13_bias    [E, 2*inter]              float
      w2_bias     [E, hidden]               float

    Args:
        start_layer_idx: offset to map local layer index → global layer index
            e.g. NPU model layers.0 maps to HF layers.{start_layer_idx}
    """
    torch.npu.empty_cache()
    name, param = item
    if name in state_dict:
        return

    # Map local layer index to global for quant key lookup
    # NPU param name: 'model.layers.{j}.mlp.experts.w13_weight' (j=0..local_num_layers-1)
    # or 'layers.{j}.mlp.experts.w13_weight'
    # Quant key: 'model.layers.{j+start_layer_idx}.mlp.experts.gate_up_proj_quant_weight'
    def _resolve_base_path(local_name):
        """Resolve NPU local layer name to HF global base path for quant key lookup."""
        import re
        # Match either 'layers.{N}...' or 'model.layers.{N}...'
        m = re.search(r'((?:model\.)?layers\.)(\d+)(\..*)', local_name)
        if m:
            prefix = m.group(1)
            local_idx = int(m.group(2))
            global_idx = local_idx + start_layer_idx
            rest = m.group(3)
            return f"layers.{global_idx}{rest}"
        return local_name

    if "mlp.experts.w13_weight" in name:
        # breakpoint()
        base_path = name[:name.find(".w13_weight")]
        global_base = _resolve_base_path(base_path)
        gate_up_weight_key = f"model.{global_base}.gate_up_proj_quant_weight"
        gate_up_scale_key = f"model.{global_base}.gate_up_proj_quant_scale"

        if gate_up_weight_key in state_dict:
            gate_up_weight = state_dict[gate_up_weight_key]  # [E, 2*inter, hidden]
            # Transpose to [E, hidden, 2*inter]
            gate_up_weight = gate_up_weight.transpose(1, 2).contiguous()

            if param.data.dtype == torch.int8:
                # PseudoQuantMoEGMMMethod: store raw int8 (no I4ZN packing)
                if gate_up_weight.shape == param.data.shape:
                    param.data.copy_(gate_up_weight.to(torch.int8))
                    print(f"Loaded w13_weight (int8) to {name}")
                else:
                    print(f"w13_weight shape mismatch: {name} expected {param.shape} got {gate_up_weight.shape}")
            else:
                # CompressedTensorW4A8Int8MoEGMMMethod: pack int4 + I4ZN fractal
                packed = pack_int4_to_int32_simple(gate_up_weight)  # [E, hidden, 2*inter//8]
                packed = nd_to_packed_i4zn(packed)
                if packed.shape == param.data.shape:
                    param.data = param.data.to(torch.int32)
                    param.data.copy_(packed)
                    print(f"Loaded w13_weight to {name}")
                else:
                    print(f"w13_weight shape mismatch: {name} expected {param.shape} got {packed.shape}")
        else:
            print(f"Missing {gate_up_weight_key} for {name}")

    elif "mlp.experts.w2_weight" in name:
        base_path = name[:name.find(".w2_weight")]
        global_base = _resolve_base_path(base_path)
        down_weight_key = f"model.{global_base}.down_proj_quant_weight"

        if down_weight_key in state_dict:
            down_weight = state_dict[down_weight_key]  # [E, hidden, inter]
            # NPU expects [E, inter, hidden] → transpose
            down_weight = down_weight.transpose(1, 2).contiguous()  # [E, inter, hidden]

            if param.data.dtype == torch.int8:
                # PseudoQuantMoEGMMMethod: store raw int8 (no I4ZN packing)
                if down_weight.shape == param.data.shape:
                    param.data.copy_(down_weight.to(torch.int8))
                    print(f"Loaded w2_weight (int8) to {name}")
                else:
                    print(f"w2_weight shape mismatch: {name} expected {param.shape} got {down_weight.shape}")
            else:
                # CompressedTensorW4A8Int8MoEGMMMethod: pack int4 + I4ZN fractal
                packed = pack_int4_to_int32_simple(down_weight)  # [E, inter, hidden//8]
                packed = nd_to_packed_i4zn(packed)
                if packed.shape == param.data.shape:
                    param.data = param.data.to(torch.int32)
                    param.data.copy_(packed)
                    print(f"Loaded w2_weight to {name}")
                else:
                    print(f"w2_weight shape mismatch: {name} expected {param.shape} got {packed.shape}")
        else:
            print(f"Missing {down_weight_key} for {name}")

    elif "mlp.experts.w13_scale" in name:
        base_path = name[:name.find(".w13_scale")]
        global_base = _resolve_base_path(base_path)
        gate_up_scale_key = f"model.{global_base}.gate_up_proj_quant_scale"

        if gate_up_scale_key in state_dict:
            scale = state_dict[gate_up_scale_key]  # [E, 2*inter, hidden//256]
            # NPU expects [E, hidden//256, 2*inter] → transpose(0,2,1)
            scale = scale.transpose(1, 2).contiguous()  # [E, hidden//256, 2*inter]

            if param.data.dtype == torch.float32:
                # PseudoQuantMoEGMMMethod: store float scale directly (no NPU trans)
                if scale.shape == param.data.shape:
                    param.data.copy_(scale.to(torch.float32))
                    print(f"Loaded w13_scale (float) to {name}")
                else:
                    print(f"w13_scale shape mismatch: {name} expected {param.shape} got {scale.shape}")
            else:
                # CompressedTensorW4A8Int8MoEGMMMethod: NPU trans quant param
                scale_shape = scale.size()
                scale_int64 = trans_quant_param_cpu(
                    scale.reshape(-1).to(torch.float32), None, 1
                ).reshape(scale_shape).cpu()

                if scale_int64.shape == param.data.shape:
                    param.data = param.data.to(torch.int64)
                    param.data.copy_(scale_int64)
                    print(f"Loaded w13_scale to {name}")
                else:
                    print(f"w13_scale shape mismatch: {name} expected {param.shape} got {scale_int64.shape}")
        else:
            print(f"Missing {gate_up_scale_key} for {name}")

    elif "mlp.experts.w2_scale" in name:
        base_path = name[:name.find(".w2_scale")]
        global_base = _resolve_base_path(base_path)
        down_scale_key = f"model.{global_base}.down_proj_quant_scale"

        if down_scale_key in state_dict:
            scale = state_dict[down_scale_key]  # [E, hidden, inter//256]
            # NPU expects [E, inter//256, hidden] → transpose(0,2,1)
            scale = scale.transpose(1, 2).contiguous()  # [E, inter//256, hidden]

            if param.data.dtype == torch.float32:
                # PseudoQuantMoEGMMMethod: store float scale directly (no NPU trans)
                if scale.shape == param.data.shape:
                    param.data.copy_(scale.to(torch.float32))
                    print(f"Loaded w2_scale (float) to {name}")
                else:
                    print(f"w2_scale shape mismatch: {name} expected {param.shape} got {scale.shape}")
            else:
                # CompressedTensorW4A8Int8MoEGMMMethod: NPU trans quant param
                scale_shape = scale.size()
                scale_int64 = trans_quant_param_cpu(
                    scale.reshape(-1).to(torch.float32), None, 1
                ).reshape(scale_shape).cpu()

                if scale_int64.shape == param.data.shape:
                    param.data = param.data.to(torch.int64)
                    param.data.copy_(scale_int64)
                    print(f"Loaded w2_scale to {name}")
                else:
                    print(f"w2_scale shape mismatch: {name} expected {param.shape} got {scale_int64.shape}")
        else:
            print(f"Missing {down_scale_key} for {name}")

    elif "mlp.experts.w13_bias" in name:
        base_path = name[:name.find(".w13_bias")]
        global_base = _resolve_base_path(base_path)
        gate_up_weight_key = f"model.{global_base}.gate_up_proj_quant_weight"
        gate_up_scale_key = f"model.{global_base}.gate_up_proj_quant_scale"

        if gate_up_weight_key in state_dict and gate_up_scale_key in state_dict:
            w13_bias = torch.zeros(param.data.shape, dtype=torch.float32)
            param.data = param.data.to(torch.float32)
            param.data.copy_(w13_bias)
            print(f"Loaded w13_bias (zeros) to {name}")

    elif "mlp.experts.w2_bias" in name:
        base_path = name[:name.find(".w2_bias")]
        global_base = _resolve_base_path(base_path)
        down_weight_key = f"model.{global_base}.down_proj_quant_weight"
        down_scale_key = f"model.{global_base}.down_proj_quant_scale"

        if down_weight_key in state_dict and down_scale_key in state_dict:
            w2_bias = torch.zeros(param.data.shape, dtype=torch.float32)
            param.data = param.data.to(torch.float32)
            param.data.copy_(w2_bias)
            print(f"Loaded w2_bias (zeros) to {name}")


def combined_experts_weight_3d(item, num_experts, state_dict):
    """Load unquantized 3D expert weights from HF state_dict.

    HF: gate_up_proj [E, 2*inter, hidden] → NPU w13_weight [E, hidden, 2*inter]
    HF: down_proj    [E, hidden, inter]   → NPU w2_weight  [E, inter, hidden]
    """
    name, param = item
    if name in state_dict:
        return

    if "mlp.experts.w13_weight" in name:
        base_path = name[:name.find(".w13_weight")]
        gate_up_key = f"{base_path}.gate_up_proj"

        if gate_up_key in state_dict:
            weight = state_dict[gate_up_key]  # [E, 2*inter, hidden]
            # Transpose to [E, hidden, 2*inter]
            weight = weight.transpose(1, 2).contiguous()
            if weight.shape == param.data.shape:
                param.data.copy_(weight)
                print(f"Loaded w13_weight to {name}")
            else:
                print(f"w13_weight shape mismatch: {name} expected {param.shape} got {weight.shape}")

    elif "mlp.experts.w2_weight" in name:
        base_path = name[:name.find(".w2_weight")]
        down_key = f"{base_path}.down_proj"

        if down_key in state_dict:
            weight = state_dict[down_key]  # [E, hidden, inter]
            # Transpose to [E, inter, hidden]
            weight = weight.transpose(1, 2).contiguous()
            if weight.shape == param.data.shape:
                param.data.copy_(weight)
                print(f"Loaded w2_weight to {name}")
            else:
                print(f"w2_weight shape mismatch: {name} expected {param.shape} got {weight.shape}")


def load_router_weight(model, state_dict):
    """Load router weight from HF 2D nn.Parameter to NPU nn.Linear.weight.

    HF: mlp.gate.weight [num_experts, hidden]
    NPU: mlp.gate.weight [num_experts, hidden] (same shape, just nn.Linear)
    """
    for name, param in model.named_parameters():
        if 'mlp.gate.weight' in name and 'shared_expert_gate' not in name:
            hf_key = name
            if hf_key in state_dict:
                param.data.copy_(state_dict[hf_key])
                print(f"Loaded router weight to {name}")


def load_rmsnorm_weight(model, state_dict):
    """Load RMSNorm weights directly from HF state_dict.

    Qwen3_5MoeRMSNorm (zero-centered) applies 1.0+weight in forward.
    Qwen3_5MoeRMSNormGated uses weight directly (not zero-centered).
    """
    for name, param in model.named_parameters():
        if 'layernorm.weight' in name or name.endswith('norm.weight'):
            hf_key = name
            if hf_key in state_dict:
                param.data.copy_(state_dict[hf_key].to(param.dtype))
                print(f"Loaded RMSNorm weight to {name}")


def quant_model(model, quant_weight_path, num_experts, variant='nz'):
    """Load quantized weights into NPU model."""
    from models.modeling_qwen3_5_moe_hiai_cpro import QLinear as QLinearCpro
    safetensors_files = glob.glob(f"{quant_weight_path}/data*.safetensors")

    quant_state_dict = {}
    print("load quant weight........")
    for file in tqdm(safetensors_files, total=len(safetensors_files)):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                quant_state_dict[key] = f.get_tensor(key)

    # Replace nn.Linear → QLinear (non-expert int8 layers)
    replace_linear_to_QLinear(model, quant_state_dict)

    # Load expert int4 weights (w13/w2 packed)
    modules_list = list(model.named_parameters())
    with ThreadPoolExecutor(max_workers=48) as executor:
        list(tqdm(
            executor.map(
                lambda x: combined_experts_weight_quant_3d(x, num_experts, quant_state_dict),
                modules_list,
            ),
            total=len(modules_list),
        ))

    return model


def combined_moe_weight(model, weight_path, num_experts):
    """Load unquantized MoE expert weights from HF checkpoint."""
    safetensors_files = glob.glob(f"{weight_path}/model*.safetensors")

    state_dict = {}
    print("load moe weight........")
    for file in tqdm(safetensors_files, total=len(safetensors_files)):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if "experts" in key:
                    state_dict[key] = f.get_tensor(key)

    modules_list = list(model.named_parameters())
    with ThreadPoolExecutor(max_workers=48) as executor:
        list(tqdm(
            executor.map(
                lambda x: combined_experts_weight_3d(x, num_experts, state_dict),
                modules_list,
            ),
            total=len(modules_list),
        ))
    return model


def quant_model_inplace(model, quant_weight_path, num_experts, start_layer_idx=0, device='cpu',
                        pseudo_quant=False, quant_bits=8):
    """Load quant weights into model (same logic as utils.quant_model but
    avoids circular import and handles device properly).
    start_layer_idx: offset for mapping local layer index to global quant key.
    pseudo_quant: if True, use PseudoQuantLinear (float dequant + matmul) instead of QLinear.
    quant_bits: 4 or 8, quantization bit width (only used when pseudo_quant=False)."""
    safetensors_files = sorted(glob.glob(f'{quant_weight_path}/data*.safetensors'))
    quant_state_dict = {}
    print('Loading quant weights...')
    for file in tqdm(safetensors_files, total=len(safetensors_files)):
        with safe_open(file, framework='pt', device='cpu') as f:
            for key in f.keys():
                quant_state_dict[key] = f.get_tensor(key)

    if pseudo_quant:
        replace_linear_to_PseudoQuantLinear(model, quant_state_dict, start_layer_idx=start_layer_idx)
    else:
        replace_linear_to_QLinear(model, quant_state_dict, start_layer_idx=start_layer_idx, quant_bits=quant_bits)

    # Load expert quant weights (packed int4 + scales) for both modes.
    # PseudoQuantMoEGMMMethod stores float scales; CompressedTensor stores int64 NPU trans scales.
    modules_list = list(model.named_parameters())
    with ThreadPoolExecutor(max_workers=48) as executor:
        list(tqdm(
            executor.map(
                lambda x: combined_experts_weight_quant_3d(
                    x, num_experts, quant_state_dict, start_layer_idx=start_layer_idx,
                ),
                modules_list,
            ),
            total=len(modules_list),
        ))
