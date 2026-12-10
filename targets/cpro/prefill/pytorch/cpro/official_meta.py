import math
from pathlib import Path
import runpy, torch, torch_npu
from enum import Enum
import ast
errsource=(Path(__file__).parent/'wheel-vendor-host/torch_npu/utils/_error_code.py').read_text()
errcls=next(n for n in ast.parse(errsource).body if isinstance(n,ast.ClassDef) and n.name=='ErrCode')
exec(compile(ast.Module(body=[errcls],type_ignores=[]),'<vendor ErrCode>','exec'))
def ops_error(code):
    return ' (' + code.msg + ')'
TORCH_DTYPE_MAP = {torch.float16: 5, torch.bfloat16: 15, torch.float32: 6, torch.float8_e5m2: 23, torch.float8_e4m3fn: 24, torch.bits8: 21, torch.int8: 1, torch.int32: 3}
TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP = {0: torch.uint8, 1: torch.int8, 2: torch.int16, 3: torch.int32, 4: torch.int64, 5: torch.float16, 6: torch.float32, 7: torch.float64, 8: torch.complex32, 9: torch.complex64, 10: torch.complex128, 11: torch.bool, 12: torch.qint8, 13: torch.quint8, 14: torch.qint32, 15: torch.bfloat16, 16: torch.quint4x2, 21: torch.bits8, 23: torch.float8_e5m2, 24: torch.float8_e4m3fn, 285: torch.uint8, 290: torch.uint8, 291: torch.float8_e5m2, 292: torch.float8_e4m3fn, 296: torch.uint8, 297: torch.uint8}
TORCH_NPU_DTYPE_TO_STRING_MAP = {285: 'torch_npu.int4', 290: 'torch_npu.hifloat8', 293: 'torch_npu.float8_e8m0fnu', 296: 'torch_npu.float4_e2m1fn_x2', 297: 'torch_npu.float4_e1m2fn_x2'}

def npu_dtype_to_str(dtype):
    torch_dtype = TORCH_NPU_DTYPE_TO_STRING_MAP.get(dtype)
    if torch_dtype is not None:
        return torch_dtype
    torch_dtype = TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP.get(dtype)
    if torch_dtype is None:
        return str(dtype)
    return str(torch_dtype)

def npu_moe_init_routing_v2_meta(x, expert_idx, *, scale=None, offset=None, active_num=-1, expert_capacity=-1, expert_num=-1, drop_pad_mode=0, expert_tokens_num_type=0, expert_tokens_num_flag=False, quant_mode=-1, active_expert_range=[], row_idx_type=0, x_dtype=None):
    x_dim = x.dim()
    torch._check(x_dim == 2, lambda : 'the x shape support only 2d' + ops_error(ErrCode.VALUE))
    expert_idx_dim = expert_idx.dim()
    torch._check(expert_idx_dim == 2, lambda : 'the expert_idx shape support only 2d' + ops_error(ErrCode.VALUE))
    torch._check(x.size(0) == expert_idx.size(0), lambda : 'the first dim of expert_idx and x should be the same' + ops_error(ErrCode.VALUE))
    if active_expert_range:
        torch._check(active_expert_range is not None and isinstance(active_expert_range, list) and (len(active_expert_range) == 2), lambda : 'active_expert_range is None or invalid. must be int[2]')
        torch._check(active_expert_range[1] > active_expert_range[0], lambda : 'active_expert_range is invalid. must be increasing')
        torch._check(active_expert_range[0] >= 0 and active_expert_range[1] <= 10240, lambda : 'active_expert_range must be within [0, 10240]')
        expert_range_length = active_expert_range[1] - active_expert_range[0]
    else:
        expert_range_length = expert_num
    torch._check(drop_pad_mode is not None and isinstance(drop_pad_mode, int) and (drop_pad_mode in [0, 1]), lambda : 'drop_pad_mode is None or invalid. must be in [0, 1]')
    torch._check(expert_tokens_num_type is not None and isinstance(expert_tokens_num_type, int) and (expert_tokens_num_type in [0, 1, 2]), lambda : 'expert_tokens_num_type is None or invalid. must be in [0, 1, 2]')
    torch._check(expert_tokens_num_flag is not None and isinstance(expert_tokens_num_flag, bool) and (expert_tokens_num_flag in [True, False]), lambda : 'expert_tokens_num_flag is None or invalid. must be in [True, False]')
    torch._check(quant_mode is not None and isinstance(quant_mode, int) and (quant_mode in [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 14, 15]), lambda : 'quant_mode is None or invalid. must be in [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 14, 15]')
    torch._check(row_idx_type is not None and isinstance(row_idx_type, int) and (row_idx_type in [0, 1]), lambda : 'row_idx_type is None or invalid. must be in [0, 1]')
    ALIGN_BASE = 64
    THREE_DIM_NUM = 3
    MXFPX_SCALE_THIRD_DIM_SIZE = 2
    INT4_IN_UINT8 = 2
    FP8_QUANT_BLOCK_SIZE = 128
    is_float4_case = hasattr(torch, 'float4_e2m1fn_x2') and x.dtype == torch.float4_e2m1fn_x2 or x_dtype == torch_npu.float4_e2m1fn_x2
    is_legacy_dynamic_int4_output = quant_mode == 1 and x_dtype == torch_npu.int4
    is_dynamic_int4_output = quant_mode == 13
    torch._check(not is_legacy_dynamic_int4_output, lambda : 'INT4 dynamic quantization uses quant_mode=13. quant_mode=1 only supports INT8 dynamic quantization' + ops_error(ErrCode.VALUE))
    if is_dynamic_int4_output:
        torch._check(drop_pad_mode == 0, lambda : 'INT4 dynamic quantization only supports drop_pad_mode=0' + ops_error(ErrCode.VALUE))
        torch._check(x.dtype in [torch.float32, torch.bfloat16], lambda : 'INT4 dynamic quantization only supports float32 or bfloat16 x' + ops_error(ErrCode.TYPE))
        torch._check(offset is None, lambda : 'INT4 dynamic quantization does not support offset' + ops_error(ErrCode.VALUE))
        torch._check(x.size(1) % INT4_IN_UINT8 == 0, lambda : 'INT4 dynamic quantization requires x.size(1) to be even' + ops_error(ErrCode.VALUE))
        torch._check(x_dtype is None or x_dtype == torch_npu.int4, lambda : 'x_dtype must be torch_npu.int4 or None when quant_mode=13' + ops_error(ErrCode.VALUE))
    if scale is not None:
        scale_dim = scale.dim()
        if quant_mode == -1:
            print(x_dtype)
            if x.dtype == torch.float8_e5m2 or x.dtype == torch.float8_e4m3fn or is_float4_case:
                torch._check(scale_dim == THREE_DIM_NUM, lambda : 'the scale shape support only 3D (bs,) in no quant mode and x type is float8_e5m2, float8_e4m3fn or float4_e2m1' + ops_error(ErrCode.VALUE))
                torch._check(x.size(0) == scale.size(0), lambda : 'the first dim of scale and the first dim of x should be the same' + ops_error(ErrCode.VALUE))
                if is_float4_case:
                    torch._check((x.size(1) * 2 + ALIGN_BASE - 1) // ALIGN_BASE == scale.size(1), lambda : 'the scale and x must have compatible second dimensions (x aligned to 64)' + ops_error(ErrCode.VALUE))
                else:
                    torch._check((x.size(1) + ALIGN_BASE - 1) // ALIGN_BASE == scale.size(1), lambda : 'the scale and x must have compatible second dimensions (x aligned to 64)' + ops_error(ErrCode.VALUE))
                torch._check(MXFPX_SCALE_THIRD_DIM_SIZE == scale.size(2), lambda : 'the third dim of scale should be 2' + ops_error(ErrCode.VALUE))
            else:
                torch._check(scale_dim == 1, lambda : 'the scale shape support only 1D (bs,) in no quant mode' + ops_error(ErrCode.VALUE))
                torch._check(x.size(0) == scale.size(0), lambda : 'the first dim of scale and the first dim of x should be the same' + ops_error(ErrCode.VALUE))
        elif quant_mode == 0:
            torch._check(scale_dim == 1, lambda : 'the scale shape support only 1D in static quant mode' + ops_error(ErrCode.VALUE))
            torch._check(scale.size(0) == 1, lambda : 'the shape of scale should be 1' + ops_error(ErrCode.VALUE))
            if offset is not None:
                offset_dim = offset.dim()
                torch._check(offset_dim == 1, lambda : 'the offset shape support only 1D' + ops_error(ErrCode.VALUE))
                torch._check(scale.size(0) == offset.size(0), lambda : 'the 1st dim of offset and the 1st dim of scale should be the same' + ops_error(ErrCode.VALUE))
        elif quant_mode == 1:
            torch._check(scale_dim == 2, lambda : 'the scale shape support only 2D in dynamic quant mode' + ops_error(ErrCode.VALUE))
            torch._check(scale.size(0) in [expert_range_length, 1], lambda : 'the first dim of scale must be in [expert_range_length, 1]' + ops_error(ErrCode.VALUE))
            torch._check(x.size(1) == scale.size(1), lambda : 'the 2nd dim of scale should be the same with the 2nd dim of x' + ops_error(ErrCode.VALUE))
        elif quant_mode == 13:
            torch._check(scale_dim == 2, lambda : 'the scale shape support only 2D in INT4 dynamic quant mode' + ops_error(ErrCode.VALUE))
            torch._check(scale.size(0) == 1, lambda : 'the first dim of scale must be 1 in INT4 dynamic quant mode' + ops_error(ErrCode.VALUE))
            torch._check(scale.dtype == torch.float32, lambda : 'the scale dtype must be float32 in INT4 dynamic quant mode' + ops_error(ErrCode.TYPE))
            torch._check(x.size(1) == scale.size(1), lambda : 'the 2nd dim of scale should be the same with the 2nd dim of x' + ops_error(ErrCode.VALUE))
        if quant_mode == 7:
            torch._check(scale_dim == 1, lambda : 'the scale shape support only 1D (bs,) in no quant mode' + ops_error(ErrCode.VALUE))
    bs = x.size(0)
    h = x.size(1)
    if is_float4_case:
        h = x.size(1) * 2
    k = expert_idx.size(1)
    expanded_x_dtype = x.dtype
    expanded_scale_dtype = torch.float32
    if x_dtype == torch_npu.hifloat8:
        expanded_x_dtype = torch.uint8
    if is_dynamic_int4_output:
        expanded_x_dtype = torch.uint8
    elif quant_mode in [0, 1]:
        expanded_x_dtype = torch.int8
    elif quant_mode in [2, 16]:
        expanded_x_dtype = torch.float8_e5m2
        expanded_scale_dtype = torch.float8_e8m0fnu
    elif quant_mode in [3, 17]:
        expanded_x_dtype = torch.float8_e4m3fn
        expanded_scale_dtype = torch.float8_e8m0fnu
    elif quant_mode in [6, 7, 8]:
        expanded_x_dtype = torch.uint8
    elif quant_mode == -1 and (x.dtype == torch.float8_e5m2 or x.dtype == torch.float8_e4m3fn or is_float4_case):
        expanded_scale_dtype = torch.float8_e8m0fnu
    elif quant_mode == 9:
        expanded_x_dtype = torch.uint8
        expanded_scale_dtype = torch.float8_e8m0fnu
    elif quant_mode in [4, 11, 14]:
        expanded_x_dtype = torch.float8_e5m2
    elif quant_mode in [5, 12, 15]:
        expanded_x_dtype = torch.float8_e4m3fn
    if drop_pad_mode == 1:
        expanded_x_dim_list = [expert_num, expert_capacity, h]
        expanded_scale_dim_list = [expert_num * expert_capacity]
    else:
        num_expanded_rows = bs * k if active_num <= 0 else min(active_num, bs * k)
        expanded_x_dim_list = [num_expanded_rows, x.size(1)]
        if quant_mode in [2, 3, 16, 17]:
            MXQUANT_BLOCK_SIZE = 32
            PAD_TO_EVEN_FACTOR = 2
            scale_cols = (h + MXQUANT_BLOCK_SIZE - 1) // MXQUANT_BLOCK_SIZE
            scale_cols = (scale_cols + PAD_TO_EVEN_FACTOR - 1) // PAD_TO_EVEN_FACTOR * PAD_TO_EVEN_FACTOR
            expanded_scale_dim_list = [num_expanded_rows, scale_cols]
        elif quant_mode == -1 and (x.dtype == torch.float8_e5m2 or x.dtype == torch.float8_e4m3fn or is_float4_case) and (scale is not None):
            scale_cols = (h + ALIGN_BASE - 1) // ALIGN_BASE
            expanded_scale_dim_list = [num_expanded_rows, scale_cols, 2]
        elif is_dynamic_int4_output:
            expanded_x_dim_list = [num_expanded_rows, x.size(1) // INT4_IN_UINT8]
            expanded_scale_dim_list = [num_expanded_rows]
        elif quant_mode in [-1, 1, 8]:
            expanded_scale_dim_list = [num_expanded_rows]
        elif quant_mode == 9:
            expanded_x_dim_list = [num_expanded_rows, x.size(1) // 2]
            scale_cols = math.ceil(h / ALIGN_BASE)
            expanded_scale_dim_list = [num_expanded_rows, scale_cols, 2]
        elif quant_mode in [11, 12]:
            PAD_TO_EVEN_FACTOR = 2
            block_size = FP8_QUANT_BLOCK_SIZE * PAD_TO_EVEN_FACTOR
            scale_cols = math.ceil(h / block_size)
            expanded_scale_dim_list = [num_expanded_rows, scale_cols, PAD_TO_EVEN_FACTOR]
        elif quant_mode in [4, 5, 14, 15]:
            expanded_scale_dim_list = [num_expanded_rows, math.ceil(h / FP8_QUANT_BLOCK_SIZE)]
    if quant_mode in [0, 6, 7]:
        expanded_scale_dim_list = []
    expanded_row_idx_dim_list = [bs * k]
    if not expert_tokens_num_flag:
        expert_token_cumsum_or_count_dim_list = []
    elif expert_tokens_num_type in range(0, 2):
        expert_token_cumsum_or_count_dim_list = [expert_range_length]
    elif expert_tokens_num_type == 2:
        expert_token_cumsum_or_count_dim_list = [expert_num, 2]
    return (x.new_empty(tuple(expanded_x_dim_list), dtype=expanded_x_dtype), x.new_empty(tuple(expanded_row_idx_dim_list), dtype=torch.int32), x.new_empty(tuple(expert_token_cumsum_or_count_dim_list), dtype=torch.int64), x.new_empty(tuple(expanded_scale_dim_list), dtype=expanded_scale_dtype))

def npu_moe_gating_top_k_softmax_meta(x, finished=None, k=1):
    x_dim = x.dim()
    torch._check(x_dim == 2 or x_dim == 3, lambda : 'the x shape support only 2d and 3d)' + ops_error(ErrCode.VALUE))
    if x_dim == 3:
        y_dim_list = [x.size(0), x.size(1), k]
        expert_idx_dim_list = [x.size(0), x.size(1), k]
        row_idx_dim_list = [x.size(0), x.size(1), k]
    else:
        y_dim_list = [x.size(0), k]
        expert_idx_dim_list = [x.size(0), k]
        row_idx_dim_list = [x.size(0), k]
    return (x.new_empty(tuple(y_dim_list), dtype=x.dtype), x.new_empty(tuple(expert_idx_dim_list), dtype=torch.int32), x.new_empty(tuple(row_idx_dim_list), dtype=torch.int32))

def gmm_get_dtype(output_dtype):
    if not output_dtype:
        return output_dtype
    elif output_dtype not in [TORCH_DTYPE_MAP[torch.float16], TORCH_DTYPE_MAP[torch.bfloat16], TORCH_DTYPE_MAP[torch.float32], TORCH_DTYPE_MAP[torch.int32]]:
        raise RuntimeError('The output dtype ', str(output_dtype), ' is not supported for now.')
    else:
        return TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP.get(output_dtype)

def is_transpose_weight(weight):
    return weight.stride()[-2] == 1 and weight.stride()[-1] == weight.shape[-2]

def npu_grouped_matmul_meta(x, weight, *, bias=None, scale=None, offset=None, antiquant_scale=None, antiquant_offset=None, per_token_scale=None, group_list=None, activation_input=None, activation_quant_scale=None, activation_quant_offset=None, split_item=0, group_type=None, group_list_type=0, act_type=0, tuning_config=None, output_dtype=None, x_dtype=None, weight_dtype=None, scale_dtype=None, per_token_scale_dtype=None):
    torch._check(group_type == -1 or group_type == 0 or group_type == 2 or (isinstance(group_list, list) and group_type is None), lambda : f'group_type only supports -1, 0 and 2, but got {group_type} {ops_error(ErrCode.VALUE)}')
    if x_dtype is not None:
        torch._check(x_dtype == torch_npu.hifloat8 or x_dtype == torch_npu.float4_e2m1fn_x2 or x_dtype == torch_npu.float4_e1m2fn_x2, lambda : 'x_dtype supports hifloat8, mxfp4 for now, but it is ' + npu_dtype_to_str(x_dtype))
    if weight_dtype is not None:
        torch._check(weight_dtype == torch_npu.hifloat8 or weight_dtype == torch_npu.float4_e2m1fn_x2 or weight_dtype == torch_npu.float4_e1m2fn_x2, lambda : 'weight_dtype only supports hifloat8, mxfp4 for now, but it is ' + npu_dtype_to_str(weight_dtype))
    if scale_dtype is not None:
        torch._check(scale_dtype == torch_npu.float8_e8m0fnu, lambda : 'scale_dtype only supports float8_e8m0fnu for now, but it is ' + npu_dtype_to_str(scale_dtype))
    if per_token_scale_dtype is not None:
        torch._check(per_token_scale_dtype == torch_npu.float8_e8m0fnu, lambda : 'per_token_scale_dtype only supports float8_e8m0fnu for now, but it is ' + npu_dtype_to_str(per_token_scale_dtype))
    y = []
    num_x = len(x)
    torch._check(num_x > 0 and len(weight) > 0, lambda : 'The number of x and weight should be greater than 0, but they are ' + str(num_x) + 'and ' + str(len(weight)) + '.' + ops_error(ErrCode.VALUE))
    singleWeight = len(weight) == 1 and len(weight[0].shape) == 3
    n = weight[0].shape[2] if singleWeight else weight[0].shape[1]
    k = 0
    m = 0
    for i in range(num_x):
        k += x[i].shape[1]
        m += x[i].shape[0]
    output_dtype = gmm_get_dtype(output_dtype)
    INT4_IN_INT32 = 8
    FP4_IN_INT8 = 2
    is_a4w4_mxfp = (x_dtype == torch_npu.float4_e2m1fn_x2 or x_dtype == torch_npu.float4_e1m2fn_x2) and (weight_dtype == torch_npu.float4_e2m1fn_x2 or weight_dtype == torch_npu.float4_e1m2fn_x2)
    is_a8w8 = x[0].dtype == torch.int8 and weight[0].dtype == torch.int8
    is_hifloat8 = x_dtype == torch_npu.hifloat8 and weight_dtype == torch_npu.hifloat8
    is_fp8 = (x[0].dtype == torch.float8_e4m3fn or x[0].dtype == torch.float8_e5m2) and (weight[0].dtype == torch.float8_e4m3fn or weight[0].dtype == torch.float8_e5m2)
    if is_a8w8 or is_a4w4_mxfp or is_fp8 or is_hifloat8:
        torch._check((m <= 0) | (n <= 0) | (k > 0), lambda : 'k must be a positive integer when m and n are positive, but it is ' + str(k) + '.' + ops_error(ErrCode.VALUE))
    if num_x > 0 and output_dtype is None:
        output_dtype = x[0].dtype
    if group_type == 2 and (split_item == 0 or split_item == 1):
        num_weight = weight[0].shape[0] if singleWeight else len(weight)
        for i in range(num_weight):
            weight_i = weight[0] if singleWeight else weight[i]
            ni = n if singleWeight else weight_i.shape[1]
            dim_n = ni * INT4_IN_INT32 if weight_i.dtype == torch.int32 else ni
            y.append(x[0].new_empty((x[0].shape[0], dim_n), dtype=output_dtype))
    elif split_item == 0:
        for i in range(num_x):
            ni = n if singleWeight else weight[i].shape[1]
            dim_n = ni * INT4_IN_INT32 if weight[i].dtype == torch.int32 else ni
            y.append(x[i].new_empty((*x[i].shape[:-1], dim_n), dtype=output_dtype))
    elif split_item == 1:
        num_group_list = group_list.shape[0] if isinstance(group_list, torch.Tensor) else len(group_list)
        pre_offset = group_list[0]
        dim_n = n * INT4_IN_INT32 if weight[0].dtype == torch.int32 else n
        y.append(x[0].new_empty((pre_offset, dim_n), dtype=output_dtype))
        for i in range(1, num_group_list):
            ni = n if singleWeight else weight[i].shape[1]
            cur_offset = group_list[i]
            dim_n = ni * INT4_IN_INT32 if weight[i].dtype == torch.int32 else ni
            y.append(x[0].new_empty((cur_offset - pre_offset, dim_n), dtype=output_dtype))
            pre_offset = cur_offset
    elif split_item == 2 or split_item == 3:
        dim_m = 0
        dim_n = n * INT4_IN_INT32 if (weight[0].dtype == torch.int32 or (weight[0].dtype == torch.float32 and weight[0].dtype != x[0].dtype)) and (not is_transpose_weight(weight[0])) else n
        for i in range(num_x):
            dim_m += x[i].shape[0]
        if is_a4w4_mxfp:
            dim_n = n if x[0].size(x[0].dim() - 1) == weight[0].size(weight[0].dim() - 2) else n * FP4_IN_INT8
        if group_type != 2:
            y.append(x[0].new_empty((dim_m, dim_n), dtype=output_dtype))
        else:
            num_group_list = group_list.shape[0]
            y.append(x[0].new_empty((num_group_list, dim_m, dim_n), dtype=output_dtype))
    return y

def is_transpose_last_two_dims(tensor):
    if tensor.dim() < 2 or tensor.dim() > 6:
        return False
    dim1 = tensor.dim() - 1
    dim2 = tensor.dim() - 2
    if tensor.stride(dim2) == 1 and tensor.stride(dim1) == tensor.size(dim2):
        tmpNxD = tensor.size(dim1) * tensor.size(dim2)
        for batchDim in range(tensor.dim() - 3, -1, -1):
            if tensor.stride(batchDim) != tmpNxD:
                return False
            tmpNxD = tmpNxD * tensor.size(batchDim)
        if tensor.size(dim1) == 1 and tensor.size(dim2) == 1:
            return False
        return True
    return False

def bias_shape_check(*args):
    (x2, bias, batch_val, is_a4w4, is_a8w4_float, transpose_x2, is_mxfp4_valid) = args
    bias_dim_num = bias.dim()
    if is_a4w4:
        torch._check(bias_dim_num == 1, lambda : "bias_dim_num should be 1 when x1's dtype is int32, please check bias dim num " + ops_error(ErrCode.VALUE))
    elif is_a8w4_float:
        torch._check(bias_dim_num == 2, lambda : 'in a8w4 float, bias_dim_num should be 2 , please check bias dim num ' + ops_error(ErrCode.VALUE))
        return
    else:
        torch._check(bias_dim_num == 1 or bias_dim_num == 3, lambda : "bias_dim_num should be 1 or 3 when x1's dtype is int8, please check bias dim num " + ops_error(ErrCode.VALUE))
    x2_dim_num = x2.dim()
    x2_n_dim = x2.size(x2_dim_num - 1) * 8 if is_a4w4 and (not transpose_x2) else x2.size(x2_dim_num - 1)
    if is_mxfp4_valid:
        x2_n_dim = x2.size(x2_dim_num - 1) if transpose_x2 else x2.size(x2_dim_num - 1) * 2
    bias_first_dim = bias.size(0)
    if bias_dim_num == 1:
        torch._check(bias_first_dim == x2_n_dim, lambda : 'bias_first_dim should be equal to x2 n dim, please check bias 1st dim value ' + ops_error(ErrCode.VALUE))
        return
    bias_second_dim = bias.size(1)
    bias_third_dim = bias.size(2)
    torch._check(bias_first_dim == batch_val, lambda : 'infered batch value should be equal to bias batch dim value, please check bias batch dim value' + ops_error(ErrCode.VALUE))
    torch._check(bias_second_dim == 1, lambda : 'bias_second_dim should be 1, please check bias second dim value ' + ops_error(ErrCode.VALUE))
    torch._check(bias_third_dim == x2_n_dim, lambda : 'bias_third_dim should be equal to x2_n_dim, please check bias third dim value ' + ops_error(ErrCode.VALUE))

def quant_matmul_shape_check(*args):
    (x1, x2, scale, offset, pertoken_scale, is_a4w4, transpose_x1, transpose_x2, is_a8w4_int, is_a8w4_float, group_sizes, is_mxfp4_valid, x1_unpack_factor, x2_unpack_factor, is_a8w4) = args
    X_MAX_DIM = 6
    X_MIN_DIM = 2
    GROUP_SIZE_A8W4 = 256
    x1_dim_num = x1.dim()
    x2_dim_num = x2.dim()
    x1_m_dim = x1.size(x1_dim_num - 2)
    x1_k_dim = x1.size(x1_dim_num - 1)
    x2_k_dim = x2.size(x2_dim_num - 2)
    x2_n_raw = x2.size(x2_dim_num - 1)
    should_unpack_weight = is_a4w4 and (not transpose_x2) or is_a8w4_int or (is_a8w4 and (not transpose_x2))
    x2_n_dim = x2_n_raw * x2_unpack_factor if should_unpack_weight else x2_n_raw
    if is_mxfp4_valid:
        x1_m_dim = x1.size(x1_dim_num - 2) if not transpose_x1 else x1.size(x1_dim_num - 2) * x1_unpack_factor
        x1_k_dim = x1.size(x1_dim_num - 1) * x1_unpack_factor if not transpose_x1 else x1.size(x1_dim_num - 1)
        x2_k_dim = x2.size(x2_dim_num - 2) if not transpose_x2 else x2.size(x2_dim_num - 2) * x2_unpack_factor
        x2_n_dim = x2.size(x2_dim_num - 1) * x2_unpack_factor if not transpose_x2 else x2.size(x2_dim_num - 1)
    torch._check(x1_dim_num >= X_MIN_DIM and x1_dim_num <= X_MAX_DIM, lambda : f'x1 dim num should be 2 ~ 6, please check x1 dim num {ops_error(ErrCode.VALUE)}')
    if is_a4w4 and (not transpose_x2):
        torch._check(x1_k_dim * x1_unpack_factor == x2_k_dim, lambda : f'k dim of x2 should be 8 multiple of k dim of x1,                 please check k dim of x1 and x2 {ops_error(ErrCode.VALUE)}')
    elif is_a8w4_float:
        if x2.dtype == torch.float32:
            if pertoken_scale is not None:
                torch._check(x1_k_dim == x2_k_dim * x2_unpack_factor, lambda : 'a8w4 NZ mx quant only support x1 not transpose and x2 transpose and k dim of x1 should be 8 multiple of k dim of x2.' + ops_error(ErrCode.VALUE))
            else:
                torch._check(x1_k_dim == x2_k_dim, lambda : 'a8w4 NZ t-cg quant only support x1 not transpose and x2 not transpose and k dim of x1 and x2 need be same.' + ops_error(ErrCode.VALUE))
        else:
            torch._check(x1_k_dim == x2_k_dim * x2_unpack_factor, lambda : 'a8w4_float ND only support x1 not transpose and x2 transpose and k dim of x1 should be 2 multiple of k dim of x2, please check k dim of x1 and x2' + ops_error(ErrCode.VALUE))
    elif is_a8w4 and transpose_x2:
        torch._check(x1_k_dim == x2_k_dim * x2_unpack_factor, lambda : 'a8w4_float ND only support x1 not transpose and x2 transpose and k dim of x1 should be 2 multiple of k dim of x2, please check k dim of x1 and x2' + ops_error(ErrCode.VALUE))
    else:
        torch._check(x1_k_dim == x2_k_dim, lambda : f'k dim of x1 and x2 need be same, please check k dim of x1 and x2 {ops_error(ErrCode.VALUE)}')
    if is_a4w4:
        torch._check(x2_dim_num == X_MIN_DIM, lambda : f"x2 dim num should be 2 when x1's dtype is int32,                 please check x2 dim num {ops_error(ErrCode.VALUE)}")
    elif is_a8w4:
        torch._check(x2_dim_num == X_MIN_DIM, lambda : f"x2 dim num should be 2 when x1's dtype is int8, x2_dtype is int4,                 please check x2 dim num {ops_error(ErrCode.VALUE)}")
    else:
        torch._check(x2_dim_num >= X_MIN_DIM and x2_dim_num <= X_MAX_DIM, lambda : f"x2 dim num should be 2 ~ 6 when x1's dtype is int8,                 please check x2 dim num {ops_error(ErrCode.VALUE)}")
    if offset is not None:
        offset_dim_num = offset.dim()
        torch._check(offset_dim_num == 1, lambda : f'the offset dim num must be 1, please check offset dim num {ops_error(ErrCode.VALUE)}')
        offset_first_dim = offset.size(0)
        torch._check(offset_first_dim == 1 or offset_first_dim == x2_n_dim, lambda : f'the offset 1st dim value must be 1 or x2 n dim value,                 please check offset 1st dim value {ops_error(ErrCode.VALUE)}')
    if group_sizes is None:
        if pertoken_scale is not None:
            pertoken_scale_dim_num = pertoken_scale.dim()
            if is_a8w4_int:
                torch._check(pertoken_scale_dim_num == 2, lambda : f'the pertoken_scale dim num must be 2, please check scale dim num {ops_error(ErrCode.VALUE)}')
            else:
                torch._check(pertoken_scale_dim_num == 1, lambda : f'the pertoken_scale dim num must be 1, please check scale dim num {ops_error(ErrCode.VALUE)}')
        scale_dim_num = scale.dim()
        if is_a8w4_int:
            torch._check(scale_dim_num == 2, lambda : f'the scale dim num must be 2, please check scale dim num {ops_error(ErrCode.VALUE)}')
            scale_first_dim = scale.size(0)
            torch._check(scale_first_dim == x1_k_dim // GROUP_SIZE_A8W4, lambda : f'the scale 1st dim value must equal to x1 k dim divide 256,                     please check scale 1st dim value {ops_error(ErrCode.VALUE)}')
            scale_last_dim = scale.size(1)
            torch._check(scale_last_dim == x2_n_dim, lambda : f'the scale last dim value must equal to x2 n dim value,                     please check scale last dim value {ops_error(ErrCode.VALUE)}')
        else:
            torch._check(scale_dim_num == 1, lambda : f'the scale dim num must be 1, please check scale dim num {ops_error(ErrCode.VALUE)}')
            scale_first_dim = scale.size(0)
            torch._check(scale_first_dim == 1 or scale_first_dim == x2_n_dim, lambda : f'the scale 1st dim value must be 1 or x2 n dim value,                     please check scale 1st dim value {ops_error(ErrCode.VALUE)}')

def quant_matmul_bias_dtype_check(bias, pertoken_scale, output_dtype):
    bias_dtype_supported_list = [torch.int32, torch.bfloat16, torch.float32, torch.float16]
    torch._check(bias.dtype in bias_dtype_supported_list, lambda : "bias's type supported for int32, bfloat16, float16 and float32, but bias.dtype is " + str(bias.dtype) + ops_error(ErrCode.TYPE))
    if bias.dtype == torch.bfloat16:
        torch._check(output_dtype == TORCH_DTYPE_MAP[torch.bfloat16], lambda : 'When bias dtype is bfloat16, output_dtype must be bfloat16, but it is ' + str(output_dtype) + ops_error(ErrCode.TYPE))
    if output_dtype == TORCH_DTYPE_MAP[torch.int32]:
        torch._check(bias.dtype == torch.int32, lambda : 'When output_dtype dtype is int32, bias_dtype must be int32, but it is ' + str(bias.dtype) + ops_error(ErrCode.TYPE))
    if pertoken_scale is not None:
        if bias.dtype == torch.float16:
            torch._check(output_dtype == TORCH_DTYPE_MAP[torch.float16], lambda : 'When bias dtype is float16 and pertoken is given, output_dtype must be float16, but it is ' + str(output_dtype) + ops_error(ErrCode.TYPE))
    else:
        torch._check(bias.dtype != torch.float16, lambda : 'Bias dtype cannot be float16 when pertoken not given.' + ops_error(ErrCode.TYPE))

def quant_matmul_extra_dtype_check(*args):
    (x1, x2, scale, pertoken_scale, x1_dtype, x2_dtype, scale_dtype, is_a8w4_float, pertoken_scale_dtype) = args
    if x1_dtype is not None:
        torch._check(x1_dtype == torch_npu.float4_e2m1fn_x2 or x1_dtype == torch_npu.hifloat8, lambda : npu_non_native_tensor_dtype_kwarg_error_message('x1', 'x1_dtype', x1_dtype))
        torch._check(x1.element_size() == 1, lambda : 'When x1_dtype is not None, x1 must be a 1 byte tensor, but the byte size of x1 is' + str(x1.element_size()) + ops_error(ErrCode.TYPE))
    if x2_dtype is not None and (not is_a8w4_float):
        torch._check(x2_dtype == torch_npu.float4_e2m1fn_x2 or x2_dtype == torch_npu.hifloat8, lambda : npu_non_native_tensor_dtype_kwarg_error_message('x2', 'x2_dtype', x2_dtype))
        torch._check(x2.element_size() == 1, lambda : 'When x2_dtype is not None, x2 must be a 1 byte tensor, but the byte size of x2 is' + str(x2.element_size()) + ops_error(ErrCode.TYPE))
    if scale_dtype is not None:
        torch._check(scale_dtype == torch_npu.float8_e8m0fnu, lambda : 'The scale_dtype supported for torch_npu.float8_e8m0fnu, but scale_dtype is ' + npu_dtype_to_str(scale_dtype) + ops_error(ErrCode.TYPE))
        torch._check(scale.element_size() == 1, lambda : 'When scale_dtype is not None, scale must be a 1 byte tensor, but the byte size of scale is' + str(scale.element_size()) + ops_error(ErrCode.TYPE))
    if pertoken_scale_dtype is not None:
        torch._check(pertoken_scale_dtype == torch_npu.float8_e8m0fnu, lambda : 'The pertoken_scale_dtype supported for torch_npu.float8_e8m0fnu, but pertoken_scale_dtype is ' + npu_dtype_to_str(pertoken_scale_dtype) + ops_error(ErrCode.TYPE))
        torch._check(pertoken_scale.element_size() == 1, lambda : 'When pertoken_scale_dtype is not None, pertoken_scale must be a 1 byte tensor, but the byte size of pertoken_scale is' + str(pertoken_scale.element_size()) + ops_error(ErrCode.TYPE))

def quant_matmul_dtype_check(*args):
    (x1, x2, scale, offset, pertoken_scale, bias, output_dtype, is_a4w4, is_a8w4_int, is_a8w4_float, y_scale, is_a8w4) = args
    if is_a8w4_int:
        torch._check(x1.dtype == torch.int8, lambda : f"x1's type should be torch.int8 in A8W4, but x1.dtype is {str(x1.dtype)} {ops_error(ErrCode.TYPE)}")
        torch._check(x2.dtype == torch.int32, lambda : f"x2's type should be torch.int32 in A8W4, but x2.dtype is {str(x2.dtype)} {ops_error(ErrCode.TYPE)}")
        torch._check(scale.dtype == torch.int64, lambda : f"scale's type should be torch.int64 in A8W4,                 but scale.dtype is {str(scale.dtype)} {ops_error(ErrCode.TYPE)}")
        if offset is not None:
            torch._check(offset.dtype == torch.float32, lambda : f"offset's type should be torch.float32 in A8W4,                     but offset.dtype is {str(offset.dtype)} {ops_error(ErrCode.TYPE)}")
        if pertoken_scale is not None:
            torch._check(pertoken_scale.dtype == torch.float32, lambda : f"pertoken_scale's type should be torch.float32 in A8W4,                     but pertoken_scale.dtype is {str(pertoken_scale.dtype)} {ops_error(ErrCode.TYPE)}")
        if bias is not None:
            torch._check(bias.dtype == torch.int32, lambda : f"bias's type should be torch.int32 in A8W4,                     but bias.dtype is {str(bias.dtype)} {ops_error(ErrCode.TYPE)}")
        if output_dtype is not None:
            torch._check(output_dtype == TORCH_DTYPE_MAP[torch.float16] or output_dtype == TORCH_DTYPE_MAP[torch.bfloat16], lambda : f"output_dtype's type should be torch.int32 or torch.bfloat16 in A8W4,                     but output_dtype.dtype is {npu_dtype_to_str(output_dtype)} {ops_error(ErrCode.TYPE)}")
    else:
        if offset is not None:
            torch._check(offset.dtype == torch.float32, lambda : f"offset's type supported for float32,                     but offset.dtype is {str(offset.dtype)} {ops_error(ErrCode.TYPE)}")
        if bias is not None:
            quant_matmul_bias_dtype_check(bias, pertoken_scale, output_dtype)
        if is_a8w4_float and y_scale is not None:
            torch._check(y_scale.dtype == torch.int64, lambda : "y_scale's type supported for int64, but y_scale.dtype is " + str(y_scale.dtype) + ops_error(ErrCode.TYPE))
    if is_a8w4:
        torch._check(x2.dtype in [torch.uint8, torch.int8], lambda : f"x2's type should be torch.uint8 or torch.int8 if x2_dtype is int4, but x2.dtype is {str(x2.dtype)} {ops_error(ErrCode.TYPE)}")

def quant_matmul_scale_offset_out_check(scale, offset, pertoken_scale, output_dtype, is_a4w4):
    if scale.dtype == torch.bfloat16:
        torch._check(output_dtype in [TORCH_DTYPE_MAP[torch.bfloat16], TORCH_DTYPE_MAP[torch.int32]], lambda : "When scale's dtype is bfloat16, output_dtype must be bfloat16 or int32, but output_dtype is " + npu_dtype_to_str(output_dtype) + ops_error(ErrCode.TYPE))
    if output_dtype == TORCH_DTYPE_MAP[torch.int32]:
        torch._check(scale.dtype in [torch.bfloat16, torch.float32], lambda : "When output_dtype is int32, scale's dtype must be bfloat16 or float32, but scale's dtype is " + str(scale.dtype) + ops_error(ErrCode.TYPE))
    if is_a4w4 and pertoken_scale is None:
        torch._check(output_dtype == TORCH_DTYPE_MAP[torch.float16], lambda : "When input's dtype is int32, output_dtype must be float16, but output_dtype is " + npu_dtype_to_str(output_dtype) + ops_error(ErrCode.TYPE))

def quant_matmul_group_sizes_check(*args):
    (x1, x2, scale, pertoken_scale, group_sizes, x1_dtype, x2_dtype, scale_dtype, pertoken_scale_dtype, is_a8w4_float) = args
    if not is_a8w4_float and pertoken_scale is not None and (pertoken_scale.dim() >= 2) and (scale.dim() >= 2):
        if pertoken_scale_dtype is not None and pertoken_scale_dtype == torch_npu.float8_e8m0fnu:
            pertoken_scale_k_idx = pertoken_scale.dim() - 2
            scale_k_idx = scale.dim() - 3
        else:
            pertoken_scale_k_idx = pertoken_scale.dim() - 1
            scale_k_idx = scale.dim() - 2
        torch._check(pertoken_scale.size(pertoken_scale_k_idx) == scale.size(scale_k_idx), lambda : 'In mx, B-B, G-B quantification, k dimension of scale and pertoken_scale must be equal, please check the sizes of scale and pertoken_scale' + ops_error(ErrCode.VALUE))
    if group_sizes is None:
        return
    torch._check(len(group_sizes) == 3, lambda : "group_sizes's length must be 3, please check group_sizes's length" + ops_error(ErrCode.VALUE))
    if is_a8w4_float:
        torch._check(group_sizes[0] == 0 and group_sizes[1] == 0 and (group_sizes[2] == 32) or (group_sizes[0] == 1 and group_sizes[1] == 1 and (group_sizes[2] == 32)), lambda : "when the dtype of input is A8W4, group_sizes's value must be [0,0,32] or [1,1,32], please check group_sizes's value" + ops_error(ErrCode.VALUE))
        return
    is_a8w8_int = x1_dtype is None and x2_dtype is None and (x1.dtype == torch.int8) and (x2.dtype == torch.int8)
    if is_a8w8_int:
        torch._check((group_sizes[0] == 0 and group_sizes[1] == 0 or group_sizes[2] == 0) or (group_sizes[0] == 1 and group_sizes[1] == 128 and (group_sizes[2] == 128)), lambda : "when the dtype of input is int8, group_sizes's value must be 0 or [1,128,128], please check group_sizes's value" + ops_error(ErrCode.VALUE))
    if pertoken_scale is None:
        torch._check(group_sizes[0] == 0 or group_sizes[1] == 0 or group_sizes[2] == 0, lambda : "when the pertoken_scale is None, group_sizes's value must be 0, please check group_sizes's value" + ops_error(ErrCode.VALUE))
    group_input_dtype_lst = [torch.uint8, torch.bits8, torch.float8_e4m3fn, torch.float8_e5m2, torch.int8]
    group_scale_dtype_lst = [torch.float32]
    has_group = group_sizes[0] > 1 or group_sizes[1] > 1 or group_sizes[2] > 1
    if group_sizes is not None and has_group:
        torch._check(scale_dtype is not None and pertoken_scale_dtype is not None or (scale.dtype in group_scale_dtype_lst or pertoken_scale.dtype in group_scale_dtype_lst), lambda : "When group_sizes's value is not 0, scale_dtype and pertoken_scale_dtype are None, dtype of scale and pertoken_scale must be both float32, but " + "scale's dtype is " + str(scale.dtype) + " pertoken_scale's dtype is " + str(pertoken_scale.dtype) + ops_error(ErrCode.TYPE))
        torch._check(x1_dtype is not None and x2_dtype is not None or (x1.dtype in group_input_dtype_lst or x2.dtype in group_input_dtype_lst), lambda : "When group_sizes's value is not 0, x1_dtype and x2_dtype are None, dtype of input must be uint8, float8_e4m3fn, float8_e5m2 , int8 or int32, but x1's dtype is " + str(x1.dtype) + " x2's dtype is " + str(x2.dtype) + ops_error(ErrCode.TYPE))
        if group_sizes[0] > 1:
            torch._check(pertoken_scale.dim() >= 2 and pertoken_scale.size(pertoken_scale.dim() - 2) == math.ceil(x1.size(x1.dim() - 2) / group_sizes[0]), lambda : 'When group_sizes[0] > 1, ceil(x1.size(-2) / group_sizes[0]) must be equal to ' + "pertoken_scale's size(-2), please check your input" + ops_error(ErrCode.VALUE))
            torch._check(group_sizes[1] == group_sizes[0] and group_sizes[1] == 128, lambda : 'When group_sizes[1] > 1, group_sizes[1] must be equal to group_sizes[2] and must be equal to 128' + ops_error(ErrCode.VALUE))
        if group_sizes[2] > 1:
            group_k_support_lst = [32, 128]
            torch._check(group_sizes[2] in group_k_support_lst, lambda : 'When group_sizes[2] > 1, group_sizes[2] must be equal to 32 or 128, but group_sizes[2] is ' + str(group_sizes[2]) + ops_error(ErrCode.VALUE))
        if group_sizes[1] > 1:
            torch._check(scale.dim() >= 2 and scale.size(scale.dim() - 1) == math.ceil(x2.size(x2.dim() - 1) / group_sizes[1]), lambda : "When group_sizes[2] > 1, ceil(x2.size(-1) / group_sizes[2]) must be equal to scale's size(-1), " + 'please check your input' + ops_error(ErrCode.VALUE))
            torch._check(group_sizes[1] == group_sizes[2] and group_sizes[1] == 128, lambda : 'When group_sizes[1] > 1, group_sizes[1] must be equal to group_sizes[2] and must be equal to 128' + ops_error(ErrCode.VALUE))

def npu_quant_matmul_meta(x1, x2, scale, *, offset=None, pertoken_scale=None, bias=None, output_dtype=None, x1_dtype=None, x2_dtype=None, pertoken_scale_dtype=None, scale_dtype=None, group_sizes=None, y_scale=None):
    BIT4_PER_BIT32 = 8
    BIT4_PER_BIT8 = 2

    def get_x2_unpack_factor(x2, x2_dtype):
        if x2.dtype in (torch.int32, torch.float32):
            return BIT4_PER_BIT32
        if x2_dtype in (torch_npu.int4, torch_npu.float4_e2m1fn_x2):
            return BIT4_PER_BIT8
        return 1

    def get_x1_unpack_factor(x1, x1_dtype):
        if x1.dtype == torch.int32:
            return BIT4_PER_BIT32
        if x1_dtype == torch_npu.float4_e2m1fn_x2:
            return BIT4_PER_BIT8
        return 1
    x1_unpack_factor = get_x1_unpack_factor(x1, x1_dtype)
    x2_unpack_factor = get_x2_unpack_factor(x2, x2_dtype)
    batch_val = 1
    x1_dim_num = x1.dim()
    x2_dim_num = x2.dim()
    out_dim_num = max(x1_dim_num, x2_dim_num)
    shape_long = x1 if x1_dim_num > x2_dim_num else x2
    shape_short = x2 if x1_dim_num > x2_dim_num else x1
    vaild_offset = out_dim_num - min(x1_dim_num, x2_dim_num)
    is_a4w4 = x1.dtype == torch.int32 and x2.dtype == torch.int32
    is_mxfp4_valid = x1_dtype == torch_npu.float4_e2m1fn_x2 and x2_dtype == torch_npu.float4_e2m1fn_x2
    is_a8w4_int = x1.dtype == torch.int8 and x2.dtype == torch.int32
    is_a8w4_float = x1.dtype == torch.float8_e4m3fn and (x2_dtype == torch_npu.float4_e2m1fn_x2 or x2.dtype == torch.float32)
    is_a8w4 = x1.dtype == torch.int8 and x2_dtype == torch_npu.int4
    dim_list = []
    transpose_x1 = False
    transpose_x2 = False
    if is_a8w4:
        transpose_x1 = is_transpose_last_two_dims(x1)
        torch._check(not transpose_x1, lambda : "transpose x1 is unsupported when x1's dtype is int8, x2_dtype is int4" + ops_error(ErrCode.VALUE))
        transpose_x2 = is_transpose_weight(x2)
        dim_list = x1.shape[:-1] + (x2.shape[-1] if transpose_x2 else x2.shape[-1] * x2_unpack_factor,)
    elif is_a8w4_int:
        dim_list = [x1.shape[0], x2.shape[1] * x2_unpack_factor]
    else:
        for i in range(0, out_dim_num - 2):
            short_dim = 1 if i < vaild_offset else shape_short.size(i - vaild_offset)
            long_dim = shape_long.size(i)
            torch._check(not (short_dim > 1 and long_dim > 1 and (short_dim != long_dim)), lambda : 'the batch shape cannot be broadcast' + ops_error(ErrCode.VALUE))
            cur_batch_val = max(short_dim, long_dim)
            batch_val = batch_val * cur_batch_val
            dim_list.append(cur_batch_val)
        if is_mxfp4_valid:
            transpose_x1 = is_transpose_last_two_dims(x1)
            transpose_x2 = is_transpose_last_two_dims(x2)
            x1_size_last_second = x1.size(x1_dim_num - 2)
            x2_size_last = x2.size(x2_dim_num - 1)
            real_m = x1_size_last_second if not transpose_x1 else x1_size_last_second * x2_unpack_factor
            real_n = x2_size_last if transpose_x2 else x2_size_last * x2_unpack_factor
            dim_list.append(real_m)
            dim_list.append(real_n)
        else:
            dimm = x1.size(x1.dim() - 2)
            transpose_x2 = x1.size(x1.dim() - 1) == x2.size(x2.dim() - 2)
            dimn = x2.size(x2.dim() - 1)
            if is_a4w4 and (not transpose_x2):
                dimn = x2.size(x2.dim() - 1) * x2_unpack_factor
            elif is_a8w4_float and x2.dtype == torch.float32 and (pertoken_scale is None):
                dimn = x2.size(x2.dim() - 1) * x2_unpack_factor
            dim_list.append(dimm)
            dim_list.append(dimn)
        if bias is not None:
            if bias.dim() == 3:
                torch._check(len(dim_list) == 3, lambda : 'when bias dim is 3, out dim need to be 3' + ops_error(ErrCode.TYPE))
            bias_shape_check(x2, bias, batch_val, is_a4w4, is_a8w4_float, transpose_x2, is_mxfp4_valid)
        quant_matmul_scale_offset_out_check(scale, offset, pertoken_scale, output_dtype, is_a4w4)
        quant_matmul_extra_dtype_check(x1, x2, scale, pertoken_scale, x1_dtype, x2_dtype, scale_dtype, is_a8w4_float, pertoken_scale_dtype)
        quant_matmul_group_sizes_check(x1, x2, scale, pertoken_scale, group_sizes, x1_dtype, x2_dtype, scale_dtype, pertoken_scale_dtype, is_a8w4_float)
    quant_matmul_dtype_check(x1, x2, scale, offset, pertoken_scale, bias, output_dtype, is_a4w4, is_a8w4_int, is_a8w4_float, y_scale, is_a8w4)
    quant_matmul_shape_check(x1, x2, scale, offset, pertoken_scale, is_a4w4, transpose_x1, transpose_x2, is_a8w4_int, is_a8w4_float, group_sizes, is_mxfp4_valid, x1_unpack_factor, x2_unpack_factor, is_a8w4)
    tensor_dtype = torch.int8
    if output_dtype is not None:
        tensor_dtype = TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP.get(output_dtype)
        if tensor_dtype is None or (tensor_dtype not in TORCH_DTYPE_MAP.keys() and tensor_dtype != torch.uint8):
            raise RuntimeError('Not supported output dtype is ' + npu_dtype_to_str(output_dtype))
    return shape_long.new_empty(tuple(dim_list), dtype=tensor_dtype)

def npu_dynamic_quant(input_dummy, *, smooth_scales=None, group_index=None, dst_type=1, quant_mode='pertoken', dst_type_max=0.0):
    dim_num = input_dummy.dim()
    scale_shape = []
    for dim in range(dim_num - 2):
        scale_shape.append(input_dummy.size(dim))
    if quant_mode == 'perchannel':
        scale_shape.append(input_dummy.size(dim_num - 1))
    else:
        scale_shape.append(input_dummy.size(dim_num - 2))
    scale = input_dummy.new_empty(scale_shape, dtype=torch.float32)
    if quant_mode == 'pertensor':
        scale = input_dummy.new_empty([1], dtype=torch.float32)
    torch_dtype = TORCH_DTYPE_ENUM_VALUE_TO_SCALAR_TYPE_MAP.get(dst_type, torch.int8)
    if torch_dtype == torch.quint4x2:
        if input_dummy.size(dim_num - 1) % 8:
            raise RuntimeError('If dst_dtype is quint4x2, the last dim of input must be divisible by 8' + ops_error(ErrCode.PARAM))
        scale_shape.append(input_dummy.size(dim_num - 1) // 8)
        output = input_dummy.new_empty(scale_shape, dtype=torch.int32)
    elif dst_type == 290:
        output = torch.empty_like(input_dummy, dtype=torch.uint8)
    elif torch_dtype == torch.float8_e5m2:
        output = torch.empty_like(input_dummy, dtype=torch.float8_e5m2)
    elif torch_dtype == torch.float8_e4m3fn:
        output = torch.empty_like(input_dummy, dtype=torch.float8_e4m3fn)
    else:
        output = torch.empty_like(input_dummy, dtype=torch.int8)
    return (output, scale)

def npu_moe_finalize_routing_meta(expanded_permuted_rows, skip1, skip2_optional, bias, scales, expanded_src_to_dst_row, expert_for_source_row, drop_pad_mode=0, k=1):
    dimm = expanded_src_to_dst_row.size(0)
    if scales is not None:
        dimm = scales.size(0)
    elif k > 0:
        dimm = dimm // k
    if drop_pad_mode == 1 or drop_pad_mode == 3:
        dimn = expanded_permuted_rows.size(2)
    else:
        dimn = expanded_permuted_rows.size(1)
    return expanded_permuted_rows.new_empty((dimm, dimn))

def npu_swiglu_meta(x, dim=-1):
    output_size = []
    for i in range(x.dim()):
        output_size.append(x.size(i))
    output_size[dim] = math.floor(output_size[dim] / 2)
    return torch.empty(output_size, dtype=x.dtype, device=x.device)
def register():
    global library
    for code,name in TORCH_NPU_DTYPE_TO_STRING_MAP.items():
        setattr(torch_npu,name.split('.')[-1],code)
    library=torch.library.Library('npu','IMPL','Meta')
    library.impl('npu_moe_init_routing_v2',npu_moe_init_routing_v2_meta)
    library.impl('npu_moe_gating_top_k_softmax',npu_moe_gating_top_k_softmax_meta)
    library.impl('npu_grouped_matmul',npu_grouped_matmul_meta)
    library.impl('npu_quant_matmul',npu_quant_matmul_meta)
    library.impl('npu_dynamic_quant',npu_dynamic_quant)
    library.impl('npu_moe_finalize_routing',npu_moe_finalize_routing_meta)
    library.impl('npu_swiglu',npu_swiglu_meta)
