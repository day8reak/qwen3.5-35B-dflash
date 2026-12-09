# from hqq.core.quantize import *
#Quantization settings

import os
import sys
import random
import numpy as np
import torch
import time
import torch.nn as nn
#from quantize.block_ap import block_ap, block_ap_withact, qwen_block_ap
from tqdm import tqdm
from pathlib import Path
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM
from accelerate import infer_auto_device_map, dispatch_model
# from hqq.core.bitpack import BitPack
from safetensors.torch import save_file, load_file

import torch
import torch_npu
import numpy as np


def pack_int4_to_int32_simple(int8_tensor):
    # 转换为无符号4位表示
    uint4_tensor = int8_tensor.to(torch.uint8) & 0x0F
    
    # 重塑并打包
    reshaped = uint4_tensor.view(int8_tensor.shape[0], -1, 8)
    
    # 使用向量化操作
    shift_mask = torch.tensor([0, 4, 8, 12, 16, 20, 24, 28], 
                             dtype=torch.int32, device=int8_tensor.device)
    
    return torch.sum(reshaped.to(torch.int32) << shift_mask, dim=2).to(torch.int32)

def symmetric_minmax_quantize(tensor, bits=8, group_size=None):
    """
    MinMax对称量化：将浮点张量量化到对称整数范围
    
    Args:
        tensor: 输入浮点张量 (torch.Tensor)
        bits: 量化位数，8/16/32 或 2(复数版)
        group_size: 按通道分组量化大小（如group_size=128）
    
    Returns:
        quantized: 量化后的整数张量
        scale: 量化尺度 (float)
        zero_point: 零点 (对称量化恒为0)
    """
    # 分组量化（权重常用）：将权重矩阵按行分块独立量化
    if group_size is not None and tensor.dim() == 2:
        # shape: [out_features, in_features]
        out_features, in_features = tensor.shape
        assert in_features % group_size == 0
        
        # 重塑为 [out_features, num_groups, group_size]
        tensor_reshaped = tensor.view(out_features, -1, group_size)
        #tensor_reshaped = tensor.view(-1, group_size)
        
        # 每组独立计算max_abs
        max_abs_per_group = tensor_reshaped.abs().max(dim=-1, keepdim=True)[0]
        
        # 计算每组的scale
        qmax = 2**(bits - 1) - 1 if bits > 1 else 1  # 2-bit复数量化特殊处理
        scale_per_group = max_abs_per_group / qmax
        
        # 量化
        quantized = torch.round(tensor_reshaped / scale_per_group)
        
        # 重塑回原形状
        quantized = quantized.view(out_features, in_features)
        
        # 将scale扩展到完整shape用于反量化
        #scale = scale_per_group.expand(-1, group_size).contiguous().view(out_features, in_features)
        scale = scale_per_group.expand(out_features, -1, group_size).contiguous().view(out_features, in_features)
        zero_point = 0
        
        # 整型转换（2-bit需特殊处理）
        if bits == 2:
            # iFairy风格：将2-bit映射到复数域 {±1, ±i}
            quantized = torch.clamp(quantized, -1, 1)  # 临时简化
            return quantized, scale, zero_point
        else:
            qmin = -2**(bits - 1)
            qmax = 2**(bits - 1) - 1
            quantized = torch.clamp(quantized, qmin, qmax)
        # deq_weight = symmetric_dequantize(quantized, scale, zero_point=0, group_size=group_size)
 
        dtype_map = {4: torch.int8, 8: torch.int8, 16: torch.int16, 32: torch.int32}
        return quantized.to(dtype_map[bits]), scale_per_group,scale, zero_point
    
    # 全局量化（激活值常用）
    max_abs = tensor.abs().max()
    
    # 2025年最新2-bit复数量化（参考iFairy论文[^99^]）
    if bits == 2:
        # 映射到复数域 {1, -1, i, -i}
        # 实际实现需配合复数运算，这里简化处理
        scale = max_abs
        q_range = torch.tensor([1, -1, 1j, -1j], dtype=torch.complex64)
        # 选择最近的复数点（简化版）
        quantized = torch.sign(tensor)  # 临时简化
        
        # 注意：实际应映射到最近复数点，需自定义kernel
        return quantized, scale, 0
    
    # 标准8/16/32位对称量化
    qmax = 2**(bits - 1) - 1
    scale = max_abs / qmax if max_abs > 0 else 1.0
    
    # 量化公式: q = clamp(round(x / scale), qmin, qmax)
    quantized = torch.round(tensor / scale)
    qmin = -2**(bits - 1)
    qmax = 2**(bits - 1) - 1
    quantized = torch.clamp(quantized, qmin, qmax)
    
    dtype_map = {4: torch.int8, 8: torch.int8, 16: torch.int16, 32: torch.int32}
    return quantized.to(dtype_map[bits]), scale, 0



# def symmetric_minmax_quantize(
#     tensor,
#     bits=8,
#     group_size=None,
#     per_token=True,
# ):
#     """
#     MinMax 对称量化

#     Args:
#         tensor: 输入张量
#         bits: 量化位数
#         group_size: group-wise 量化大小
#         per_token:
#             对二维权重 [out_features, in_features]：
#             每一行独立计算 scale。
#             例如 [4096, 2048] -> scale.shape = [4096]
#     """

#     # ============================================================
#     # Per-row / Per-output-channel 权重量化
#     # ============================================================
#     if per_token:
#         if tensor.dim() != 2:
#             raise ValueError(
#                 f"per_token weight quantization expects 2D tensor, "
#                 f"but got shape={tensor.shape}"
#             )

#         if bits == 2:
#             raise NotImplementedError(
#                 "per_token 暂不支持当前 2-bit 复数量化"
#             )

#         qmin = -2 ** (bits - 1)
#         qmax = 2 ** (bits - 1) - 1

#         # tensor: [4096, 2048]
#         #
#         # 每行取最大绝对值
#         # max_abs: [4096]
#         max_abs = tensor.abs().amax(dim=1)

#         # scale: [4096]
#         scale = torch.where(
#             max_abs > 0,
#             max_abs / qmax,
#             torch.ones_like(max_abs),
#         )

#         # broadcast:
#         #
#         # tensor       [4096, 2048]
#         # scale[:,None][4096,    1]
#         #
#         # -> [4096, 2048]
#         quantized = torch.round(
#             tensor / scale[:, None]
#         )

#         quantized = torch.clamp(
#             quantized,
#             qmin,
#             qmax,
#         )

#         dtype_map = {
#             4: torch.int8,
#             8: torch.int8,
#             16: torch.int16,
#             32: torch.int32,
#         }

#         return (
#             quantized.to(dtype_map[bits]),
#             scale,
#             0,
#         )

#     # ============================================================
#     # Group-wise quantization
#     # ============================================================
#     if group_size is not None and tensor.dim() == 2:
#         out_features, in_features = tensor.shape
#         assert in_features % group_size == 0

#         tensor_reshaped = tensor.view(
#             out_features,
#             -1,
#             group_size,
#         )

#         max_abs_per_group = tensor_reshaped.abs().max(
#             dim=-1,
#             keepdim=True
#         )[0]

#         qmax = 2 ** (bits - 1) - 1
#         scale_per_group = torch.where(
#             max_abs_per_group > 0,
#             max_abs_per_group / qmax,
#             torch.ones_like(max_abs_per_group),
#         )

#         quantized = torch.round(
#             tensor_reshaped / scale_per_group
#         )

#         qmin = -2 ** (bits - 1)
#         quantized = torch.clamp(
#             quantized,
#             qmin,
#             qmax,
#         )

#         quantized = quantized.view(
#             out_features,
#             in_features
#         )

#         dtype_map = {
#             4: torch.int8,
#             8: torch.int8,
#             16: torch.int16,
#             32: torch.int32,
#         }

#         # [out_features, num_groups]
#         # scale_per_group = scale_per_group.squeeze(-1)
#         scale = scale_per_group.expand(out_features, -1, group_size).contiguous().view(out_features, in_features)
#         return (
#             quantized.to(dtype_map[bits]),
#             scale_per_group,
#             scale,
#             0,
#         )

#     # ============================================================
#     # Per-tensor
#     # ============================================================
#     max_abs = tensor.abs().max()

#     qmax = 2 ** (bits - 1) - 1
#     qmin = -2 ** (bits - 1)

#     scale = (
#         max_abs / qmax
#         if max_abs > 0
#         else torch.tensor(
#             1.0,
#             device=tensor.device,
#             dtype=tensor.dtype,
#         )
#     )

#     quantized = torch.round(
#         tensor / scale
#     )

#     quantized = torch.clamp(
#         quantized,
#         qmin,
#         qmax,
#     )

#     dtype_map = {
#         4: torch.int8,
#         8: torch.int8,
#         16: torch.int16,
#         32: torch.int32,
#     }

#     return (
#         quantized.to(dtype_map[bits]),
#         scale,
#         0,
#     )

def symmetric_dequantize(quantized, scale, zero_point=0, group_size=None):
    """对称量化的反量化"""
    if group_size is not None and isinstance(scale, torch.Tensor) and scale.dim() > 1:
        # 分组反量化
        return quantized.to(torch.float32) * scale
    else:
        # 全局反量化
        # import pdb;pdb.set_trace()
        return quantized.to(torch.float32) * scale + zero_point


def symmetric_minmax_quantize_3d(tensor_3d, bits=4, group_size=None):
    """
    3D 分组对称量化：[num_experts, out_features, in_features]
    沿 in_features 维分组量化，内部 reshape 到 2D 复用 symmetric_minmax_quantize。
    返回:
        quantized_3d: [E, out, in]，int8 容器存 int4 值
        scale_per_group_3d: [E, out, num_groups]
        scale_expend_3d: [E, out, in]，用于反量化
        zero_point: 0（对称量化）
    """
    E, out_f, in_f = tensor_3d.shape
    assert in_f % group_size == 0, f"in_features({in_f}) 不能被 group_size({group_size}) 整除"
    tensor_2d = tensor_3d.reshape(E * out_f, in_f)
    quantized, scale_per_group, scale_expend, zero_point = symmetric_minmax_quantize(
        tensor_2d, bits=bits, group_size=group_size
    )
    quantized_3d = quantized.reshape(E, out_f, in_f)
    scale_per_group_3d = scale_per_group.reshape(E, out_f, -1)  # 去掉 keepdim 的 size-1 维
    scale_expend_3d = scale_expend.reshape(E, out_f, in_f)

    return quantized_3d, scale_per_group_3d, scale_expend_3d, zero_point

from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, asdict
import json
@dataclass
class TensorMetadata:
    """张量元数据"""
    key: str
    filename: str
    shape: List[int]
    dtype: str
    num_elements: int
    size_bytes: int
    offset: Optional[Tuple[int, int]] = None  # 用于稀疏存储时的偏移量
    checksum: Optional[str] = None  # 校验和
    
    def to_dict(self) -> Dict:
        return asdict(self)
import datetime
class SafeTensorSplitter:
    """
    高级的字典分割保存器，支持多种分割策略和索引生成
    """
    
    def __init__(self, 
                 output_dir: str = "./output",
                 max_file_size_mb: float = 2000.0,  # 默认2GB
                 compression: bool = False,
                 checksum: bool = True,
                 naming_strategy: str = "sequential"):
        """
        初始化分割器
        
        Args:
            output_dir: 输出目录
            max_file_size_mb: 每个文件的最大大小（MB）
            compression: 是否使用压缩
            checksum: 是否计算校验和
            naming_strategy: 命名策略，可选 "sequential", "hash", "key_based"
        """
        self.output_dir = Path(output_dir)
        self.max_file_size = int(max_file_size_mb * 1024 * 1024)  # 转换为字节
        self.compression = compression
        self.checksum = checksum
        self.naming_strategy = naming_strategy
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 存储状态
        self.current_file_size = 0
        self.current_file_index = 0
        self.current_file_data = {}
        self.metadata_list = []
        self.index_map = {}
        
        print(f"初始化SafeTensorSplitter: 输出目录={output_dir}, 最大文件大小={max_file_size_mb}MB")
    
    def _calculate_tensor_size(self, tensor: torch.Tensor) -> int:
        """计算张量在内存中的大小（字节）"""
        # 基本大小：元素数量 × 每个元素的字节数
        element_size = tensor.element_size()
        num_elements = tensor.numel()
        
        # 加上一些元数据开销（保守估计）
        metadata_overhead = 128  # 字节
        
        return num_elements * element_size + metadata_overhead
    
    def _generate_filename(self, key: Optional[str] = None) -> str:
        """根据命名策略生成文件名"""
        # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # if self.naming_strategy == "hash" and key:
            # # 使用键的哈希作为文件名部分
            # key_hash = hashlib.md5(key.encode()).hexdigest()[:8]
            # return f"data_{timestamp}_{key_hash}_part{self.current_file_index}.safetensors"
        # elif self.naming_strategy == "key_based" and key:
            # # 使用键名作为文件名部分（清理无效字符）
            # safe_key = "".join(c if c.isalnum() else "_" for c in key)
            # return f"{safe_key}_part{self.current_file_index}.safetensors"
        # else:
            # # 顺序命名
        return f"data_part_{self.current_file_index:04d}.safetensors"
    
    def _calculate_checksum(self, tensor: torch.Tensor) -> str:
        """计算张量的校验和"""
        if not self.checksum:
            return None
        
        # 将张量转换为字节并计算MD5
        if tensor.is_cuda:
            tensor_cpu = tensor.cpu()
        else:
            tensor_cpu = tensor
            
        # 使用numpy数组计算校验和
        tensor_np = tensor_cpu.numpy()
        return hashlib.md5(tensor_np.tobytes()).hexdigest()
    
    def _save_current_file(self) -> str:
        """保存当前累积的数据到文件"""
        if not self.current_file_data:
            return None
        
        # 生成文件名
        filename = self._generate_filename()
        filepath = self.output_dir / filename
        
        try:
            # 保存为safetensors格式
            if self.compression:
                # 注意：safetensors原生不支持压缩，这里使用torch的压缩保存
                compressed_data = {
                    k: v.cpu().half() if v.dtype == torch.float32 else v.cpu() 
                    for k, v in self.current_file_data.items()
                }
                save_file(compressed_data, str(filepath))
            else:
                save_file(self.current_file_data, str(filepath))
            
            print(f"保存文件: {filename} (大小: {self.current_file_size / (1024*1024):.2f} MB)")
            
            # 重置当前文件状态
            self.current_file_data = {}
            self.current_file_size = 0
            self.current_file_index += 1
            
            return filename
            
        except Exception as e:
            print(f"保存文件失败: {e}")
            raise
    
    def add_tensor(self, key: str, tensor: torch.Tensor) -> None:
        """
        添加张量到分割器
        
        Args:
            key: 张量的键名
            tensor: PyTorch张量
        """
        # 计算张量大小
        tensor_size = self._calculate_tensor_size(tensor)
        
        # 检查是否需要开始新文件
        if self.current_file_size + tensor_size > self.max_file_size and self.current_file_data:
            # 保存当前文件
            filename = self._save_current_file()
            
            # 更新索引映射
            for meta in self.metadata_list[-len(self.current_file_data):]:
                self.index_map[meta.key] = {
                    "filename": filename,
                    "key": meta.key,
                    "shape": meta.shape,
                    "dtype": meta.dtype
                }
        
        # 创建元数据
        #checksum = self._calculate_checksum(tensor)
        metadata = TensorMetadata(
            key=key,
            filename="",  # 将在保存时填充
            shape=list(tensor.shape),
            dtype=str(tensor.dtype),
            num_elements=tensor.numel(),
            size_bytes=tensor_size,
            checksum=None
        )
        
        # 添加到当前文件数据
        self.current_file_data[key] = tensor
        self.current_file_size += tensor_size
        self.metadata_list.append(metadata)
        
        #logger.debug(f"添加张量: {key}, 形状: {tensor.shape}, 大小: {tensor_size / 1024:.2f} KB")
    
    def save_dict(self, data_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """
        保存字典为多个safetensors文件
        
        Args:
            data_dict: 包含张量的字典
            
        Returns:
            包含索引信息的字典
        """
        print(f"开始保存字典，包含 {len(data_dict)} 个张量")
        
        total_size = 0
        tensor_count = 0
        
        # 按大小排序，优化空间利用率
        sorted_items = sorted(
            data_dict.items(),
            key=lambda x: self._calculate_tensor_size(x[1]),
            reverse=True  # 先处理大的张量
        )
        
        # 添加所有张量
        for key, tensor in sorted_items:
            self.add_tensor(key, tensor)
            total_size += self._calculate_tensor_size(tensor)
            tensor_count += 1
        
        # 保存最后一个文件
        if self.current_file_data:
            filename = self._save_current_file()
            
            # 更新最后一个文件的索引映射
            for meta in self.metadata_list[-len(self.current_file_data):]:
                self.index_map[meta.key] = {
                    "filename": filename,
                    "key": meta.key,
                    "shape": meta.shape,
                    "dtype": meta.dtype
                }
        
        # 生成总索引
        total_index = self._create_comprehensive_index(total_size, tensor_count)
        
        # 保存索引文件
        self._save_index_file(total_index)
        
        print(f"保存完成！总共 {tensor_count} 个张量，{self.current_file_index} 个文件")
        print(f"总大小: {total_size / (1024*1024*1024):.2f} GB")
        
        return total_index
    
    def _create_comprehensive_index(self, total_size: int, tensor_count: int) -> Dict[str, Any]:
        """创建综合索引信息"""
        return {
            "version": "1.0",
            #"created_at": datetime.now().isoformat(),
            "total_tensors": tensor_count,
            "total_files": self.current_file_index,
            "total_size_bytes": total_size,
            "total_size_gb": total_size / (1024*1024*1024),
            "split_strategy": {
                "max_file_size_mb": self.max_file_size / (1024*1024),
                "compression": self.compression,
                "checksum": self.checksum,
                "naming_strategy": self.naming_strategy
            },
            "file_index": {
                f"file_{i:04d}": {
                    "filename": self._get_filename_by_index(i),
                    "tensor_count": self._count_tensors_in_file(i),
                    "size_bytes": self._calculate_file_size(i)
                }
                for i in range(self.current_file_index)
            },
            "tensor_index": self.index_map,
            "metadata": [meta.to_dict() for meta in self.metadata_list]
        }
    
    def _get_filename_by_index(self, index: int) -> str:
        """根据索引获取文件名（简化实现）"""
        # 在实际实现中，需要记录每个文件的信息
        # 这里返回一个示例文件名
        return f"data_part_{index:04d}.safetensors"
    
    def _count_tensors_in_file(self, file_index: int) -> int:
        """计算文件中张量数量（简化实现）"""
        # 在实际实现中，需要根据metadata_list计算
        return len([m for m in self.metadata_list if m.filename.endswith(f"part{file_index}.safetensors")])
    
    def _calculate_file_size(self, file_index: int) -> int:
        """计算文件大小（简化实现）"""
        # 在实际实现中，需要根据metadata_list计算
        return sum(m.size_bytes for m in self.metadata_list if m.filename.endswith(f"part{file_index}.safetensors"))
    
    def _save_index_file(self, index_data: Dict[str, Any]) -> None:
        """保存索引文件"""
        index_path = self.output_dir / "index.json"
        
        # 保存JSON格式
        with open(index_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, indent=2, ensure_ascii=False)
        
        # 同时保存为易于读取的格式
        summary_path = self.output_dir / "summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"=== SafeTensors 分割保存摘要 ===\n")
            #f.write(f"生成时间: {index_data['created_at']}\n")
            f.write(f"总张量数: {index_data['total_tensors']}\n")
            f.write(f"总文件数: {index_data['total_files']}\n")
            f.write(f"总大小: {index_data['total_size_gb']:.2f} GB\n\n")
            
            f.write("文件列表:\n")
            for file_key, file_info in index_data['file_index'].items():
                f.write(f"  {file_info['filename']}: {file_info['tensor_count']}个张量, "
                       f"{file_info['size_bytes'] / (1024*1024):.2f} MB\n")
        
        print(f"索引文件已保存: {index_path}")
        print(f"摘要文件已保存: {summary_path}")

def save_dict_as_safetensors(
    data_dict: Dict[str, torch.Tensor],
    output_dir: str = "./output",
    max_file_size_mb: float = 2000.0,
    compression: bool = False,
    checksum: bool = True,
    naming_strategy: str = "sequential"
) -> Dict[str, Any]:
    """
    主函数：将字典保存为多个safetensors文件并生成索引
    
    Args:
        data_dict: 输入字典，键为字符串，值为torch.Tensor
        output_dir: 输出目录
        max_file_size_mb: 每个文件的最大大小（MB）
        compression: 是否使用压缩
        checksum: 是否计算校验和
        naming_strategy: 命名策略
        
    Returns:
        索引字典
    """
    splitter = SafeTensorSplitter(
        output_dir=output_dir,
        max_file_size_mb=max_file_size_mb,
        compression=compression,
        checksum=checksum,
        naming_strategy=naming_strategy
    )
    
    return splitter.save_dict(data_dict)

if __name__ == '__main__':
    save_path = os.environ['W4_CHECKPOINT']
    model_path = os.environ['HF_CHECKPOINT']
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map='cpu',
        # torch_dtype="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
    )

    print(model)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True,)
    #Replace your linear layer 
    #breakpoint()
    prompt = '世界上最高的山是哪座山？'
    messages = [
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )
    # model_inputs = tokenizer([text], return_tensors="pt", return_token_type_ids=False).to(model.device)

    # generated_ids = model.generate(
    #     **model_inputs,
    #     max_new_tokens=200
    # )

    # response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    # print('before: ',response)
    # import glob
    # from safetensors import safe_open
    # safetensors_files = glob.glob(f"{quant_weight_path}/data*.safetensors")

    # quant_state_dict = {}
    # print("load quant weight........")
    # for file in tqdm(safetensors_files, total=len(safetensors_files)):
    #     with safe_open(file, framework="pt", device="cpu") as f:
    #         for key in f.keys():
    #             quant_state_dict[key] = f.get_tensor(key)#.to(torch.float16)

    save_data = {}
    groupSize=None
    perToken=True
    for name, module in tqdm(model.named_modules(), total=len(list(model.named_modules()))):
        if isinstance(module, nn.Embedding):
            print("embedding weight", module.weight.shape)
            device = module.weight.device
            dtype = module.weight.dtype
            # # 对称量化
            # quantized, scale, zero_point = symmetric_minmax_quantize(module.weight, bits=8, group_size=None)
            quantized, scale = torch_npu.npu_dynamic_quant(module.weight.npu())
            print(quantized.dtype, scale.dtype)
            # import pdb;pdb.set_trace()
            quantized.detach().cpu().numpy().tofile(save_path +"qwen3_5_moe_embdedding_weight.bin")
            scale.to(torch.float32).detach().cpu().numpy().tofile(save_path +"qwen3_5_moe_embdedding_scale.bin")
            # exit()
            module.weight = nn.Parameter((quantized.to(torch.float32) * scale.unsqueeze(1)).to(device).to(dtype))
        # 判断模块是否为 torch 的 Linear 层
        if isinstance(module, nn.Linear):
            if  'linear_attn' in name or 'shared_expert' in name or 'self_attn' in name or 'mlp.' in name or 'lm_head' in name:
                # print('--------8bit: ',name)
                device = module.weight.device
                dtype = module.weight.dtype
                # # 对称量化
                quantized, scale, scale_expend, zero_point = symmetric_minmax_quantize(module.weight, bits=4, group_size=256)
                # quantized, scale, zero_point = symmetric_minmax_quantize(module.weight.to("cpu"), bits=4, group_size=groupSize)
                if scale.dim() == 1:
                    scale = scale.unsqueeze(1)
                # import pdb;pdb.set_trace()
                # print(zero_point)
                # quantized = quant_state_dict[name+'_quant_weight']
                # scale = quant_state_dict[name+'_quant_scale']
                # zero_point=0
                print("quantized shape", quantized.shape)
                print("scale shape", scale.shape)
                module.weight = nn.Parameter(symmetric_dequantize(quantized, scale_expend, zero_point=zero_point, group_size=groupSize).to(device).to(dtype))
                save_data[name+'_quant_weight'] = quantized.to('cpu')
                save_data[name+'_quant_scale'] = scale.to('cpu')
                # # 对称量化 end

            else:
                # import pdb;pdb.set_trace()
                print(f"name: {name} is linear, but no quant", name)
        #         save_data[name] = module.weight.to('cpu')
        elif 'mlp.experts' in name and hasattr(module, 'gate_up_proj') \
                and isinstance(module.gate_up_proj, nn.Parameter):
            # Qwen3_5MoeExperts: 3D nn.Parameter 专家权重 -> int4 分组量化
            device = module.gate_up_proj.device
            dtype = module.gate_up_proj.dtype
            for pname in ('gate_up_proj', 'down_proj'):
                w = getattr(module, pname).to("cpu")  # [num_experts, out_features, in_features]
                quantized, scale, scale_expend, zero_point = symmetric_minmax_quantize_3d(
                    w, bits=4, group_size=256
                )
                # 原地反量化回填，供后续 model.generate 验证 fake-quant 效果
                setattr(module, pname, nn.Parameter(
                    symmetric_dequantize(quantized, scale_expend, zero_point=zero_point, group_size=256)
                    .to(device).to(dtype)
                ))
                save_data[name + '.' + pname + '_quant_weight'] = quantized.to('cpu')
                save_data[name + '.' + pname + '_quant_scale']   = scale.to('cpu')
        elif 'mlp.gate' in name and hasattr(module, 'weight') \
                and isinstance(module.weight, nn.Parameter) and module.weight.dim() == 2:
            # Qwen3_5MoeTopKRouter: 2D nn.Parameter [num_experts, hidden] -> int8 per-tensor
            device = module.weight.device
            dtype = module.weight.dtype
            quantized, scale, scale_expend, zero_point = symmetric_minmax_quantize(
                module.weight, bits=4, group_size=256
            )
            if scale.dim() == 1:
                scale = scale.unsqueeze(1)
            module.weight = nn.Parameter(
                symmetric_dequantize(quantized, scale_expend, zero_point=zero_point, group_size=None)
                .to(device).to(dtype)
            )
            save_data[name + '_quant_weight'] = quantized.to('cpu')
            save_data[name + '_quant_scale']   = scale.to('cpu')
        elif hasattr(module, "weight"):
            print(f"name: {name} not linear", name, module.weight.shape, module.weight.dtype)
        #     save_data[name] = module.weight.to('cpu')

    index = save_dict_as_safetensors(
            data_dict=save_data,
            output_dir=save_path,
            max_file_size_mb=10240,  # 100MB每个文件
            compression=False,
            checksum=True,
            naming_strategy="sequential"
        )
   
    print(f"保存完成！生成 {index['total_files']} 个文件")
    print(f"索引文件保存在: {save_path}/index.json")

    # model_inputs = tokenizer([text], return_tensors="pt", return_token_type_ids=False).to(model.device)
    # # model=model.to("cpu")
    # print(model_inputs)
    # generated_ids = model.generate(
    #     **model_inputs,
    #     max_new_tokens=300,
    #     do_sample=False,
    #     temperature=1,
    # )

    # response = tokenizer.batch_decode(generated_ids, skip_special_tokens=False)[0]
    # print(generated_ids)
    # print(response)
    # breakpoint()
    # model.save_pretrained("./new_model_moe_1201_4_3", safe_serialization=True)
    # tokenizer.save_pretrained("./new_model_moe_1201_4_3")
