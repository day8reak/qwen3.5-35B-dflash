# 在 CPro 独立运行六层 DFlash Draft

此用例固定 batch 为 1，包含 16 个上下文位置、1 个 anchor 和 15 个 MASK。每组板端输入有五个张量：Target 特征、Draft embedding、RoPE 的 cos 和 sin、布尔注意力掩码。CPro 从这些输入计算 6 层 hidden、15 × 248,320 个 logits 和 15 个候选 token。两组 Target 特征使用种子 17 和 23 生成。embedding 和完整 LM head 来自 Target 的公开检查点。

| 板端模型 | 计算 |
|---|---|
| `core.omc` | 特征投影、六层 attention 和 SwiGLU、残差与最终 RMSNorm。前五层因果，最后一层双向。 |
| `head_tile.omc` | 复用同一个 NNRT executor，每次输入 512 行真实 LM head 权重，485 次覆盖完整词表。板端将 BF16 权重转换为 FP16，并按原顺序拼回 logits。 |
| `stable_arg_max.omc` | 在每行词表上取首个最大值的索引。 |

## CPro 实测

HAD-W32（KirinX90，OpenHarmony 7.1.0.21）的 `HIAI_F` 执行六层 OMC、词表头和 Top1。与同输入的独立 PyTorch FP16 参考比较：

| Target 特征种子 | 15 行中的 Top1 一致数 | 最终 hidden 余弦 | 全词表 logits 余弦 |
|---|---:|---:|---:|
| 17 | 14/15 | 0.999954 | 0.999991 |
| 23 | 15/15 | 0.999938 | 0.999989 |

种子 17 的首行在 token 13 与 318 之间翻转。PyTorch 的 FP16 分数为 8.0390625 和 8.03125，板端为 8.015625 和 8.0546875。作为额外对照，用相同权重及输入在主机以 FP32 重跑六层，首行两者分数为 8.0331068 和 8.0327921，差约 0.000315。使用板端 hidden 和原始权重在主机以 FP64 重算这两个分数，仍由 318 领先。两组板端 Top1 都与各自回读 logits 的首个最大值索引逐项一致。严格的逐 token 验收为 29/30。从头重新编译并复跑后，两组 hidden、logits 和 token 与第一次逐字节一致。产物哈希、输出哈希和误差见[实机验证记录](validation.json)。此用例覆盖独立 Draft 的一次前向；35/78 的真实 Target 特征、增量 KV、verify 和 DFlash 接受率需另行对齐。

## 编译与复现

从仓库根目录执行。环境安装和 USB 连接见 [X90 环境配置 skill](../../../.skills/setup-x90-environment/SKILL.md)。`DRAFT_DIR` 指向含 `config.json` 和 `model.safetensors` 的 z-lab 检查点。`TARGET_DIR` 指向对应 Target 的索引和第 9 个 shard，或仓库脚本支持的 `source.json`、LM head 与 embedding 切片目录。两个权重版本在 [模型锁定清单](../../../specs/upstream.lock.json) 中。

```bash
model="$PWD/targets/cpro/draft-public"
top="$PWD/targets/cpro/ops/draft/stable_arg_max/scripts"
env_dir="$HOME/.local/share/cann-x90/9.3.0"
frontend="$HOME/.local/share/cann-x90/pytorch-2.9"
work=$(mktemp -d "$HOME/x90-draft-XXXXXX")
"$frontend/venv/bin/python" -m pip install safetensors==0.8.0

# PyTorch 参考环境需要 torch、numpy 和 safetensors。
export REFERENCE_PYTHON=/path/to/reference/venv/bin/python
OMP_NUM_THREADS=4 "$REFERENCE_PYTHON" "$model/fixture.py" "$DRAFT_DIR" "$TARGET_DIR" "$work/fixture"
bash "$model/run.sh" build "$env_dir" "$frontend" "$DRAFT_DIR" "$work/models"
bash "$top/build_public.sh" "$env_dir" "$frontend" "$work/top1"

# OHOS_NATIVE_SDK 指向公开 native SDK，SN 取自 hdc list targets -v。
bash "$model/run.sh" board "$work/models" "$work/top1/omc/stable_arg_max.omc" "$work/fixture" "$SN"
```

每次编译保存 AIR、权重、OMC 和 ATC 日志；每次上板使用独立目录，只发送模型、LM head 和运行时输入。板端回收的 hidden、全词表 logits 和 token 保存在 `fixture/replay-*/`。比较脚本按全量张量计算余弦相似度与误差，并单独验证 CPro 的 token 与其本次 logits 的 argmax 一致。严格检查要求两组各 15 个 token 全部符合 PyTorch 且 hidden 和 logits 余弦相似度均达到 0.999。未通过时保留差异行、双方分数与设备目录。

## 注意力实现

[PyTorch 导出入口](export_air.py) 读取原模型的 69 个权重。Q/K/V 使用 BSND 顺序，32 个 query 头分成 8 组，每组共享 1 个 KV 头。`DraftAttention` 是这个固定形状的 Ascend C 实现，在设备上用 FP32 完成 QK 点积、softmax 和 V 加权求和，最终写回 FP16。布尔掩码中的 True 屏蔽该位置。各行至少有一个可见 key；最后一层使用全 False 掩码。[Host 注册](../ops/draft/attention/op_host/draft_attention.cpp) · [设备 kernel](../ops/draft/attention/op_kernel/draft_attention.cpp)

对照第一层中间值时，内置 `FusedInferAttentionScore` 的一版 BSND 图中，Q、K、V 对 PyTorch 的余弦均高于 0.99998，注意力输出仅为 0.186。独立验证自定义算子覆盖第一层实际 Q/K/V 与因果掩码、随机输入与全可见掩码、随机输入与非连续掩码。每组重复三次，组内逐字节一致。修正仅针对该用例、软件版本和设备。
