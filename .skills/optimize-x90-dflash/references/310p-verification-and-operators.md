# 从两个 Ascend 310P 分支移植到 KirinX90

## 用块验证替代逐 token 验证

在第一个候选位置比较 anchor 行的 Target 预测。接受连续的 a 个候选时，待提交的输入数是 a+1，含旧 anchor。第一次拒绝后由 Target 给出的替代 token 成为新的 anchor；全部接受时使用最后一行的 bonus token。EOS 和剩余输出预算可以提早截断发射和提交范围。下一轮的绝对位置跟随实际提交数。[4B 生成与提交实现](https://github.com/day8reak/qwen3.5-4B-dflash/blob/90186732d915e8b058b2a053d205991d805eae76/models/internal_dflash_bridge.py)

| 可移植机制 | 移到 35B 时如何验证 |
| --- | --- |
| Chunk 路径先评估有效块，再从同一轮初态以 a+1 为有效长度重算 GDR 前缀 | 分别留存整轮初态及提交后终态。对全部前缀长度，核对 GDN recurrent、conv、注意力 KV、提交的特征以及后续一步 logits。相同长度的卷积窗口和 KV 地址一起回退。 |
| MTP 路径按候选行保存 recurrent state，接受后选第 a 槽 | 计算 35B 的 30 个 GDN 层在实际 state 精度下的额外驻留。比较 state bank 的写入、选择和带宽与重算代价。4B 的 recurrent 边界是 FP32，X90 应以所选 Target 的真实描述符为准。 |
| 第二遍只需要最终递归状态 | 将确认过的 K/V、门控、初态和有效长度回放；在只写最终状态的实现中省掉无需导出的 Q 路径和输出。覆盖非零初态、零接受至全接受及未写区，全长验证仍需 Q。 |

先分别测普通 T1、整块 Verify 和提交。相同输入从第 2 行开始出现差异时，先区别投影、卷积、递归的舍入边界与写错缓存。4B 的 24 层 GDN、Verify 图内提交和状态格式都是该分支的实现选择。35B 可以借鉴前缀语义，再依据自己的实际精度边界决定用内部融合或独立提交。[4B 架构与验证契约](https://github.com/day8reak/qwen3.5-4B-dflash/blob/90186732d915e8b058b2a053d205991d805eae76/docs/ARCHITECTURE.md) · [310P 状态专用核与实测方法](https://github.com/SuperFCZ/qwen3.5-4B-dflash/blob/a82676501e9d86269a623e6f8ecff42095740db7/framework/custom_ops/target_gdr_prefix/README.md)

## 从完整请求选择算子

| 310P 候选 | 适用热区与移植要点 |
| --- | --- |
| 全词表投影合并 Top-1 | 沿词表分块，对每一行做完整 K 归约、按模型精度舍入 logits，再更新最大值和原始词表 ID。分块最大值并列时取最小 ID。验证所有候选行、跨块并列和物理补齐行。 |
| 分组量化 Linear、离线 NZ、W4 解包 | 对真实 checkpoint 检查 code、group scale 和维度映射，逆变换恢复原权重。比较运行时转置、布局转换、搬运与计算的合计时间。4B 的五层 W8/W4 与六层 FP16 属于不同 checkpoint；35B 的 FP16 Draft 和 W4A8 Target 分别核对。 |
| gate/up 合并 SwiGLU、down 合并 residual | 配对同一输出列的两路 tile，保持投影、激活、乘法和残差处的舍入顺序。比较结果及中间张量的实际读写量。 |
| 分段 GQA、仅 context 的 Draft | 共享特征投影，多层分别派生 context K/V；已提交的上下文写入持久缓存，候选块 KV 临时使用。分段 attention 要保留各段 mask、RoPE、归一化合并。仅 context 路径先比完整 KV 和未写区，再接回普通提案。 |
| Target Prefill 共用权重 tile | 将多个 token tile 留在片上，权重 panel 搬一次后依次计算。按 X90 的 L1/L0/UB 容量重做 tiling，测首块、整块、跨页和短尾以及最终特征。 |

先读实现状态与测试边界，区分已接入的基线、板端单核和设计预算。310P 报告有普通贪心输出差异，须同时查看逐题 token 和停止原因。报告中的 20.22 ms 为六层 FP16 Draft 的特定混合调用均值；分支列出的算子目标预算不能计入蓝区收益。[4B 实测](https://github.com/day8reak/qwen3.5-4B-dflash/blob/90186732d915e8b058b2a053d205991d805eae76/docs/RESULTS.md) · [310P 算子方案、精度和验收范围](https://github.com/SuperFCZ/qwen3.5-4B-dflash/blob/a82676501e9d86269a623e6f8ecff42095740db7/docs/OPTIMIZATION.md) · [四页 Prefill 实验](https://github.com/SuperFCZ/qwen3.5-4B-dflash/blob/a82676501e9d86269a623e6f8ecff42095740db7/framework/custom_ops/target_prefill256/README.md)
