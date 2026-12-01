# 复用 35B 仓库的独立 Draft

历史基线使用六层、C16、KV 容量 192、1 个 anchor 加 15 个 MASK、248320 全词表。归档 OMC 大小为 1,791,018,585 字节，SHA-256 为 `bc693db0bc3833d532f6b2158b3f1f19939311beb6941ff43c8c05b9aa4631dd`。先核实产物身份和设备兼容性，找不到原归档时可按固定提交重建并记录新哈希。[35B 历史基线与归档标识](https://github.com/day8reak/qwen3.5-35B-dflash/blob/7637dfe14ae7d0b0292115deaf947226d3b73e57/docs/optimization-strategy.md)

| 路径 | 值得保留的实现和复测边界 |
| --- | --- |
| 特征与投影 | 将 16 行八层特征作为 4×4 空间块做完整 K=16384 投影；各层复用投影结果。合并 K/V 和 gate/up，按 GQA 头组 reshape，避免复制 KV；滑窗和全注意力各建一份 mask。 |
| 输入准备 | 在预分配的 CPU 缓冲中按 FP16 字重排 512 KiB，省去两次设备 Transpose。使用索引在 host 查 FP16 embedding，预计算 FP32 RoPE sin/cos，并核对绝对位置。计入 host pack、输入绑定与同步。 |
| 全词表选词 | 对已经舍入的有限 FP16 logits 做设备端 StableArgMax，并列取最小原始 ID。K15 路径只需回传 15 个 INT32。分别核对输出 ID、hidden 与 KV。 |
| 布局选择 | 历史 ND 权重配合 transpose_x2；重测时先用它做对照。显式离线 W.T 从 60.407 变为 73.657 ms；历史 NZ 导入把分块字节当普通 ND 读取，单次 HiAI V2 也未提速。换 DDK 时重新做物理布局见证。 |

历史 38 次混合诊断的 **60.4067 ms** 包括 CPU pack、SetInput/ReuseInput、同步 API。isolated/feedback 的 proposal 均值分别为 61.3763/59.6208 ms；另有 catchup 调用。模型加载、文件 I/O、KV 回读、快照和提交都在该窗口之外。两个模式各自 Top1 命中 83/86，hidden 和 KV 仍有偏差。另一轮 pack 优化的 488 个区域逐字节相同，用于证明 pack 等价。[独立 Draft 实测与精度](https://github.com/day8reak/qwen3.5-35B-dflash/blob/7637dfe14ae7d0b0292115deaf947226d3b73e57/docs/results.md)

接入 1K 时先列出各层能访问的上下文以及物理槽位。cap192 无法直接保存整个 1K 提示。保留全上下文语义可按需扩容、重编并用相同真实特征实测；若尝试缩短 Draft 上下文，要保留绝对 RoPE 和 Target 原上下文，另报接受率、实发速度与质量。前面五层滑窗和最后一层的 attention 范围分别对照实际 checkpoint。每轮只持久化已提交上下文，验证初始 catchup、跨容量边界以及下一轮的候选。[35B 缓存与调度合同](https://github.com/day8reak/qwen3.5-35B-dflash/blob/7637dfe14ae7d0b0292115deaf947226d3b73e57/model/qwen35_moe_dflash/draft/incremental/runtime.py)
