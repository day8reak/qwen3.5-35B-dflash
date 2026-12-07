# DFlash 优化路线（40 层 T16 Verify）

基线：40 层 T16 Verify 单次 519 ms，decode 79.9 ms/token，投机接受 4.35 token/轮。
打平 decode 需要 verify ≤308 ms；1.25× 需要 ≤239 ms。

## 主路径

1. **8 行早停验证**
   - 每轮 anchor + 7 候选，8 行一次；首个不匹配即停，全接受则继续同一 draft block 的下一窗口；
   - 目标：8 行单次 ≤280 ms（打平），≤200–220 ms（1.2–1.3×）；
   - 调度参考实现：`model/qwen35_moe_dflash/target/verify_windows.py`。

2. **算子效率**
   - `X90VerifyRoutedTop8`：专家权重带宽 32 → 50 GB/s，目标 103 → 70–80 ms/帧；
   - `X90VerifyFlatAttention16`：单核改多核，目标 68 → 40 ms/帧；
   - 两项落地后 8 行 verify 预计 150–170 ms（1.4–1.6×）。

3. **跨请求合批（服务端）**
   - K=2/4 请求，块对角 mask，每请求 80 份状态 bank，按请求提交；
   - 64 行时每行专家/稠密流量约减半，聚合吞吐可达 2–3×。

## 可选实验

- **union 专家预算**：不砍每 token top-k，只限制验证块的专家并集（按聚合 router 分数选 top-B）。16 行数据下 B=44/50 覆盖 95% 权重，专家流量约 -10~20%，整次 verify 约 -5%。

## 已放弃

- 逐 token 砍 top-k（top8→top4）：MoE 输出相对 L2 87%，不可用；
- 专家剪枝、更低 bit、低秩：decode 与 verify 同比例变化，DFlash 倍率不变；
- router 轻量化：router 仅占 2.3%，上限约 11 ms；
- 训练/蒸馏提升接受率：当前不具备训练能力。

## 里程碑

| 阶段 | 内容 | 目标 |
| --- | --- | --- |
| M1 | 8 行窄图 + 调度 | verify ≤280 ms |
| M2 | routed/attention 优化 | verify ≤220 ms |
| M3 | 40 层请求级早停 | ≥1.2× decode |
| M4 | K=2 合批 | 服务端 2× |
