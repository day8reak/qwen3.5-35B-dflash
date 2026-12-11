---
name: optimize-x90-dflash
description: 在蓝区 CPro / KirinX90 上接入 Qwen3.5-35B-A3B 的完整 DFlash 投机解码，复用 packed Draft、移植批量验证和前缀提交，并以真实引擎的已发 token、状态和时延验收。
---

# 在 CPro 上优化 DFlash

先固定同一份 Target 权重、路由、分词、提示词、采样器和 EOS 规则，保存普通贪心的 token、停止原因和终态。35B 的对照使用完整 40 层，每层从 256 个专家选择 8 个，并保留共享专家。Draft 可以近似提案，候选是否进入最终输出由该 Target 决定。

1. **恢复 Draft 热路径。** 核对 OMC 哈希、词表头、特征层号、行顺序、cache 容量、绝对 RoPE 位置和 ABI。用真实 Target 中间特征替代固定提案文件，分别计时首次载入、context 追赶、每轮打包加同步提案、KV 更新。35B 分支保留的 60 ms 配置和长上下文迁移条件见 [35B packed Draft](references/35b-packed-draft.md)。
2. **把 Verify 做成一块。** 输入已发出的 anchor 和本轮候选，Target 得到各行预测，在首个不匹配处截取连续前缀。每轮保留起始状态，只提交 anchor 加实际接受的候选对应的状态。记录替代 token 或 bonus token 的归属，避免下一轮再次发出。两种 GDR 状态提交、短尾和页边界见 [310P 的验证流程和算子迁移](references/310p-verification-and-operators.md)。
3. **按每轮实发数量选热点。** 对同一次请求记录轮数、提案数、接受数、实际发出数，以及 Draft、Target Verify、状态提交的墙钟时间。候选数量很大但经常早拒时，对照多个 K 和一次块验证的代价。计算 2 倍预算时使用相同计时窗口的普通引擎基准。可运行 `python3 scripts/round_budget.py SUMMARY.json --target-tok-s RATE` 检查当前每轮时延和目标预算。
4. **在蓝区独立验收。** 从 0 接受、部分接受、全接受、EOS、输出预算尾块和跨缓存页开始。逐步比对普通 Target 的 token、八层特征、卷积与递归状态、有效和未写 KV 区。遇到分歧时固定相同输入历史，定位首个偏离的层、行和状态。正式测量用关闭 profiling 的 `cann-local-lm`，1,024 个有效输入、200 个实际输出，单列首字、首末 token 吞吐、峰值内存与完整回答。自写 runner 的设备 trace 用来定位算子。

310P3 的核数、片上容量、DDK、量化布局和调度随平台改变。移到 X90 时，按本机编译器、真实张量及权重重建候选，对同一板卡、相同数据和性能档交替测量。每条收益注明芯片、checkpoint、输入行数、缓存长度、测量边界和验证结果。

X90 CPro 上 40 层 Verify 与 6 层 Draft 的算子融合、W8A8 Draft、单图 `commit_gdn30`、`2×20L` 分片编译、真机硬件同步规范（3 槽环形缓冲、`V_MTE1` 同步、op cache tiling 失效规则）及实测台账详见 [Verify + Draft vopt6 深度优化与真机踩坑手册](references/verify-draft-vopt6-playbook.md)。
