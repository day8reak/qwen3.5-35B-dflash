# KirinX90 CPro DFlash Verify + Draft 深度优化与真机踩坑手册（vopt5d → vopt6）

本文档沉淀 Qwen3.5-35B-A3B DFlash（40 层 Target Verify + 6 层 Draft + GDN 前缀提交）在 KirinX90 (`dav-l300`) 上压榨硬件带宽、算子融合、真机流水线安全以及低内存工程编译的全部有效经验与实测记录。

---

## 一、Draft 优化点（6 层增量 DFlash Draft）

1. **W8A8 原生 `MMAD_S8` 线性层 (`X90DraftW8Linear`) + `M=32` 合并 `kv_proj`**
   - 将 Draft 6 层内全部 31 处线性投影从 FP16 量化为 per-`K=2048`-chunk per-channel 对称 INT8，按 L0B 分形排布 `[K/2048, N/512, 32 kSub, 2 k32, 32 n16, 16n, 32k]` 打包，外置权重从 `784 MB` 压到 **`369 MB`（2.13× 压缩）**。
   - 算子内部融合 FP16→INT8 动态量化（零外部 `DynamicQuant`）+ 双缓冲 L0B 非停顿 MTE2 预取 + 原生 `mad` (`INT8×INT8→INT32`)。
   - 每层把 `[context(16), normed(16)]` 拼成 `M=32` 一次通过拼接权重 `[k_proj; v_proj]`，KV 权重 DRAM 读取直接降为原来的 1/4。
   - **真机实测（`cann-local-lm`）**：Draft Core 从 `33.24 ms` 降至 **`22.4–23.6 ms`（1.44×）**，`DRAFT_PRIME_MS` 从 `2,130 ms` 降至 **`1,204–1,370 ms`（1.6–1.75×）**，接受率与 FP16 完全一致。

2. **融合 W4A8 LM Head + 向量化 64-lane 精确 ArgMax (`X90VerifyLmHeadArgMax`)**
   - 直接复用 Target 词表权重（zero-delta 零字节增量），在单算子内完成非停顿 MTE2 权重流式加载 + 64-lane 向量化 exact smallest-index ArgMax，消除独立 `StableArgMax` 以及每轮 `2 × 7.95 MB`（每头读写合计 `15.9 MB`）FP16 logits DDR 往返。
   - **真机实测（`cann-local-lm`）**：`draft_w4_head` 从 `11.15 ms` 降至 **`4.95–5.23 ms`（2.2×）**，同时用于 Target Verify 尾部消除 `X90VerifyLmHead + StableArgMax`。

---

## 二、Verify 本体与 GDN 提交优化点（40 层 Target）

1. **GDN 单图 30 层 3 槽环形流水提交 (`commit_gdn30` / `ReplayV3`)**
   - 将 30 个 GDN 层合并为单张 `commit_gdn30` OMC（ping-pong 零拷贝状态指针交换），与 4 线程 CPU KV/Conv 提交完全并发。
   - `X90Chunk16ReplayRanks` (`ReplayV3`) 采用 UB `3×32 KB` 3 槽环形缓冲（`MTE2(vi+1) || RVECEX(vi) || MTE3(vi-1)` 三级完全重叠）+ 寄存器内融合 `DIST_UNPACK_B16 → FP32 WY → DIST_PACK_B32` + 预加载 16 个 K-head 到 64 KB L1。
   - **真机实测（`cann-local-lm`）**：30 层 GDN 提交从 `2×commit_gdn20` 的 `20.4–23.5 ms` 降至 **`13.5 ms`（-7 ~ -10 ms/轮）**，实机逐元素对比 `cos = 1.0000000`（`n=1, 4` 为 `0/524288 bitdiff`）。

2. **MoE 双算子大块融合 + 压缩 FP32 Expert Scale (`X90VerifyRoutedUpQuant` + `X90VerifyRoutedDownSum`)**
   - 将 `W13 (2048→1024)` + `TargetExpertSwiglu` + `DynamicQuant` 融合成单个 `X90VerifyRoutedUpQuant`，消除 `128×1024` FP16 中间张量 DDR 写读及独立量化算子。
   - 将 `W2 (512→2048)` + `X90WeightedExpertSum` + 共享专家门控残差融合为单个 `X90VerifyRoutedDownSum`，专家加权累加全部驻留 L1 (`accL1`)，消除 `128×2048` FP16 DDR 往返。
   - Expert scales 从 INT64（8B）压缩为低 32 位 FP32（4B），scale DRAM 流量减半，零增量打包器通过 `COMPACT` 指令在板端直接由原始 `repacked40/scales40` 现场生成。

3. **去 20×`PagedCommit16` 的在位 L1 补丁注意力 (`X90VerifyFlatAttentionV3`)**
   - 10 层 Full Attention（GQA）中不再先调用 20 次 `X90VerifyPagedCommit16` 写回整块 2 MiB KV Cache，而是直接向 `FlatAttentionV3` 传入 `(k_new, v_new, start, valid)`，在加载目标尾页到 L1 时仅对当前页在位打补丁；真实 KV Cache 写回全部留给 Commit 阶段的 4 线程 CPU 并发隐藏。

4. **全链路大块融合（4 层压缩至 72 个 AIcore 算子，整网 40 层仅 708 个 AIcore 算子）**
   - `X90VerifyRmsNormQuant` / `X90VerifyRmsNormQuantGate`：融合 OffsetRmsNorm + DynamicQuant（以及共享专家门控点积+Sigmoid）。
   - `X90VerifyMoeInputProj`：融合共享专家 `gate_proj + up_proj + SwiGLU + DynamicQuant` 与 `router_proj`，共享一次激活 L1/L0A 装载。
   - `X90VerifyConvSiluQkv`：融合 `Conv16 + SiLU + QKV Split`，消除中间 8192 维 DDR 往返。
   - `X90VerifyGdnGateQuant` / `X90VerifyGateMulQuant`：融合 GDN/GQA 门控后处理与 `o_proj` 输入动态量化。
   - `X90VerifyQueryGateNormRope` / `X90VerifyHeadNormRope`：融合 Q/K Head RMSNorm + RoPE + Query/Gate 拆分。
   - `X90Chunk16PredictRanks` (`PredictV2`)：单核消除 barrier 与 8 核冗余调度开销。
   - 所有 27 个算子统一原生支持 `M ∈ {8, 16}`，为无损 `T=8` Early-Stop 多窗提供底层支撑。

5. **无损 `T=8` Early-Stop 多窗校验 (`DFLASH_VERIFY_WINDOW=8`)**
   - Draft 每次仍提案 15 个 token（零额外 Draft 调用），Verify 先校验前 8 个位置；仅当第 1 窗满接受（`consumed == 8` 且未遇 EOS 且 `following == draft[8]`）时才触发第 2 窗校验后 8 个位置，与 `T=16` 输出 token 与状态数学完全等价。
   - **MoE 激活专家数红利**：在 256 选 8 的 MoE 架构下，`T=16`（128 个专家槽）每层约激活 ~95 个独立专家，而 `T=8`（64 个专家槽）仅激活 ~55 个独立专家，**直接把 MoE 权重 DRAM 读取量砍掉 ~35–40%**，大幅超过 ~13% 的第二窗触发率。
   - **零额外权重磁盘占用（实测确认）**：`T=8` 与 `T=16` 的 `vopt6` 图生成的 `SubGraph_*.weight` **SHA-256 完全一致**，板端只需软链接复用同一份 16.8 GiB 权重，零增量部署仅需推送 2 份 ~3.5 MB 的 `.omc`。

---

## 三、KirinX90 真机硬件安全与工程编译规范（血泪踩坑总结）

1. **禁止使用的硬件事件与语法**
   - 严禁使用 `HardEvent::M_MTE1(0/1/2)`（仅用 `4, 5`）；严禁使用 `EVENT_ID7`；严禁使用 `LocalTensor` 数组（导致编译器栈溢出或寻址错乱）。
2. **循环内 `L1 → UB` (`MTE1`) 必须配对 `V_MTE1` 反向同步**
   - CAModel 往往掩盖 MTE1 抢跑，真机标量发射超前会把 `MTE1` 队列全部打满并覆写单份 UB 暂存区（实锤案例：`ReplayV3` 中 `DataCopy(khInK, kL1[hi])` 漏掉 `V_MTE1(EVENT_ID3)` 导致 `vh=2..29` 全读到最后一个 head 的 K，补上 4 行 `V_MTE1` 后立刻 `0/524288 bitdiff`）。
3. **跨批次延迟消费的 L1/UB 预取缓冲必须用 3 槽 (`bi % 3`)，严禁 2 槽 (`bi & 1`)**
   - 若某缓冲在 batch `bi` 头部由 `MTE2` 预取 `bi+1`，但槽位释放要等到 batch `bi+1` 的 Cube 循环内部 `ReduceLane(bi)` 才触发 `SetFlag<MTE1_MTE2>`，2 槽缓冲在 `bi=1`（总批数 ≥3）时必然导致 `MTE2` FIFO 阻塞并引发 HWTS `0xc0000201` 真机死锁（实锤案例：`X90VerifyRoutedUpQuant` 的 `scaleL1Buf_` 从 2 槽改为 3 槽 `bi % 3` 后彻底解决）。
4. **`atc` 算子编译缓存 (`--op_compiler_cache_dir`) 不对 Host Tiling 值做哈希**
   - KirinX90 静态图下 `atc` 会把 host `tiling` 常量直接特化进 `.o` 二进制，但 op cache 键仅含算子源码与张量 shape。**只要改了 `op_host` 里的 tiling 值，必须手动删除缓存目录里对应算子的 `te_<op>_*` 文件**，否则会静默命中旧 `.o`（例如旧 `headsPerCore=32` 导致真机 SMMU Translation Fault）。
5. **13 GB 内存 + 32 GB Swap 宿主机的极速低内存编译实践**
   - **Verify 拆分为 `2×20L` OMC**（`half0`: `embed + L0..19`, `half1`: `L20..39 + norm + LmHeadArgMax + Accept`，每份外置权重 ~8.4 GiB）：单份编译仅需 ~15 分钟、Swap 占用仅 ~2 GiB（较单张 40L 提速数倍且加载还快 ~1 秒），同时需配合 `patched-ge` 直接调用 `atc.bin`（不可用 `LD_PRELOAD` 套 `bin/atc` bash 包装脚本，会令 `/bin/bash` 缺 `liblowering.so` 符号崩溃）。
   - **严格串行 + 4L 真机快测前置**：先用 4 层图（`t16_block0` / `t8_block0`，编译仅 ~1 分钟）上真机验证全部 17 个层内算子无死锁、无异常，再启动 `2×20L` 整网编译；整网改算子不改权重时，`SubGraph_*.weight` SHA-256 不变，板上已组装权重可直接复用。
   - **零增量上板组装**：本地通过 `pack_t64_zero_delta.py` 将 16.8 GiB 权重压成两份 `1.7 MB` 的 `delta.bin` + `assemble.plan`，经 HDC 秒传并在板端 `assemble_t64_weight` 40 秒内组装并通过 `sha256sum -c`。

---

## 四、蓝区 CPro 实测进展台账（`cann-local-lm`, `perf=EXTREME_HIGH`, `power-shell setmode 600`, profiling OFF）

| 版本 | 模型口径（1024→200, `input1024.bin`） | `avg_draft_ms` (core+head) | `avg_verify_ms` (body+commit) | `DRAFT_PRIME_MS` | `mean_emit` | 纯 Verify+Draft 吞吐 | 含 Prime 吞吐 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 基线 6-OMC | FP16 Draft (`v4`) + `vopt5d` 40L + `2×commit_gdn20` | 44.39 ms (33.24+11.15) | 155.0 ms (135+20) | 2,130 ms | 4.326 | 21.10 tok/s | 17.34 tok/s | 已验收 |
| Phase-1 | **W8A8 Draft (`v5`) + 融合 DHead** + `vopt5d` 40L + `2×commit_gdn20` | **28.64 ms** (23.64+5.05) | 155.51 ms (135.0+20.4) | **1,369.7 ms** | 4.146 | **22.56 tok/s** | **19.53 tok/s** | 已实测 |
| vopt6 T=16 (`2×20L`) | W8A8 Draft (`v5`) + 融合 DHead + `vopt6` `2×20L` + `commit_gdn30` | **30.08 ms** (24.76+5.35) | **125.22 ms** (106.59+18.49) | **1,202.9 ms** | 4.234 | **27.34 tok/s**（峰值 **27.69**） | **23.46 tok/s**（峰值 **23.78**） | 已验收（3 轮 200/200 + 170 题 **98.29 分 / 35.85 tok/s**） |
| vopt6 T=8 Early-Stop (`2×20L`) | 同上 + 无损 `T=8` Early-Stop 多窗 + `commit_gdn30_t8`（与 `T=16` 权重 SHA-256 完全一致，软链 0 增量） | **30.08 ms** (24.76+5.34) | **116.09 ms**（最快 **114.98**；单窗 `100.8 ms`，`1.14` 窗/轮） | **1,225.0 ms** | 3.980 | **27.31 tok/s**（峰值 **27.60**；同接受率折算 **29.28**） | **23.38 tok/s**（峰值 **23.59**） | 已实测（3 轮 200/200 确定） |

### 实测关键结论：`T=8 Early-Stop` vs `T=16` 拐点分析与后续突破 `30+ tok/s` 路径
1. **`T=8` 单窗收益与 MoE 热点集中效应**：
   - 真机上 `T=8` 将单窗 Verify body 从 `104.3 ms` 降至 **`~85.0 ms`（`-19.3 ms / -18.5%`）**，`commit_gdn30_t8` 从 `17.0 ms` 降至 `15.8 ms`，单窗总计节省 **`-22.4 ms`（`123.3 → 100.8 ms`）**。
   - 之所以缩减幅度为 `-18.5%` 而非理想均匀分布的 `-35%`，是因为真实文本下 Qwen3.5-35B-A3B 路由存在高频热点专家集中（`T=16` 实际独立专家约 ~60 个、`T=8` 约 ~42 个，MoE 部分降 ~30%），叠加 ~35 ms 固定稠密层与 `LmHeadArgMax` 权重带宽，综合单窗降幅 ~19%。
   - **场景分界线**：当 `P(accept ≥ 8) < 20%`（如短问答/指令/开放推理，`wins/round ≤ 1.15`）时，`T=8` 单轮快 `-9 ~ -16 ms`；当 `P(accept ≥ 8) > 25%`（如数学 `50.05 tok/s`、编程 `62.89 tok/s`）时，`T=16` 单发免去第 2 窗开销更优。由于两套图外置权重 **SHA-256 逐字节一致**，部署包可零权重增量同时携带 `T=16`（通用推荐默认）与 `T=8`（仅 +6.9 MB `.omc`）。
2. **进一步冲击单题 `1024→200` `30–35 tok/s` 的高确定性路线**：
   - **路线 A：按层把 `commit_gdn30` 融进下一轮 Verify 开头（预计省 `8–12 ms/轮`）**——消除每轮 30 层 GDN 状态 `S`（30 MiB）独立提交图的 DDR 写回再重读往返。
   - **路线 B：Draft 6L 量化到 W4A8（预计省 `8–10 ms/轮`）**——将 Draft 权重从 `369 MB` 砍半至 `~185 MB`，`core_ms` 从 `24.8 ms` 压至 `~14 ms`（需同步检验接受率波动）。
   - **路线 C：CAModel 波形驱动 MoE 核调优（预计省 `6–12 ms/轮`）**——利用 `.skills/x90-simulator-waveform` 对 `X90VerifyRoutedUpQuant` / `X90VerifyRoutedDownSum` 与 `b1` 尾部 `LmHeadArgMax` 做跨专家预取与空泡消除。
   - **路线 D：`M=64` Draft Prime 专图（专门加速含 Prime 吞吐）**——复用同一份 369 MB Draft 权重，将 `DRAFT_PRIME_MS` 从 `1.20 s` 压至 `~0.40 s`。
