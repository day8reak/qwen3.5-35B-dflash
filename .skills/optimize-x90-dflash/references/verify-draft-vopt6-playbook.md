# KirinX90 CPro DFlash Verify + Draft 深度优化与真机踩坑手册（vopt5d → vopt6 → vopt7）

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

3. **Draft 注意力 V2 (`X90DraftCacheWrite V2` + `X90DraftIncAttention V2`, `draft6-fast-v5`)**
   - 将 Draft KV Cache 改为 **head-major 连续排布** `[8, 2048, 128]`（与原 `[1, 2048, 8, 128]` 精确保持 4 MiB 同 ABI），使 `X90DraftIncAttention V2` 可以按 **`TILE=64`**（64-lane 100% SIMD 满载）做**单次连续 16 KB GM→L1 `Nd2Nz` 双缓冲预取**，彻底消除主循环内 `PIPE_ALL` 与逐行分散访存。
   - **真机实测（`cann-local-lm`）**：`avg_draft_ms` 从 `30.08 ms` 直降至 **`20.33–21.06 ms`（-9.5 ms/轮，core 从 24.8 ms 降至 15.3–15.6 ms）**，`DRAFT_PRIME_MS` 从 `1,203 ms` 压至 **`783–886 ms`**。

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

6. **vopt7 内联融合 GDN Replay+Predict (`X90Chunk16ReplayAndPredictRanks`) + 零 Swap 3-OMC 架构 (`12L+16L+12L`)**
   - **彻底取消独立 `commit_gdn30` OMC**：把上一轮接受前缀的 GDN 状态递推（`ReplayV3`）直接内联进下一轮 Verify 每层开头，在 KirinX90 精确 **`128 KB UB (131,072 B)` + `224 KB L1 (<< 1 MiB)`** 约束内完成 L1 双缓冲预取 `S_old[vh+1]`/`prev_ranks[vh+1]` → UB 寄存器内原地更新 `S_new[vh]` → 同时打包进 L1 `sb0` 喂给 Cube `ProjectKQ` 并并行写回 GM `StOut[vh]`（支持 `INPLACE` 原地写回），消除独立提交图调用与 30 MiB DDR 状态重读。CAModel 12/12 用例（含 `prev_count ∈ {0,1,2,4,8,16}` 与 `inplace=0/1`）**`0` bit-diff**，真机实测仅 **`245.0 µs/层`**。
   - **零 Swap 3-OMC 切分 (`part0 12L + part1 16L + part2 12L`)**：三份外置权重分别为 `5.32 / 6.46 / 5.09 GiB`，宿主机 13 GB RAM 下 `atc.bin` 全程零 Swap 抖动（峰值 RAM `8.9/12 GiB`、Swap 增量仅 `~150 MiB`，三份总编译 ~22 分钟）。注意 GE 会对末层特征去重（`feat_L11 == part0.outputs[0]`、`feat_L27 == part1.outputs[0]`），实机 I/O 为 `part0: 57/54`、`part1: 74/71`、`part2: 58/55`。
   - **运行时大核绑核 + 常驻 4 线程异步提交池 + 零拷贝直写 (`dflash_cann_lm_bench.cpp`)**：
     - 启动时通过 `PinToBigCores()` 自动探测并绑定到最高频大核簇（KirinX90 `cpu12..19`, `2.316 GHz`），消除客户端主线程被系统调度到 830 MHz 小核引起的 ION cache flush / IPC 抖动（`Verify` 从 `126 ms` 直降至 **`104.8–108.6 ms`**，`Draft` 从 `24.9 ms` 降至 **`20.3–21.0 ms`**，`T64 Prefill` 降至 **`3.27–3.33 s`**）。
     - 常驻 4 线程异步提交池 + 无锁快路径 `WaitBgCommit` + 直写 `dinc.inputs[di_new_ctx]` / `di_noise_emb` / `part0.inputs[3]` mask + 预分配 I/O 向量 + 移除 `CpuCommitRange` 中全部冗余 `SetCacheStatus(0)`（原每轮 140 次跨线程 `dlsym`），将后台提交可见耗时压至 **`0.05–0.10 ms`**（并发 CPU 仅 **`0.21–0.26 ms`**）。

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
   - **推荐 `3-OMC` 零 Swap 切分 (`vopt7`: `12L+16L+12L`, `5.3/6.5/5.1 GiB`)**，峰值内存仅 `8.9/12 GiB` 全程驻留物理内存不换页；或 `2×20L` (`vopt6`, 各 ~8.4 GiB)。均需配合 `patched-ge` 直接调用 `atc.bin`（不可用 `LD_PRELOAD` 套 `bin/atc` bash 包装脚本，会令 `/bin/bash` 缺 `liblowering.so` 符号崩溃）。
   - **严格串行 + 4L 真机快测前置**：先用 4 层图（`t16_block0` / `t8_block0`，编译仅 ~1 分钟）上真机验证全部层内算子无死锁、无异常，再启动整网编译；整网改算子不改权重时，`SubGraph_*.weight` SHA-256 不变，板上已组装权重可直接复用。
   - **零增量上板组装**：本地通过 `pack_t64_zero_delta.py` 将 16.8 GiB 权重压成极小 `delta.bin` + `assemble.plan`，经 HDC 秒传并在板端 `assemble_t64_weight` 40 秒内组装并通过 `sha256sum -c`。
6. **KirinX90 SRAM 真实上限与 Event 1-to-1 平衡红线**
   - 真实 `KirinX90.ini` 硬件规格：**`ub_size = 131,072 B`（128 KB，绝非 256 KB！）**、`l1_size = 1 MiB`、`l0_a = 64 KB`、`l0_b = 64 KB`、`l0_c = 128 KB`、`ai_core_cnt = 1`。
   - 循环内每个 `SetFlag` 必须与 `WaitFlag` 严格 1-to-1 平衡，严禁尾迭代多发未消费的 `SetFlag`（实锤案例：`DraftIncAttention V2` 初版每次迭代都发 `SetFlag<MTE1_MTE2>(evKV)` 导致每个 head 泄漏 1 次事件，在 Draft Prime 第 8 个 chunk 打爆 AIcore 硬件事件计数器触发 HWTS `0x200000000`；改为 `if (ti + 2 < full_tiles) SetFlag` 并去掉多余 drain wait 后彻底根治）。
7. **官方 `cann-local-lm` 引擎与 ARM64 缓存一致性机制（64K KV 零刷写核心突破）**
   - **`SetCacheStatus(1)` 的真实硬件语义（KirinX90 真机实证）**：在 `OH_NNExecutor_RunSync` 下，对任一张输入张量设置 `SetCacheStatus(1)` 会导致 `hiaiserver` **跳过整次 `RunSync` 全部输入/输出张量的内核 `DMA_BUF_IOCTL_SYNC`**（绝非逐张量开关！）。
     - 若只设 `SetCacheStatus(1)` 而不手动维护 CPU 缓存，CPU 写入的小输入（`ids/pos/hidden/conv_in/k_cache`）会滞留在 CPU L1/L2，且 NPU 写入的输出（`hidden/feat/proj/k_new/v_new/consumed/following`）会被 CPU 缓存旧行遮蔽，导致立即可复现的写坏/错乱。
     - **正确用法（`DFLASH_FAST_CACHE=1`，`vopt7_64k` 默认开启）**：(a) `Load()` 时对全部 output 做一次 `dc civac + dsb sy` 清空潜在脏行；(b) 状态恢复时对 `conv/state/prev_*` 及已写 KV 页做 `CpuCivac` 后再对全部输入输出置 `SetCacheStatus(1)`；(c) 每轮前仅对 CPU 改写的控制输入（`~4.5 KB`）及 `EnsureKvPagesClean()` 新跨入的 KV 页（每 32 token 清零刷写 1 页，摊薄 `~0.001 ms/token`）做 `CpuCivac`；(d) 每轮后仅对 CPU 实际读取的输出切片（`consumed/following` 128 B、`feat` 8 平面 `count` 行、`proj` 末 4 行、`k_new/v_new` `count` 行）先 `CpuCivac` 再读；(e) **严禁 CPU 写任何 NPU output 缓冲区**，确保对 output 调用 `dc civac` 是纯失效（零写回）。
     - **实测收益**：100% 消除 40L 64K KV（`1.25 GiB`）与 30 层 GDN 状态（`30 MiB`）的内核 `dma_buf` 刷写开销，**40L 单轮直省 `50.7–56.4 ms`**（`1K: 140.5 → 89.9 ms`，`64K: 474.3 → 420.9 ms`），40L 5 步全网 `fast_cache=1` vs `cs=0` 在 `1K` 与 `64K` 下均 **`tok_diff=0, feat_bit_diff=0/16384`** 逐位一致；在 2K `vopt7` 上亦实测 `200/200` 与 golden 逐位一致且提速至 **`34.84 tok/s`**（`avg_verify_ms=92.54 ms`）。
   - **GDN `prev/cur` 状态必须坚持零拷贝指针轮换 (`DFLASH_STATIC_FD=0`)**：启用 `fast_cache=1` 时，`static_fd=0`（`SwapPrevCurGdnV7`）让 `k/decay/ranks` 全程留在 NPU DRAM 内零拷贝流转，CPU 零碰触，确定性 100% 稳定；`static_fd=1` 对 32 头跨步 `cur_ranks` 做 CPU `memcpy` 可能触发 ARM64 预取偶发分叉，默认关闭。
   - **严禁在 `perfMode = EXTREME_HIGH` 下同时设 `bandMode = HIGH`**：会导致 NPU/DDR 降频至一半（Prefill `3.37s → 6.56s`），必须保持 `perfMode = EXTREME_HIGH, bandMode = UNSET`。
   - **已验证淘汰的 64K 缓存方案（勿重复踩坑）**：(a) `CreateKVCacheBuffer` 静态图下 `Run()` 直接返回 `st=1` 不支持；(b) KV 作为 graph output 原地别名（`FlatAttnV4`）虽 bit-exact，但 `RunSync` 仍对 `1.25 GiB` output 付 `+63 ms/40L` 失效开销；(c) 仅对 `k_prefix` 置 `cs=1` 而不刷其他 I/O（Split-Tier 未加 `dc civac`）会因 `cs=1` 的整调用语义导致 `hidden` 读到旧值。
   - **交付包与复现脚本便携红线**：未来打包独立交付包必须内置 `models/embed/qwen3_5_moe_embdedding_{weight,scale}.bin`（可通过 `export_cpu_embed.py` 从 HF safetensors 或 packed 权重直接导出），并由 `CpuEmbed::InitAuto()` 自动从 `<board_root>/embed/` 与 `../embed/` 解析，禁止依赖宿主机私有路径或板端预置全局权重目录。

---

## 四、蓝区 CPro 实测进展台账（`cann-local-lm`, `perf=EXTREME_HIGH`, `power-shell setmode 600`, profiling OFF）

| 版本 | 模型口径（1024→200, `input1024.bin`） | `avg_draft_ms` (core+head) | `avg_verify_ms` (body+commit) | `DRAFT_PRIME_MS` | `mean_emit` | 纯 Verify+Draft 吞吐 | 含 Prime 吞吐 | 状态 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 基线 6-OMC | FP16 Draft (`v4`) + `vopt5d` 40L + `2×commit_gdn20` | 44.39 ms (33.24+11.15) | 155.0 ms (135+20) | 2,130 ms | 4.326 | 21.10 tok/s | 17.34 tok/s | 已验收 |
| Phase-1 | **W8A8 Draft (`v5`) + 融合 DHead** + `vopt5d` 40L + `2×commit_gdn20` | **28.64 ms** (23.64+5.05) | 155.51 ms (135.0+20.4) | **1,369.7 ms** | 4.146 | **22.56 tok/s** | **19.53 tok/s** | 已实测 |
| vopt6 T=16 (`2×20L`) | W8A8 Draft (`v5`) + 融合 DHead + `vopt6` `2×20L` + `commit_gdn30` | **30.08 ms** (24.76+5.35) | **125.22 ms** (106.59+18.49) | **1,202.9 ms** | 4.234 | **27.34 tok/s**（峰值 **27.69**） | **23.46 tok/s**（峰值 **23.78**） | 已验收（3 轮 200/200 + 170 题 **98.29 分 / 35.85 tok/s**） |
| vopt6 T=8 Early-Stop (`2×20L`) | 同上 + 无损 `T=8` Early-Stop 多窗 + `commit_gdn30_t8`（与 `T=16` 权重 SHA-256 完全一致，软链 0 增量） | **30.08 ms** (24.76+5.34) | **116.09 ms**（最快 **114.98**；单窗 `100.8 ms`，`1.14` 窗/轮） | **1,225.0 ms** | 3.980 | **27.31 tok/s**（峰值 **27.60**；同接受率折算 **29.28**） | **23.38 tok/s**（峰值 **23.59**） | 已实测（3 轮 200/200 确定） |
| **vopt7 T=16 (`3-OMC 12L+16L+12L`, 2K)** | W8A8 Draft V2 (`draft6-fast-v5`) + 融合 DHead + `vopt7` `12L+16L+12L` 内联 GDN + `PinToBigCores` + 常驻 4T 异步池（`cs=0`；开 `fast_cache=1` 可达 **34.84 tok/s** / **92.54 ms** 且 200/200 golden 一致） | **20.50 ms** (`20.33–21.06`) | **107.23 ms** (`cs=0`) / **92.54 ms** (`fast_cache=1`) | **882.4 ms** | 3.980–4.146 | **30.83–32.53 tok/s** (`cs=0`) / **34.84 tok/s** (`fc=1`) | **27.50–28.43** (`cs=0`) / **30.20 tok/s** (`fc=1`) | 已验收（200/200 golden + 170 题 **99.29 分 / 41.45 tok/s**） |
| **vopt7_64k T=16 (`3-OMC`, 64K 上下文 + `FastCache`)** | **64K 2,048 页 `X90VerifyFlatAttentionV3`（单遍 16 页 L1 superblock + UB 在线因果掩码）+ 动态 FP64 RoPE `[16,64]` + `DFLASH_FAST_CACHE=1` (`SetCacheStatus(1)` + 精准 `dc civac` + `EnsureKvPagesClean`) + `static_fd=0`** | **21.14–21.75 ms** (core `16.1–16.6` + head `5.1`) | **98.58–99.76 ms**（对比 `fc=0` `150.2–155.5 ms` 直省 **~52–56 ms**；后台 `0.10 ms`） | **868.3–883.2 ms** | 4.234–4.523 | **35.23–37.47 tok/s**（3 轮 **37.47 / 35.46 / 35.23**；`fc=0` `24.20–24.98`） | **30.53–32.12 tok/s**（含 Prime 首次破 30！） | **正式 64K 验收通过**（1K–64K 全通过；40L `1K`/`64K` `fc=1` vs `fc=0` **0 bit-diff**） |

### 64K 上下文多长度扩展实测（40L `vopt7_64k` · `verify-64k-bench`, `cann-local-lm`, `setmode 600`）

- 40L 64K Verify 装载：`load_ms = 5,804.9 ms`，`2,048` 页连续 KV 占用 `1.25 GiB`（`10 × 2 × 64 MiB`），全量 3-OMC 装载后板上 `MemAvailable` 仍余 **`5.92 GiB`**（`24.54 → 5.92 GiB`）。
- 覆盖至 **`pos = 65,535`（第 `2,047` 页）**，全部上下文 `bad_f16 = 0`，`40L 5-step` `fast_cache=1` vs `cs=0` 在 `1K` 与 `64K` 均 **`tok_diff = 0, feat_bit_diff = 0/16384`**：

| 上下文长度 (`ctx`) | 末尾位置 (`end_pos`) | 40L 稳态单轮 (`steady_ms`) | `part0 (12L)` | `part1 (16L)` | `part2 (12L+head)` | 相对 `cs=0` 节省 (`VERIFY_64K_PARITY`) | `bad_f16` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1,024** | 1,023 | **88.77 ms** | 26.89 ms | 30.22 ms | 30.52 ms | **-50.66 ms** (`140.54 → 89.88 ms`, 0 bit-diff) | 0 |
| **4,096** | 4,095 | **102.00 ms** | 30.63 ms | 35.75 ms | 34.28 ms | — | 0 |
| **8,192** | 8,191 | **122.72 ms** | 37.37 ms | 43.65 ms | 40.39 ms | — | 0 |
| **16,384** | 16,383 | **164.90 ms** | 49.72 ms | 60.76 ms | 53.01 ms | — | 0 |
| **32,768** | 32,767 | **251.11 ms** | 76.12 ms | 94.68 ms | 78.85 ms | — | 0 |
| **65,536** | **65,535** | **419.52 ms** | 125.86 ms | 162.29 ms | 129.97 ms | **-53.31 ms** (`474.25 → 420.94 ms`, 0 bit-diff) | 0 |

### 实测关键结论：`vopt7_64k`（64K + `35+ tok/s`）总结与后续方向
1. **`vopt7_64k` 核心突破**：
   - **算子层（支持最高 128K / 4,096 页）**：`X90VerifyQueryGateNormRope` / `X90VerifyHeadNormRope` 新增逐行动态 RoPE `[M,64]` 模式（主机 FP64 计算、无长度上限，CAModel 64K `cos=1.0000000`）；`X90VerifyFlatAttentionV3` 升级单遍 16 页 L1 KV superblock（`744 KB` L1，KV DRAM 流量减半）+ UB 在线因果掩码（`127.25 KB` UB，彻底消除 2 MiB 64K mask 搬运，CAModel 64K `cos≥0.9999992`）。
   - **运行时层（`DFLASH_FAST_CACHE=1`）**：利用 `SetCacheStatus(1)` + 精准 ARM64 `dc civac` + `EnsureKvPagesClean()`，把 64K `1.25 GiB` KV 与 `30 MiB` GDN 状态的驱动同步开销从 `~52–56 ms` 压至 `0 ms`，使 64K Verify 在 `1024→200` 上非但零退化，反而比原 2K `vopt7`（`cs=0` `30.8–32.5 tok/s`）进一步跃升至 **`35.23–37.47 tok/s`**（含 Draft Prime 达 **`30.53–32.12 tok/s`**），且 3-OMC 严格串行编译全程零 swap（11.5 分钟出齐 3 份）。
2. **后续演进方向**：
   - 将 40L T64 Prefill 与 6L Draft 同步扩展至 64K 上下文（复用同一套动态 FP64 RoPE + 2,048 页 KV 布局与 `DFLASH_FAST_CACHE=1`），实现 Prefill + Draft + Verify 全链路 64K 端到端推理；
   - 将 `draft_w4_head` 融合进 `draft6_inc.omc`（再省 `~2.5 ms/轮` 且减少 1 张 OMC）。
