# KirinX90 40L Qwen3.5-35B-A3B DFlash（T=16）进一步提速优化路线图

- **日期**：2026-12-09
- **分支**：`feature/t16-verify-draft-fast`
- **基线版本**：`T=16` 定案最快版（`vopt3-fast` + `draft6-fast-v3` + `vopt-draft-w4-head` + `vopt-lm_head_accept16`）
- **当前实机基线**：单轮 `297.11 ms`（40L Verify `244.78 ms` + 6L Draft `52.33 ms`），平均净产出 `4.738 tok/轮` → **纯 Decode `16.00 tok/s`**（含 Draft Prime `13.54 tok/s`）
- **硬件天花板参考**：KirinX90 CPro 实测持续 DRAM 读带宽上限 ~50–52 GB/s；40L Verify 有效权重读量约 7.0–7.8 GB（纯读带宽下限 ~140–155 ms），距离物理天花板仍有 **`~80–100 ms/轮`** 的可工程化优化空间。

---

## 一、当前单轮耗时解剖（含 Draft 独立 `32.5 ms` → 联跑 `52.3 ms` 根因）

| 组件 | 当前实测耗时 | 占比 | 关键瓶颈定位 |
|---|---:|---:|---|
| 40L Verify — `embed16` | `1.56 ms` | 0.5% | 独立子图调度开销 |
| 40L Verify — `10 × 4L blocks` | `200.07 ms` | 67.3% | MoE 中间激活 GM 往返、10 次子图调度气泡、GDN 软件模拟浮点 |
| 40L Verify — `lm_head_accept16` | `7.11 ms` | 2.4% | 已近硬件带宽上限（独立 `5.88 ms`，热态 `7.11 ms`） |
| 40L Verify — `commit_gdn20` + CPU KV/Conv | `33.35 ms` | 11.2% | **严重异常**：仅 60 MB 读写却耗时 33 ms（`block_dim=1` + 30,720 次 `PipeBarrier`） |
| 40L Verify — 块间 `copy_ms` | `2.69 ms` | 0.9% | 重复写 10 次 `mask_buf`（1.28 MB）+ 块间 `hidden` `slot_copy` |
| 6L Draft — `core_ms` | `45.36 ms` | 15.3% | **含 12×2.5 MiB = 30 MiB CPU `slot_copy` + NPU 30 MiB `copyFull` + 热态降频** |
| 6L Draft — `head_ms` | `6.98 ms` | 2.3% | 已近带宽上限（独立 `5.57 ms` / 47.8 GB/s，联跑热态 `+25%`） |
| **合计（单轮）** | **`297.11 ms`** | **100%** | **纯 Decode `16.00 tok/s`（`4.738 tok/轮`）** |

### 附：为什么 6L Draft 独立测 `26.9 / 32.5 ms`，联跑变成 `52.3 ms`？
1. **CPU 端每轮硬拷贝 30 MiB KV Cache（约 `+10–12 ms`）**：
   - `targets/cpro/scripts/t16-fast/dflash_staged_bench.c`（L1137、L1102）在 `core_ms` 计时区间内对 12 个 `[1, 1280, 8, 128]` FP16 KV Cache 逐个执行单线程 `slot_copy`（30 MiB 读 + 30 MiB 写 = 60 MiB DRAM 流量 + 24 次 `DMA_BUF_IOCTL_SYNC`）。
   - 交叉验证：Draft Prime 连续跑 64 次（无 40L 干扰、平均 `total_ctx` 更短），每次平均就高达 `2258.4 / 64 = 35.29 ms`（比独立 `ab_draft6` 的 `26.89 ms` 多 `+8.4 ms`）。
2. **40L 满载联跑后的热态降频 + SLC 冷缓存效应（约 `+7–9 ms`）**：
   - 几乎无拷贝的 `draft_w4_head` 从独立 `5.57 ms` 变为联跑 `6.98 ms`（**+25.3%**）；同等比例作用在 `26.89 ms` 主干上约增加 `+6–8 ms`（联跑内 `ROUND 04` 曾低至 `39.34 ms`，`ROUND 30` 波动至 `64.11 ms`）。

---

## 二、第一梯队：低风险立竿见影（不改权重，预计省 `35–42 ms/轮` → `~18.1–18.6 tok/s`）

### 优化 1：消除 Draft 30 MiB KV Cache 的“CPU + NPU 双重全量拷贝”
- **预计收益**：**`-12 ~ -15 ms/轮`**（同时 Draft Prime `2.26 s → ~1.5 s`）
- **涉及文件**：
  - `targets/cpro/scripts/t16-fast/dflash_staged_bench.c`（L1102、L1137）
  - `targets/cpro/ops/draft-fast/op_kernel/x90_draft_cache_write.cpp`（L63–L64）
  - `targets/cpro/scripts/t16-fast/export_draft6_fast.py`
- **问题定位**：
  - CPU 端每轮 `slot_copy` 搬运 60 MiB；
  - NPU 端 `x90_draft_cache_write.cpp` L63–L64 因 NNRT 输入/输出 tensor 地址不同（`k_in != k_out`），又执行 `copyFull` 再搬运 60 MiB；
  - 实际每轮仅新增 `vl ≤ 16` 行（12 个张量总计仅 **384 KB**），有效数据占比仅 `0.6%`，白白浪费 120 MiB 带宽。
- **具体做法**：
  - **快路径（纯 Runtime，无需重编译 `.omc`）**：在 `dflash_staged_bench.c` 中对 12 个 KV Cache 改为双缓冲指针乒乓交换（类似 `t1_block` 和 `commit_gdn20` 的 ping-pong executor/tensor 策略），先直接省掉 CPU 端 `~10–12 ms`。
  - **彻底根治（算子+图微调）**：不再让 `draft6_inc` 输出 12 个全量 30 MiB KV Cache，改为只输出每层新增的 12 个小切片 `[1, 16, 8, 128]`（共 384 KB），由 CPU 原地写入 `kc0..vc5` 的 `[ctx_start : ctx_start + ctx_valid]` 区间（耗时 `<0.1 ms`），彻底删除 `X90DraftCacheWrite` 的 `copyFull` 60 MiB 搬运；完成后还可免费把 Draft KV 容量从 1280 扩到 2048 且零额外拷贝代价。

### 优化 2：重构 GDN Commit 核 `X90Chunk16ReplayRanks`
- **预计收益**：**`-20 ~ -25 ms/轮`**（`commit_ms` 从 `33.35 ms → ~8–10 ms`）
- **涉及文件**：
  - `targets/cpro/ops/verify-vopt/op_kernel/x90_chunk16_replay_ranks.cpp`（L479–L566）
  - `targets/cpro/ops/verify-vopt/op_host/ops_vopt.cpp`（L97–L99）
  - `targets/cpro/scripts/t16-fast/dflash_staged_bench.c`（L420–L562）
- **问题定位**：
  - 30 层 GDN 状态总大小仅 30 MB（读 30 MB + 写 30 MB = 60 MB，理论带宽下限仅 `1.2 ms`），但实测 `gdn20_npu_ms = 38.22 ms`、`commit_ms = 33.35 ms`，效率不足硬件理论的 1/10。
  - 代码中的三大硬伤：
    1. `tile_rep` 写死了 `block_dim = 1`（而隔壁同类算子 `X90Chunk16PredictRanks` 实测 `block_dim = 8` 明显更快）；
    2. L553–L564 把每 head 32 KB 的 `seedGM` 拆成 8 次 4 KB 串行搬运，每块前后都插 `PipeBarrier<PIPE_ALL>()`，单 head 高达 32 次全管线停顿，30 层累计 **30,720 次 `PipeBarrier`**，且相邻 head 间零双缓冲；
    3. `replayStateWY` 用 Vector 逐通道串行做 $128 \times 128$ 秩-$n$ 更新 `S = gEnd * S + K_scaled^T @ U`，未使用 Cube 单元。
- **具体做法**：
  1. 在 `x90_chunk16_replay_ranks.cpp` 中将 `seedGM` 改为整块 32 KB 一次 `DataCopy` + 相邻 `vh` 双缓冲（MTE2/V/MTE3 流水重叠），消除 32 次 `PipeBarrier<PIPE_ALL>()`；
  2. 利用 Cube FP16 直接计算 `delta = K_scaled^T @ U`（$128 \times 16 \times 128$），Vector 只做 `S = gEnd * S + delta`；
  3. 实机 A/B `block_dim = 8` vs `1`；
  4. 将 `commit_fast_all` 中的并行 CPU KV/Conv 线程（当前 `cpu_parallel_ms = 11.58 ms`）从 2 线程扩到 4 线程，压到 `~5–6 ms`，确保不拖住 NPU。

### 优化 3：消除 40L 块间冗余拷贝与重复写 `mask_buf`
- **预计收益**：**`-2.0 ~ -2.5 ms/轮`**（`copy_ms` 从 `2.69 ms → ~0.2 ms`）
- **涉及文件**：`targets/cpro/scripts/t16-fast/dflash_staged_bench.c`（L585–L596）
- **具体做法**：
  - 当前每轮把完全相同的 `mask_buf`（`16 × 2048 × 4 B = 128 KB`）重复 `slot_write` 给 10 个 block（1.28 MB + 10 次 `DMA_BUF_SYNC`），且块间 `hidden`（64 KB）也在做 `slot_copy`；
  - 改为 10 个 block 共享同一个 `mask_buf` `NN_Tensor*`（每轮只写 1 次），并将前一块的输出 `hidden` `NN_Tensor*` 直接传入下一块（配合指针探针或 ping-pong）。

---

## 三、第二梯队：模型量化、子图合并与算子融合（预计再省 `35–50 ms/轮` → `~21.5–23.0 tok/s`）

### 优化 4：6L Draft 权重从 FP16 量化为 W4 / W8（严格无损于 Target 输出）
- **预计收益**：在优化 1 基础上再省 **`-15 ~ -20 ms/轮`**（Draft 总耗时压进 `15–20 ms`，Draft Prime 压进 `< 0.8 s`）
- **涉及文件**：`targets/cpro/scripts/t16-fast/export_draft6_fast.py`、复用 `targets/cpro/ops/verify-vopt/op_kernel/x90_dflash_block_linear.cpp`
- **原理与做法**：
  - 当前 `draft6-fast-v3` 权重是 **FP16（771.8 MB）**，单读权重就锁死了 ~16–20 ms 物理下限；
  - 投机解码中 Draft 量化**完全不改变 Target 模型的数学输出分布（严格无损）**，只可能极轻微影响 `mean_accept`；
  - 直接复用 Verify 侧已经验证且跑出 `47.8 GB/s` 带宽的 W4 `X90DFlashBlockLinear`（per-group=256，或 W8 per-channel）替换 `draft6-fast` 的 `CustomMatmul`，权重体积从 `771.8 MB` 压缩至 **~193 MB（W4）** 或 **~386 MB（W8）**，纯读权重下限骤降至 `~4 ms`（W4）。

### 优化 5：40L 子图合并（`10 × 4L` → `2 × 20L` 或 `4 × 10L`）
- **预计收益**：**`-8 ~ -15 ms/轮`**
- **涉及文件**：`targets/cpro/scripts/t16-fast/export_staged40.py`、`dflash_staged_bench.c`
- **原理与做法**：
  - 当前每轮 Verify 要做 `1 embed + 10 blocks + 1 head + 2 commit = 14 次 OH_NNExecutor_RunSync`，每次跨子图均有 NPU 图启动/收尾同步气泡（约 0.8–1.5 ms/次）；
  - 在编译主机内存与板端运行内存允许的范围内，将 `10 × 4L` 合并为 `2 × 20L`（或 `4 × 10L`），将 `embed16` 与 `lm_head_accept16` 分别融进首尾图，并将 `2 × commit_gdn20` 合并为单次 `commit_gdn30`，总调度次数从 14 次压至 3–4 次。

### 优化 6：40L Verify 算子层深度融合与去冗余
- **预计收益**：**`-10 ~ -20 ms/轮`**
- **涉及文件**：
  - `targets/cpro/ops/verify-vopt/op_kernel/x90_verify_routed_top8.cpp`
  - `targets/cpro/ops/verify-vopt/op_kernel/x90_chunk16_predict_ranks.cpp`（L28–L153）
- **具体做法**：
  1. **MoE 尾声融合**：当前 40 层 MoE 每层按 `W13 → SwiGlu → DynamicQuant → W2 → WeightedExpertSum` 执行（5 个独立算子 + 4 次中间激活 GM 往返）；可将 `SwiGLU + DynamicQuant` 融进 `X90VerifyRoutedTop8(W13)` 尾声直接输出 INT8 激活与 token scale，再将 `WeightedExpertSum` 融进 W2 写回阶段，40 层共削减 **120 次算子启动 + 全部 MoE 中间激活 GM 流量**。
  2. **清理 `X90Chunk16PredictRanks` 的软件模拟浮点**：该核 L28–L153 仍保留着为了 CPU bit-exact 编写的 64-bit 软件模拟 `GdrFma` / `GdrCorrectQuotient` / `GdrReferenceDecay`；替换为硬件向量 `Exp / Div / Sqrt`（`ReplayRanks` 已验证硬件 `Exp` 精度满足端到端要求），可减少 30 层 GDN 预测的标量瓶颈。

---

## 四、第三梯队：算法与系统调度协同（预计再提 `+1.5–2.5 tok/s` → `~23–25 tok/s`）

### 优化 7：基于 Draft 置信度的自适应 `T=8 / T=16` 动态切换
- **依据**：此前 `T=8` 消融实测证明，固定 `T=8` 单轮能省 **~35 ms**（`297.1 → 264.7 ms`），输在截断了高命中轮次（原 `T=16` 多轮命中 15/15）；而在低命中轮次（accepted=0..3），跑 `T=16` 白白多算了大量路由专家。
- **具体做法**：
  - `vopt3 (T=16)` 与 `vopt8 (T=8)` 共享磁盘与内存中的**同一份 W4 外部权重**（额外内存占用极小）；
  - 让 `draft_w4_head` 同时输出前 8 个候选 token 的 Top-1 置信度/概率（或熵），低于阈值时本轮调用 `T=8` Verify 省 ~35 ms，高于阈值时调用 `T=16` Verify 吃满 15/15 长接受，兼顾高吞吐与高净产出。

### 优化 8：异构流水重叠（NPU / CPU Overlap）
- 将上一轮 `commit_fast_all` 的 4 线程 CPU KV/Conv 更新与 `out_feats` 抽取、下一轮 `new_ctx` / `mask_buf` 准备，完全重叠在 NPU `commit_gdn` 执行窗口内，消除一切串行 CPU 暴露时间。

---

## 五、分阶段收益与验收里程碑总表

| 阶段 | 包含优化项 | 单轮耗时预估 | 纯 Decode 吞吐预估 | 精度/风险等级 | 建议验收标准 |
|---|---|---:|---:|---|---|
| **基线（当前）** | `vopt3-fast` + `draft6-fast-v3` | `297.1 ms` | **`16.00 tok/s`** | 已验收 | `harmony-model-devset` 4/4 完成题 100% 正确 |
| **第一梯队** | #1 Draft 零拷贝 KV + #2 重构 `ReplayRanks` + #3 块间零拷贝 | `~255–262 ms` | **`~18.1–18.6 tok/s`** | 低风险（数学等价） | 200-tok 输出与基线高度一致、`mean_emit ≥ 4.7` |
| **第二梯队** | #4 Draft W4 量化 + #5 `2×20L` 合并 + #6 MoE 融合 / 去软件浮点 | `~205–220 ms` | **`~21.5–23.0 tok/s`** | 中低风险（Draft W4 严格无损 Target） | 40L 精度 `cos ≥ 0.99`、`devset` 满分、`mean_emit ≥ 4.5` |
| **第三梯队** | #7 自适应 `T=8/T=16` + #8 异构重叠 | `~190–205 ms` | **`~23–25 tok/s`** | 算法调参 | `devset` 满分且长文本吞吐稳定超 `23 tok/s` |
