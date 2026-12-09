# Qwen3.5-35B-A3B DFlash (`T=16`) 冲刺纯 Decode >= 18.0 tok/s 优化计划与本轮实测复盘

- **日期**：2026-12-09
- **分支**：`feature/t16-verify-draft-fast`（基线提交 `8848917`）
- **硬件平台**：KirinX90 CPro (`dav_l300`)，板端序列号 `3QC0124C11000849`，加载前可用物理内存 `~14.7 GB`
- **优化目标**：在保持 `harmony-model-devset` (6Q) 精度无损的前提下，将 40 层 `T=16` DFlash **纯 Decode 吞吐**从基线 **`16.00 tok/s`** 稳定提升至 **`>= 18.0 tok/s`**（即使在热稳态 / 完整 Prefill 之后）。

> **说明**：为保证分支代码完整性和连续性，本轮（`8848917` 之后）的实验性代码修改已全部退回，本文件完整沉淀本轮实测验证过的有效手段、关键根因定位、避坑结论以及下一轮可直接按步骤落地的实施计划。

---

## 1. 目标拆解与耗时缺口分析

以 `T=16` 实测平均接受长度 `mean_emit ≈ 4.6 ~ 4.85 tok/round` 计算：

| 状态 | `avg_draft_ms` | `avg_verify_ms` | 单轮总耗时 | 估算纯 Decode 吞吐 (`mean_emit=4.75`) |
| --- | ---: | ---: | ---: | ---: |
| `4cb8da5` 已提交基线 | `52.33 ms` | `244.78 ms` | `297.11 ms` | `~16.00 tok/s` |
| 本轮实测可复现（冷板 + 组合优化） | `34.71 ~ 35.36 ms` | `234.1 ~ 239.5 ms` | `~269 ~ 275 ms` | `~17.3 ~ 17.6 tok/s` |
| **目标态（稳定 `>= 18.0 tok/s`）** | **`<= 33 ms`** | **`<= 218 ~ 222 ms`** | **`<= 250 ~ 255 ms`** | **`>= 18.6 ~ 19.0 tok/s`** |

要**稳定**站上 `18.0 tok/s`（覆盖热降频波动），需要从 `4cb8da5` 基线合计压缩 **`~42 ~ 47 ms/round`**；其中本轮已验证的优化可立刻收回 **`~25 ~ 30 ms/round`**，剩余缺口约 **`15 ~ 20 ms/round`**。

---

## 2. 本轮实测已验证的关键发现（下一轮优先直接复现）

### 2.1 板端 14.7 GB 内存墙与模型加载顺序（最关键根因）

实测板端 `free -m` 在加载 40L 前可用物理内存仅 **`14,737 MB`**，而 `40L (13 GB) + Draft (0.74 GB) + KV/GDN/head/embed (~1.5 GB)` 总占用 **`~15.2 GB`**。
- 凡是**排在 10 个 `t16_block` 之后加载**的小模型，都会落入高碎片 / swap 压力区，导致显著的性能退化：
  1. **Draft-first 加载顺序**（将 `draft6_inc` + `draft_w4_head` 移到 `load_staged_t16` 之前加载）：
     - `DFLASH_PRIME_MS`：`2,222 ms` → **`1,405 ~ 1,452 ms`**（**-770 ~ -817 ms**）
     - `avg_draft_ms`：`48.45 ms` → **`34.71 ~ 35.36 ms`**（**-13.1 ~ -13.7 ms/round**，单轮最佳 `30.81 ms`）
  2. **`head16` + `commit_gdn20` 前置加载 + 释放闲置 dummy ION tensor**（`cm20` 仅实际使用 `t[0], t[1]` 与 `p==0` 的 15 个输出，释放其余 `75×4 + 15×2` 个未用 `NN_Tensor` 可节省 **`~140 MB`** ION 内存）：
     - `gdn20_npu_ms`：`31.18 ~ 33.32 ms` → **`23.94 ms`**（**-7.2 ~ -9.4 ms/round**）
     - `commit_ms`：`31.02 ~ 32.70 ms` → **`25.50 ms`**
     - `blocks_ms` 同步降至 **`204.84 ms`**

### 2.2 Draft `INPLACE` KV 模式（0 CPU copy + 0 NPU `copyFull`）

- 将 `draft6_inc` 的输入 KV cache tensor `in_t[di_cache[c]]` 直接作为 `out_t[1+c]` 传入 `OH_NNExecutor_RunSync`：
  - 同时跳过每轮 `30 MiB` CPU `slot_copy` 和 `X90DraftCacheWrite` 内部的 `copyFull`。
  - 独立验证（`diag_draft_ip`）：**`0/32768 bit diff`**，单步耗时 `21.17 ms → 14.99 ms`。

### 2.3 Verify 40L 零拷贝 (`zerocopy_40l=1`) + 4 线程 CPU KV/Conv 并行

- 10 个 `t16_block` 共享 `blk[0].t[1..4]`（`pos / eff16 / mask_buf / qlen`），块间 `hidden` 及 `blk[9] -> head16` 直接透传 `NN_Tensor*`：
  - `copy_ms`：`2.69 ms` → **`0.13 ~ 0.17 ms`**。
- CPU KV/Conv/Feat commit 拆分为 4 线程（`[0..3), [3..6), [6..8), [8..10)`）与 NPU `commit_gdn20` 并行：
  - `cpu_parallel_ms`：`11.58 ms` → **`8.08 ms`**（完全被 NPU commit 掩盖）。

### 2.4 `X90Chunk16ReplayRanks` (`commit_gdn20`) 算子重构（独立 2.49× 提速）

- 保持 `block_dim=1, headsPerCore=16`：
  - 删除 ~450 行死代码及未使用的 `beta` load；
  - 32-head `cum`/`Exp` 预计算外提到 head 循环之前只算一次；
  - 两个 16 KB state half 双缓冲（`stage0/stage1` + `seed0/seed1`），消除 32-head 主循环内全部 `PipeBarrier<PIPE_ALL>()`；
  - 新增无分支 `replayStateWY64_Fixed<1..4>`，将 `u` 提升至向量寄存器。
- 独立基准 `ab_commit_gdn20`（2× `commit_gdn20` = 30L）：
  - `n=1`：`16.73 ms → 6.72 ms`（**2.49×**）
  - `n=5`：`22.75 ms → 9.12 ms`（**2.49×**）
  - `n=16`：`30.40 ms → 17.32 ms`（**1.76×**）
  - 精度：`cos = 1.0000000`，`max_abs = 0.00002 ~ 0.00024`，`0 NaN`。
- **关键悬案（下一轮最高优先级金矿）**：
  - 同一份新 `commit_gdn20.omc` 在独立测试 `diag_cm_40l` 中 30L (`n=5`) 仅 **`10.30 ms`**，但在 40L E2E 中前置加载后仍需 **`23.94 ms`**，存在 **`+13.6 ms/round` 的异常额外开销**！解决它几乎单点就能把纯 Decode 推过 `18.0 tok/s`。

### 2.5 `harmony-model-devset` 6Q 精度验证

- 在上述 Tier-1 优化（Draft-first + `INPLACE` + `zerocopy_40l` + 新 `commit_gdn20`）下已跑过 `eval-batch 512`：
  - 5/5 完整结束题目 **100% 正确**（Q4/Q5 含 Prefill+Prime 吞吐达 `17.6 ~ 18.8 tok/s`），Q0 在 512-token 截断前也已给出正确答案 `A. 隋炀帝`。

---

## 3. 本轮避坑结论（明确不再重复试错）

| 实验项 | 实测结果 | 结论 |
| --- | --- | --- |
| **6L Draft W4 量化 (`draft6-w4`)** | 权重 `736 → 235 MB`，但 `avg_draft_ms=41.08 ms`、`df_prime=1799 ms`、`mean_accept=3.234`，全面弱于 FP16 `draft6-fast-v3`（`34.7~35.4 ms`, `1452 ms`, `3.42~3.85`）；且 `DynamicQuant` 在 `(16, 16384)` tiling 失败 | **放弃**；继续保留 FP16 `draft6-fast-v3` |
| **`X90Chunk16ReplayRanks` `block_dim=8`** | KirinX90 单统一核调度下 `n=5/16` 达 `15.65/30.28 ms`，比 `block_dim=1` 慢 **2×** | **放弃**；坚持 `block_dim=1` |
| **`commit_gdn20` 输入输出 in-place alias (`commit_inplace=1`)** | `diag_commit20` 实测 `sep=10.30 ms` vs `inplace=12.48 ms`（alias 触发 HIAI_F 慢路径，慢 **`+2.2 ms`**） | **放弃**；坚持 `commit_inplace=0` ping-pong |
| **CPU KV/Conv 串行化 (`cpu_commit_serial=1`)** | `commit_ms` 从 `30.1~32.7 ms` 恶化至 `42.26 ms` | **放弃**；坚持 4 线程 CPU 并行 |
| **`W13Fused` 非对齐 `Reg::StoreAlign(..., outScP + row)`** | `outScP + row` 步长为 4B（非 32B 对齐），导致 7/8 scale 覆写，`b0` 输出 `cos` 降至 `0.992` | **避坑**：先 `StoreAlign` 到 32B 对齐的 `scp`，再 `V_S` 同步后标量写 `outSc.SetValue(row, scTmp.GetValue(0))` |
| **忘记指定快速 Head 环境变量** | 若漏传 `DFLASH_DHEAD_DIR=vopt-draft-w4-head` 与 `DFLASH_VHEAD_DIR=vopt-lm_head_accept16`，会回退到旧 `13 ms` head，每轮白白多花 **`+12 ms`** | 后续所有脚本及 `dflash_staged_bench.c` 默认值统一指向 `vopt-*` head |

---

## 4. 下一轮分阶段优化实施计划（冲刺 `>= 18.0 tok/s`）

### Phase 1：合入已验证低成本优化 + 攻克 `commit_gdn` 剩余 `+13.6 ms` 悬案
**预期收益：`-30 ~ -38 ms/round`（总耗时 `297 → ~259 ~ 267 ms`，纯 Decode 触达 `17.8 ~ 18.4 tok/s`）**

1. **合入 `dflash_staged_bench.c` 运行时优化**：
   - Draft-first 加载（`dinc` + `dhead` 位于 40L 之前）；
   - `head16` + `cm20` 前置加载（位于 `blk[0..9]` 之前），并销毁 `cm20` 闲置 dummy input/output ION tensor（省 `~140 MB`）；
   - 默认 `DFLASH_DHEAD_DIR=vopt-draft-w4-head`、`DFLASH_VHEAD_DIR=vopt-lm_head_accept16`；
   - 默认 `draft_kv_mode=INPLACE`、`zerocopy_40l=1`、`commit_inplace=0`、`cpu_commit_serial=0`（4 线程）。
2. **合入 `b1` 版 `X90Chunk16ReplayRanks` (`commit_gdn20`)**（保持 `block_dim=1, headsPerCore=16`）。
3. **定向诊断并消除 `commit_gdn20` 的 `+13.6 ms` 异常差值（`23.94 ms` vs `10.30 ms`）**：
   - 排查项 1：在 `commit_fast_all` 内分别打印 `h=0` 与 `h=1` 耗时（验证是否 `h=1` 对应 `blk[5..9]` 落入高地址碎片/swap 页导致慢 2×）。
   - 排查项 2：将 **`blk[0..9]` 的 30 个 GDN state tensor 与 120 个 bundle 输出** 改为**启动时前置统一预分配**（总计仅 `~42 MB`），通过外部 `NN_Tensor*` 绑定给 `blk[0..9]` 和 `cm20`，彻底避免状态张量落入 14.7 GB 内存边缘碎片区，同时避免 `blk[b]` 因 ping-pong 换指针触发 `alternating_1exec` 额外重绑开销。
   - 排查项 3：**将 `2 × commit_gdn20`（各 15L）合并为 `1 × commit_gdn30`（单图 30L）**，省掉 1 次 NPU 调度与 1 套 executor 内存。
   - 排查项 4：在 `x90_chunk16_replay_ranks.cpp` 中，对 `n=5..16` 的 `K_scaled^T @ U`（`[128,16]@[16,128]→[128,128]`）改用 **Cube FP16 `mad`**，消除热稳态 Vector 降频影响，将 30L `n=5..16` 压至恒定 `~8 ~ 10 ms`。

### Phase 2：结构级合并（减少 NPU Graph Dispatch 空泡 + 融合小稠密 MatMul）
**预期收益：`-12 ~ -18 ms/round`（总耗时压至 `<= 245 ~ 250 ms`，纯 Decode 稳破 `18.8 ~ 19.5 tok/s`）**

1. **Verify Block 合并：`10 × 4L` → `5 × 8L`（或 `4 × 10L`）**：
   - 当前每轮 Verify 需调用 `1 (embed16) + 10 (blocks) + 1 (head16) + 2 (commit_gdn20) = 14` 次 `OH_NNExecutor_RunSync`。
   - 宿主机可用内存 `5.5 GB`，导出 `8L`（~2.6 GB 权重，external weight 流式写入）或 `10L` 安全可控；合并后每轮 `RunSync` 降至 `6 ~ 7` 次，直接削减 NPU 图调度空泡及中间 hidden DRAM 往返。
   - 同步把 `embed16` 融合进 `block0`（若 `lm_head` 允许，也可评估 `head16` 与末块合并）。
2. **层内小稠密 MatMul 水平融合（`export_staged40.py`）**：
   - `shared_expert.gate_proj + up_proj`（`[2048→512] × 2 → [2048→1024]`）：全 40L 少 **40 次** kernel launch，且复用同一次输入 `DynamicQuant`；
   - Full-Attention `k_proj + v_proj`（10 处）水平合并；
   - GDN `in_proj_a + in_proj_b`（30 处）水平合并。

### Phase 3：Wave 4 (`vopt4`) 算子精细化修复 + 波形图定向去空泡
**预期收益：`-5 ~ -10 ms/round`（进一步巩固热稳态余量）**

> 背景：本轮 `vopt4-t16_block0` 虽然将单块算子数从 `149 → 135`（消除 2× `PagedCommit16` + 4× `DynamicQuant` + 4× `SwiGLU` + 4× `WeightedExpertSum`），但实测仅快 `-0.3 ms/block`（`19.05 → 18.76 ms`），原因在于 `W13Fused`/`W2Fused` 内部同步停顿抵消了融合收益。

1. **拆解独立 A/B**：先单独测试 **`X90VerifyFlatAttention16V3`**（L1 直接 patch `<=16` 新 K/V slot，消除每轮 20 次 `PagedCommit16` / 80 MiB DRAM 拷贝），保留原 `W13`/`W2`，确认净收益。
2. **修复并优化 `W13Fused` & `W2Fused`**：
   - `W13Fused`：修复 `outScP + row` 32B 对齐 bug（写 `scp` + `V_S` 同步 + `outSc.SetValue(row, ...)`），将 `cos` 恢复至 `>= 0.9995`；
   - `W2Fused`：对 `accRow` 做 2-slot 双缓冲（`accRow[2][1024]`），同 batch 内所有 lane 必属不同 token 且 `nt=0/1` 列区间互斥，零 RAW 冲突，可彻底消除每 MoE 层 256 次串行 `WaitFlag<MTE3_MTE1>` 停顿；
   - **消除 cross-expert 4-way pipeline drain**：去掉 `produceBatch` 末尾的 `WaitFlag<M_MTE2>(0/1)` + `WaitFlag<FIX_M>(0/1)`，改为跨 batch 连续推进 `bCur`/`cSlot`，40L 减少 ~5,600 次 Cube/MTE2 排空。
3. **指令级波形图诊断（按需）**：
   - 如 `b0` 仍卡在 `18 ms` 附近，从 `origin/external/cpro-cann-9.3.0` 检出 `.skills/x90-simulator-waveform/`，使用本机已验证可用的 `bisheng` + `msprof` + `libruntime_camodel.so` 对 `X90VerifyRoutedTop8`、`X90Chunk16PredictRanks` 和 `X90QLinearSmall` 拉取时间轴波形，定向消除 MTE2/Cube/Vector 空泡。

### Phase 4（可选进阶：冲刺 `20 tok/s`）
- **置信度自适应 `T=8 / T=16` 动态切换**：`vopt3 (T=16)` 与 `vopt8 (T=8)` 复用板端同一份 W4 外部权重（零额外磁盘），让 `draft_w4_head` 额外输出 top-1 置信度/margin；低置信度轮次自动走 `T=8`（`-35 ms`），高置信度轮次走 `T=16` 维持 `4.7+ tok/round` 接受率。

---

## 5. 下一轮验收标准与环境备忘

### 5.1 验收标准
1. **单块/单算子 A/B**：`cos >= 0.999`、`0 NaN`，且有明确单次/单轮净加速；
2. **40L 端到端 1024→200 (`dflash` 含完整 Prefill)**：纯 Decode `df_tok_s >= 18.0 tok/s`（同时记录冷板 `dflash-cached` 与热稳态 `dflash` 数据）；
3. **精度回归 (`harmony-model-devset` 6Q, `eval-batch 512`)**：全部完成题目 100% 正确、无退化复读/乱码。

### 5.2 关键环境与命令备忘
- 环境加载：`source /home/zjx/cpro-resources/handoffs/qwen35-dflash-20261207/env.sh`
- 验证目录（宿主机）：`R=/home/zjx/.local/share/cann-x90/validation/verify40-rebuild-20261207-220323`
- 板端目录：`BROOT=/data/local/tmp/verify40-rebuild-20261207-220323`
- Prompt 文件：`/data/local/tmp/dflash_20261130T094947Z_19889_4a3151/engine/input1024.bin`
- OHOS 链接规则：链接 `-lneural_network_core -ldl -lm -lpthread`（勿用 `-lneural_network_runtime`），并在 `main()` 开头 `dlopen("/system/lib64/ndk/libhiai_foundation.so", RTLD_NOW|RTLD_LOCAL)`。
- 基准运行必备环境变量：
  ```bash
  DFLASH_DRAFT_DIR=draft6-fast-v3 \
  DFLASH_DHEAD_DIR=vopt-draft-w4-head \
  DFLASH_VHEAD_DIR=vopt-lm_head_accept16
  ```
- 拉取波形图 skill（需要时执行）：
  ```bash
  git checkout origin/external/cpro-cann-9.3.0 -- .skills/x90-simulator-waveform
  ```
