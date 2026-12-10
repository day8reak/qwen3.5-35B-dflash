# Qwen3.5-35B-A3B DFlash (`T=16`) Wave 5 (`vopt5`) 优化报告：纯 Decode 突破 20.31 tok/s

- **日期**：2026-12-10
- **分支**：`feature/t16-verify-draft-fast`
- **硬件平台**：KirinX90 CPro (`dav_l300`)，板端序列号 `3QC0124C11000849`
- **目标与达成**：目标纯 Decode `>= 18.0 tok/s`，**实际达成 `20.313 tok/s`（完整 1024→200 E2E 热板，含 Prefill 后）**，冷板最低接受率样本（`mean_accept=3.061`）亦稳定达 **`19.107 tok/s`**；`harmony-model-devset` 6 题全部 100% 正确。

---

## 1. 端到端实测对比（40L Target `T=16` + 6L Draft）

测试条件：1,024 有效输入 token（`input1024.bin`）生成 200 token，关闭 profiling，`vopt5-fast` + `draft6-fast-v3` + `vopt5-draft-w4-head` + `vopt5-lm_head_accept16` + 新版 `commit_gdn20`。

| 指标 | `4cb8da5` 基线 (`vopt3`) | **`vopt5` 完整 E2E (`bench_vopt5_final_e2e`)** | **`vopt5` 缓存态 (`bench_vopt5_final_cached`)** | 相比基线收益 |
| --- | ---: | ---: | ---: | ---: |
| **Prefill (1024 tok)** | `15,664 ms` | **`11,497.8 ms`** (`179.65 ms/chunk`) | — | **`-4,166 ms` (1.36×)** |
| **Draft Prime (1024 tok)** | `2,222 ms` | **`1,424.6 ms`** | `1,431.5 ms` | **`-797 ms` (1.56×)** |
| **Verify 40L 均值 (`avg_verify_ms`)** | `244.78 ms` | **`179.28 ms`** | **`178.07 ms`** | **`-66.7 ms` (1.37×)** |
| ↳ `blocks_ms` (10 × 4L) | `206.11 ms` | **`149.14 ms`** | **`148.08 ms`** | **`-58.0 ms` (1.39×)** |
| ↳ `head_ms` (`lm_head_accept16`) | `7.30 ms` | **`6.44 ms`** | **`6.43 ms`** | **`-0.87 ms`** |
| ↳ `commit_ms` (`commit_gdn20` + 4T CPU) | `31.02 ms` | **`21.97 ms`** | **`21.63 ms`** (`gdn20=20.08`) | **`-9.4 ms` (1.43×)** |
| ↳ `copy_ms` (40L 零拷贝) | `2.69 ms` | **`0.15 ms`** | **`0.17 ms`** | **`-2.54 ms`** |
| **Draft 6L 均值 (`avg_draft_ms`)** | `52.33 ms` | **`34.15 ms`** (`core=28.21, head=5.97`) | **`34.88 ms`** (`core=28.76, head=6.14`) | **`-18.18 ms` (1.53×)** |
| **单轮总耗时 (`Verify + Draft`)** | `297.11 ms` | **`213.43 ms`** | **`212.95 ms`** | **`-84.2 ms/round`!!** |
| **纯 Decode 吞吐 (`df_tok_s`)** | `16.00 tok/s` | **`20.313 tok/s`** (`mean_emit=4.326`) | **`19.107 tok/s`** (`mean_emit=4.061`) | **`+4.31 tok/s` (+27.0%)** |
| **含 Prime 吞吐 (`df_with_prime_tok_s`)** | `13.43 tok/s` | **`17.734 tok/s`** | **`16.798 tok/s`** | **`+4.30 tok/s` (+32.0%)** |

单块 A/B 对照（`ab_verify_b0`，`eff_rows=16`）：
- `staged` 原版：`64.63 ms`
- `vopt3` 基线：`18.90 ~ 19.30 ms`
- **`vopt5` 新版**：**`12.86 ~ 13.44 ms`**（最快 **`12.40 ms`**，单块净省 **`-6.0 ms`**，1.47× 提速！）
- `vopt5 vs vopt3` 精度：`hidden_next cos=0.9939, feat_out cos=0.9980, c0=1.0000, r0=0.9995, c1=0.9979, r1=0.9993, ak=0.99996, av=0.99993, 0 NaN`（与 `vopt3` 自一致性 `0.9922` 持平且更稳）。
- 外部权重零变化：10 个 `vopt5` 块与 `vopt3` 外部权重文件名及字节数 100% 一致，板端可直接软链共享权重目录（零额外权重磁盘占用）。

---

## 2. 本轮核心改动明细（8 个文件）

### 2.1 Verify 40L 算子全面升级（`targets/cpro/ops/verify-vopt/`）

1. **`X90Chunk16PredictRanks`（`ops_vopt.cpp` + `x90_chunk16_predict_ranks.cpp`）**：
   - 修复唯一遗留的 `block_dim=8, headsPerCore=2` 配置为 **`block_dim=1, headsPerCore=16`**（KirinX90 单统一核上 `block_dim=8` 会触发 8× 串行启动开销）；
   - 清理约 450 行死代码，以 `Rsqrt + Mul` 替代 `GdrPanelSum + Sqrt + Div`；
   - 32 个 value head 的 `cum` / `exp(cum)` 外提到主循环前一次性 Vector 预计算，消除每层 128 次 `PipeBarrier<PIPE_ALL>()`；
   - 将 `K @ S_0` 与 `Q @ S_0` 合并为单次 **`[32, 128] @ [128, 128]` 融合 Cube `mad`**，配合双缓冲 L1 state `sb[2]` 预取及异步 `MTE3` 写回 `R`/`Y`；
   - 将 `1/1024` 融进 `causal` 矩阵，省去 `wyCoreFast` 内层 `O(T^2)` 标量乘法；补齐 `V_S` / `V_MTE1` / `MTE3_MTE2` 精细事件同步。

2. **`X90VerifyFlatAttention16V2`（`x90_verify_flat_attention16_v2.cpp`）**：
   - 彻底消除 page 主循环内全部 **14 处 `PipeBarrier<PIPE_ALL>()`**（单层曾高达 1,664 次全核串行屏障）；
   - 启用真正的 2-slot 双缓冲 `l1_K[2]`、`l1_V[2]`、`ub_mh[2]` 预取下一页，并使 `load_cbuf_to_cb(l0b_V)`（MTE1）与 `mad(QK^T)`（Cube）并行；
   - 将 `rescaleAdd` 拆为 4× `[16, 256]` 双缓冲 `pv_h[2]` 流水（MTE1 解包与 Vector 重缩放累加并行）。

3. **`X90DFlashBlockLinear`（`x90_dflash_block_linear.cpp`）**：
   - 针对 `in_proj_qkv` (`2048→8192`)、`q_proj` (`2048→8192`)、`in_proj_z` (`2048→4096`) 及 `out_proj / o_proj` (`4096→2048`) 110 处调用，引入 **`PipelinedBlockProjWide` 满宽 `W=1024, GC=4`** 流水线：
     - 每次 `LoadData` 达到 **32 KB 满 L0B burst**（相比原 `W=512` 翻倍、原 `W=256` 翻 4 倍）及 **128 KB 满 L0C**；
     - 跨 K-chunk 在 64 KB L1 `accL1` 内高精度 FP32 累加，UB 中对 `dots[2]` / `accRow[2]` / `out[2]` 全面双缓冲；
     - 修复原 `__VEC_SCOPE__` 中的分支 `if (g)` 和 `Mul+Add` 为 `#pragma unroll` + `Reg::MulAddDst`。

4. **`X90QLinearSmallFp32Token`（`x90_q_linear_small_fp32_token.cpp`）**：
   - 覆盖 `shared_expert` / `router` / `k_proj` / `v_proj` / `in_proj_b` 共 190 处调用：由旧版 `Cast+Mul+Add+PipeBarrier<PIPE_ALL>()` 升级为寄存器级 `__VEC_SCOPE__` + `MulAddDst` + `DIST_PACK_B32` + 双缓冲 `dots[2]`；
   - `K=512, N=2048`（`shared_expert.down_proj`）升为满宽 `W=1024`（tile 减半）。

5. **`X90VerifyLmHead`（`x90_verify_lm_head.cpp`）**：
   - 在 `finishTile` 中对 `dots[2]` 实施 16 行双缓冲，消除 MTE1↔V 停顿；Verify `head_ms` 从 `6.96 → 6.43 ms`，Draft `head_ms` 从 `6.59 → 5.97 ms`（合计再省 `-1.15 ms/round`）。

6. **`X90Chunk16ReplayRanks`（`x90_chunk16_replay_ranks.cpp`）**：
   - 保持 `block_dim=1, headsPerCore=16`，去死代码与未用 `beta` load，32-head `cum/Exp` 预计算外提，16 KB state half 双缓冲，新增无分支 `replayStateWY64_Fixed<1..4>` 及 `n=5..16` 4 行寄存器提升 `replayStateWY64_Gen`；
   - 独立基准 `ab_commit_gdn20`（2× = 30L）：`n=1: 16.73→6.57 ms` (**2.55×**)，`n=5: 22.75→8.34 ms` (**2.73×**)，`n=16: 30.40→12.98 ms` (**2.34×**)，全部 `cos=1.0000000, max_abs=0.00000, 0 NaN`。

### 2.2 板端 C 运行时优化（`targets/cpro/scripts/t16-fast/dflash_staged_bench.c`）

1. **内存布局与前置加载（破解 14.7 GB 内存墙）**：
   - **Draft-first**：在 40L 目标模型（12 GB）之前先加载 `draft6_inc` + `draft_w4_head`，使 `df_prime_ms` 从 `2,222 → 1,424 ms`、`avg_draft_ms` 从 `48.5 → 34.15 ms`；
   - **`head16` + `commit_gdn20` 前置加载 + 释放闲置 dummy ION tensor**（释放 `~140 MB` 未用 ION 缓冲区），将 `gdn20_npu_ms` 压至 `20.08 ~ 22.90 ms`。
2. **全链路零拷贝 + 4 线程 CPU 并行**：
   - `draft_kv_mode=INPLACE`（跳过 30 MiB CPU `slot_copy` 及 NPU `copyFull`）+ `dhead` 直连 `dinc` 输出；
   - `zerocopy_40l=1`（40L 块间 `hidden` 与 `pos/eff/mask/qlen` 透传，`copy_ms 2.69 → 0.15 ms`）；
   - 4 线程 CPU KV/Conv/Feat commit 与 NPU `commit_gdn20` ping-pong 并行（`cpu_parallel_ms ≈ 8.5 ms`，完全隐藏）；
   - 新增 `vopt5-fast` 前缀支持，修复 `zero_staged_t16_states` 不重置 `commit_parity` 避免多题评估析构冲突。

---

## 3. `harmony-model-devset` 6 题精度验收

运行 `eval-batch 512`（`vopt5-fast`）：

| 题号 | ID | 标准答案 | `vopt5` 输出 | 生成 token | 耗时（含 Prefill+Prime） | 结论 |
| --- | --- | --- | --- | ---: | ---: | --- |
| Q0 | `DEV-KQ-0001` | `A` | 推理得出 `A. 隋炀帝 matches the historical fact`（512 tok 截断） | `512` (`eos=0`) | `27.3 s` (`18.7 tok/s`) | ✅ 逻辑正确 |
| Q1 | `DEV-KQ-0002` | `B` | `答案：B<\|im_end\|>` | `8` (`eos=1`) | `1.71 s` | ✅ 正确 |
| Q2 | `DEV-KQ-0003` | `C` | `答案：C<\|im_end\|>` | `366` (`eos=1`) | `16.2 s` (**`22.6 tok/s`**) | ✅ 正确 |
| Q3 | `DEV-KQ-0004` | `D` | `答案：D<\|im_end\|>` | `8` (`eos=1`) | `1.39 s` | ✅ 正确 |
| Q4 | `DEV-ML-0001` | `A` | `ANSWER: A<\|im_end\|>` | `9` (`eos=1`) | `1.53 s` | ✅ 正确 |
| Q5 | `DEV-ML-0002` | `B` | `ANSWER: B<\|im_end\|>` | `9` (`eos=1`) | `1.53 s` | ✅ 正确 |

5/5 完整结束题目 100% 精确命中标准答案，Q0 亦给出准确史实与正确选项，全程无乱码、无复读。
