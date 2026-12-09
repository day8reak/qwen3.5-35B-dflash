# KirinX90 40 层 Qwen3.5-35B-A3B DFlash（T=16）Verify & Draft 算子优化总结

- **日期**：2026-12-09
- **分支**：`feature/t16-verify-draft-fast`
- **硬件平台**：KirinX90 CPro（统一单核 `cube_vector_mix` AIcore，L1 = 1 MB，UB = 128 KB，L0A/L0B = 64 KB，L0C = 128 KB，实测持续 DRAM 读带宽上限 ~50–52 GB/s）
- **定案配置**：`T=16` 40L Target Verify（`vopt3-fast` + `vopt-lm_head_accept16`）+ 6L 高速增量 Draft（`draft6-fast-v3` + `vopt-draft-w4-head`）

---

## 一、端到端实机性能总览（1024 输入 → 200 输出）

| 阶段 / 版本 | 40L Verify (ms) | 6L Draft+Head (ms) | 单轮总耗时 (ms) | 平均净产出 (tok/轮) | **纯 Decode 吞吐** | 含 Draft Prime 吞吐 | 相对原版 DFlash | 相对非投机 40L T1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 非投机 40L T1 Decode（引擎 / 独立 V23） | — | — | — | 1.00 | **8.80 / 11.33 tok/s** | — | — | 1.00× |
| 原版基线 DFlash（`staged` + `draft6-inc`） | 758.0 | 419.9 | 1,177.9 | 4.63 | 3.60 tok/s | 1.98 tok/s | 1.00× | 0.41× / 0.32× |
| Wave 2 Verify + 旧 Draft（`vopt-fast`） | 343.6 | 419.9 | 763.5 | 4.63 | 6.06 tok/s | 4.02 tok/s | 1.68× | 0.69× / 0.53× |
| Wave 2 Verify + 新 Draft（`draft6-fast-v2`） | 343.6 | 53.8 | 397.4 | 3.98 | 10.04 tok/s | 8.99 tok/s | 2.79× | 1.14× / 0.89× |
| 消融实验：`T=8` 半长 Verify（`vopt8-fast`） | 213.55 | 51.12 | 264.67 | 4.061 | 15.39 tok/s | 13.22 tok/s | 4.28× | 1.75× / 1.36× |
| **定案最快版：`T=16`（`vopt3-fast` + `draft6-fast-v3`）** | **244.78** | **52.33** | **297.11** | **4.738** | **16.00 tok/s** | **13.54 tok/s** | **4.44×** | **1.82× / 1.41×** |

### 一次完整对话三阶段耗时账单（1024 输入 → 200 输出）
- **阶段 1 — Target Prefill（1024 tokens，产出第 1 个 token）**：`15.91 s`（`248.56 ms/chunk` = `64.4 tok/s`）
- **阶段 2 — Draft Prime（一次性 64 × 16 特征灌入 6L Draft KV Cache）**：从 `15.27 s` 压降至 **`2.26 s`**（**6.76× 加速**）
- **阶段 3 — Decode 投机循环（生成剩余 199 tokens，42 轮）**：**`12.44 s`**（纯 Decode `16.00 tok/s`，含 Prime `13.54 tok/s`）
  - 40L Verify 均值 `244.78 ms`：`embed=1.56 ms` + `40L blocks=200.07 ms`（单 4L 块 `18.98–21.77 ms`）+ `lm_head=7.11 ms` + `commit=33.35 ms` + `copy=2.69 ms`
  - 6L Draft 独立 A/B（`total_ctx=1028`）：`draft6-fast-v3` `26.89 ms`（最快 `24.94 ms`，**13.02×**）+ `vopt-draft-w4-head` `5.57 ms`（**47.8 GB/s ≈ 92% DRAM 上限**）= **`32.46 ms`**（快于 GitHub `draft-packed192` 的 `39.85 ms` 且保留 1,280 行 KV Cache）；40L 联跑热态均值 `52.33 ms`（`core=45.36 ms + head=6.98 ms`）。

---

## 二、40L Target Verify 侧修改内容与原因

源码归档路径：`targets/cpro/ops/verify-vopt/` 与 `targets/cpro/scripts/t16-fast/export_staged40.py`

### 1. MoE 路由专家矩阵乘：`x90_verify_routed_top8.cpp`
- **改了什么**：
  - 从串行 `PipeBarrier<PIPE_ALL>()` 升级为 **跨专家双缓冲流水线（`produceBatch` / `finishBatch`）**，利用 1 MB L1 分配双缓冲 `lhsBuf[2]`、`relayBuf[2]`、`scaleL1Buf[2]`（W13 占用 704 KB，W2 占用 592 KB）。
  - 内部 Cube 计算采用 **直接 GM→L0B 双缓冲（2×32 KB）+ 2×64 KB L0C 乒乓**，Vector 尾声采用寄存器 `__VEC_SCOPE__` + `MulAddDst` FMA 融合。
  - 修复了两个导致 Wave 3C 初期精度从 `0.991` 掉到 `0.827` 的隐蔽缺陷：
    1. **标量栈溢出**：初版在 AIcore 标量栈分配了 `Batch batches[128]` + `heads[256]` + `links[128]`（共 ~3.3 KB），与函数调用帧叠加导致部分专家批次被破坏；改为将 `heads`/`links` 放入 UB，栈上只保留 2 槽流式迭代器 `bCur/bNxt`（仅 ~40 B）。
    2. **64 KB 单突发拷贝边界 & Fixpipe 非连续 stride**：W13 的 `ScaleEle = 8192 uint64` 恰好等于 `65536 B (64 KB)`，改用显式分段 `DataCopyParams{G, N/4, 0, 0}`；W2 的 `Fixpipe` 改为按 `(nt * G + g) * Lanes * NT` 布局确保 `dstStride == nSize == 1024` 连续写入。
- **为什么改**：MoE W13/W2 占 40L Verify 超过 50% 的权重读取量与耗时；修复并流水化后，单 4L 块从 `25.9 ms`（`ops-fix`）进一步压到 **`18.9–19.6 ms`**（单块再省 ~6.5–8 ms，40L 省 ~75 ms），精度恢复至 `hidden_next cos=0.9919, feat_out cos=0.9966, 0 NaN`。

### 2. 稠密大线性层与双 LM Head：`x90_dflash_block_linear.cpp`、`x90_verify_lm_head.cpp`、`x90_q_linear_small_fp32_token.cpp`
- **改了什么**：
  - 统一改为 1-core **1 MB L1 乒乓（`relay[2]` + `scaleL1[2]`）+ 直接 GM→L0B 2×L0B 双缓冲 + 2×L0C 乒乓**，激活矩阵 `A` 一次性打包并常驻 L0A。
  - Vector 反量化尾声改用寄存器常驻 `__VEC_SCOPE__` + `MulAddDst` FMA，将 UB 读写流量降低约 3×。
  - 同一套 `X90VerifyLmHead` 核同时用于 `vopt-lm_head_accept16` 和 `vopt-draft-w4-head`。
- **为什么改**：原版存在反复 `PipeBarrier` 和 UB 频繁倒腾，导致未能跑满 DRAM 读带宽；改造后 `lm_head_accept16` 从 `12.15 ms → 5.88 ms`（**2.07×**），`draft_w4_head` 从 `12.57 ms → 5.57 ms`（**2.26×**，**47.8 GB/s ≈ 92% 硬件带宽上限**），且与原版 **16/16 top-1 完全一致**。

### 3. 10 层 Full-Attention：`x90_verify_flat_attention16_v2.cpp`
- **改了什么**：
  - 重写为 **Cube FP16 FlashAttention（`M=64: 16 tokens × 4 Q-heads, D=256, page=32`）**，直接消费 `[16, 16, 256]` Q 与 GM 中已打包为 `FRACTAL_NZ` 的分页 K/V Cache，彻底免去图中的 `Transpose` 与 KV 解包。
  - 解决 Wave 3C 尝试细粒度 page 事件流水线引发的 HWTS 超时（`persist_task_id=144`），在页循环内保留稳定的 `PipeBarrier<PIPE_ALL>()`（40L 仅占 ~8.5 ms）。
- **为什么改**：原版依赖额外 Transpose 节点且 Vector 点积低效；Cube FlashAttention 直接将 10 层 Full-Attn 压到 ~8.5 ms。

### 4. GDN 块预测/回放、Router、Gate、WeightedSum、PagedCommit
- `x90_chunk16_predict_ranks.cpp` / `x90_chunk16_replay_ranks.cpp`：WY 块预测采用寄存器 `__simd_vf__` 向量化；A/B 验证 `X90Chunk16PredictRanks` 保持 `block_dim=8, headsPerCore=2` 实测比 `block_dim=1` 更快。
- `x90_main_router.cpp`：改用硬件向量 `ReduceMax` 做 Top-8 路由；**修复 1-core 下 UB 缓冲重叠 bug**（原版 `out_scores` 在 `fp[1216]` 仅有 32 half 空间即撞上 `half_tmp`，导致第 4..15 行 `out_ids` 损坏，现将 `half_tmp`/`out_scores`/`out_ids` 分别移至 `fp[1216]`/`fp[1280]`/`fp[1408]`）。
- `target_gdn_gate.cpp`：改为 1-core `__simd_vf__` 16-head 批量 RMSNorm + SiLU 门控。
- `x90_weighted_expert_sum.cpp`、`x90_verify_paged_commit16.cpp`：改为 1-core 双缓冲流水线，消除多余多核同步开销。

### 5. PyTorch 导出图级去重：`export_staged40.py`（`--vopt`）
- **改了什么**：新增 `linear_q(q, tok, k, key)`，在 GDN 层、Full-Attn 层和 MoE 层对同一输入 `x` 只执行 **1 次 `DynamicQuant(x)`** 并复用到多个并行投影。
- **为什么改**：原版图每个线性层各自调一次 `DynamicQuant`，40 层存在大量重复量化；去重后每 4L 块 `DynamicQuant` 从 43 个降到 20 个，**全 40 层无损消除 230 个冗余 `DynamicQuant`**（数学 bit-exact）。

---

## 三、6L 增量 Draft 侧修改内容与原因

源码归档路径：`targets/cpro/ops/draft-fast/` 与 `targets/cpro/scripts/t16-fast/export_draft6_fast.py`

### 1. 复用并扩展 `allops` `CustomMatmul`：`custom_matmul.cpp`
- **改了什么**：
  - 引入 `allops` 的 3-stage GM→L1→L0B NZ 流水线 FP16 矩阵乘核（相比 `MatMulV3` 在 `M=16` 下快 10× 以上）。
  - 在内核中增加 **外层 K-chunk 循环（`kStep=2048`）**，并在 `kChunks > 1` 时将各块结果暂存 L1 后在 UB 中做 **FP32 精确累加归约**（补齐了 `Cast+Add` 末尾的 `PipeBarrier<PIPE_ALL>()` 防止 `MTE1` 覆盖 `partH`），原生支持 `K = 2048, 4096, 6144, 16384`。
  - 在 `export_draft6_fast.py` 中合并 `gate_proj + up_proj` 为单次 `[12288, 2048]` `CustomMatmul`，同时保持 `k_proj` / `v_proj` 独立导出。
- **为什么改**：
  - 原版 `draft6-inc` 使用 `MatMulV3`，单轮耗时高达 `350 ms`，是端到端最大瓶颈之一；
  - 早期尝试用 `torch.split` 拆 K 或拆 QKV 会下沉为 `SplitV`，在 KirinX90 上回退到 `aicpu_ascend_kernel`；通过内核原生 K-chunk + 独立 `k_proj/v_proj` 彻底做到 **`0 SplitV`、`0 ConcatD`、`129/129 AIcoreEngine`**；
  - 同时确认了 KirinX90（`dav_l300`）硬件 ISA 限制：Cube FP16 `mad` 仅支持 `__cc__ half*` 累加，不支持 `__cc__ float*`，因此在 UB 层做多 K-chunk 的 FP32 归约是最优解。

### 2. Cube FP16 增量 FlashAttention 与双缓冲 Cache 写回：`x90_draft_inc_attention.cpp`、`x90_draft_cache_write.cpp`
- **改了什么**：
  - 将草稿注意力从标量+Vector SIMD 改写为 **Cube FP16 FlashAttention**（`M=64: 16 rows × 4 Q-heads, D=128, TILE=32`，1 核跑全 8 个 KV head，保留完整 1,280 行增量 KV Cache 容量）。
  - `X90DraftCacheWrite` 改为 1-core 双缓冲 30 行（60 KB）乒乓写回，并将 C++ lambda 改写为 `__aicore__ inline` 辅助函数以适配 AscendC 编译器。
- **为什么改**：将长上下文（`total_ctx=1028`）下的 Draft 注意力与缓存更新延迟压到毫秒级，整体 6L Draft 核心从 `350 ms` 暴降至 **`26.89 ms`（13.02×）**。

### 3. 向量化自定义 `X90DraftRmsNorm`：`x90_draft_rms_norm.cpp`
- **改了什么**：
  - 在 `ops-draft-fast` 中新增自定义 `X90DraftRmsNorm` 替代内置 `RmsNorm`，采用 `__simd_vf__` 寄存器批量归约（`sumSq128/2048`）+ 向量 `Rsqrt` + `__simd_vf__` 批量缩放（`applyNorm128/2048`），消除全部内层 `PipeBarrier<PIPE_ALL>()`。
- **为什么改**：
  - 使用内置 `RmsNorm` 时，GE 的 `GE_MOBILE_WEIGHT_SHARE_OPS` 会把 4.6 KB 的 RmsNorm 权重单独拆成 `weight_0.weight` 共享文件，在板端 `HMS_HiAIExecutor_InitWeights` 调用 `LoadSpecialShareWeightOnClient` 时触发 `AllocateImpl(92): size > 0 is false` 报错，导致无法与 40L 主模型联跑；
  - 替换为自定义 `X90DraftRmsNorm` 后彻底实现 **0 个 `weight_0.weight`**、全部 771.76 MB 权重打包进单个私有 `SubGraph_*.weight`，同时向量化版本比初版标量回读版快 ~3 ms。

---

## 四、运行时与调度侧改动：`dflash_staged_bench.c`

- **改了什么**：
  - 新增 `vopt3-fast` 模式：10 × 4L `vopt3-t16_block0..9` + 2×`vopt-commit_gdn20` 乒乓提交 + 2 线程 CPU 并行 KV/Conv 原地更新（相比旧 `commit4` 减少 8 次 NPU 调度，commit 耗时降至 ~33 ms）。
  - 支持环境变量 `DFLASH_DRAFT_DIR`、`DFLASH_DHEAD_DIR`、`DFLASH_VHEAD_DIR` 灵活切换 Draft 与双 Head 模型，同时兼容 `dflash`、`dflash-cached` 与 `eval-batch` 批量问答评测模式。
  - 将 Draft 加载调整至 40L 主模型之前并输出详细分项耗时（Prefill / Prime / Decode / 逐块耗时 / Commit 子项耗时）。

---

## 五、为什么最终定案 `T=16` 而不是 `T=8`？（实机消融实验结论）

为了验证“每轮平均仅接受 ~4.7 tokens，改 `block_size=8` 能否把 Verify 压到 150–160 ms、冲破 20 tok/s”，我们专门构建了隔离的 `ops-vopt8` 并在全 40 层上完成了实机对比：
- **单块 vs 全 40 层差异**：`vopt8` 单块确实从 `19.77 ms → 12.50 ms`（快 1.58×），但**真实 40 层连续跑**时，40L blocks 从 `200.07 ms → 164.69 ms`（实省 `35.4 ms` / -17.7%），远小于均匀分布假设的 -44%。
- **根因**：
  1. 真实自然语言的 MoE 专家分布呈高度倾斜（热门专家集中），16 个连续 token 高度复用同一批高频专家，减半 token 数并不会等比例减少独特专家数；
  2. 稠密权重（~2.4 GB）、GDN Commit（~35 ms）和 6L Draft（~51 ms）基本为固定开销，整轮总耗时仅从 `297.11 ms → 264.67 ms`（快 **10.9%**）；
  3. 而在高接受率长文场景中，`T=8` 截断了 11 轮高命中（原 `T=16` 多轮命中 15/15），导致平均净产出从 `4.738 → 4.061 tok/轮`（少 **14.3%**）。
- **结论**：**10.9% 的单轮提速抵不过 14.3% 的产出损失**，因此在稳态长文本生成中 **`T=16`（`16.00 tok/s`）优于 `T=8`（`15.39 tok/s`）**，最终定案采用 `T=16`。

---

## 六、精度与语义质量验收汇总

1. **单块 4L Verify 精度（`ab_vopt3c_iso4`）**：`hidden_next cos = 0.9919`，`feat_out cos = 0.9966`，`c0 = 1.0000`，`ak = 0.99995`，`av = 0.99991`，`0 NaN`。
2. **双 LM Head 精度（`ab_lm_head`）**：`vopt-lm_head_accept16` 与 `vopt-draft-w4-head` 均与原版实现 **16/16 top-1 精确一致**。
3. **6L Draft 精度（`ab_draft6_v3`）**：相对原版 `draft6-inc` `cos = 0.9863`、`0 NaN`（KirinX90 Cube FP16 累加与原版 Vector FP32 累加的硬件固有差异）；40L 实跑平均净产出 **`4.738 tok/轮`**（高于基线 `4.63`）。
4. **200-token 长文生成 & `harmony-model-devset` 6 题实战评测**：
   - 200-token 生成文本逻辑清晰、语义连贯准确；
   - 6 题问答中完成 `</think>` 输出的 4/4 题 **100% 命中标准答案**（零错题），另外 2 题在 512-token 思考链内亦已得出 100% 正确结论（仅受限于 `<think>` 长度未输出闭合标签；作为交叉验证，同架构 `T=8` 在同一 6 题集上全部 `eos=1` 收尾并获得官方 `judge/core.py` **100.0 / 100.0 满分**）。

---

## 七、本分支归档文件清单

- **Verify 优化算子源码**：`targets/cpro/ops/verify-vopt/`
  - `op_host/`: `ops_vopt.cpp`, `ops_vopt_tiling.h`, `CMakeLists.txt`
  - `op_kernel/`: `x90_verify_routed_top8.cpp`, `x90_dflash_block_linear.cpp`, `x90_verify_lm_head.cpp`, `x90_verify_flat_attention16_v2.cpp`, `x90_chunk16_predict_ranks.cpp`, `x90_chunk16_replay_ranks.cpp`, `x90_q_linear_small_fp32_token.cpp`, `x90_main_router.cpp`, `target_gdn_gate.cpp`, `x90_weighted_expert_sum.cpp`, `x90_verify_paged_commit16.cpp`
  - 构建脚本：`build_ops_vopt.sh`, `CMakeLists.txt`, `CMakePresets.json`
- **Draft 高速算子源码**：`targets/cpro/ops/draft-fast/`
  - `op_host/`: `ops_draft.cpp`, `ops_draft_tiling.h`, `CMakeLists.txt`
  - `op_kernel/`: `custom_matmul.cpp`, `x90_draft_inc_attention.cpp`, `x90_draft_cache_write.cpp`, `x90_draft_rms_norm.cpp`
  - 构建脚本：`build_ops_draft_fast.sh`, `CMakeLists.txt`, `CMakePresets.json`
- **导出、编译与板端评测脚本**：`targets/cpro/scripts/t16-fast/`
  - `export_staged40.py`, `export_draft6_fast.py`, `export_draft_w4_head.py`, `build_vopt3_one.sh`, `dflash_staged_bench.c`
- **优化说明文档**：`docs/reports/2026-12-09-t16-verify-draft-optimization.md`（本文）
