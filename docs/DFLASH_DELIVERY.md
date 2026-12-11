# Qwen3.5-35B-A3B DFlash（KirinX90 CPro · 6-OMC 单图版）交付与源码复现说明

本文档遵循 [Target 部署交付清单、生产源码包与 GitHub 上传规范](target-delivery-and-release-guidelines.md)，明确区分**板端部署交付包（OMC + 权重 + 运行库，保存在代码仓库外）**与**生产源码包（纯源码，可直接推送至 GitCode / GitHub）**。所有脚本与文档路径均通过环境变量或命令行参数配置，不含任何本机私有路径。

---

## 1. 核心实测结果（蓝区 KirinX90 CPro · 官方未修改 `cann-local-lm`）

- **测试条件**：官方未修改 `cann-local-lm`（`libcann_lm_engine.so`，上游提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`，**无需任何引擎补丁**），`perfMode=EXTREME_HIGH`、`bandMode=UNSET`、`power-shell setmode 600`、关闭 profiling，batch=1、1,024 有效输入 token 贪心生成 200 token。
- **对比口径**：严格区分 **40L T64 Prefill**、**6L Draft**、**40L T16 Verify** 与**普通非 DFlash T1 Decode**；Prefill → Verify 换图耗时单列，不混入 Verify 吞吐。

| 指标 | 旧 21-OMC 拆分版（暖缓存） | 6-OMC 40L 单图版 (`vopt5d`) | **`vopt6` `2×20L` 融合版 (`T=16`, 3 轮均值 / 峰值)** | 说明 |
| --- | ---: | ---: | ---: | --- |
| **OMC 总数量** | 21 | 6 | **7**（1×T64 + 1×LMHead1 + **2×20L Verify** + 1×`commit_gdn30` + 1×W8A8 Draft + 1×融合 DHead） | Verify 拆成 `2×20L`（各 ~8.4 GiB）避开宿主机 Swap 抖动，编译快数倍 |
| **40L T64 Prefill 首字 (TTFT)** | 3.82 s | 3.43–3.51 s | **3.41 s**（3.37–3.46 s） | 单图 40L `210.7–216.5 ms/chunk`（16 chunks） |
| **40L Verify 单轮耗时** | 179.14 ms | 168.62–168.97 ms | **125.22 ms**（最快 **123.25 ms**：`b0=48.3 + b1=58.3` + `cm30=18.5`） | 全链路 16 项算子融合（整网 708 AIcore 算子）+ 单图 30 层 `commit_gdn30` |
| **6L Draft 单轮耗时（15 候选）** | 36.58 ms | 36.94–38.90 ms | **30.08 ms**（最快 **29.67 ms**：`core=24.8` + `head=5.3`） | W8A8 `MMAD_S8` Draft（权重 369 MB）+ 融合 W4 LMHead+ArgMax |
| **纯 DFlash 发射吞吐（不含换图）** | 20.10 tok/s | 20.87–21.10 tok/s | **27.34 tok/s**（峰值 **27.69 tok/s**） | 对比基线 6-OMC 提速 **+30% (+6.59 tok/s)**，对比 T1 Decode 提速 **2.25×** |
| **含 Draft Prime 吞吐（不含换图）** | 17.39 tok/s | 17.23–17.54 tok/s | **23.46 tok/s**（峰值 **23.78 tok/s**） | `DRAFT_PRIME_MS` 从 2,130 ms 压至 **1,180–1,229 ms** |
| **Prefill → Verify 换图（单列）** | 8.38 s | 8.53–9.76 s | **8.70 s**（8.52–8.86 s） | 卸载 Prefill + 回收 ION + 加载 `2×20L` Verify (`6.51–6.83 s`) + 恢复 80 状态 |
| **接受统计** | `mean_emit=4.326` | `mean_emit=4.326` | `rounds=47, accepted=152/687, mean_emit=4.234` | 3 轮输出 **`200/200` 逐位一致** |

### 精度与全量能力验收（`harmony-model-devset` 170 道纯文本题）
通过 `dflash_cann_lm_bench eval-batch` 在蓝区 CPro 实机跑完全部 170 道纯文本题（跳过 30 道多模态题）并经官方 `judge/core.py score` 评测：
- **`vopt6 T=16` (`2×20L` + W8A8 Draft + `commit_gdn30`)**：
  - **官方总分：`98.29 / 100.0`**（`170/170` 正常 EOS，0 空答、0 截断、0 报错；知识问答/多语言/数学/指令遵循/搜索 Agent/通用 Agent/编程 7 个场景满分 `100.00`，长上下文 `94.60`，编程专项 `90.00`）
  - **170 题整体纯 DFlash 发射吞吐：`35.85 tok/s`**（相比基线 `25.73 tok/s` 暴涨 **`+39.3%`**；含 Prime **`32.70 tok/s`**；编程 **`62.89 tok/s`**、编程专项 **`60.99 tok/s`**、数学 **`50.05 tok/s`**、长上下文 **`35.13 tok/s`**）
- **基线 6-OMC (`vopt5d` + `draft6-fast-v4`)**：
  - **官方总分：`99.4 / 100.0`**（8/9 场景满分 `100.00`，`170/170` EOS），整体纯发射吞吐 **`25.73 tok/s`**（含 Prime `23.60 tok/s`）。
- **无损 `T=8 Early-Stop` 对照（`DFLASH_VERIFY_WINDOW=8`）**：
  - `t8_half0/half1` 与 `t16_half0/half1` 外置权重 **SHA-256 逐字节一致**（零磁盘增量），3 轮 `1024→200` 实测单窗 Verify 压至 `100.8 ms`（单轮 `114.98–118.24 ms`，比 `T=16` 单轮快 `~10 ms`），`200/200` 确定，峰值 `27.60 tok/s`（同接受率折算 `29.28 tok/s`）；低接受率场景占优，通用及编程/数学高接受率场景默认推荐 `T=16`。

---

## 2. 部署交付包清单（仓外大文件归档，不入 Git）

部署交付包（`qwen35-35b-dflash-6omc-20261210/`）包含 6 张严格通过 `audit_omc.py` 审计的 `.omc`、配套外置 `.weight`、官方未修改 `cann-local-lm` 运行库、`AUDIT_REPORT.json`、`SHA256SUMS.txt`、`MANIFEST.json` 与一键板端运行脚本：

| # | 模型目录 | OMC 大小 | 外置权重 | Kernel Tasks | `audit_omc` 审计结果 | 用途 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| 1 | `models/t64s40-t64_block0/t64_block0.omc` | 8.31 MB | 16.15 GiB | 1,001 | `missing=0, mismatch=0, fc=1260/1260, raw_var=0` | 40L 单图 T64 Prefill + 8 路 DFlash 特征提取 |
| 2 | `models/staged-lm_head1/lm_head1.omc` | 0.06 MB | 246.8 MiB | 4 | `missing=0, mismatch=0, fc=3/3, raw_var=0` | Prefill 末 token W4 词表头 + 稳定 ArgMax |
| 3 | `models/vopt5d-t16_full40/t16_full40.omc` | 10.19 MB | 17.33 GiB | 1,469 | `missing=0, mismatch=0, fc=1215/1215, raw_var=0` | 40L 单图 T16 Verify（`embed16 + 40L + head16`，85 输入 / 180 输出） |
| 4 | `models/vopt-commit_gdn20/commit_gdn20.omc` | 0.44 MB | 0 B | 15 | `missing=0, mismatch=0, fc=0/0, raw_var=0` | 15 层 GDN 状态延迟提交子图（每轮调 2 次覆盖 30 层） |
| 5 | `models/draft6-fast-v4/draft6_inc.omc` | 1.08 MB | 736.6 MiB | 129 | `missing=0, mismatch=0, fc=87/87, raw_var=0` | 6L DFlash Draft 主干（`CAP=2048`，增量 KV） |
| 6 | `models/vopt5-draft-w4-head/draft_w4_head.omc` | 0.05 MB | 246.7 MiB | 3 | `missing=0, mismatch=0, fc=2/2, raw_var=0` | 16-token Draft W4 词表头 + 稳定 ArgMax |

> 板端前置依赖：CPU 查表 embedding 权重（默认 `/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_{weight,scale}.bin`，支持通过 `DFLASH_EMBED_WEIGHT` / `DFLASH_EMBED_SCALE` 覆盖）。

### 板端一键运行命令（官方 `cann-local-lm`）
```sh
# 1. 校验交付包完整性（可选，推荐首次上板执行）
cd "$BUNDLE_DIR" && sha256sum -c SHA256SUMS.txt

# 2. 跑正式 1024->200 性能与一致性基准（自动设 mode 600、关闭 profiling）
sh runtime/run_dflash_1024_200.sh "$BUNDLE_DIR" "$INPUT1024_BIN" "$OUT_DIR" 200
```

---

## 3. 生产源码包与从零复现构建（GitCode / GitHub 仓库内容）

本仓库仅包含纯源码，**不含任何 `.omc`、`.weight`、权重切片、板端算子包或测试集**。关键源码目录映射如下：

| 模块 | 源码路径 | 说明 |
| --- | --- | --- |
| **40L T64 Prefill（`<4s` 算子 + GE 补丁 + 审计器）** | `targets/cpro/prefill-t64-under4s/` | 含 `compiler/patches/ge-9.3-mobile-fileconstant.patch`（解决单 OMC >5 GiB 权重重定位限制）与 `compiler/audit_omc.py` |
| **40L Verify 自定义算子 (`vopt6` / `vopt5d`)** | `targets/cpro/ops/verify-vopt/` | `vopt6` 全链路 27 个算子（原生支持 `M ∈ {8, 16}`）：`X90VerifyRoutedUpQuant`（3 槽环形预取 + 压缩 FP32 scale）、`X90VerifyRoutedDownSum`、`X90VerifyFlatAttentionV3`（在位 L1 补丁去 `PagedCommit16`）、`X90VerifyLmHeadArgMax`（64-lane exact ArgMax）、`X90VerifyMoeInputProj`、`X90VerifyConvSiluQkv`、`X90VerifyRmsNormQuant[Gate]`、`X90VerifyGdnGateQuant`、`X90VerifyGateMulQuant`、`X90VerifyQueryGateNormRope`、`X90VerifyHeadNormRope`、`X90Chunk16ReplayRanks`（3 槽 `ReplayV3` + `V_MTE1` 同步）、`X90Chunk16PredictRanks`（单核 `PredictV2`）等 |
| **6L Draft 自定义算子 (`draft6-fast-v5` W8A8 / `v4`)** | `targets/cpro/ops/draft-fast/` | `X90DraftW8Linear`（per-2048-chunk INT8 L0B 分形 + 原生 `MMAD_S8` + `M=32` 合并 `kv_proj`）、`CustomMatmul`（WAR 修正）、`X90DraftCacheWrite`（`CAP=2048`）、`X90DraftIncAttention`、`X90DraftRmsNorm` |
| **PyTorch 导出与一键编译脚本** | `targets/cpro/scripts/t16-fast/` | **`export_vopt6.py`**（`2×20L` `T=16`/`T=8` Verify + `commit_gdn30[_t8]` + 融合 `draft_w4_head`）、**`export_draft6_w8.py`**（W8A8 `draft6-fast-v5`）、**`build_vopt6.sh`**（全环境变量配置、自动审计放置 + 零增量打包 / `SKIP_PACK=1`）、`export_prefill_t64_staged.py`、`export_staged40.py`、`pack_t64_zero_delta.py`、`assemble_t64_weight.c` |
| **官方 `cann-local-lm` 板端推理客户端** | `targets/cpro/scripts/t16-fast/cann_lm_dflash/` | `dflash_cann_lm_bench.cpp`（支持 `TWO_20L_OMC`、`DFLASH_VERIFY_WINDOW=8/16` 无损 Early-Stop、单图 `commit_gdn30` ping-pong、`eval-batch` 170 题批量评测，零直接 NNRT 调用）、`CMakeLists.txt`、`run_dflash_1024_200.sh` |
| **优化方法论与波形分析 Skills** | `.skills/optimize-x90-dflash/`、`.skills/x90-simulator-waveform/` | 完整记录 `vopt6` 真机优化手段、KirinX90 硬件同步红线、CAModel 波形分析脚本与蓝区实测台账 |

### 3.1 关键编译环境约定（单图 40L 16–17.3 GiB 权重）
1. **GE `>5 GiB` 源码补丁**：在 ABI 匹配的 `cann/ge`（commit `cf0257ed`，`USE_CXX11_ABI=0`）应用 `targets/cpro/prefill-t64-under4s/compiler/patches/ge-9.3-mobile-fileconstant.patch`，构建独立 `libge_common_base.so`（不覆盖系统默认 CANN 库），通过 `--ge-lib` / `GE_COMMON_BASE_LIB` 传入并在运行时校验 `/proc/<pid>/maps` 绑定。
2. **内存与 Swap 建议**：单张 40L 图在 `atc.bin` 阶段峰值虚拟内存约 `22–23 GiB`；推荐宿主机 **≥13 GiB RAM + 32 GiB Swap**，严格**串行**执行（先退出 PyTorch 导出进程，再启动单个 `atc.bin`），并设置 `MULTI_THREAD_COMPILE=0`、`TE_PARALLEL_COMPILER=1`、`TMPDIR=/tmp` 以及持久化 `--op_compiler_cache_dir`。日常迭代亦可使用 `--layers-per-block 20`（2×20L）加速编译。
3. **环境变量配置**：
   ```bash
   export CANN_ACTIVATE_SH="/path/to/cann-9.3.0/activate.sh"
   export QWEN35_TARGET_CKPT="/path/to/Qwen3.5-35B-A3B"
   export QWEN35_DRAFT_CKPT="/path/to/Qwen3.5-35B-A3B-DFlash"
   export DFLASH_WORK_DIR="/path/to/work_dir"
   export DFLASH_PACKED_WEIGHTS="$DFLASH_WORK_DIR/weights-forty-board-aligned"
   export GE_COMMON_BASE_LIB="/path/to/patched-ge/libge_common_base.so"
   ```
4. **交叉编译官方 `cann-local-lm` 推理客户端**：
   ```bash
   cmake -S targets/cpro/scripts/t16-fast/cann_lm_dflash -B "$DFLASH_WORK_DIR/build_cann_lm_dflash" \
     -DCMAKE_TOOLCHAIN_FILE="$OHOS_NATIVE_SDK/build/cmake/ohos.toolchain.cmake" \
     -DOHOS_ARCH=arm64-v8a \
     -DENGINE_DIR="$CANN_LOCAL_LM_SRC" \
     -DENGINE_LIBRARY="$CANN_LOCAL_LM_LIB/libcann_lm_engine.so"
   cmake --build "$DFLASH_WORK_DIR/build_cann_lm_dflash" -j4
   ```
