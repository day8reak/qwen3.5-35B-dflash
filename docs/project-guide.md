# Qwen3.5-35B-A3B DFlash（Kirin X90）项目脉络、原理与源码学习指南

本文档面向初次接触本仓库的开发者，系统梳理以下四个核心问题：

1. **Target、Draft、Verify 三者的关联与 DFlash 块级投机解码原理**
2. **从前端 PyTorch 代码编译为 `.air`，再编译为 `.omc` 并部署到官方 `cann-local-lm` 的完整链路**
3. **Ascend C 自定义算子如何与 PyTorch 模型、TorchAir、ATC 和板端运行时贯通**
4. **循序渐进的源码阅读学习路径**

> 本文档对应仓库最新 **6-OMC 单图 40L DFlash + 官方未修改 `cann-local-lm`** 架构（参见 [DFLASH_DELIVERY.md](DFLASH_DELIVERY.md)）。

---

## 一、项目全局定位与代码层次

本工程的核心目标是在 **Kirin X90（蓝区 CPro / OpenHarmony）** 端侧 NPU 上高效运行 **Qwen3.5-35B-A3B** 大模型，通过 **DFlash 投机解码**在官方未修改的 `cann-local-lm` 引擎上实现高吞吐与严格贪心一致：

- **40L T64 Prefill 首字延迟（TTFT）**：**3.43 s**（单跑 Target T64 Prefill 独立基线可达 **3.19 s**）
- **纯 DFlash 发射吞吐（1024→200）**：**20.87–21.10 tok/s**（对比非 DFlash T1 Decode 的 12.3 tok/s 提速 **1.72×**，200/200 Bit-Exact 确定性）
- **`harmony-model-devset` 170 道纯文本题验收**：官方总分 **99.4 / 100.0**，整体实测 **25.73 tok/s**（编程场景平均 46.27 tok/s，峰值 68.07 tok/s）

阅读仓库代码前，需要先分清仓库内的**两层代码结构**，避免混淆历史与主干：

| 层次 | 主要目录 | 定位与用途 |
| --- | --- | --- |
| **算法参考与基础框架层** | `model/qwen35_moe_dflash/`、`reference/`、`targets/cpro/runtime/` | 完整 Python 模型定义、纯 CPU 可运行的缩小版 DFlash 块验证样例、通用编译校验工具与早期 C++ 运行时 |
| **6-OMC 单图生产交付层（当前主力）** | `targets/cpro/prefill-t64-under4s/`、`targets/cpro/ops/`、`targets/cpro/scripts/t16-fast/` | 达成 21.10 tok/s & 3.43 s TTFT 的核心代码：三大自定义算子包、GE `>5 GiB` 源码补丁、6-OMC 导出与审计工具、官方 `cann-local-lm` 推理客户端 |

---

## 二、Target、Draft、Verify 的关联与核心原理

最容易产生误解的一点是：**整个系统只有两套权重（40 层 Target 与 6 层 Draft）；Verify 并不是第三个独立模型，而是 Target 一次性并行接收 16 个 token 时的批量验证形态。**

### 1. 两套模型的结构分工

| 维度 | Target（Qwen3.5-35B-A3B） | Draft（DFlash 轻量候选模型） |
| --- | --- | --- |
| **层数与架构** | 40 层：按「3 层 GDN 线性注意力 + 1 层 Full Attention」重复 10 组（30 GDN + 10 Full-Attn） | 6 层：前 5 层滑窗因果注意力 + 第 6 层块内双向注意力 |
| **FFN 结构** | 每层 256 选 8 路由 MoE + 1 个共享专家 | 标准 SwiGLU MLP（中间维度 6144） |
| **Hidden / 词表** | 2048 / 248,320（与 Draft 共享 Embedding 和词表头） | 2048 / 248,320 |
| **跨步状态（共 80 + 12 份）** | 30 份 GDN 卷积状态 + 30 份 GDN 递归状态矩阵 `S` + 10 组 Full-Attn K/V Cache | 6 层增量 K/V Cache（12 份，容量 `CAP=2048`） |
| **量化与精度** | W4A8 为主（路由专家/线性层/词表头 W4，动态激活 Int8） | 主干 FP16 + 词表头共享 Target W4 |

同一套 Target 权重按输入行数 `T` 表现为三种形态：
- **Prefill（`T=64` 分块）**：吃掉用户 Prompt，建立 80 份初始状态，输出第 1 个生成词（称为 **anchor**）及 Prompt 对应的 **8 层中间隐藏特征**（第 `1, 6, 11, 16, 22, 27, 32, 37` 层拼接，宽 `8 × 2048 = 16384`）。
- **普通 Decode（`T=1`）**：逐 token 自回归生成，作为精度与性能对照基线。
- **Verify（`T=16` 块验证）**：DFlash 每轮并行校验 `[anchor, p1, ..., p15]` 共 16 个 token，验证 Draft 提案并决定实际发射数量。

### 2. Draft 如何一次并行猜出 15 个候选？

传统投机解码需要小模型自回归串行跑 15 步，而 **DFlash** 利用 Target 已确认 token 的 **8 层中间隐藏特征**作为强条件上下文：
1. 将新提交 token 的 `[1, <=16, 16384]` 特征投影为 `[1, <=16, 2048]`，增量写入 Draft 自己 6 层的 KV Cache（Prompt 结束后会先跑一次 **Draft Prime** 追赶写入全部 Prompt 特征）。
2. 将 `[anchor_emb, MASK_emb × 15]` 共 16 行拼成噪声块一次送入 6 层 Draft（结合 KV Cache 中的历史 Context 注意力，第 6 层块内双向交互），经共享 W4 词表头和 `StableArgMax`，**单次前向直接并行输出 15 个候选 token `[p1, p2, ..., p15]`**。

### 3. 最新 6-OMC 单图体系与完整闭环

借助 GE `>5 GiB` 外置权重源码补丁，系统将早期 21 张分块 OMC 收敛为极简的 **6 张 OMC**（Target 仅剩 **2 张 40L 整网大图**）：

| # | OMC 模型 | 外置权重 | 用途 |
| --- | --- | ---: | --- |
| 1 | `t64_block0.omc` | 16.15 GiB | **Target 40L 单图 T64 Prefill** + 8 路 DFlash 特征提取 |
| 2 | `lm_head1.omc` | 246.8 MiB | Prefill 末 token W4 词表头 + `StableArgMax`，生成首个 `anchor` |
| 3 | `t16_full40.omc` | 17.33 GiB | **Target 40L 单图 T16 Verify**（融合 `embed16 + 40L + head16`，85 输入 / 180 输出） |
| 4 | `commit_gdn20.omc` | 0 B | **15 层 GDN 状态延迟提交子图**（每轮调 2 次覆盖 30 层 GDN，无权重） |
| 5 | `draft6_inc.omc` | 736.6 MiB | **Draft 6L 主干**（增量 KV，`CAP=2048`） |
| 6 | `draft_w4_head.omc` | 246.7 MiB | **Draft 16 行 W4 词表头** + `StableArgMax` |

完整执行流如下：

```mermaid
flowchart TD
    P["Prompt Token IDs"] --> E0["CPU 查表 Embedding"]
    E0 --> T64["(1) t64_block0.omc<br/>40L 单图 T64 Prefill (按64分块)"]
    T64 --> H1["(2) lm_head1.omc<br/>吐出首个 anchor"]
    T64 -->|"80 份初始状态 + Prompt 8层特征"| SW["换图: 卸载 Prefill → 加载 Verify<br/>恢复 80 状态 + Draft Prime 预填 KV"]
    H1 --> D5

    subgraph Loop ["DFlash 投机解码循环 (每轮 ~205ms，均发 ~4.33 tok)"]
        D5["(5) draft6_inc.omc<br/>写入新特征到 Draft KV + 前向 [anchor, MASK×15]"] --> D6["(6) draft_w4_head.omc<br/>一次并行输出 15 候选 [p1..p15]"]
        D6 --> V3["(3) t16_full40.omc (单图 40L Verify)<br/>输入 [anchor, p1..p15] + 80 份只读旧状态<br/>完成 Embed16 → 40L → Head16 → Accept16"]
        V3 -->|"consumed(count) + following(新anchor)<br/>+ 8层特征 + GDN ranks + Full-Attn k/v"| C4["延迟前缀提交 (仅推进前 count 步)<br/>• NPU 调 2× (4) commit_gdn20.omc 重放 30L GDN 状态<br/>• CPU 4线程并行更新 30L Conv + 10L KV + 截断 8层特征"]
        C4 -->|"新 anchor + 前 count 行 8 层特征"| D5
    end

    SW --> D5
```

> **核心设计洞察：为什么 Verify 拆成「单图 Predict + 延迟 Commit」？**
> - Full-Attention 层若只接受前 `count` 个 token，只需将 KV 指针前移 `count` 即可回退。
> - 但 Qwen3.5 有 30 层 **GDN 线性注意力（维护 Conv 窗口与递归状态矩阵 `S`）**，一旦在 Verify 阶段把 16 步全部原地写入 `S`，部分拒绝后便无法回滚。
> - 因此 `t16_full40.omc` 只读取旧状态做并行前向，输出每层 GDN 的中间量与 `ranks`（同时省去下游不用的 GDN `v`，将总输出控制在 **180 ≤ NNRT 200 输出上限**）；算出实际接受长度 `count = accepted + 1` 后，再由无权重的 `commit_gdn20.omc`（NPU）与 4 线程 CPU 并行精确重放前 `count` 步状态，保证与逐 token 贪心解码严格等价。

---

## 三、从 PyTorch 到 AIR，再到 OMC 与板端运行的编译链路

整条构建流水线可在**纯 CPU Linux 主机**完成前四步，最后部署到板端：

```mermaid
flowchart LR
    S1["1. PyTorch 前端模型<br/>权重打包(W4/NZ) +<br/>custom_op & Meta 推导"] --> S2["2. TorchAir Lite 导出<br/>.air (GE ModelDef) +<br/>weight/ 外置 FileConstant"]
    S2 --> S3["3. ATC 离线编译<br/>加载自定义 OPP overlay +<br/>GE >5GiB 补丁库 → .omc"]
    S3 --> S4["4. OMC 静态审计<br/>audit_omc.py --strict<br/>校验权重重定位与核清单"]
    S4 --> S5["5. 板端部署运行<br/>官方未修改 cann-local-lm<br/>驱动 6 张 OMC"]
```

各环节关键机制：

1. **纯 CPU 主机导出 `.air`（TorchAir Lite）**
   - 脚本调用 `torch.utils.rename_privateuse1_backend('npu')` 并进入 `lite_export_context(LiteConfig(target_soc='KirinX90'))`，关闭依赖主机 NPU 卡的图融合，由 `torch.dynamo` 配合 `Meta`/`FakeTensor` 做静态 shape 推导并生成 GE IR（Protobuf `ModelDef`）。
2. **外置权重（`FileConstant`）与零拷贝落盘**
   - [torch_weight_export.py](../model/qwen35_moe_dflash/draft/incremental/torch_weight_export.py) 的 `external_weight_export()` 在导出进程内临时接管 TorchAir 的常量判定，强制把所有权重写到同级 `weight/` 目录，`.air` 仅存相对路径引用。
   - 导出 40L 单图 `t16_full40` 时，[export_staged40.py](../targets/cpro/scripts/t16-fast/export_staged40.py) 还通过 `torch.from_file` 内存映射 + `fast_save_weights` 硬链接直接复用预打包权重，避免主机 OOM 和反复拷贝十余 GiB 数据。
3. **GE `>5 GiB` 移动端源码补丁（单图 40L 必需）**
   - 原版 CANN 9.3.0 的 `libge_common_base.so` 在 `RemapVarAddrArgsToWeightAddr` / `ConstructSecondaryAddrContext` 中使用硬编码的 `kMemoryVarManagerMallocSize = 5 GiB` 判断变量区地址，导致单图权重超过 5 GiB（40L Prefill 16.15 GiB、40L Verify 17.33 GiB）时 `FileConstant` 无法重定位。
   - 本仓库提供上游 GE 源码补丁 [ge-9.3-mobile-fileconstant.patch](../targets/cpro/prefill-t64-under4s/compiler/patches/ge-9.3-mobile-fileconstant.patch) 与裁剪构建脚本 [configure_mobile_base.py](../targets/cpro/prefill-t64-under4s/compiler/patches/configure_mobile_base.py)，仅编译独立 `libge_common_base.so`（不覆盖系统默认 CANN），运行时校验 `/proc/<pid>/maps` 绑定。
4. **ATC 编译与 `audit_omc.py` 审计门禁**
   - 先编译对应算子包得到 vendor overlay，设置 `ASCEND_CUSTOM_OPP_PATH` 后运行 `atc --framework=1 --model=xxx.air --soc_version=KirinX90 --external_weight=2 ...` 生成 `.omc` 和合并外置权重 `weight/SubGraph_*.weight`。
   - 随后用 [audit_omc.py](../targets/cpro/prefill-t64-under4s/compiler/audit_omc.py) 做严格静态审计，确保 `missing=0`、`mismatch=0`、`fc_ok == total_fc_refs`、`raw_var=0`。
   - 遵循 [target-delivery-and-release-guidelines.md](target-delivery-and-release-guidelines.md)：**严禁导出后改写 AIR 或编译后二进制修补 OMC**，所有改动必须体现在 PyTorch 源码、算子源码或 GE 源码补丁中。
5. **官方未修改 `cann-local-lm` 板端执行**
   - 板端 C++ 客户端 [dflash_cann_lm_bench.cpp](../targets/cpro/scripts/t16-fast/cann_lm_dflash/dflash_cann_lm_bench.cpp) 链接官方原版 `libcann_lm_engine.so`（零引擎补丁、零直接 NNRT 调用），按槽位名绑定张量并调度 6 张 OMC；大权重推板还可结合 [pack_t64_zero_delta.py](../targets/cpro/scripts/t16-fast/pack_t64_zero_delta.py) 与 [assemble_t64_weight.c](../targets/cpro/scripts/t16-fast/assemble_t64_weight.c) 在板端零增量组装。

---

## 四、自定义 Ascend C 算子如何与模型串接？

整个串接的本质是**同一个 `op_type` 字符串及输入输出签名在 5 个层次上精确对齐**：

```text
[1] Ascend C 算子源码 (op_host + op_kernel)
      │  build_*.sh (CMake -DASCEND_COMPUTE_UNIT=kirinx90 + ascendc_impl_build.py)
      ▼
    Vendor OPP Overlay (aic-kirinx90-ops-info.ini + host 注册 .so + kernel 入口)
                                                                       │
[2] PyTorch 前端占位算子                                               │
    @torch.library.custom_op / LIB.define + register_fake / Meta       │
      │                                                                │
[3] TorchAir Converter                                                 │
    @torchair.register_fx_node_ge_converter                            │
    → ge_op(op_type="X90...", inputs={...}, outputs=[...])             │
      │  (op_type 与输入输出槽位名必须与 [1] op_host 严格一致)          │
      ▼                                                                │
    .air 图中的自定义节点 ──────────────▶ [4] ATC (ASCEND_CUSTOM_OPP_PATH)
                                               │  查表 Tiling + 编译 AI Core 核函数
                                               ▼
                                             .omc 离线模型
                                               │
                                               ▼
                                          [5] 板端 cann-local-lm 运行时
                                              (不单调算子，按张量名编排 6 张 OMC)
```

本仓库当前实际使用的**三套主力自定义算子包**：

| 算子包 | 源码路径 | 构建脚本 | 代表算子 |
| --- | --- | --- | --- |
| **T64 Prefill（`<4s`）** | `targets/cpro/prefill-t64-under4s/allops/` | [build_vendor.sh](../targets/cpro/prefill-t64-under4s/allops/build_vendor.sh) | `X90FloatGateGdr`、`X90ExpertUpQuant`、`X90RoutedGmmFp32`、`X90RmsNormQuant`、`X90RmsNormQuantGate`、`X90MoeInputProjections`、`X90MainRouter` |
| **T16 Verify（`vopt5d`）** | `targets/cpro/ops/verify-vopt/` | [build_ops_vopt.sh](../targets/cpro/ops/verify-vopt/build_ops_vopt.sh) | `X90Chunk16PredictRanks`、`X90Chunk16ReplayRanks`、`X90VerifyFlatAttention16V2`、`X90DflashBlockLinear`、`X90QLinearSmallFp32Token`、`X90VerifyRoutedTop8`、`X90VerifyLmHead` |
| **6L Draft（`draft6-fast-v4` + Top1）** | `targets/cpro/ops/draft-fast/`、`targets/cpro/ops/draft-top1/` | [build_ops_draft_fast.sh](../targets/cpro/ops/draft-fast/build_ops_draft_fast.sh) | `CustomMatmul`、`X90DraftCacheWrite`、`X90DraftIncAttention`、`X90DraftRmsNorm`、`StableArgMax` |

---

## 五、推荐的循序渐进源码阅读路径

建议按以下 **5 个阶段**由浅入深阅读，先懂算法与数据流，再看编译导出，最后啃板端调度和 Ascend C 算子微架构。

### 阶段 1：建立全局概念 & 纯 CPU 跑通块验证原理（0 硬件依赖）

1. [DFLASH_DELIVERY.md](DFLASH_DELIVERY.md) — **首读总纲**：掌握 6-OMC 清单、实测指标、170 题 devset 结果与全仓源码索引。
2. [model-architecture.md](model-architecture.md) 与 [model-reproduction.md](model-reproduction.md) — 熟悉 Target/Draft 层结构、anchor/mask 机制与 CPU 验证命令。
3. [block_verify_example.py](../reference/block_verify_example.py) — **最适合首读的 Python 代码（76 行）**：用 4 层 Target + 2 层 Draft 在 CPU 上跑完整块 Verify 与受控部分接受。
4. 顺着 `block_verify_example.py` 深入参考层核心逻辑：
   - [generation.py](../model/qwen35_moe_dflash/fused/generation.py)：逐轮 DFlash 生成调度
   - [session.py](../model/qwen35_moe_dflash/fused/session.py) & [model.py](../model/qwen35_moe_dflash/fused/model.py)：前缀匹配截断、GDN/KV 状态提交与恢复
   - [model/qwen35_moe_dflash/model.py](../model/qwen35_moe_dflash/model.py)：标准 PyTorch 版 `DFlashDraftModel` 定义

### 阶段 2：掌握 PyTorch → AIR → OMC 最小闭环与单图编译机制

1. [setup-x90-environment/SKILL.md](../.skills/setup-x90-environment/SKILL.md) — CANN 9.3.0 工具链、TorchAir 导出与 ATC 编译基础。
2. [pytorch_add.py](../.skills/setup-x90-environment/scripts/pytorch_add.py) → [draft-public/export_air.py](../targets/cpro/draft-public/export_air.py) — 从最简单 `Add` 算子过渡到带外置权重的 6 层 Draft 导出。
3. [torch_weight_export.py](../model/qwen35_moe_dflash/draft/incremental/torch_weight_export.py) — 理解外置权重 `FileConstant` 的原生拦截实现。
4. 单图 40L 突破关键源码：
   - [ge-9.3-mobile-fileconstant.patch](../targets/cpro/prefill-t64-under4s/compiler/patches/ge-9.3-mobile-fileconstant.patch)（53 行看懂 `>5 GiB` 权重重定位修复）
   - [audit_omc.py](../targets/cpro/prefill-t64-under4s/compiler/audit_omc.py)（理解 OMC 二进制容器与重定位审计）

### 阶段 3：精读最新 6-OMC 生产导出与官方引擎板端调度

1. **Draft 导出（最清晰的单文件全流程范本）**：
   - [export_draft6_fast.py](../targets/cpro/scripts/t16-fast/export_draft6_fast.py)（229 行一站式展示 NZ 打包、`custom_op`、6 层增量前向、TorchAir converter 与 AIR 导出）
   - [export_draft_w4_head.py](../targets/cpro/scripts/t16-fast/export_draft_w4_head.py)（3 节点 W4 词表头导出）
2. **40L 单图 Verify 导出**：
   - [export_staged40.py](../targets/cpro/scripts/t16-fast/export_staged40.py) — 重点阅读 `t16_full40`（融合 `embed16 + 40L + head16`、180 输出设计）及 `fast_save_weights`。
3. **40L 单图 T64 Prefill 导出（`<4s` 基线）**：
   - [prefill-t64-under4s/README.md](../targets/cpro/prefill-t64-under4s/README.md) 与 [compiler/build.py](../targets/cpro/prefill-t64-under4s/compiler/build.py)
   - [export_prefill_t64_staged.py](../targets/cpro/scripts/t16-fast/export_prefill_t64_staged.py)（在 `<4s` 基线上增加 8 路 DFlash 特征提取，支持 `--layers-per-block 40`）
4. **官方 `cann-local-lm` 板端推理客户端**：
   - [run_dflash_1024_200.sh](../targets/cpro/scripts/t16-fast/cann_lm_dflash/run_dflash_1024_200.sh)
   - [dflash_cann_lm_bench.cpp](../targets/cpro/scripts/t16-fast/cann_lm_dflash/dflash_cann_lm_bench.cpp) — 重点看 `LmModel`、`StagedT64Prefill`、`StagedT16Verify`、`RunDraftStep` 及 `main()` / `RunEvalBatch()` 的完整数据流与 4 线程 CPU 并行提交。

### 阶段 4：深入 Ascend C 自定义算子（从简到难）

1. **单算子入门（结构最干净）**：
   - [draft-top1/README.md](../targets/cpro/ops/draft-top1/README.md)、[op_host/stable_arg_max.cpp](../targets/cpro/ops/draft-top1/op_host/stable_arg_max.cpp)、[op_kernel/stable_arg_max.cpp](../targets/cpro/ops/draft-top1/op_kernel/stable_arg_max.cpp)
2. **Draft 算子包（`draft6-fast-v4`）**：
   - [build_ops_draft_fast.sh](../targets/cpro/ops/draft-fast/build_ops_draft_fast.sh)、[op_host/ops_draft.cpp](../targets/cpro/ops/draft-fast/op_host/ops_draft.cpp)、[op_kernel/custom_matmul.cpp](../targets/cpro/ops/draft-fast/op_kernel/custom_matmul.cpp)、[op_kernel/x90_draft_inc_attention.cpp](../targets/cpro/ops/draft-fast/op_kernel/x90_draft_inc_attention.cpp)
3. **Verify 核心算子包（`vopt5d`）**：
   - [build_ops_vopt.sh](../targets/cpro/ops/verify-vopt/build_ops_vopt.sh) & [op_host/ops_vopt.cpp](../targets/cpro/ops/verify-vopt/op_host/ops_vopt.cpp)
   - GDN 预测与前缀重放双子星：[x90_chunk16_predict_ranks.cpp](../targets/cpro/ops/verify-vopt/op_kernel/x90_chunk16_predict_ranks.cpp) & [x90_chunk16_replay_ranks.cpp](../targets/cpro/ops/verify-vopt/op_kernel/x90_chunk16_replay_ranks.cpp)
   - 无 Transpose 块验证 Attention 与量化线性层：[x90_verify_flat_attention16_v2.cpp](../targets/cpro/ops/verify-vopt/op_kernel/x90_verify_flat_attention16_v2.cpp)、[x90_dflash_block_linear.cpp](../targets/cpro/ops/verify-vopt/op_kernel/x90_dflash_block_linear.cpp)、[x90_q_linear_small_fp32_token.cpp](../targets/cpro/ops/verify-vopt/op_kernel/x90_q_linear_small_fp32_token.cpp)
4. **T64 Prefill `<4s` 融合算子与模型封装**：
   - [allops/build_vendor.sh](../targets/cpro/prefill-t64-under4s/allops/build_vendor.sh) & [allops/phase_sources.py](../targets/cpro/prefill-t64-under4s/allops/phase_sources.py)
   - [prefill_fusions.py](../targets/cpro/prefill-t64-under4s/pytorch/models/prefill_fusions.py) & [modeling_qwen3_5_moe_hiai_cpro.py](../targets/cpro/prefill-t64-under4s/pytorch/models/modeling_qwen3_5_moe_hiai_cpro.py)

### 阶段 5：专题深化（按需查阅）

- **量化协议与 MoE/GDN 算子理论详析**：[qwen35-moe-operators-and-quantization-analysis.md](reference/qwen35-moe-operators-and-quantization-analysis.md)
- **Kirin X90 微架构与算子优化模式**：[kirinx90-t64-operator-optimization/SKILL.md](../.skills/kirinx90-t64-operator-optimization/SKILL.md) & [optimize-x90-operators/SKILL.md](../.skills/optimize-x90-operators/SKILL.md)
- **板端零增量权重组装工具**：[pack_t64_zero_delta.py](../targets/cpro/scripts/t16-fast/pack_t64_zero_delta.py) & [assemble_t64_weight.c](../targets/cpro/scripts/t16-fast/assemble_t64_weight.c)
- **性能优化演进历史**：[target40-performance.md](reports/target40-performance.md) & [2026-12-10-t16-vopt5-20tps-report.md](reports/2026-12-10-t16-vopt5-20tps-report.md)
- **部署交付与仓库整洁规范**：[target-delivery-and-release-guidelines.md](target-delivery-and-release-guidelines.md)
