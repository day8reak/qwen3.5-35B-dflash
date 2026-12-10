# 蓝区 CPro Target Multi-Width (T64 / T128 / T256) Prefill 生产源码包（T256 1.95s / T128 2.38s / T64 3.05s）

本源码包为 Qwen3.5-35B-A3B（40 层，KirinX90 / 蓝区 CPro）统一多宽度分块 Prefill（支持 **T64 / T128 / T256**，三档共用同一份源码与 `17.34 GiB` 外置权重，仅 23 个活跃 Prefill 自定义算子族）的生产源码包，覆盖从 PyTorch 源码 → TorchAir AIR → 自定义算子编译 → ATC OMC → 原版 `cann-local-lm` 板端推理与多轮确定性验收的完整可复现链路。生产包不含转换好的 OMC 模型或部署权重。

## 1. 已验证 40 层真机指标（`KirinX90`，`power mode 600`，关闭 profiling）

- **推理引擎**：上游原版 `cann-local-lm`（提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`，无引擎补丁），调用公开 `hiai::IModelManager`（`EXTREME_HIGH` / `UNSET`），客户端自动按 OMC 输入张量形状识别分块宽度（64 / 128 / 256），共享 80 份状态无缝切换至冻结 T1 Decode。
- **1,024-token Prefill 实测对比（`PREFILL_READY_TO_FIRST_TOKEN_MS`，3 轮连续复测）**：

| 版本 / 分块宽度 | 3 轮实测 (ms) | 中位数 (ms) | 相对 R2 提速 | 40L `.prof` 设备侧耗时 (ms) | 单块 Task 数 | 最小可用内存 (`min_MemAvailable`) |
|---|---:|---:|---:|---:|---:|---:|
| R2 原版基线 (T64) | — | `12,195.4` | `1.00×` | — | — | — |
| 上一轮基线 `cand40-v2` (T64) | `3,231.1 / 3,188.7 / 3,098.4` | `3,188.7` | `3.82×` | `2,972.26` | `1,007` | `6.25 GiB` |
| **本版 T64 (`cand40-t64-v3`)** | `3,106.3 / 3,049.4 / 3,052.3` | **`3,052.3`** | **`4.00×`** | **`2,871.11`** | **`853`** | `6.07 GiB` |
| **本版 T128 (`cand40-t128`)** | `2,376.2 / 2,346.8 / 2,382.6` | **`2,376.2`** | **`5.13×`** | **`2,254.39`** | **`853`** | `6.61 GiB` |
| **本版 T256 (`cand40-t256`)** | `1,938.3 / 1,945.9 / 1,951.6` | **`1,946.0`** | **`6.27×`** | **`1,885.56`** | **`853`** | `6.48 GiB` |

- **40L T256 设备侧主要算子拆解（`1,885.56 ms`，4 chunks 共 `3,412` tasks）**：
  `X90ExpertUpQuant 663.26 ms`（`35.2%`）、`X90QLinearFp32Token 263.22 ms`（`14.0%`）、`X90RoutedGmmFp32 251.22 ms`（`13.3%`）、`X90FloatGateGdr 180.11 ms`（`9.6%`）、`X90MainRouter 100.75 ms`（`5.3%`）、`X90PrefillGdnQkv 66.84 ms`、`X90GdnGateQuant 61.06 ms`、`X90ExactLmHead 14.46 ms`。
- **精度与零随机性多轮确定性验收**：
  - **4 层 39 遍真机确定性压测**：T64 / T128 / T256 三档在 `1024tok`（各 5 遍）、`pad65 p1`（各 5 遍）、`pad65 p33`（各 3 遍）上完整 `logits.f32` 与全部 8 份状态均 **100% 逐位一致**（`bit_equal=True, max_abs=0`）。
  - **40 层跨宽度逐位一致**：T64 / T128 / T256 三档 200-token 贪婪解码 **200/200 token 完全一致**（首 token `248068`，3 轮 `passes_deterministic=true`，Decode 速度 `11.7–12.25 tok/s`）；65-token 推理重复 3 轮 `pad1` 及 `pad1 vs pad33` 全部 4 个解码步完整 248,320 维 FP32 logits 均 **`eq=True, max_abs=0`**，且三档宽度之间 4 步逐位相等；对照 R2 参考 **`4/4` `top1` 一致**（`cos = 0.9950–0.9962`）。

## 2. 核心优化内容（仅保留最新 23 个活跃 Prefill 算子族）

1. **PyTorch 模型、Schema/Meta 与 TorchAir 转换器**（`pytorch/models/modeling_qwen3_5_moe_hiai_cpro.py`、`pytorch/models/prefill_fusions.py`、`pytorch/models/target_ops.py`、`pytorch/models/paged_gqa.py`、`pytorch/cpro/expert_weight_view.py`）：
   - 全链路支持 `rows ∈ {64, 128, 256}` 动态导出，三档共享完全一致的 `17.34 GiB` 外置部署权重。
   - 压缩路由专家 `w2_scale` 为紧凑 FP32；融合 `X90RmsNormQuant`、`X90AddRmsNormQuantGate`（残差加 + RMSNorm + Quant + SharedGateDot + Sigmoid）、`X90GdnGateQuant`（GDN 门控 + RMSNorm + SiLU + Quant）、`X90MergeGqaGateQuant`（GQA 合并 + 门控 + Quant）、`X90MoeInputProjections`（共享一次 `StageA()` 完成 `shared_gate + shared_up + router + SwiGLU + Quant`）、`X90ExpertSumGatedResidual`（内联 `shared_gate` 的单 `LocalMemBar` 残差合并），单块 task 从 `1,007` 降至 **`853`**。
2. **Ascend C 算子微架构与多宽度优化**（`allops/op_host/`、`allops/op_kernel/`、`allops/phase_sources.py`）：
   - `X90ExpertUpQuant` / `X90RoutedGmmFp32`：**Multi-Tile L0B 权重复用**（`packTile` 编码 `valid - 1` 支持 `1..32` 行；Up `relayRows=30` 满用 1024 KiB L1，Down panel-first 双子块共享 32 KiB 权重片并重叠 Panel-0 Vector 与 Panel-1 Cube），T64→T256 MoE 合计下降 **`-830.2 ms`**，且逐位一致。
   - `X90FloatGateGdr`：L1 状态驻留多块流水 `ProcessFastMultiChunk`（2-vhead 共享 Q/K 与 `KK`/`QK` Cube + 8 行分块精确 FP32 `(I+L)^{-1}` 前代 + 融合状态更新），并补齐多块 Phase-0 `V→MTE2` 与尾块切换 `MTE3→MTE2` 屏障，彻底根除多块及 `pad65` 随机性。
   - `X90MainRouter`：零临时栈 `TransDataTo5HD<half>` 转置 + 9 寄存器无别名 `Reg::Max/Min` 插入网络 + `Gather` 转置输出（保留边界回退确保逐位一致）。
   - `X90QLinearFp32Token` / `X90QLinearSmallFp32Token`：单次 DDR 权重读取 L1 复用 + 满宽 Cube 分派（`W=128, MBlk=64` / `W=64, MBlk=64`）+ `Reg::MulAddDst` FMA。
   - 全量 Prefill 算子与 `runtime/` 均已泛化支持 `T64 / T128 / T256`。

## 3. 原始权重与环境配置

检查点哈希清单见 `weights/checkpoints.json`：

- `HF_CHECKPOINT`：原始 `Qwen/Qwen3.5-35B-A3B`（提交 `59d61f3ce65a6d9863b86d2e96597125219dc754`）完整快照或其三分片视图（第 9、13、14 片及对应索引、配置与 `tokenizer.json`）。
- `W4_CHECKPOINT`：2026-11-29 留存的 CPro group-256 W4 检查点（4 个 `data_part_*.safetensors`，942 张量，`index.json` SHA-256 `32bb50bc296227ead9880795e0f5852bb983f2dbfe06a3fddcc984cd44800440`）。
- Python / 工具链环境变量：
  - 激活 CANN 9.3.0 KirinX90 环境（提供 `ASCEND_HOME_PATH` 与 `atc`）。
  - `TORCH_PYTHON`（PyTorch 2.9 CPU Python 3.10）、`TORCH_NPU_WHEEL`（`torch_npu-2.9.0.post9`）、`TORCH_DELEGATE_SRC`（CANN 9.3.0 `torch_delegate` 源码目录）。
  - 可选：`TRANSFORMERS_SITE`、`TARGET_WEIGHT_CACHE`（更换权重或打包代码时务必指向新缓存目录）。

## 4. CANN 9.3.0 `> 5 GiB` 外置权重编译补丁（40 层必需）

原版 CANN 9.3.0 的 `libge_common_base.so` 中 `RemapVarAddrArgsToWeightAddr` / `ConstructSecondaryAddrContext` 使用硬编码 `kMemoryVarManagerMallocSize = 5 GiB` 判断变量区地址，导致 40 层 `--external_weight=2`（权重 `17.34 GiB > 5 GiB`）中位于 `0xc1_4000_0000` 之上的 `FileConstant` 参数未被重映射，上板加载报 `ccGetUpdateBaseAddrTbe failed for opid:0, offset:16`。

本包在 `compiler/patches/` 中附带了上游 GE 9.3.0 源码补丁与裁剪配置脚本（**严禁在导出后改写 AIR 或在编译后修补 OMC**）：
- `compiler/patches/ge-9.3-mobile-fileconstant.patch`（适用 GE 提交 `fd210281b1a61df8dbc1e1ec5cd79581250ec8e3`）
- `compiler/patches/configure_mobile_base.py`（配合 metadef `ce9755051316d6ebbcf1d95bdc6ff53e4c692559` 头文件，仅编译 `ge_common_base` 目标生成 `libge_common_base.so`）

构建出补丁版 `libge_common_base.so` 后，通过 `--ge-lib` 或环境变量 `GE_COMMON_BASE_LIB` 传入 `compiler/build.py`。构建脚本会在 `atc.bin` 运行期间通过 `ld-linux --list` 与 `/proc/<pid>/maps` 实时校验动态库绑定，并在编译完成后自动运行 `compiler/audit_omc.py` 校验 `missing=0`、`mismatches=0`、`fc_ok=1158/1158`、`raw_var=0`。

## 5. 从源码完整复现构建（PyTorch → AIR → OMC）

### 5.1 4 层快速验证（无需 `> 5 GiB` GE 补丁，推荐先验证）

```bash
python3 compiler/build.py --phase prefill --layers 4 --rows 256 --out "$OUT"   # 可选 --rows 64|128|256
```

### 5.2 完整 40 层 Prefill 生产构建（T64 / T128 / T256）

```bash
export GE_COMMON_BASE_LIB=/path/to/patched/libge_common_base.so
python3 compiler/build.py --phase prefill --layers 40 --rows 256 --out "$OUT" --te-parallel-compiler 2
python3 compiler/build.py --phase prefill --layers 40 --rows 128 --out "$OUT" --vendor "$VENDOR" --te-parallel-compiler 2
python3 compiler/build.py --phase prefill --layers 40 --rows 64  --out "$OUT" --vendor "$VENDOR" --te-parallel-compiler 2
```

说明：
- 可通过 `--vendor` / `--air` 复用本次源码编译的算子包或已导出 AIR；三档宽度产出的 40 层 `SubGraph_*.weight` 字节一致，板端可共用同一份权重文件。
- 构建成功后 `$OUT/prefill-40l-*/` 下生成 `prefill.omc`、`weight/SubGraph_*.weight` 与 `build.json`（含全量源码 SHA-256、AIR 合约校验、GE 库 SHA-256 及 OMC 重定位审计结果）。
- 也可单独执行 `python3 compiler/audit_omc.py /path/to/prefill.omc --strict` 对任意 OMC 做内核与 `FileConstant` 重定位审计。

## 6. 原版 `cann-local-lm` 主机构建与板端推理复现

### 6.1 交叉编译多宽度板端推理与测试客户端

`ENGINE_DIR` 指向原版 `cann-local-lm`（提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`）的 `cann_local_lm/engine`，`ENGINE_LIBRARY` 指向对应 OpenHarmony 版 `libcann_lm_engine.so`，`OHOS_SDK_NATIVE` 指向 Native SDK：

```sh
cmake -S runtime -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ENGINE_DIR/ohos/ohos.toolchain.cmake" \
  -DENGINE_DIR="$ENGINE_DIR" -DENGINE_LIBRARY="$ENGINE_LIBRARY" \
  -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE"
cmake --build "$BUILD" --target generate measure_target_latency capture_padding_logits
```

### 6.2 板端推理、计时与多轮确定性验收

将 `generate`、`measure_target_latency`、`capture_padding_logits`、`runtime/run_target.sh`、原版 `libcann_lm_engine.so` 与 `libc++_shared.so` 部署至板端同一目录；板端确认 `power mode 600` 后运行（同一二进制自动适配 T64 / T128 / T256 OMC）：

```sh
# 1) 常规生成与主机侧解码
sh run_target.sh "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_I32" 200 > generation.log
python3 decode_output.py "$TOKENIZER_JSON" generation.log

# 2) 1024-token 无 profiling 实测计时（T256 ~1.95s / T128 ~2.38s / T64 ~3.05s）
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/system/lib64/platformsdk/libintl_util.z.so${LD_PRELOAD:+:$LD_PRELOAD}"
unset X90_PROFILE_DIR CANN_LM_PROFILE_PREFILL CANN_LM_PROFILE_DECODE CANN_LM_X90_PROFILE_DIR CANN_LM_X90_PROFILE HIAI_PROFILING
./measure_target_latency "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_1024_I32" > timing.log

# 3) 65-token 尾块多轮确定性与 pad 不变性校验（pad=1 重复多轮 vs pad=33，须 100% 逐位一致）
./capture_padding_logits "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_65_I32" 1
./capture_padding_logits "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_65_I32" 33
```

主机侧也可直接运行 `tests/verify_prefill_board.py` 一键驱动 3 轮无 profiling 计时、内存采样、3 轮 65-token `pad1` 原始 FP32 logits 逐位确定性校验、`pad1 vs pad33` 逐位不变性与参考 logits 对比，并可用 `tests/parse_prof.py <prefill.omc> <prof_dir> 40` 解析板端 `.prof` 算子耗时表。
