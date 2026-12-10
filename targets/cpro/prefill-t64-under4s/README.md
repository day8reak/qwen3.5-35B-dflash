# 蓝区 CPro Target T64 Prefill 生产源码包（3.19s 新基线）

本源码包为 Qwen3.5-35B-A3B（40 层，KirinX90 / 蓝区 CPro）T64 Prefill `< 4s` 优化后的生产基线，覆盖从 PyTorch 源码 → TorchAir AIR → 自定义算子编译 → ATC OMC → 原版 `cann-local-lm` 板端推理与验收的完整可复现链路。生产包不含转换好的 OMC 模型或部署权重。

## 1. 已验证基线指标（实机 `KirinX90`，`power mode 600`）

- **推理引擎**：上游原版 `cann-local-lm`（提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`，无引擎补丁），调用公开 `hiai::IModelManager`（`EXTREME_HIGH` / `UNSET`），关闭 profiling，1,024-token 输入（16 块 T64）+ 冻结 T1 Decode。
- **1K Prefill TTFT (`PREFILL_READY_TO_FIRST_TOKEN_MS`)**：
  - 3 次连续复测：**`3,231.107 ms` / `3,188.729 ms` / `3,098.411 ms`**（中位数 **`3,188.7 ms` / `3.19 s`**，较 R2 原版基线 `12,195.4 ms` 提速 **`3.82×`**，较 `< 4,000 ms` 目标余量 **`811 ms`**）。
- **40 层板端设备算子耗时（独立 profiling 采集）**：`2,972.26 ms`（16 块共 `16,112` 个 device task，单块 `1,007` 个 task；Top 算子：`X90ExpertUpQuant 1,184.1 ms`、`X90RoutedGmmFp32 525.1 ms`、`X90QLinearFp32Token 300.7 ms`、`X90FloatGateGdr 260.9 ms`、`X90MainRouter 137.5 ms`）。
- **精度与不变性**：
  - 65-token 尾块 pad 不变性（`pad=1` vs `pad=33`，`step-0..3`）：全部 **100% 逐位一致**（`eq=True, max_abs=0, cos=1.00000000`）。
  - 对照 R2 参考 logits（`step-0..3`）：`cos = 0.9939–0.9960`，**`4/4` `top1` 完全一致**（差异来自本版精确 FP32 分块前代 `(I+L)^{-1}` GDR 替代原 3 步 FP16 Newton-Schulz）。
  - 200-token 贪心 Decode：3 轮输出完全一致，首 token `248068` 与参考一致，生成速度 `12.13–12.44 tok/s`。
- **内存占用**：`peak VmHWM = 115,308 KB`（`112.6 MiB`），`min MemAvailable = 6,246,400 KB`（`5.96 GiB`）。

## 2. 核心优化内容（源码位置）

1. **PyTorch 模型与算子注册**（`pytorch/models/modeling_qwen3_5_moe_hiai_cpro.py`、`pytorch/models/prefill_fusions.py`、`pytorch/models/target_ops.py`、`pytorch/models/paged_gqa.py`、`pytorch/cpro/expert_weight_view.py`）：
   - 移除 Full-Attention 的 3 处 `Transpose` 与 `[live, 2048)` 无效尾零清零；压缩路由专家 `w2_scale` 为紧凑 FP32（40 层部署权重由 `19.18 GiB` 降至 `17.40 GiB`）。
   - 新增 4 个融合算子（完整 PyTorch schema + Meta + TorchAir converter + Ascend C host/kernel）：
     - `X90RmsNormQuant`（融合 `input_layernorm` + `DynamicQuant`，消除中间 FP16 DDR 读写）
     - `X90RmsNormQuantGate`（融合 `post_attention_layernorm` + `DynamicQuant` + `shared_expert_gate` 点积与 Sigmoid）
     - `X90MoeInputProjections`（共享一次 `StageA()` 完成 `shared_gate + shared_up + router + SiluPatch + Mul + DynamicQuant`）
     - `X90ExpertSumGatedResidual`（将 `shared_gate * shared` 内联进单 `LocalMemBar` 残差合并）
2. **Ascend C 算子微架构优化**（`allops/op_host/`、`allops/op_kernel/`、`allops/phase_sources.py`）：
   - `X90FloatGateGdr`：2-vhead 共享 Q/K 与 `KK`/`QK` Cube 计算 + 4 行分块精确 FP32 `(I+L)^{-1}` 前代 + 融合状态更新（`699 ms → 261 ms`）。
   - `X90RoutedGmmFp32` / `X90ExpertUpQuant`：基于 `HardEvent::M_MTE1(4,5)` 的 tile 级双缓冲流水线、预扫描紧凑 `uint32_t` 任务列表、base `LocalTensor` 引用去运行时分支（`883 ms → 525 ms`）。
   - `X90MainRouter`：转置 `keysT[10,64]` 向量化批处理 + `Reg::Scatter` 元素偏移（`250 ms → 137 ms`）。
   - `X90WindowSoftmax`、流水线 `X90QLinearFp32Token` / `X90QLinearSmallFp32Token` / `X90ExactLmHead` / `X90PrefillGdnQkv` / `TargetGdnGate` / `X90RouteQuantizedRows` / `X90Sigmoid` / `X90OffsetRmsnorm` / `DynamicQuant` / `SiluPatch`。

## 3. 原始权重与环境配置

检查点哈希清单见 `weights/checkpoints.json`：

- `HF_CHECKPOINT`：原始 `Qwen/Qwen3.5-35B-A3B`（提交 `59d61f3ce65a6d9863b86d2e96597125219dc754`）完整快照或其三分片视图（第 9、13、14 片及对应索引、配置与 `tokenizer.json`）。
- `W4_CHECKPOINT`：2026-11-29 留存的 CPro group-256 W4 检查点（4 个 `data_part_*.safetensors`，942 张量，`index.json` SHA-256 `32bb50bc296227ead9880795e0f5852bb983f2dbfe06a3fddcc984cd44800440`）。
- Python / 工具链环境变量：
  - 激活 CANN 9.3.0 KirinX90 环境（提供 `ASCEND_HOME_PATH` 与 `atc`）。
  - `TORCH_PYTHON`（PyTorch 2.9 CPU Python 3.10）、`TORCH_NPU_WHEEL`（`torch_npu-2.9.0.post9`）、`TORCH_DELEGATE_SRC`（CANN 9.3.0 `torch_delegate` 源码目录）。
  - 可选：`TRANSFORMERS_SITE`、`TARGET_WEIGHT_CACHE`（更换权重或打包代码时务必指向新缓存目录）。

## 4. CANN 9.3.0 `> 5 GiB` 外置权重编译补丁（40 层必需）

原版 CANN 9.3.0 的 `libge_common_base.so` 中 `RemapVarAddrArgsToWeightAddr` / `ConstructSecondaryAddrContext` 使用硬编码 `kMemoryVarManagerMallocSize = 5 GiB` 判断变量区地址，导致 40 层 `--external_weight=2`（权重 `17.40 GiB > 5 GiB`）中位于 `0xc1_4000_0000` 之上的 `FileConstant` 参数未被重映射，上板加载报 `ccGetUpdateBaseAddrTbe failed for opid:0, offset:16`。

本包在 `compiler/patches/` 中附带了上游 GE 9.3.0 源码补丁与裁剪配置脚本（**严禁在导出后改写 AIR 或在编译后修补 OMC**）：
- `compiler/patches/ge-9.3-mobile-fileconstant.patch`（适用 GE 提交 `fd210281b1a61df8dbc1e1ec5cd79581250ec8e3`）
- `compiler/patches/configure_mobile_base.py`（配合 metadef `ce9755051316d6ebbcf1d95bdc6ff53e4c692559` 头文件，仅编译 `ge_common_base` 目标生成 `libge_common_base.so`）

构建出补丁版 `libge_common_base.so` 后，通过 `--ge-lib` 或环境变量 `GE_COMMON_BASE_LIB` 传入 `compiler/build.py`。构建脚本会在 `atc.bin` 运行期间通过 `ld-linux --list` 与 `/proc/<pid>/maps` 实时校验动态库绑定，并在编译完成后自动运行 `compiler/audit_omc.py` 校验 `missing=0`、`mismatches=0`、`fc_ok=total`、`raw_var=0`。

## 5. 从源码完整复现构建（PyTorch → AIR → OMC）

### 5.1 4 层快速验证（无需 `> 5 GiB` GE 补丁，推荐先验证）

```bash
python3 compiler/build.py --phase prefill --layers 4 --out "$OUT"
```

### 5.2 完整 40 层 T64 Prefill 生产构建

```bash
export GE_COMMON_BASE_LIB=/path/to/patched/libge_common_base.so
python3 compiler/build.py --phase prefill --layers 40 --out "$OUT" --te-parallel-compiler 2
```

说明：
- 可额外通过 `--vendor` / `--air` 复用已编译算子包或已导出 AIR；`--phase both` 同时构建 Prefill 与 Decode。
- 构建成功后 `$OUT/prefill-40l-*/` 下生成 `prefill.omc`、`weight/SubGraph_*.weight` 与 `build.json`（含全量源码 SHA-256、AIR 合约校验、GE 库 SHA-256 及 OMC 重定位审计结果）。
- 也可单独执行 `python3 compiler/audit_omc.py /path/to/prefill.omc --strict` 对任意 OMC 做内核与 `FileConstant` 重定位审计。

## 6. 原版 `cann-local-lm` 主机构建与板端推理复现

### 6.1 交叉编译板端测试客户端

`ENGINE_DIR` 指向原版 `cann-local-lm`（提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`）的 `cann_local_lm/engine`，`ENGINE_LIBRARY` 指向对应 OpenHarmony 版 `libcann_lm_engine.so`，`OHOS_SDK_NATIVE` 指向 Native SDK：

```sh
cmake -S runtime -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ENGINE_DIR/ohos/ohos.toolchain.cmake" \
  -DENGINE_DIR="$ENGINE_DIR" -DENGINE_LIBRARY="$ENGINE_LIBRARY" \
  -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE"
cmake --build "$BUILD" --target generate measure_target_latency capture_padding_logits
```

### 6.2 板端推理、计时与精度验收

将 `generate`、`measure_target_latency`、`capture_padding_logits`、`runtime/run_target.sh`、原版 `libcann_lm_engine.so` 与 `libc++_shared.so` 部署至板端同一目录；板端确认 `power mode 600` 后运行：

```sh
# 1) 常规生成与主机侧解码
sh run_target.sh "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_I32" 200 > generation.log
python3 decode_output.py "$TOKENIZER_JSON" generation.log

# 2) 1024-token 无 profiling 实测计时（复现 ~3.19s 首 token 延迟）
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/system/lib64/platformsdk/libintl_util.z.so${LD_PRELOAD:+:$LD_PRELOAD}"
unset X90_PROFILE_DIR CANN_LM_PROFILE_PREFILL CANN_LM_PROFILE_DECODE CANN_LM_X90_PROFILE_DIR CANN_LM_X90_PROFILE HIAI_PROFILING
./measure_target_latency "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_1024_I32" > timing.log

# 3) 65-token 尾块 pad 不变性校验（pad=1 vs pad=33）
./capture_padding_logits "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_65_I32" 1
./capture_padding_logits "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_65_I32" 33
```

主机侧也可直接运行 `tests/verify_prefill_board.py` 一键驱动 3 轮无 profiling 计时、内存采样、65-token pad 不变性与参考 logits 对比，并可用 `tests/parse_prof.py <prefill.omc> <prof_dir> 40` 解析板端 `.prof` 算子耗时表。
