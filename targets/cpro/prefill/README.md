# 蓝区 CPro Target 64K 长上下文多宽度 Prefill（T256 / T128 / T64）+ 配套 64K Cube-FlashDecode 生产源码包

本源码包为 Qwen3.5-35B-A3B（40 层，W4A8，KirinX90 / 蓝区 CPro）完整 **64K（`65,536` tokens）长上下文**统一多宽度 Prefill（支持 **T256 / T128 / T64**，三档共用同一份源码与 `17.351 GiB` 外置权重，仅保留 **23 个活跃 Prefill 自定义算子族**）及配套 **64K Cube 加速 T1 Decode**（仅保留 **22 个活跃 Decode 自定义算子族**，合计 38 个活跃算子族，零废弃算子残留）的生产源码包。覆盖从 PyTorch 源码 → TorchAir AIR → Ascend C 自定义算子编译 → GE 9.3.0 `> 5 GiB` 外置权重编译与 OMC 审计（含 `zero_copy < 4 GiB` 硬门禁）→ **原版 `cann-local-lm`（零引擎补丁）**板端推理与多轮逐位确定性验收的完整可复现链路。生产源码包不含编译后的 `.omc` 模型或部署权重。

---

## 1. 已验证 40 层真机指标（`KirinX90`，`power mode 600`，关闭 profiling）

- **推理引擎**：上游原版 `cann-local-lm`（提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`，**零引擎补丁**），仅调用公开 `hiai::IModelManager` 与 `INDTensorBuffer::SetCacheStatus(4)`（NPU 驻留零 CPU Cache 维护）接口；运行时自动按 OMC 描述符识别分块宽度（`64 / 128 / 256`）与上下文长度（`65,536`），支持单份原地 KV 缓冲（`CPRO_INPLACE_GQA_KV=1`，40 层 64K KV 仅占 `1.25 GiB`），无缝切换至配套 64K Decode。

### 1.1 40 层 64K 多宽度 Prefill 长上下文实测（纯 Prefill `measure_prefill_long`，`SetCacheStatus(4)`，每格 2 遍逐位一致）

| 输入长度 | **T256** (`743` tasks) | **T128** (`743` tasks) | **T64** (`743` tasks) | 跨宽度一致 (`T256 == T128 == T64`) | 最小可用内存 |
|---|---:|---:|---:|---|---:|
| **1K (`1,024`)** | **`1.667 s`** (`614.4 tok/s`，最佳 `1.649 s`) | **`2.010 s`** (`509.5 tok/s`) | **`2.699 s`** (`379.5 tok/s`，快于旧 2K `2.80 s`) | **100% 逐位一致** (`max_abs=0`) | `5.43–5.45 GiB` |
| **4K (`4,096`)** | **`7.095 s`** (`577.3 tok/s`) | **`8.836 s`** (`463.6 tok/s`) | **`11.975 s`** (`342.0 tok/s`) | **100% 逐位一致** (`max_abs=0`) | — |
| **8K (`8,192`)** | **`15.735 s`** (`520.6 tok/s`) | **`19.253 s`** (`425.5 tok/s`) | **`25.623 s`** (`319.7 tok/s`) | **100% 逐位一致** (`max_abs=0`) | — |
| **32K (`32,768`)** | **`101.832 s`** (`321.8 tok/s`) | **`115.065 s`** (`284.8 tok/s`) | **`139.639 s`** (`234.7 tok/s`) | **100% 逐位一致** (`max_abs=0`) | — |
| **64K (`65,536`)** | **`307.799 s`** (`212.9 tok/s`) | 支持（共用权重） | 支持（共用权重） | `2× bit_eq=True` | `5.73 GiB` |

> 注：对比 R2 2K T64 基线（`12.195 s`），64K T256 在 `1K` 输入下提速 **`7.32×`**（相对旧版 2K T256 无退化，且 T64/T128 均快于旧版 2K）；三档宽度共享同一份 `17.351 GiB` 外置权重（`SubGraph_1ea185...weight`）。

### 1.2 40 层 64K Prefill T256 + 配套 64K Cube-FlashDecode 端到端连续生成实测（`measure_target_latency`，`SetCacheStatus(4)`）

| 上下文长度 + 生成步数 | 端到端 Prefill TTFT (`measure_target_latency`) | **64K Decode 延迟** | **64K Decode 吞吐** | 确定性与一致性 |
|---|---:|---:|---:|---|
| **1K (`1,024 + 200`)** (`CS=4`) | `1.748 s` | **`80.18 ms/tok`**（最佳 `78.54 ms/tok`） | **`12.472 tok/s`**（最佳 `12.732 tok/s`，快于旧 2K） | 3 遍 200/200 完全一致，`CS=4 == CS=-1`，`min_mem = 4.97 GiB` |
| *对照：`1K (1,024 + 200)` (`CS=-1`)* | *`1.892 s`* | *`145.15 ms/tok`* | *`6.889 tok/s`* | *`SetCacheStatus(4)` 为 Decode 带来 **`1.81×`** 提速且 200/200 逐位一致* |
| **4K (`4,096 + 30`)** | `7.185 s` | **`83.80 ms/tok`** | **`11.934 tok/s`** | 2 遍 30/30 完全一致 |
| **8K (`8,192 + 30`)** | `15.868 s` | **`85.15 ms/tok`** | **`11.745 tok/s`** | 2 遍 30/30 完全一致 |
| **32K (`32,768 + 20`)** | `101.980 s` | **`96.88 ms/tok`** | **`10.322 tok/s`** | 2 遍 20/20 完全一致 |
| **64K (`65,472 + 20`)** | `307.789 s` | **`111.46 ms/tok`** | **`8.971 tok/s`** | 2 遍 20/20 完全一致 |

- **40 层 65-token 尾块多遍逐位确定性与 R2 精度验收**（40L 64K Prefill T256 + 40L 64K Decode）：
  - `pad=1` 连续 3 遍及 `pad=1 vs pad=33` 全部 4 个解码步完整 `248,320` 维 FP32 logits 均 **`bit_equal=True, max_abs=0`**；
  - 对照 R2 参考 **`4/4` Top-1 完全一致**（`step-0..3`：`cos = 0.9960 / 0.9963 / 0.9944 / 0.9959`，Top-5 重合 `4–5/5`）。

---

## 2. 核心架构与算子优化内容（零废弃算子）

1. **64K 上下文无关融合 FlashAttention Prefill (`X90FlashGqaPrefill`) & 零 `attention_mask` 图剪枝**：
   - 将原 `X90PackGqa + X90GqaWindowQk + X90WindowSoftmax + X90GqaWindowPv` 四算子融合为单一分块在线 Softmax 算子 `X90FlashGqaPrefill`（原生读取 `FRACTAL_NZ` 分页 KV，支持至 `128K` 页表，40L 单块任务数由 `814` 再降至 **`743`**），并从 Prefill 图中完全移除 `[T, max_context]` `attention_mask`；
   - `X90PagedCacheUpdate` 支持原地更新快速路径（`input == input_ref` 时零拷贝），配合运行时单份原地 KV 缓冲，40L 64K KV 内存减半至 **`1.25 GiB`**，且严格满足 KirinX90 ROM `zero_copy < 4.000 GiB` 安全上限（`memory_size = 2.67 GiB`）。
2. **64K Cube 加速 FlashDecode (`AdnFusedInferAttention/decode`) + 融合 `X90PrefillPartialRope (T=1)` + 共享 `DynamicQuant`**：
   - 彻底重写 `AdnFusedInferAttention/decode` 为 Cube 加速 `FlashDecodeCube`（`M=16, N=64, K=256` QK 与 `M=16, N=256, K=64` PV、2 页 64-token 双缓冲 `GM→L1`、驻留 `l0aQ`、局部块最大值归一化 `p_local = exp(s - mBlk)` + FP32 `beta` 累加防 64K FP16 下溢、尾页 UB NaN 清洗），CAModel 单算子 `1K` 较旧 2K 提速 **`6.12×`**、`4K` 较纯 Vector 提速 **`2.78×`**（达到 ~95% MTE2 DDR 带宽上限）；
   - 将融合精确 FP32 算子 `X90PrefillPartialRope` 扩展支持 `T=1` Decode，并放开 `T=1` `DynamicQuant` 复用，使 40L Decode 任务数从 `2,182` 骤降至 **`1,712`**（甚至比旧 2K Decode 的 `2,037` 还少 325 个任务），同时将全图 `Cast` 节点由 `101` 降至仅 `1` 个（彻底规避 CANN 9.3.0 `trans_Cast` 并行编译内核绑定缺陷）。
3. **Prefill 全链路微架构优化（保留最新 23 个活跃 Prefill 算子族）**：
   - 包含 `X90ExpertSumGatedResidualRmsQuant` 跨层融合、`X90ExpertUpQuant` / `X90RoutedGmmFp32`（Multi-Tile L0B 复用 + Quarter-Paced `UpPostUnit`）、`X90MoeInputProjections` 连续多块流水、`X90FloatGateGdr` L1 驻留流水、`X90MainRouter` 硬件 `TransDataTo5HD` Top-8、`X90AddRmsNormQuantGate`、`X90GdnGateQuant`、`X90MergeGqaGateQuant` 等全部已验证优化。

---

## 3. 原始权重与环境配置

检查点哈希清单见 `weights/checkpoints.json`：

- `HF_CHECKPOINT`：原始 `Qwen/Qwen3.5-35B-A3B`（提交 `59d61f3ce65a6d9863b86d2e96597125219dc754`）完整快照或其三分片视图（含 `config.json` 与 `tokenizer.json`）。
- `W4_CHECKPOINT`：group-256 W4 检查点（4 个 `data_part_*.safetensors`，942 张量，`index.json` SHA-256 `32bb50bc296227ead9880795e0f5852bb983f2dbfe06a3fddcc984cd44800440`）。
- 工具链环境变量：
  - 激活 CANN 9.3.0 环境（提供 `ASCEND_HOME_PATH` 与 `atc`）。
  - `TORCH_PYTHON`（PyTorch 2.9 CPU Python 3.10）、`TORCH_NPU_WHEEL`（`torch_npu-2.9.0.post9`）、`TORCH_DELEGATE_SRC`（CANN 9.3.0 `torch_delegate` 源码目录）。
  - 可选：`TRANSFORMERS_SITE`、`TARGET_WEIGHT_CACHE`、`ASCEND_COMPUTE_UNIT`（默认 `kirinx90`，支持 `kirin9030`）、`ASCEND_VENDOR_NAME`（默认 `cprotarget`）。

---

## 4. CANN 9.3.0 `> 5 GiB` 外置权重编译补丁（40 层必需）

原版 CANN 9.3.0 的 `libge_common_base.so` 中 `RemapVarAddrArgsToWeightAddr` / `ConstructSecondaryAddrContext` 使用硬编码 `kMemoryVarManagerMallocSize = 5 GiB` 判断变量区地址，导致 40 层 `--external_weight=2`（权重 `17.35–17.82 GiB > 5 GiB`）中 `0xc1_4000_0000` 之上的 `FileConstant` 参数未被重映射。

本包在 `compiler/patches/` 中提供上游 GE 9.3.0 源码补丁（**严禁在导出后改写 AIR 或在编译后修补 OMC**）：
- `compiler/patches/ge-9.3-mobile-fileconstant.patch`（适用 GE 提交 `fd210281b1a61df8dbc1e1ec5cd79581250ec8e3`）
- `compiler/patches/configure_mobile_base.py`（配合 metadef `ce9755051316d6ebbcf1d95bdc6ff53e4c692559` 头文件，仅构建 `libge_common_base.so`）

将编译出的 `libge_common_base.so` 通过 `--ge-lib` 或 `GE_COMMON_BASE_LIB` 传入 `compiler/build.py`。构建脚本会在 `atc.bin` 运行期实时验证 `/proc/<pid>/maps` 绑定，并在编译后自动执行 `compiler/audit_omc.py` 强制校验：`missing=0`、`mismatches=0`、`fc_ok==total`、`raw_var=0`、`io_offsets_ge_4gib=0`。

---

## 5. 从源码完整复现构建（PyTorch → AIR → OMC）

### 5.1 4 层快速验证（推荐先跑通 4 层门禁）

```bash
python3 compiler/build.py --phase prefill --layers 4 --rows 256 --context 65536 --out "$OUT_PRE4"
python3 compiler/build.py --phase decode  --layers 4 --context 65536 --te-parallel-compiler 1 --out "$OUT_DEC4"
```

### 5.2 完整 40 层 64K Prefill（T256 / T128 / T64）与 64K Decode 生产构建

```bash
export GE_COMMON_BASE_LIB=/path/to/patched/libge_common_base.so

# 1) 40L 64K Prefill（三档共享同一 vendor 与字节一致的 17.351 GiB 外部权重）
python3 compiler/build.py --phase prefill --layers 40 --rows 256 --context 65536 --te-parallel-compiler 2 --out "$OUT_T256"
python3 compiler/build.py --phase prefill --layers 40 --rows 128 --context 65536 --vendor "$PREFILL_VENDOR" --te-parallel-compiler 2 --out "$OUT_T128"
python3 compiler/build.py --phase prefill --layers 40 --rows 64  --context 65536 --vendor "$PREFILL_VENDOR" --te-parallel-compiler 2 --out "$OUT_T64"

# 2) 40L 64K Cube-FlashDecode（推荐 --te-parallel-compiler 1，17.820 GiB 外部权重）
python3 compiler/build.py --phase decode --layers 40 --context 65536 --te-parallel-compiler 1 --out "$OUT_DEC"
```

> 单独审计任意 OMC：`python3 compiler/audit_omc.py /path/to/model.omc --strict`

---

## 6. 原版 `cann-local-lm` 构建与板端推理复现（零引擎补丁）

### 6.1 交叉编译板端推理与评测二进制

`ENGINE_DIR` 指向原版 `cann-local-lm`（提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`）的 `cann_local_lm/engine`，`ENGINE_LIBRARY` 指向对应 OpenHarmony `libcann_lm_engine.so`，`OHOS_SDK_NATIVE` 指向 Native SDK：

```sh
cmake -S runtime -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ENGINE_DIR/ohos/ohos.toolchain.cmake" \
  -DENGINE_DIR="$ENGINE_DIR" -DENGINE_LIBRARY="$ENGINE_LIBRARY" \
  -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE"
cmake --build "$BUILD" --target generate measure_target_latency capture_padding_logits measure_prefill_long
```

### 6.2 板端推理、长上下文评测与多轮确定性验收

将编译产物（`generate`、`measure_target_latency`、`capture_padding_logits`、`measure_prefill_long`）、`runtime/run_target.sh`、原版 `libcann_lm_engine.so` 与 `libc++_shared.so` 置于板端同一目录，确认板端锁定 `power mode 600`（运行时默认启用 `CPRO_INPLACE_GQA_KV=1` 与 `CPRO_STATE_CACHE_STATUS=4`）：

```sh
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/system/lib64/platformsdk/libintl_util.z.so${LD_PRELOAD:+:$LD_PRELOAD}"
unset X90_PROFILE_DIR

# 1) 端到端贪婪生成 + 主机侧文本解码
sh run_target.sh "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_I32" 200 > generation.log
python3 decode_output.py "$TOKENIZER_JSON" generation.log

# 2) 1K..64K 端到端 Prefill + Decode 延迟/吞吐评测（支持自定义长度与生成步数）
./measure_target_latency "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_1024_I32" 1024 200
./measure_target_latency "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_1024_I32" 65472 20

# 3) 纯长上下文 Prefill 基准（1K / 4K / 8K / 32K / 64K）
./measure_prefill_long "$PREFILL_OMC" "$PREFILL_WEIGHTS" 65536 "$PROMPT_1024_I32"

# 4) 65-token 尾块多轮逐位确定性与 pad 不变性校验（pad=1 重复 3 轮 vs pad=33，须 bit_equal=True）
./capture_padding_logits "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_65_I32" 1
./capture_padding_logits "$PREFILL_OMC" "$PREFILL_WEIGHTS" "$DECODE_OMC" "$DECODE_WEIGHTS" "$PROMPT_65_I32" 33
```
