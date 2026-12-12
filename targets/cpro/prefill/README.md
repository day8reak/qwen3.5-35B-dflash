# Qwen3.5-35B-A3B 64K 共享专家权重的 Prefill 与 Decode

本包对应 KirinX90 CPro 上的 40 层 W4A8 Target，使用 T64 Prefill 和 T1 Decode。包内只有模型、算子、编译、执行和测试源码。部署时另备 OMC、外置权重和运行库。板测使用模型适配器直接调用原版 cann-local-lm 的 HiAI 后端与贪婪采样器。完整请求调度、DFlash、Verify 和 Draft 均不在本次测试范围。

## 模型与运行时约定

- T1 的 W13、W2 量化 scale 在 PyTorch 中从 INT64 的低 32 位按位取出 FP32，Decode 算子的输入描述和读取方式随之变更。打包的 W4 权重和有效 scale 位保持一致。
- 每层两个权重和两个 scale 由 GE 直接编入共享段。40 层共 160 个常量，占 16,609,443,840 字节。构建器在 ATC 阶段启用 `GE_EXTERNAL_WEIGHT=2` 及 `GE_MOBILE_WEIGHT_SHARE_OPS`，保留原始 AIR 和编译器生成的 OMC。
- `check_shared_pair.py` 在部署前核对两个共享文件的 SHA-256、逐项布局、重定位、上下文与状态描述。部署目录包含 `prefill.omc`、`decode.omc`、两份私有 `weight/SubGraph_*.weight` 和一份 `weight/weight_0.weight`。对这两张图使用同一实际权重目录，禁止混用其他版本的文件。硬链接部署后应将原始文件和部署目录都视为只读。
- `generate --resident` 先初始化 Prefill，以 `GetModelID()` 取得共享源，初始化 Decode 时填入 `shareWeightsModelId`。两次 `Init` 均完成后依次调用 Prefill 和 Decode 的 `InitWeights`，两次传入相同的权重目录。40 层运行时如果先装载 Prefill 权重，HiAI 在初始化 Decode 时可能因 `PreCheckModelMemoryLimit` 返回 6 而拒绝构造执行器。两张图按顺序使用同一份请求状态，退出时先释放 Decode。多个输入按顺序独立推理，每个新请求都清零状态、位置和缓存标志。并发请求需要独立的状态和调度。
- 运行引擎使用 cann-local-lm 提交 `12de8120893c40593cda944bd5089e14a3a1cc6d`，无需引擎补丁。40 层外置权重构建依赖下面的 GE 编译器补丁。

## 构建环境

权重文件校验信息见 `weights/checkpoints.json`。设置 `HF_CHECKPOINT` 为 Qwen/Qwen3.5-35B-A3B 提交 `59d61f3ce65a6d9863b86d2e96597125219dc754` 的本地目录，需包含配置和分词器。设置 `W4_CHECKPOINT` 为 group-256 W4 权重目录，含 4 个 `data_part_*.safetensors` 和 942 份张量，`index.json` 的 SHA-256 为 `32bb50bc296227ead9880795e0f5852bb983f2dbfe06a3fddcc984cd44800440`。

激活 CANN 9.3.0，设置 `ASCEND_HOME_PATH`、`TORCH_PYTHON`（Python 3.10 与 PyTorch 2.9.0 CPU）、`TORCH_NPU_WHEEL`（torch_npu 2.9.0.post9）、`TORCH_DELEGATE_SRC`（CANN 9.3.0 的 torch_delegate 源码），按环境设置 `TRANSFORMERS_SITE`。主机审计需要 protobuf，文本解码需要 tokenizers。

GE 9.3.0 在外置权重超过 5 GiB 后会漏掉部分 FileConstant 重定位。对 GE 提交 `fd210281b1a61df8dbc1e1ec5cd79581250ec8e3` 应用 `compiler/patches/ge-9.3-mobile-fileconstant.patch`，配套 metadef 提交 `ce9755051316d6ebbcf1d95bdc6ff53e4c692559`。可使用 `compiler/patches/configure_mobile_base.py` 单独准备 base 构建。用 `GE_COMMON_BASE_LIB` 指向编译的 `libge_common_base.so`。构建器检查 ATC 进程实际加载的库及 OMC 的任务、权重地址和 4 GiB 零拷贝地址上限。

## 从源码构建

以下命令在包根目录执行。将 `OUT` 指向新的工作目录，选用容量足够的磁盘。两个阶段串行编译，每个阶段均直接由源码构建算子、导出并编译。使用 WSL 的 DrvFS 工作目录时，可在调用构建器前执行 `export PYTHONPATH="$PWD/wsl-ipc${PYTHONPATH:+:$PYTHONPATH}"`，让 ATC 的 Python 工作进程使用 Linux 抽象套接字。

```bash
set -eo pipefail
: "${OUT:?set OUT}" "${GE_COMMON_BASE_LIB:?set GE_COMMON_BASE_LIB}"
mkdir -p "$OUT"/{tmp,cache,runs}
export TMPDIR="$OUT/tmp" TEMP="$OUT/tmp" TMP="$OUT/tmp"
export TARGET_WEIGHT_CACHE="$OUT/cache" ASCEND_WORK_PATH="$OUT"
export PYTHONDONTWRITEBYTECODE=1
"$TORCH_PYTHON" tests/test_shared_weights.py -v
build_pair() {
    local layers="$1" work="$OUT/layers-$1"
    mkdir -p "$work"
    python3 compiler/build.py --phase prefill --rows 64 --layers "$layers" --context 65536 \
      --te-parallel-compiler 2 --out "$work" | tee "$work/prefill.log"
    python3 compiler/build.py --phase decode --layers "$layers" --context 65536 \
      --te-parallel-compiler 2 --out "$work" | tee "$work/decode.log"
    python3 compiler/check_shared_pair.py "$(tail -n 1 "$work/prefill.log")" \
      "$(tail -n 1 "$work/decode.log")" --layers "$layers" \
      --out "$work/pair-audit.json" --deploy "$work/model"
}
build_pair 4
# 4 层板测通过后执行 build_pair 40
```

## 板端命令

设置 `ENGINE_DIR` 为上游的 `cann_local_lm/engine`，`ENGINE_LIBRARY` 为对应的 OpenHarmony 版 `libcann_lm_engine.so`，`OHOS_SDK_NATIVE` 指向 OpenHarmony Native SDK。

```bash
cmake -S runtime -B "$OUT/ohos" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ENGINE_DIR/ohos/ohos.toolchain.cmake" \
  -DENGINE_DIR="$ENGINE_DIR" -DENGINE_LIBRARY="$ENGINE_LIBRARY" \
  -DOHOS_SDK_NATIVE="$OHOS_SDK_NATIVE"
cmake --build "$OUT/ohos" --target generate measure_shared_weights
```

将 `model/` 整目录和 `generate`、`measure_shared_weights`、`runtime/run_target.sh`、`libcann_lm_engine.so`、`libc++_shared.so` 放在板端同一工作目录。输入为一维小端 int32 token ID 文件。以下板端命令演示共享常驻、连续多个请求和串行基线。若从主机传输时丢失权限，先执行 `chmod 700 generate measure_shared_weights run_target.sh`。多请求输出用从 0 起的 REQUEST 行分隔，每个生成 token 对应一行 TOKEN。遇到 EOS 或达到上下文上限就停止。

```sh
unset X90_PROFILE_DIR
export CPRO_INPLACE_GQA_KV=1 CPRO_STATE_CACHE_STATUS=4
sh run_target.sh --resident model 200 input1024.bin > one.log
sh run_target.sh --resident model 200 input1024.bin input65.bin input1024.bin > batch.log
sh run_target.sh model/prefill.omc model/weight model/decode.omc model/weight input1024.bin 200 > serial.log
```

把日志取回主机后运行 `python3 decode_output.py "$HF_CHECKPOINT/tokenizer.json" batch.log`。

## 复测方法

在设备独占、功耗模式相同、无 profiling 的条件下测试。40 层两份完整权重超出 32 GB 设备容量，只运行 serial 和 shared。先执行下面的公共设置，再执行定时和精度测试。串行对照使用相同的配对文件，卸载 Prefill 后加载 Decode。若要复测原版，另传原版 T64、T1 及各自的原始权重目录，用原版路径替换串行模式的 4 个图和权重参数。定时测试固定生成 200 个 token，测量首字之后的 199 次 Decode。精度模式额外同步输出并比较全部字节。

```sh
set -e
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LD_PRELOAD="/system/lib64/platformsdk/libintl_util.z.so${LD_PRELOAD:+:$LD_PRELOAD}"
measure_pair() {
    mode="$1"
    shift
    ./measure_shared_weights "$mode" model/prefill.omc model/weight model/decode.omc model/weight "$@"
}
for i in 0 1 2
do
    for mode in serial shared
    do
        measure_pair "$mode" input1024.bin 1024 1 200 1 none unused > "$mode-$i.log"
    done
done
measure_pair shared input1024.bin 1024 1 200 4 none unused > warm.log
mkdir gold65
measure_pair serial input65.bin 65 1 200 1 save gold65
measure_pair shared input65.bin 65 1 200 3 compare gold65
measure_pair shared input65.bin 65 33 200 3 compare gold65
```

主机执行 `python3 tests/analyze_shared_weights.py serial-*.log shared-*.log --out timing.json` 核对每步 ID 并汇总。warm.log 的第 2 到 4 次请求已经复用两张图。分别看 setup_ms、prefill_ms、switch_ms、first_gap_ms 和 ms_per_decode，首字时间计入模型准备或状态清零。共享常驻路径中没有切换时需要执行的模型加载步骤，switch_ms 只记录相邻计时点的开销。用户可感知的停顿以 first_gap_ms 为准。可用 HiAI 日志的 `LoadSpecialShareWeightOnClient` 核对权重文件、源模型 ID 和借用模型 ID。

4 层门禁另对 1024、65 两种长度各建立参考目录，分别用相同宽度的原始串行模型保存所有输出，每种输入至少复测三遍。4 层检查器会额外保存并逐字节检查全部 8 份状态，64K 状态很大，短验收可取 4 步。40 层的 65-token 验收逐步核对完整 FP32 logits，并分别检查 pad=1 和 pad=33。任一处差异都应暂停放行并定位。
