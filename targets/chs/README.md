# Kirin 9030 PC 开发环境与执行入口

目标是 32 GB CHS PC。此分支随附可移植源码、工具链配置和验证入口。35B PC 的 OMC 编译、权重共驻、数值与时延仍待该平台实测。旧 9030 手机的算子来自 NEXT DDK 6.0.1.0；表中标出当时的 shape 与设备证据。[算子与移植边界](../../docs/chs-9030-dflash-migration.md)

## 配置构建主机

准备 CANN 9.3.0 mobile-station Toolkit、**对应 Kirin9030** 的 NN/Math/Transformer OPP、cann-local-lm 的编译器及 PyTorch/TorchAir 导出环境、OHOS Native SDK 和 HDC。将与主机架构相符的 Toolkit 和 SoC 包下载或从联网机带到本机，按发行方安装说明安装到独立目录。Toolkit 自带的 `aic-kirin9030-ops-info-cv.json` 只能说明它有 CV 清单。旧手机的 NEXT 安装树与 X90 的 ops 包均不能证明 35B PC 已具备目标算子。CPro 侧复现使用的 cann-local-lm 提交是 `12de8120893c40593cda944bd5089e14a3a1cc6d`。PC 记录自己使用的版本。[工具链依赖](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/env_dependencies.md) · [CANN Kit 迁移说明](https://developer.huawei.com/consumer/cn/doc/HarmonyOS-Guides/cannkit-migration-guidance-overview/)

在仓库根执行，`RUN` 选在有空间的产物盘。复制样例后填入**本机实际安装目录**。编译用 Python 对应 TBE/GE，前端 Python 对应 PyTorch、TorchAir 和 torch_delegate。两个环境独立填写。

```bash
export RUN=/path/to/chs-run
mkdir -p "$RUN"
cp targets/chs/env.example.sh "$RUN/chs.env"
# 编辑 "$RUN/chs.env"，填写工具链和 PC 配置。
source targets/chs/scripts/activate.sh "$RUN/chs.env"
```

## 编译六层参考 Draft

用真实 Target 与六层 Draft 权重准备 FP16 输入。CHS 参考前端在 PyTorch 中表达时间优先特征投影、激活、绝对 RoPE、完整词表 argmax 和已提交缓存。导出时写出 19 入 / 14 出的顺序；随后将同一份 IR 和权重交给编译器保存 AIR 与 OMC。实际选核、首个不支持的 GE 节点及逐行 Top1 需在 PC 确认。

```bash
"$CHS_FRONTEND_PYTHON" targets/cpro/scripts/prepare_draft.py \
  --target-weights "$TARGET_WEIGHTS" --draft-weights "$DRAFT_WEIGHTS" --output "$RUN/prepared"
bash targets/chs/scripts/build-draft.sh "$RUN/prepared" "$RUN/draft-reference"
```

`TARGET_WEIGHTS` 和 `DRAFT_WEIGHTS` 指向匹配检查点的本机目录。每个构建目录对应一套输入。设备先测空窗、未满窗、满 192 行和滑窗后的绝对位置；比较 15 个 ID、完整 hidden、六对 KV 和下一窗。优化时将 9030 算子接入模型源码/前端 converter，再从头导出。[CHS 导出入口](scripts/export_draft.py) · [39.85 ms CPro 的同源 PyTorch 导出器](../cpro/draft-public/export_packed.py)

## 生成进程内算子包

以下三条可分别准备旧 9030 的 FP16 NZ 矩阵乘、4B Draft 注意力和 QKV Prepare。脚本使用所选 CANN 安装提供的 CMake 模板，生成当前进程使用的 host/tiling 与设备核源码包；设备任务在编图时编译。三份源码包保留各自的 vendor 名。对剩余 GDR、W4、Top1 等源核，可按同一模板挑选匹配的一套 Host、Tiling、Kernel。部分旧 host 库共享相同兼容导出符号，分别打包，避免重复定义。ONNX 的旧前端插件位于各源码目录的 `framework` 下。PyTorch 路径使用 TorchAir converter。

```bash
bash targets/chs/scripts/build-operator.sh nz "$RUN/nz"
bash targets/chs/scripts/build-operator.sh attention "$RUN/attention"
bash targets/chs/scripts/build-operator.sh qkv "$RUN/qkv"
export ASCEND_CUSTOM_OPP_PATH="$RUN/nz/overlay/chsnz:$RUN/attention/overlay/chsattention:$RUN/qkv/overlay/chsqkv${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
```

将已有 9030 NZ 核接入真实 35B Draft 时，可构建一张候选图与上面的 reference 对照。新增的十二个调用位于六层 Q 和 gate/up，词表头继续走完整 FP16 投影。导出前把静态权重按每 16 个输出通道交织；编译前检查两组各六个节点，实机比较对应层输出与同批候选 ID。

```bash
bash targets/chs/scripts/build-draft.sh "$RUN/prepared" "$RUN/draft-nz" nz
```

旧 NZ 可从 M16/K2048/N4096 和 N12288 的真实投影开始；旧注意力与 QKV 先复测自己支持的窗口，再按 35B 的 K208 和非连续有效区修改。注册 package 后，还需在源图中选用对应 op，检查 OMC 中的实际设备任务。[4B 算子](operators/4b) · [0.8B 算子](operators/0.8b) · [原始授权与来源](operators/NOTICE.md)

## 交叉编译 NNRT 运行器并回读

```bash
cmake -S targets/chs/runtime/nnrt_profile_runner -B "$RUN/runner" \
  -DCMAKE_TOOLCHAIN_FILE="$OHOS_NATIVE_SDK/build/cmake/ohos.toolchain.cmake" \
  -DOHOS_ARCH=arm64-v8a -DOHOS_STL=c++_static -DCMAKE_BUILD_TYPE=Release
cmake --build "$RUN/runner" --parallel 2
client=("$HDC")
if [[ -n ${HDC_SERVER:-} ]]; then client+=(-s "$HDC_SERVER"); fi
"${client[@]}" list targets -v
```

在配置中选择实际 PC 序列号 `SN`。以下以单输入单算子为例，设置 `OP_OMC` 与 `INPUT0`。多输入模型逐个发送张量，并在 `--` 后按真实 ABI 顺序列出全部文件。运行器支持内嵌权重的静态 OMC，选中 HIAI_F 后检查所有输入字节数。输出按槽位连续写入 `outputs.bin`，根据 `timing.json` 中的 `output_sizes` 拆开做数值比对。

```bash
board=("${client[@]}" -t "${SN:?select the CHS PC}")
case_dir=/data/local/tmp/chs-case-$(date +%s)-$$
"${board[@]}" shell mkdir "$case_dir"
"${board[@]}" file send "$RUN/runner/nnrt_profile_runner" "$case_dir/runner"
"${board[@]}" file send "$OP_OMC" "$case_dir/model.omc"
"${board[@]}" file send "$INPUT0" "$case_dir/input0.bin"
"${board[@]}" shell chmod 755 "$case_dir/runner"
"${board[@]}" shell "$case_dir/runner" --model "$case_dir/model.omc" --model-name chscase --output "$case_dir/outputs.bin" --report "$case_dir/timing.json" --warmup 2 --iterations 7 -- "$case_dir/input0.bin"
mkdir -p "$RUN/results"
"${board[@]}" file recv "$case_dir/timing.json" "$RUN/results/timing.json"
"${board[@]}" file recv "$case_dir/outputs.bin" "$RUN/results/outputs.bin"
```

相同输入的多次 RunSync 可检查单图热时延。DFlash 的跨轮状态和拒绝后的下一步用驻留调度器接入；参考 0.8B 的[连续前缀决策函数](runtime/dflash_scheduler.cpp)及 CPro 的[滑动缓存和计时实现](../cpro/draft-public/window-runtime)。PC 需要重绑 80 个 Target 状态、八个 tap 和十二个 Draft K/V。[完整验收顺序](../../docs/chs-9030-dflash-migration.md)

## 40 层大权重编译补丁与多宽度 Prefill 复用组件

在 Kirin 9030 上编译 40 层 35B `--external_weight=2`（`> 5 GiB` 外置权重）时，可直接复用 [targets/cpro/prefill](../cpro/prefill/README.md) 中的通用基础设施与最新多宽度源码：

- **GE 9.3.0 `> 5 GiB` `FileConstant` 源码补丁**：[ge-9.3-mobile-fileconstant.patch](../cpro/prefill/compiler/patches/ge-9.3-mobile-fileconstant.patch) 与 [configure_mobile_base.py](../cpro/prefill/compiler/patches/configure_mobile_base.py)，配合 [audit_omc.py](../cpro/prefill/compiler/audit_omc.py) 校验 `missing=0`、`mismatches=0`、`raw_var=0`。
- **多宽度（T64 / T128 / T256）前端、原版 `cann-local-lm` 客户端与多轮确定性门禁**：[targets/cpro/prefill/pytorch](../cpro/prefill/pytorch)、[targets/cpro/prefill/runtime](../cpro/prefill/runtime) 与 [targets/cpro/prefill/tests](../cpro/prefill/tests)。
- **跨设备部署与算子优化通用 skill**：[ascend-mobile-llm-deploy](../../.agents/skills/ascend-mobile-llm-deploy/SKILL.md) 与 [ascend-mobile-operator-optimization](../../.agents/skills/ascend-mobile-operator-optimization/SKILL.md)。
