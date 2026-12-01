---
name: setup-x90-environment
description: 在 x86_64 Linux 或 WSL2 配置公开的 CANN 9.3.0 mobile-station Toolkit 和 KirinX90 ops，从 PyTorch 导出 AIR 并编译 OMC，安装 Linux HDC，在 CPro 上用 cann-local-lm 或原生 NNRT 运行模型、校验输出并回收 HiAI profiling。
---

# Kirin X90 公开编译与上板环境

把主机安装目录、模型仓库和板端运行目录分别管理。小图可以从 PyTorch 模型或已有 epair 起步。完整 HF 权重、量化和整网精度分别按模型需求验证。[官方快速入门](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/QUICKSTART.md) · [官方构建指南](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/build_guide.md)

## 连接设备

Linux x86-64 / WSL2 可使用 DevEco Command Line Tools 中的 Linux toolchains，或已保存的 HDC 离线 ZIP。将同版 `hdc` 和 `libusb_shared.so` 安装到新的用户目录。安装器接受 SDK ZIP、已解压的 toolchains 目录和两文件离线包。本项目 D 盘工具包名为 `hdc-linux-x86_64-3.2.0e.zip`，配套 SHA-256 文件可用于检查离线副本。[华为开发者工具下载](https://developer.huawei.com/consumer/cn/deveco-studio/resources/) · [HDC 使用说明](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/hdc)

```bash
python3 "$SKILL_DIR/scripts/install-hdc.py" "$HDC_PACKAGE" "$HOME/.local/share/hdc-3.2.0e"
export PATH="$HOME/.local/share/hdc-3.2.0e:$PATH"
hdc -v
hdc list targets -v
```

已有模型用 [cann-local-lm 推理与 profiling](references/inference-and-profiling.md) 部署 Prefill、Decode、tokenizer 和外置权重，用 `bbit` 或 `cllm generate` 生成文本，按图回收原始设备事件。先验证采集环境可运行 `check.sh board-profile CASE_DIR HDC_SERIAL OUTPUT_ROOT`。

用户要求先连设备时，优先执行 `hdc list targets -v`。对选中的序列号执行 `hdc -t "$SN" shell 'echo SHELL_READY; param get ohos.boot.chiptype; param get const.product.model; param get const.ohos.fullname'`。用返回标记、SoC 和系统信息确认已进入目标板。WSL 下出现空列表、重新插拔或权限错误时，按 [USB 连接与恢复](references/usb.md) 定位。

## 安装编译环境

在干净的 Bash 会话中，准备普通 Linux 用户、Python 3.10 或以上及 venv、Git、curl、CMake 3.18 或以上、Make 和 GCC/G++。实测主机为 Ubuntu 22.04 x86_64。主机需要访问软件源，或在 `CANN_PACKAGE_CACHE` 下提供官方同名的两个安装包。脚本使用安装器的静默模式，按上游约定接受对应软件许可。

```bash
# SKILL_DIR 指向本 skill 目录，ENV_DIR、CASE_DIR 分别指向待新建的目录。
bash "$SKILL_DIR/scripts/setup.sh" "$ENV_DIR"
source "$ENV_DIR/activate.sh"
command -v cann_lm_compile
printf '%s\n' "$ASCEND_HOME_PATH" "$SOC_VERSION"
```

安装脚本按 Toolkit、KirinX90 ops 的顺序装入同一前缀，固定使用公开的 cann-local-lm 源码版本，构建 C++ 编译器。安装记录、venv 和构建依赖均放入 `ENV_DIR`。脚本用私有 mount namespace 隔离安装器对当前用户默认 CANN 路径的写入，所在系统需要支持普通用户创建 user/mount namespace。失败时检查 `ENV_DIR/logs`。若环境已存在，直接激活并用下面的小图验证；选用已有的 CANN 时确认 `ASCEND_HOME_PATH`、`LD_LIBRARY_PATH` 和 `SOC_VERSION=KirinX90` 对应同一套安装。

## 从 PyTorch 导出 AIR、编译并上板

`pytorch` 使用 [PyTorch 模型脚本](scripts/pytorch_add.py) 定义的 `forward(x) = torch.add(x, x)`。导出前端使用独立的 CPU venv，实测为 Python 3.10、PyTorch 2.9.0+cpu 和 Ascend 官方 2.9.0.post9 wheel 中的 TorchAir。需要匹配当前 Python 和主机架构的 wheel。可以通过 `X90_WHEEL_CACHE` 提供本地缓存的这两个官方 wheel。

```bash
FRONTEND_DIR="$HOME/.local/share/cann-x90/pytorch-2.9"
bash "$SKILL_DIR/scripts/setup-pytorch.sh" "$FRONTEND_DIR"
bash "$SKILL_DIR/scripts/check.sh" pytorch "$ENV_DIR" "$FRONTEND_DIR" "$CASE_DIR"
# SN 来自 hdc list targets -v，OHOS_NATIVE_SDK 为带 NNRT 的 native 目录。
bash "$SKILL_DIR/scripts/check.sh" board "$CASE_DIR" "$SN"
```

`torchair.dynamo_export` 在 CPU 上把该模型转换为 `Data → Add → NetOutput`，写出 `add.air`。脚本使用上游 Lite 上下文关闭依赖主机 NPU 的融合，并在文件写出的位置保存 TorchAir 已生成的 GE ModelDef 原始字节。导出时按调用方声明核对图中的单算子类型。随后单独启动的 ATC 仅从磁盘读取 AIR。

```bash
atc --framework=1 --model="$CASE_DIR/add.air" --soc_version=KirinX90 --output="$CASE_DIR/add"
```

板端输入和参考输出由同一个 PyTorch 模型在 CPU 生成。查看 `pytorch.log`、`dynamo.pbtxt`、`atc.log`，以及 `replays/run-*/board.log`、`output.bin`、`compare.log`。实测正确输出的 SHA-256 为 `810234c98d97d6ec79e309a99d958e6df159495d43b9a9f813ad35a34b3f6323`。

## 编译独立自定义算子

在已验证的 CANN 9.3.0 安装上，`tools/op_project_templates/ascendc/customize` 提供工程模板。用 `ASCEND_COMPUTE_UNIT=kirinx90` 构建 host 注册与 tiling，再按生成的 `aic-kirinx90-ops-info.ini` 调用工具包自带的 `ascendc_impl_build.py` 生成设备编译入口。把 `ASCEND_CUSTOM_OPP_PATH` 设为本次构建的 vendor 目录后调用 ATC。

用于单输入、单输出静态图的 `run_add.c` 可通过可选的最后两个参数校验 NNRT 实际 dtype、物理 shape 和字节数。Draft StableArgMax 的实测参数为 `fp16:1x1x15x248320 i32:1x15x1x1`。省略参数时校验原 Add 小图的 ABI。实测形状适用范围为该 OMC 与设备后端。

## 使用公开 epair 流程

已有 epair 或需要对照上游转换器时，用下面任一命令生成新的用例目录。两种方式均可用上面的 `board` 命令上板。

```bash
# 从同一 PyTorch 模型经 torch.export、torch_delegate 和官方转换器生成 epair、AIR、OMC。
bash "$SKILL_DIR/scripts/check.sh" pytorch-epair "$ENV_DIR" "$FRONTEND_DIR" "$CASE_DIR-epair"
# 仅验证编译器与设备时，使用仓库内置的固定 Add epair。
bash "$SKILL_DIR/scripts/check.sh" compile "$ENV_DIR" "$CASE_DIR-fixed"
```

两种小图都使用 `GE_EXTERNAL_WEIGHT=0`，输入为 `FP16[1,16,16,16]`。带外置权重的实际模型需按配置部署对应 sidecar、保持相对路径，并核对输入输出槽位。板端脚本检查退出码、张量 shape 和 dtype，回收输出并逐字节比较，成功后清理本次板端目录。失败时保留该次目录和日志。

在 HAD-W32、`ohos.boot.chiptype=KirinX90`、OpenHarmony 7.1.0.21 上，公开 NNRT 接口枚举到 `HIAI_F`，4096 个 FP16 元素逐字节一致。复现时留意以下实测条件。

- runner 装载设备自带的 `/system/lib64/ndk/libhiai_foundation.so` 后枚举加速器。通过张量描述符核对 dtype、shape 和容量。
- 使用 `OH_NNTensor_GetFd` 和 `DMA_BUF_IOCTL_SYNC` 包住主机侧输入写入与输出读取。只检查 `OH_NNExecutor_RunSync` 的返回码会漏掉缓存可见性错误。
- 选算子时检查当前安装的 `opp/built-in/op_impl/ai_core/tbe/config/kirinx90`。在这个版本上，单独的 ReLU 曾生成 OMC，板端加载却报告 `kernelBin num ... num[0]`。遇到此类错误，用同一请求的 hiaiserver 日志和目标包的算子清单定位。

## 从小图扩展到带权重的 Transformer

在本次 CANN 9.3.0 环境中，FP16 线性层可从 PyTorch 导出为 `MatMulV3(x, weight, transpose_x2=true)`。ATC 使用 `--input_format=ND` 和公开工具链的 `--fusion_switch_file="$GE_FUSION_SWITCH_FILE"`。以 `[16,2048] × [512,2048]ᵀ` 为例，CPro 的两个输入槽位报告 65,536 和 2,097,152 字节，输出为 16,384 字节。用图内的参数名和实际描述符绑定输入，尤其是形状相同的 cos 和 sin。

TorchAir 生成的 `FileConstant` 按 AIR 中的相对路径读取。保存 AIR 及其同级 `weight/` 目录，在该目录的父目录中启动 ATC。测试模型时用两组不同输入，在主机上独立计算参考 hidden、完整 logits 和首个最大值索引；同一张图成功返回也可能给出偏离参考的结果。

六层 Draft 的公开示例包含独立的 PyTorch 参考、五输入 NNRT runner、板端分块词表投影及逐行 Top1 比较，可用于带权重模型的环境复验。[六层 Draft 编译、上板与对照](https://github.com/day8reak/qwen3.5-35B-dflash/tree/external/cpro-cann-9.3.0/targets/cpro/draft-public)
