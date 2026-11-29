---
name: setup-x90-environment
description: 在 x86_64 Linux 或 WSL2 配置公开的 CANN 9.3.0 mobile-station Toolkit 和 KirinX90 ops，编译 OMC，经 USB HDC 在 CPro 上运行并校验小图。适用于 X90 纯蓝区环境搭建和连接排障。
---

# Kirin X90 公开编译与上板环境

把主机安装目录、模型仓库和板端运行目录分别管理。本流程的编译输入是带 Ascend IR 的 epair JSON。HF 权重导出和整模型验证分别按模型需求进行。[官方快速入门](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/QUICKSTART.md) · [官方构建指南](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/build_guide.md)

## 连接设备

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

## 编译、运行与验收

```bash
bash "$SKILL_DIR/scripts/check.sh" compile "$ENV_DIR" "$CASE_DIR"
# OHOS_NATIVE_SDK 下应有 llvm/bin/clang 和带 NNRT 头文件、库的 sysroot。
export OHOS_NATIVE_SDK=/path/to/openharmony/native
bash "$SKILL_DIR/scripts/check.sh" board "$CASE_DIR" "$SN"
```

用例为单输入 `FP16[1,16,16,16]` 的 `Add(x,x)`。编译命令对该无权重图设置 `GE_EXTERNAL_WEIGHT=0`；有外置权重的模型应按自身配置编译并部署 sidecar。输出包括 `add.omc`、输入、期望值、每次上板的输出和日志。脚本检查远端退出码与 8192 字节的输出内容，成功后清理该次板端目录；失败时保留现场用于诊断。

在 HAD-W32、`ohos.boot.chiptype=KirinX90`、OpenHarmony 7.1.0.21 上，公开 NNRT 接口枚举到 `HIAI_F`，4096 个 FP16 元素逐字节一致。复现时留意以下实测条件。

- runner 装载设备自带的 `/system/lib64/ndk/libhiai_foundation.so` 后枚举加速器。通过张量描述符核对 dtype、shape 和容量。
- 使用 `OH_NNTensor_GetFd` 和 `DMA_BUF_IOCTL_SYNC` 包住主机侧输入写入与输出读取。只检查 `OH_NNExecutor_RunSync` 的返回码会漏掉缓存可见性错误。
- 选算子时检查当前安装的 `opp/built-in/op_impl/ai_core/tbe/config/kirinx90`。在这个版本上，单独的 ReLU 曾生成 OMC，板端加载却报告 `kernelBin num ... num[0]`。遇到此类错误，用同一请求的 hiaiserver 日志和目标包的算子清单定位。
