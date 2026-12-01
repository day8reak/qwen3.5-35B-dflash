# Kirin X90 外部直通环境

本分支从 `main` 建立，在 Linux 主机上使用公开的 CANN Toolkit 9.3.0 mobile-station、KirinX90 ops 和 OpenHarmony Native SDK，经 USB HDC 把 OMC 部署到 CPro。主机安装、WSL2 USB 恢复与设备回读均记录在 [X90 环境配置 skill](.skills/setup-x90-environment/SKILL.md)。[上游快速入门](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/QUICKSTART.md)

## 40 层 Target 的 1K 实测（2026-12-01）

蓝区 CPro，单请求，1,024 个有效输入 token，贪心输出 200 个 token。采用混合精度全注意力 Prefill 后，原生预热首字为 **7.58–7.60 s**，cann-local-lm 四次实测为 **7.62–7.66 s**。最近两次引擎复跑中，Decode 就绪后为 **9.72–9.78 token/s**，从首字起计入换图后为 **6.35–6.36 token/s**。精确配置的原生 Decode 为 **11.35 token/s**。两种配置的计时和精度对照见 [40 层 Target 性能报告](docs/reports/target40-performance.md)。

## 运行第一个 OMC

从仓库根目录运行下面的命令。`ENV_DIR` 和 `CASE_DIR` 选用新目录。在 HDC 列表中确认设备，将其序列号设为 `SN`，将 OpenHarmony SDK 的 native 目录设为 `OHOS_NATIVE_SDK`。

```bash
SKILL_DIR="$PWD/.skills/setup-x90-environment"
ENV_DIR="$HOME/.local/share/cann-x90/9.3.0"
CASE_DIR="$HOME/x90-add-case"
hdc list targets -v
bash "$SKILL_DIR/scripts/setup.sh" "$ENV_DIR"
FRONTEND_DIR="$HOME/.local/share/cann-x90/pytorch-2.9"
bash "$SKILL_DIR/scripts/setup-pytorch.sh" "$FRONTEND_DIR"
bash "$SKILL_DIR/scripts/check.sh" pytorch "$ENV_DIR" "$FRONTEND_DIR" "$CASE_DIR"
bash "$SKILL_DIR/scripts/check.sh" board "$CASE_DIR" "$SN"
```

本例从 [PyTorch 的 Add 模块](.skills/setup-x90-environment/scripts/pytorch_add.py) 导出 AIR，公开版 ATC 读取该文件生成 OMC。实测设备为 HAD-W32，系统为 OpenHarmony 7.1.0.21。FP16 Add 通过公开 NNRT 的 HIAI_F 后端执行，板端回读的全部 4096 个值与主机参考相同。需要在其他 Codex 工作目录复用时，可将 [skill 目录](.skills/setup-x90-environment) 安装到用户的 Codex skills 目录。

## 六层 Draft 上板

公开分支提供从真实检查点导出六层 PyTorch Draft、编译 KirinX90 OMC、在 CPro 的 NNRT 上计算完整词表并与 PyTorch 对照的入口。[独立运行步骤与实测结果](targets/cpro/draft-public/README.md)

## 模型实现

分支保留 40 层 Target、6 层 Draft 的模型定义、权重和量化接口、状态映射，以及 DFlash 生成与验证逻辑。缩小模型可以在 CPU 上独立运行；复现 35/78 整网所需的权重、版本和参考输出将另行提供。[模型结构](docs/model-architecture.md) · [复现步骤与当前结果](docs/model-reproduction.md)
