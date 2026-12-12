# Qwen3.5-35B-A3B · 共享专家权重的 Prefill 与 Decode

本分支提供 KirinX90 CPro 上 40 层 T64 Prefill 和 T1 Decode 的共享常驻实现。两张 64K 图共用 15.47 GiB 专家权重，使用原版 `cann-local-lm` 公开接口。

1,024 输入、生成 200 个 token 时，首字到第二字的中位间隔从 8.746 秒降到 74.23 毫秒。首次请求的首字时间增加 1.56 秒，总耗时从 33.01 秒降至 25.89 秒。同进程后续请求总耗时为 18.37 秒。板测使用 HiAI 执行器和模型适配器。

[源码、构建与板端运行](targets/cpro/prefill/README.md) · [性能、精度和配对审计](docs/reports/sharedWeight/README.md)

## 基线环境与历史记录

本分支从 `main` 建立，在 Linux 主机上使用公开的 CANN Toolkit 9.3.0 mobile-station、KirinX90 ops 和 OpenHarmony Native SDK，经 USB HDC 把 OMC 部署到 CPro。主机安装、WSL2 USB 恢复与设备回读均记录在 [X90 环境配置 skill](.skills/setup-x90-environment/SKILL.md)。[上游快速入门](https://gitcode.com/cann/cann-local-lm/blob/master/docs/zh/QUICKSTART.md)

## 40 层 Target 的 1K 性能（2026-12-01）

蓝区 CPro 上用 `cann-local-lm` 验收，固定 1,024 个有效输入、200 个输出。当前默认用路由向量化 Prefill 与门控融合 T1；同场精确 Decode 平均 9.83 tok/s，融合后平均 **10.25 tok/s**，两轮为 **10.55、9.95 tok/s**。首 token **5.714–5.715 秒**，含换图 **6.70–7.03 tok/s**。算术和阅读题答对，固定历史后 195/199 步选词一致。[版本总结、精度与历次优化](docs/reports/target40-performance.md)

六层 Draft 接入相同的路由版 Target Prefill 后，DFlash 实测首 token **5.864 秒**，首末间 **3.729 token/s**。200 个输出和 80 份最终状态与严格贪心一致。当前使用串行 Target 校验。[DFlash 版本和精度](docs/reports/target40-performance.md#dflash)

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
