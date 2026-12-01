# X90 公开环境

环境、参考权重、编译产物和 HDC 回读放在仓库外。公开安装、编译和单算子上板验证见 [.skills/setup-x90-environment/SKILL.md](.skills/setup-x90-environment/SKILL.md)。

模型改动保留 Target、Draft 和 DFlash 的输入输出语义、量化约定及状态提交条件。整网结论需要对应权重版本、输入、模型产物和板端输出。涉及历史实现时，按 [模型复现说明](docs/model-reproduction.md) 核对来源和当前验证范围。

正式性能取蓝区 CPro 关闭 profiling 的 `cann-local-lm` 请求，记录引擎入口、模型版本、物理块长、运行档和权重装载状态。Target 用 1,024 个有效输入 token 生成 200 个 token，报告首 token、换图时间、Decode 就绪后及含换图的吞吐。DFlash 报告实际发射的 token。自写 runner 采集算子 profiling，复核热点、融合和精度。若有阶段直接执行 NNRT，在实验明细中注明。原始 trace 放在 Windows E 盘的 `CPro-Profiling` 目录。

每次确认一项蓝区 Target 性能优化有效后，在 [40 层 Target 性能优化记录](docs/reports/target40-performance.md) 追加具体改动、测量口径、实测收益和精度对照，将这项记录推送到当前外部直通分支。

进行 DFlash 移植和整网验收时，参阅[DFlash 批量验证、Draft 与前缀提交](.skills/optimize-x90-dflash/SKILL.md)。

## CPro 工作站的产物存放位置

编译和运行前先确认 `/mnt/e` 已挂载到项目移动硬盘。所有生成产物直接写入 E 盘，按运行编号分目录。

| 内容 | Windows 目录 |
| --- | --- |
| AIR、OMC、转换后的部署权重、编译缓存和临时文件 | `E:\Qwen35-CPro\build\` |
| 推理与精度测试的输出、完整吐字、内存记录和日志 | `E:\Qwen35-CPro\runs\` |
| 原始 profiling、Prefill 和 Decode 算子表、用于发送的结果包 | `E:\CPro-Profiling\` |

源码、脚本、原始权重和可复用测试集保存在 `D:\Qwen35-CPro\`。在 WSL 中，E 盘对应 `/mnt/e`。将输出目录、编译缓存和临时目录在启动时指向 E 盘。工作区需要固定路径时，使用指向对应 E 盘目录的链接。

拔盘后仍可用 D 盘的输入继续开发，或在板端运行。需要保存到主机的产物等 E 盘重新挂载后再写入或回收。调用有 D 盘自动回退的脚本前，先检查移动硬盘已就绪。
