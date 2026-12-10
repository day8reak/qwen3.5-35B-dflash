# X90 公开环境

环境、参考权重、编译产物和 HDC 回读放在仓库外。公开安装、编译和单算子上板验证见 [.skills/setup-x90-environment/SKILL.md](.skills/setup-x90-environment/SKILL.md)。

模型改动保留 Target、Draft 和 DFlash 的输入输出语义、量化约定及状态提交条件。整网结论需要对应权重版本、输入、模型产物和板端输出。涉及历史实现时，按 [模型复现说明](docs/model-reproduction.md) 核对来源和当前验证范围。

正式性能取蓝区 CPro 关闭 profiling 的 `cann-local-lm` 请求，记录引擎入口、模型版本、物理块长、运行档和权重装载状态。Target 用 1,024 个有效输入 token 生成 200 个 token，报告首 token、换图时间、Decode 就绪后及含换图的吞吐。DFlash 报告实际发射的 token。自写 runner 采集算子 profiling，复核热点、融合和精度。若有阶段直接执行 NNRT，在实验明细中注明。原始 trace 按运行编号保存在本机配置的 profiling 目录。

每次确认一项蓝区 Target 性能优化有效后，在 [40 层 Target 性能优化记录](docs/reports/target40-performance.md) 追加具体改动、测量口径、实测收益和精度对照，将这项记录推送到当前外部直通分支。

进行 DFlash 移植和整网验收时，参阅[DFlash 批量验证、Draft 与前缀提交](.skills/optimize-x90-dflash/SKILL.md)。

整理 Target 部署交付件、生产源码包以及向 GitHub 上传代码与算子时，遵循 [Target 部署交付清单、生产源码包与 GitHub 上传规范](docs/target-delivery-and-release-guidelines.md)。所有算子与多宽度（T64/T128/T256）改动须通过真机多次重复运行逐位确定性校验（完整 FP32 logits 与全部状态 `bit_equal=True, max_abs=0`），严禁存在随机性或偶发抖动。
