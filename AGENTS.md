# X90 公开环境

环境、参考权重、编译产物和 HDC 回读放在仓库外。公开安装、编译和单算子上板验证见 [.skills/setup-x90-environment/SKILL.md](.skills/setup-x90-environment/SKILL.md)。

模型改动保留 Target、Draft 和 DFlash 的输入输出语义、量化约定及状态提交条件。整网结论需要对应权重版本、输入、模型产物和板端输出。涉及历史实现时，按 [模型复现说明](docs/model-reproduction.md) 核对来源和当前验证范围。

每次确认一项蓝区 Target 性能优化有效后，在 [40 层 Target 性能优化记录](docs/reports/target40-performance.md) 追加具体改动、测量口径、实测收益和精度对照，将这项记录推送到当前外部直通分支。
