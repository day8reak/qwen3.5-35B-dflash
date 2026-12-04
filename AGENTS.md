# CHS PC 与 CPro 的模型工作约定

本分支的目标平台为 32 GB Kirin 9030 PC。先读 [CHS 环境](targets/chs/README.md) 和 [按任务选择 skill](docs/chs-skills.md)。设备、工具链和运行根由本地配置指定。

上板的 35B 六层 Draft 从 PyTorch 直接导出并编译到 AIR / OMC。布局、RoPE、缓存和算子替换在 PyTorch、converter 或 kernel 源码中表达。编译消费同一次导出的 IR 与权重，中间不以脚本修改 AIR。保留参考路径，与普通 CHS Target 同初态核查候选 ID、有效前缀和 80 份状态。来自 16 GB 手机、X90 CPro 的实测及 32 GB PC 的估算分别记录。

以下原始 CPro 约定仅用于复现对应平台。

## X90 公开环境

环境、参考权重、编译产物和 HDC 回读放在仓库外。公开安装、编译和单算子上板验证见 [.skills/setup-x90-environment/SKILL.md](.skills/setup-x90-environment/SKILL.md)。

模型改动保留 Target、Draft 和 DFlash 的输入输出语义、量化约定及状态提交条件。整网结论需要对应权重版本、输入、模型产物和板端输出。涉及历史实现时，按 [模型复现说明](docs/model-reproduction.md) 核对来源和当前验证范围。

正式性能取蓝区 CPro 关闭 profiling 的 `cann-local-lm` 请求，记录引擎入口、模型版本、物理块长、运行档和权重装载状态。Target 用 1,024 个有效输入 token 生成 200 个 token，报告首 token、换图时间、Decode 就绪后及含换图的吞吐。DFlash 报告实际发射的 token。自写 runner 采集算子 profiling，复核热点、融合和精度。若有阶段直接执行 NNRT，在实验明细中注明。原始 trace 按运行编号保存在本机配置的 profiling 目录。

每次确认一项蓝区 Target 性能优化有效后，在 [40 层 Target 性能优化记录](docs/reports/target40-performance.md) 追加具体改动、测量口径、实测收益和精度对照，将这项记录推送到当前外部直通分支。

进行 DFlash 移植和整网验收时，参阅[DFlash 批量验证、Draft 与前缀提交](.skills/optimize-x90-dflash/SKILL.md)。
