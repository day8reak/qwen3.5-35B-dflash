---
name: optimize-x90-operators
description: 在 KirinX90 / CPro 上根据真实整网 profiling 定位并优化 GDR、W4 投影、MoE、注意力和中间调用，复核缓存、数值与端到端收益。
---

# X90 算子与运行流程优化

用于已有可上板的模型及精度基线。先记录原始输入、权重版本、执行档和计时边界，从整网高耗时的算子或中间调用开始，逐项替换并在同一输入回放。

按热点选择精确改法、完整状态检查和长请求计时方式。[算子与调用优化方法](references/x90-operator-and-runtime.md)

处理 W4A8 MoE、补齐尾行或融合时，可按 9030 已有经验在 X90 重建单算子基线，核对真实专家行数、量化布局和全部状态。[9030 方法在 X90 的用法与 GMM 实例](references/kirin9030-methods-on-x90.md)

每次新增整网结果，先更新版本总结表中的改动、精度和两阶段时延，并在主文档的逐版清单中保留历次改动、同条件收益、精度和采用结论。单算子有效但整网回退的方案也要保留，标明测量范围。逐轮数据写入实验明细。[40 层 Target 性能记录](../../docs/reports/target40-performance.md)

本项目在蓝区 CPro 上用自写 runner 回放相同输入、路由和状态，采集算子的调用次数与设备耗时。按完整阶段累计确定热点，再做单算子对照和精度回归。正式验收用关闭 profiling 的 `cann-local-lm` 引擎执行 Prefill 和 Decode，固定 1,024 个有效输入 token 和 200 个实际输出。记录分词至首 token、换图时间、Decode 就绪至末 token 的 ms/token 和 tok/s，以及首末 token 间含换图吞吐。DFlash 按实际发射数计算吞吐。记录入口、装载状态和性能档。含直接 NNRT 调用的阶段单列为适配器实验。

在本项目的 D/E 盘工作机上，确认优化有效后将版本号、改动、引擎测量、精度与完整 profiling 的路径写入本地发布队列 `D:\Qwen35-CPro\mail\jobs`。已有发信脚本按版本去重，从 JSON 生成正文并附上覆盖全部设备事件的 Prefill、Decode 两张算子 CSV。另附同版本引擎跑到 EOS 的完整逐字回答 TXT，保留提示模式、生成长度和文件哈希。完整 trace 保存在 E 盘，发送回执保存在 D 盘。发布字段和发送方式见工作机的 `tools/profile-mail/README.md`。

选择性能版时，在同一 Prefill 上比较不同 Decode 图，并写明是否复用同一权重。先看引擎速度、完整回答是否连贯以及题目能否答对。记录 cos、相对 L2 和固定历史选词结果，帮助定位错误；发生数值偏差时复核实际回答及状态提交。

每个新版本都单独复测 Prefill 和 Decode 的板端内存，DFlash 另测完整请求。固定模型、真实输入和状态，计时轮之外在设备上用 `sh measure-memory.sh samples.csv <命令及参数>` 执行同配置，保留装载前、运行中和释放后的样本。用汇总脚本生成 JSON，随完整 profiling 在 E 盘留存。在主报告列出运行前可用量、运行中最低可用量和下降量（GiB）、采样范围与轮数。系统可用内存的变化反映整板压力。能取得进程 RSS 或专用 NPU 内存计数时单列来源与单位。[板端采样脚本](scripts/measure-memory.sh) · [主机汇总脚本](scripts/summarize-memory.py)
