---
name: optimize-x90-operators
description: 在 KirinX90 / CPro 上根据真实整网 profiling 定位并优化 GDR、W4 投影、MoE、注意力和中间调用，复核缓存、数值与端到端收益。
---

# X90 算子与运行流程优化

用于已有可上板的模型及精度基线。先记录原始输入、权重版本、执行档和计时边界，从整网高耗时的算子或中间调用开始，逐项替换并在同一输入回放。

按热点选择精确改法、完整状态检查和长请求计时方式。[算子与调用优化方法](references/x90-operator-and-runtime.md)

处理 W4A8 MoE、补齐尾行或融合时，可按 9030 已有经验在 X90 重建单算子基线，核对真实专家行数、量化布局和全部状态。[9030 方法在 X90 的用法与 GMM 实例](references/kirin9030-methods-on-x90.md)

每次新增整网结果，先更新版本总结表中的改动、精度和两阶段时延，并在主文档的逐版清单中保留历次改动、同条件收益、精度和采用结论。单算子有效但整网回退的方案也要保留，标明测量范围。逐轮数据写入实验明细。[40 层 Target 性能记录](../../docs/reports/target40-performance.md)

本项目以蓝区 CPro 的 `model_run_tool` 做 Target 阶段性能验收。对固定的 1,024 个有效输入 token 记录完整 Prefill，对真实交接状态记录 T1 Decode 的 ms/token 及 token/s。比较候选时使用相同的输入、状态、测量位置和性能档。原生 runner 的 199 步自回归用于连续生成和数值回归，引擎请求另列历史参考。

每个新版本都单独复测 Prefill 和 Decode 的板端内存，DFlash 另测完整请求。固定模型、真实输入和状态，计时轮之外在设备上用 `sh measure-memory.sh samples.csv <命令及参数>` 执行同配置，保留装载前、运行中和释放后的样本。用汇总脚本生成 JSON，随完整 profiling 在 E 盘留存。在主报告列出运行前可用量、运行中最低可用量和下降量（GiB）、采样范围与轮数。系统可用内存的变化反映整板压力。能取得进程 RSS 或专用 NPU 内存计数时单列来源与单位。[板端采样脚本](scripts/measure-memory.sh) · [主机汇总脚本](scripts/summarize-memory.py)
