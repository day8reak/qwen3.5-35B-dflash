---
name: optimize-x90-operators
description: 在 KirinX90 / CPro 上根据真实整网 profiling 定位并优化 GDR、W4 投影、MoE、注意力和中间调用，复核缓存、数值与端到端收益。
---

# X90 算子与运行流程优化

用于已有可上板的模型及精度基线。先记录原始输入、权重版本、执行档和计时边界，从整网高耗时的算子或中间调用开始，逐项替换并在同一输入回放。

按热点选择精确改法、完整状态检查和长请求计时方式。[算子与调用优化方法](references/x90-operator-and-runtime.md)

在本工程中，每项通过整网验证的优化都追加到性能记录，写明具体改动、计时范围、前后数据和精度证据。[40 层 Target 性能记录](../../docs/reports/target40-performance.md)
