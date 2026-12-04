---
name: deploy-kirin9030-model
description: 在 Kirin 9030 上迁移端侧模型时，配置 CANN、注册算子、定位精度和访存瓶颈、通过 HDC 和 NNRT 验收、打包复现结果。适用于 4B 或 0.8B 手机经验迁移到 35B CHS PC。
---

# 在 Kirin 9030 上交付模型

从目标机器的 RAM、SoC、实际 OPP、Native SDK 和运行时版本开始。旧 9030 手机使用 NEXT DDK 6.0.1.0，本分支目标是 32 GB PC 上的 CANN 9.3.0。路径由本机配置提供。[环境、构建与上板命令](../../targets/chs/README.md)

1. 固定 checkpoint、权重和量化参数、输入 ID、输出、状态和计时边界。先用四个真实层跑通普通 Target，然后冻结同平台 T1 轨迹。35B 的 T64 有效行数、T1 的绝对位置、T16 的前缀提交影响后续状态。列出每张图的输入名、顺序、dtype、逻辑和物理布局。稠密模型的 scale、专家轴和缓存上限以当前模型为准。[35B 迁移合同](../../docs/chs-9030-dflash-migration.md)
2. 移植单个算子时从原 host tiling、设备核及所用 frontend 注册开始。按平台的本地内存容量复算分块、栈和 DMA 尾块。为每个同名注册选择一个实现，在当前进程组合 vendor 目录。先用独立参考和实际输入验算，再放回原图；两处都检查设备任务和实际选核。[旧 9030 源码目录](../../targets/chs/operators)
3. 先在板上跑全零、非零基向量、真实边界和不对齐尾块，重复同一输入检查稳定性。查首个数值分歧，再向上追激活、权重、量化、行掩码或未写区。设备及参考按相同形状/类型解码。测缓存时比较前态、更新区、保留区和下一轮。
4. 统计每次有效字节、物理字节、实际 M/N/K、带宽、数据方向和同步调用耗时。对有重叠的传输与计算取关键路径，对串行阶段分别计时。需要校准 roofline 时使用 [工作量斜率的测法](references/roofline/benchmark-method.md) 和 [计算工具](scripts/roofline.py)。[手机微基准与 PC 情景表](../../docs/chs-performance.md)
5. 上板时使用已选设备、独立目录、单一运行者和按 ABI 排序的输入。保存原始输出和运行状态，再做比较。导出 OMC 后核对外置权重是否确实载入。正式计时先预热，关闭 profiling；另采一份相同输入的 profile。NNRT 模型就绪后的 RunSync、完整同步调用、首末输出间隔和请求总时延分别报告。
6. 交付包以一份环境配置、同源前端与算子源码、权重准备方法、注册方式、ABI、独立参考、已测版本和结果为边界。记录候选、实测及失败范围，留可回退的模型/运行配置。整网验收覆盖自然结束、重复请求、状态重置及实际常驻内存。35B DFlash 的首拒、部分接受、全接受和十领域在线统计见[投机解码 skill](../speculative-decoding-kirin9030/SKILL.md)。

## 端侧精度定位标准（CPro / CHS 共用）

项目浮点边界以 cosine > 0.99、relative L2 < 0.05、KL < 0.005、RMSE < 1、mean relative error < 1 定位。任一必需项缺失时记录为未判定；已有更严格的逐 ID、状态、缓存保留区合同单列。完整定义和零值处理见[误差定义](references/device-accuracy.md)。
