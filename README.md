# Qwen3.5-35B-A3B 与 DFlash · Kirin 9030 CHS PC

本分支从 `external/cpro-cann-9.3.0` 建立，目标是 32 GB Kirin 9030 PC。包含六层 Draft 的 PyTorch 前端、40 层 Target 的模型与量化合同、旧 4B 和 0.8B 的 9030 算子，以及 CPro 上完整同步 39.85 ms 的 Draft 参考实现。CHS 提供标准算子基线和十二个 NZ 投影的候选入口，PC 上的速度、精度和共驻待验。

| 从这里开始 | 内容 |
|---|---|
| [CHS 环境配置与运行](targets/chs/README.md) | 配置 CANN 9.3.0、准备权重、直接导出 Draft、构建算子包、通过 HDC 与 NNRT 回读 |
| [带宽、算力与 35B 性能表](docs/chs-performance.md) | CPro 实测、旧 9030 手机实测，以及 CHS PC 三种带宽情景下的 Draft、T1 和 Verify 预算 |
| [35B 迁移清单](docs/chs-9030-dflash-migration.md) | 哪些接口和算子可用、哪些需要改写，32 GB 内存与端到端验收 |
| [旧项目 skill 对照](docs/chs-skills.md) | 从 4B、0.8B 的流程定位 W4A8、投机解码或端到端部署 skill |
| [CPro 六层 Draft 实测源码](targets/cpro/draft-public/packed-192.md) | 39.85 ms 所用前端、导出参数、算子、计时与已验证边界 |
| [CPro 原说明](docs/cpro-overview.md) | 来源分支的环境、Target 优化及历史 DFlash 版本 |
