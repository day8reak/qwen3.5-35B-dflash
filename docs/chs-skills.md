# 旧 Kirin 9030 项目的 skill 如何在 35B 上使用

4B 项目有单独维护的 W4A8 skill。4B 和 0.8B 的项目清单都列出了同一组公共环境、上板和交付 skill。这里按任务合并出三个 9030 入口，原 CPro 的三个 skill 保留在同一分支。

| 旧 skill / 来源 | 本分支入口 | 复用到 CHS PC 的内容 |
|---|---|---|
| 4B 项目的 `optimize-qwen35-kirin9030-w4a8` | [W4A8](../.skills/optimize-qwen35-kirin9030-w4a8/SKILL.md) | 签名 W4、A8 量化、静态 T 档、有效行、权重常驻、词表重排的边界，以及 35B K256 和多专家迁移 |
| 0.8B 的 MTP / DFlash / DFlash2 部署经验，`speculative-decoding-kirin9030` | [投机解码](../.skills/speculative-decoding-kirin9030/SKILL.md) | 完整词表、拒绝回滚、缓存写回、五层与六层接口、离线与在线接受率、35B 的 80 状态 |
| 两项目的 `setup-kirin9030-operator-env`、`run-kirin9030-operator-on-board` | [环境、上板和回读](../targets/chs/README.md) | 目标配置、进程内 OPP 注册、OHOS 构建、明确 HDC 设备、NNRT 有序输入与回读 |
| 两项目的 `develop-custom-operators`、`cce-operator-optimization-patterns`、`package-operator-production` | [算子开发与交付](../.skills/deploy-kirin9030-model/SKILL.md) | host/kernel 配对、数值与重复性、真核验证、本地内存及搬运、组合注册、打包和版本范围 |
| 两项目的 `deliver-model-end-to-end`；公共 `estimate-cce-operator-roofline` | [整网验收与性能校准](../.skills/deploy-kirin9030-model/SKILL.md) | 普通 Target 先行、四层到四十层、逐步提交和重入、五项数值定义、斜率法与持续带宽 |
| CPro 的 `optimize-x90-dflash`、`optimize-x90-operators`、`setup-x90-environment` | [原始 CPro 入口](../.skills) | 查来源、还原 X90 图与已测实验。CHS 的 SoC、插件、执行器和内核几何取 9030 配置 |

从仓库根进入项目时，可按表读取相应的 `SKILL.md`。这些文档中的模型源码、运行器和测量数据均按本仓库相对路径索引。
