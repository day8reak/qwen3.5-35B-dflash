---
name: keep-cpro-resources-local
description: 从 CPro 拷贝权重、板端算子工程或测试集，或准备提交、推送相关代码时，确保这些资源保存在本地代码仓库之外。
---

# CPro 板端资源

将以下资源下载到代码仓库外。当前 WSL 使用 `~/cpro-resources/`，保留各资源自身的目录名。

| 资源 | 板端来源 | WSL 存放位置 |
| --- | --- | --- |
| 模型权重（含量化版本及分片） | `/data/local/weights/` | `~/cpro-resources/weights/` |
| 板端算子工程 | `/data/local/temp/allops` | `~/cpro-resources/operators/allops` |
| 测试集 | `/data/local/temp/harmony-model-devset` | `~/cpro-resources/datasets/harmony-model-devset` |

禁止将这些资源、其副本、样本内容或压缩包加入 Git、Git LFS、提交或推送到代码仓库。这条规则也适用于算子工程里的源文件和测试集里的小文本文件。项目代码通过本地路径读取资源。

提交前用 `git diff --cached --name-status` 核对暂存内容。推送前检查待推送提交，包括中间提交中曾加入又删除的文件。若其中含板端资源，停止推送并告知用户，保留本地原件。
