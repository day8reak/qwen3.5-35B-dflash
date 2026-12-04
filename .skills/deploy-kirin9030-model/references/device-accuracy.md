# CPro / CHS 共用的浮点误差计算口径

阈值见 [SKILL.md](../SKILL.md)。这是本项目的端侧定位标准。不同模型明确约定的任务验收、精确索引和状态合同仍须满足。

先核对 shape、dtype、布局、有效长度和状态语义，对已经对齐的完整逻辑张量进行 float64 归约。布局不同先按已验证描述解码，不能通过截断 numel、删 padding 或只比较更新区制造通过。分块读取时统计范围仍是整张量。

令 a 为 actual，g 为 golden，n 为元素数：

- CosineSimilarity = dot(a,g)/(norm(a)*norm(g))。
- RelativeEuclideanDistance = norm(a-g)/norm(g)，与报告 relative_l2 相同，0.05 表示 5%。
- RootMeanSquareError = sqrt(sum((a-g)^2)/n)。
- MeanRelativeError = mean(abs(a/g-1))；沿用 MindStudio 口径，abs(g) ≤ float64 epsilon 的项贡献 0，但仍计入 n，并记录此类元素数量。不能靠该指标放过零参考非零输出，其余指标仍须通过。
- KullbackLeiblerDivergence 沿用 MindStudio msaccucmp 的张量分布定义：a、g 分别 min-max 归一化，常量张量跳过 min-max，再截至至少 float32 epsilon，各自除以元素和得到 P、Q，计算 sum(P*ln(P/Q))，方向为 actual || golden。整个张量共用 min/max 和归一化和，不逐分块归一化。这不是原始负值直接取 log，也不是默默添加 softmax；概率输出若采用其他 KL 合同需显式记录。

明确处理：两边均为非空全零张量时约定 cosine=1、relative_l2=0；只有一边为零时不能通过。空张量、NaN/Inf、归约溢出或缺失指标不可判通过。保留不可用原因，不把 null/NaN 转成 0。阈值比较使用完整精度，不能先格式化。

报告应保存五项数值、阈值、各项判定及失败项、计算口径、dtype 和重复稳定性。Cache／整数按原始 dtype 精确检查，大 int64 不先转 float64 再判相等。整网结论仍需整网输出、真实状态反馈及任务级指标，单边界合格只覆盖该输入范围。

算法定义参考：[MindStudio KL 实现](https://github.com/Ascend/msprobe/blob/4729e4e9b31a6f997e6f24e64dddd3fd9ec248ab/python/msprobe/msaccucmp/algorithm_manager/builtin_algorithm/alg_KullbackLeiblerDivergence.py)、[MeanRelativeError 实现](https://github.com/Ascend/msprobe/blob/4729e4e9b31a6f997e6f24e64dddd3fd9ec248ab/python/msprobe/msaccucmp/algorithm_manager/builtin_algorithm/alg_MeanRelativeError.py)。本地实现应记录上述零范数与不可用值策略，不声称与任意工具版本逐位一致。
