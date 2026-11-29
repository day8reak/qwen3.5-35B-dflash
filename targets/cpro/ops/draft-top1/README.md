# Draft 词表 Top1

StableArgMax 对 Draft 的完整 FP16 词表 logits 求最后一维最大值，返回 INT32 索引，并列时取最小索引。保留的部署形状为 `[1,15,248320] → [1,15]`。完整输入约束、主机参考和 kernel 分别见 [算子约定](docs/CONTRACT.md)、[参考实现](src/reference) 和 [kernel](op_kernel/stable_arg_max.cpp)。

本分支的小图验证使用内置 Add。StableArgMax 在公开工具链上的注册、编译和整网验证留待对应 Draft 权重与基线就绪后执行。
