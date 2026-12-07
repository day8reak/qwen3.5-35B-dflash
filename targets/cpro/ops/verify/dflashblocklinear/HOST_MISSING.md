# X90DflashBlockLinear host 源码缺失

- 本包只归档了 kernel（`op_impl/.../dynamic/x90_dflash_block_linear.cpp`）与 op info；
- 工作区（`target-private-build`、`q35-perf`、`/tmp/q35-dflash-*`）中未找到对应的 `op_host` tiling 源码；
- 该算子的 host 可能只存在于已编译 overlay 或另一台构建机，需要从原始算子工程补入。

在补到 host 之前，本包不能独立构建，但 kernel 可用于审阅和复用。
