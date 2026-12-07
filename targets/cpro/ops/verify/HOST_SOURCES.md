# verify 算子 host 源码覆盖情况

本目录在 overlay 快照（op_impl/op_api/op_proto/framework）之外，补充了各算子的 `op_host` tiling 源码。

- 31 个包已包含 `op_host/`，来源见各包的 `HOST_PROVENANCE.json`；
- `dflashblocklinear` 暂未找到 host 源码，只保留 kernel 与 config，见 `dflashblocklinear/HOST_MISSING.md`；
- `x90target` 是 stock/组合包，host 中包含 Bitcast、CacheUpdate 等内置算子，属于正常情况；
- `x90draft` 的 host 取自 `targets/cpro/ops/draft/stable_arg_max/op_host/`（StableArgMax）。

host 源码负责：shape/dtype 推导、tiling data 生成、block dim 设置、算子注册。只有 kernel 没有 host 时，算子工程无法独立构建。
