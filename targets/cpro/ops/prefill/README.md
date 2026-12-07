# Prefill 自定义算子源快照（T64）

本目录保存 T64 Prefill 图使用的自定义 OPP 算子包源码，对应 `prefill-four` 的注册列表（23 个包）。

- 来源：`ordered-window-quant/chunk-verify16/prefill-four/registration.json`
- 布局与 `targets/cpro/ops/verify` 相同：每个子目录保留 `op_impl/op_api/op_proto/framework`，附 `operator.json` 记录来源与 SHA-256
- 编译产物（.so/.o）不纳入

注意：`cprotarget` 包未在本次快照中找到源目录，后续补入。
