# Draft 自定义算子（六层 DFlash Draft）

六层 Draft 的自定义算子分两类：

1. **Draft 专属**，已在仓库中：
   - `targets/cpro/draft-public/attention/`：`draft_attention` 的 op_host/op_kernel；
   - `targets/cpro/ops/draft-top1/`：`stable_arg_max` 的 op_host/op_kernel/operator.json。
2. **与 Target 共用**的 X90 算子（`x90gdngate`、`x90gdnconv`、`x90rmsdelta`、`x90lmhead`、`x90token`、`x90concat`、`x90smalltoken` 等）：
   - 源码已归档在 `targets/cpro/ops/verify/` 与 `targets/cpro/ops/prefill/` 的同名包中；
   - 这些包是同一份 overlay 源，Draft 编译时复用，不需要重复提交。

如果后续 Draft 走独立的注册清单（`registration.json`），把清单和差异包补到本目录即可。
