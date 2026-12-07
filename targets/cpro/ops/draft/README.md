# Draft 自定义算子

六层 DFlash Draft 的自定义算子统一放在本目录：

```
targets/cpro/ops/draft/
  attention/          # DraftAttention：QK/softmax/V 的 Ascend C 实现（op_host + op_kernel + build.sh）
  stable_arg_max/     # stable_arg_max：词表 logits 取最大索引（op_host + op_kernel + scripts + operator.json）
```

- `attention/` 原位于 `targets/cpro/draft-public/attention`，已迁移；`draft-public` 的脚本和文档已更新指向新路径。
- `stable_arg_max/` 原位于 `targets/cpro/ops/draft-top1`，已迁移；`operator.json` 中的 `id` 保留 `draft-top1` 以兼容旧记录。
- 与 Target 共用的 X90 包（`x90gdngate`、`x90gdnconv`、`x90rmsdelta`、`x90lmhead`、`x90token`、`x90concat`、`x90smalltoken` 等）归档在 `targets/cpro/ops/verify/` 与 `targets/cpro/ops/prefill/` 的同名包中，不在此重复。
