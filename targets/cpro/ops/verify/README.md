# Verify 自定义算子源快照（40 层 T16）

本目录保存 40 层 T16 Verify 图使用的自定义 OPP 算子包源码，来源是本轮已验证的 overlay 目录。

- 模型 OMC：`7553fb960ad5d22e470ddcf05660d1789fb6874a7c7ec62f128ce48e7efec20d`
- sidecar：`aef60d142f2ed1144994d748120ce4cc58b2cde7f7a66dc77d23c3905919f385`
- 图接口：85 输入 / 91 输出（16 行物理宽度）
- 编译来源：`registration.json` 的 32 个算子包

## 目录约定

每个子目录对应一个 OPP 包，保留其原始布局：

```
<package>/
  op_impl/ai_core/tbe/<package>_impl/dynamic/*.cpp   # AI Core kernel 源码
  op_impl/ai_core/tbe/<package>_impl/dynamic/*.py    # TBE 编译入口
  op_impl/ai_core/tbe/config/kirinx90/aic-kirinx90-ops-info.json
  op_api/include/*.h
  op_proto/inc/op_proto.h
  framework/plugin/npu_supported_ops.json
  version.info
  operator.json                                      # 来源路径与文件 SHA-256
```

编译产物（`libcust_opmaster_rt2.0.so`、`liboptiling.so`、`*.o`）未纳入，构建时由算子工程重新生成。

## 用途

- 这些文件是 40 层 Verify OMC 编译时实际使用的 kernel/op info 源码；
- 修改算子时，应在对应算子工程里改 `src/op_host` 与 `src/op_kernel`，再原地替换 overlay 中对应文件；
- 仅作为源码归档与追溯，不包含 CMake 工程文件；完整可构建工程在算子工作目录中。
