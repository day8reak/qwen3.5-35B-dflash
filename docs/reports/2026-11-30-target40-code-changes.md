# 40 层 Target 代码改动对照

后续整网优化、1K 输入和 200 个输出的同机实测见[性能优化记录](target40-performance.md)。

截至 2026-11-30，蓝区 CPro 的 40 层 Target 已跑通 Prefill 到 Decode 的连续生成。满 64 个有效 token 的 Prefill 在已实测整网版本上仍有数值偏差。最新注意力修正已逐层上板，并已编入候选整网 OMC，整网精度待复测。

本文比较原始 CPro PyTorch 源码、原始 allops 算子包及蓝区实际使用的实现。Prefill 的物理长度为 64，分别测试 19 和 64 个有效 token。Decode 每次输入 1 个 token。层号从 0 开始。

## 实板验证范围

| 对象 | 验证状态 | 结论 |
| --- | --- | --- |
| 40 层 Prefill，19 个有效 token | 当前已跑整网的基线 | 81 个返回项中 81 个逐位一致。logits 相对 L2 为 0.000%。 |
| 40 层 Prefill，64 个有效 token | 当前已跑整网的基线 | 81 个返回项中 41 个逐位一致。logits 相对 L2 为 9.015%。 |
| 40 层 Decode，从 CPU 参考状态起步 | 已跑整网 | 同一参考状态起步连续 15 步，1,215 项检查通过，全词表 logits 逐位一致。 |
| 板端 Prefill 接续 Decode | 已跑整网 | 板端实际产生的 80 份状态接续 Decode，首个 token 加后续 15 个全部与参考相同。 |
| 最新 Prefill 注意力核 | 已编入候选整网 | 10 个注意力层以真实输入分别在板上对齐，带此修改的 40 层整网尚无新的端到端结果。 |

### 全词表 logits 与 CPU 参考的余弦相似度

Prefill 比较最后一个有效输入位置的 248,320 个 logits。Decode 每步比较同一位置、同一输入 token 的全词表 logits，15 步平均值按每步等权计算。下表对应已完成端到端运行的 40 层模型。

| 有效提示词长度 | Prefill | 接板端 Prefill 状态的 Decode 首步 | 接板端状态的 Decode 连续 15 步 |
| --- | ---: | ---: | --- |
| 19 个 token | 1.000000 | 待实测 | 待实测 |
| 64 个 token | 0.995976 | 0.995409 | 平均 0.993307，最低 0.987807（位置 71），最高 0.997733（位置 77） |

以 64-token 的 CPU 参考状态单独启动同一 Decode OMC，位置 64 至 78 每一步的全词表 logits 均与 CPU 逐位一致，余弦相似度为 1.000000。接板端 Prefill 状态连续生成时，这 15 步选出的 token 也全部与 CPU 一致。

## PyTorch 与模型导出

9 个原始 Python 文件中，4 个与当前 Prefill 导出目录有差异。另将蓝区与黄区同版生成的 5 个关键导出文件比较，模型实现、导出入口、包装器和配置 4 个文件逐字节一致。`utils.py` 的两处专家量化参数打包改为在蓝区主机 CPU 上完成。

| 位置 | 原始 CPro | 当前实现 | 改动位置 | 对应文件 |
| --- | --- | --- | --- | --- |
| 模型输入与权重加载 | 量化导出入口另读 embedding 数据和 scale，准备外部输入词向量。 | 整网使用 INT32 token ID，在模型内部用 `embed_tokens` 查表。量化线性层显式使用 CProQLinear。LM head 匹配自己的量化权重键。 | 模型导出 / 加载 | `export_glm_model_qwen3_5_moe.py`、`utils.py` |
| QLinear 缩放系数 | 分组权重 scale 沿用传入张量类型。替换线性层时使用默认 QLinear。 | 注册和调用 CProQLinear 时明确分组权重 scale 为 FP16。模型整体 half 转换时保留装载的 scale。逐 token 的激活 scale 在蓝区 AIR 接到 FP32 输出。 | PyTorch。最后一项在 AIR | `modeling_qwen3_5_moe_hiai_cpro.py`、`source_exporter.py`、`bind_qlinear_f32_scale.py` |
| 旋转位置编码 RoPE | 以 `position_ids` 索引缓存，按调用处类型旋转 Q/K。 | cos、sin 通过 `index_select` 和整型位置索引取出，Q、K 旋转用 FP32，再回到隐藏层类型。AIR 侧用与 CPU 一致的 `inv_freq` 精度生成并绑定 cos/sin 常量。 | PyTorch＋AIR 常量 | `modeling_qwen3_5_moe_hiai_cpro.py`、`l3-precise-rope/bind_tables.py` |
| RMSNorm 与激活 | 通用 `npu_rms_norm`、F.silu、F.softplus。普通 RMSNorm 在 forward 中计算 weight+1。 | 接入 `rmsnorm_patch`、`silu_patch`、`softplus_patch`。普通 RMSNorm 导出前准备 gamma，门控 RMSNorm 使用自身 weight。导出器增加对应 Meta/GE 转换。 | PyTorch＋导出 | `modeling_qwen3_5_moe_hiai_cpro.py`、`export_glm_model_qwen3_5_moe.py` |
| GDN 因果卷积与状态 | `linear_attention_convstate_update` 给出窗口和新状态，随后执行分组 conv1d。 | 显式拼接旧状态与本批 QKV，取最后 4 行写回。计算窗口用同一份卷积权重执行分组 conv2d，再接 SiLU。GDR 原有 `effective_length` 参数继续传入，导出时检查 chunk 和输入类型。 | PyTorch＋导出 | `modeling_qwen3_5_moe_hiai_cpro.py`、`source_exporter.py` |
| 专家输入、共享专家门控 | 原专家路径在已有逐 token scale 时仍从原激活重新取 view。共享门控通过模块默认类型投影。 | 量化分支保留动态量化产生的 INT8。已量化分支校验并复用 INT8。共享门控显式使用 FP16 输入和权重做线性投影，再做 sigmoid。路由输入匹配 gate 权重类型。 | PyTorch | `modeling_qwen3_5_moe_hiai_cpro.py` |
| 蓝区主机量化参数 | 专家权重两处分组 scale 打包调用 `npu_trans_quant_param`，要求主机有 NPU。 | 这两处改用 `trans_quant_param_cpu`，为专家权重生成相同格式的 INT64 参数。发生在导出准备阶段。 | 蓝区相对黄区导出源码的差异 | `utils.py`、`main-to-external-utils.patch` |
| 导出环境兼容 | NZ 辅助模块在 import 时加载 `torch_npu`。 | 把 `torch_npu` 延迟到使用它的函数。公开工具链的 `allops_fx` 另外适配量化、矩阵乘、路由的 Meta 与 GE 转换。 | 依赖与导出适配 | `modeling_qwen3_5_moe_hiai_nz.py`、`allops_fx.py` |

## allops 算子、AIR 改图与 OMC 部署

原 allops 已提供 GDR、注意力、量化矩阵乘、RMSNorm、SiLU 和 Softplus。表中给出整网实际选用的内核，以及每项改动的验证范围。

| 位置 | 原 allops 或原图 | 蓝区实际实现 | 改动与验证状态 | 核对依据 |
| --- | --- | --- | --- | --- |
| W4A8 普通投影 | `QuantBatchMatmulV4444`。原 A8/W4 头文件有 `mad_s4` 路径。 | `X90QLinearFp32Token` 和 `X90QLinearSmallFp32Token`。Decode 用 `X90DecodeQLinear` 和 `X90DecodeQLinearExtra`。改写 A8/W4 的装载与 `mad_s8s4` 调用，group=256 做 INT32 点积，FP32 逐组乘加，再乘 FP32 token scale，最后写 FP16。 | 替换。已进入实测 Prefill 与 Decode | 两种阶段各 350 个普通投影任务。`qlinear-fp32-token/RESULT.md` |
| MoE 专家上下投影 | `GroupedMatmulV555`。原 grouped A8/W4 实现有 `mad_s4` 路径。 | `X90RoutedGmmFp32` / `X90DecodeRoutedGmmFp32`。按路由后的专家及 token 分组执行 gate/up 和 down，用 INT32 点积、FP32 缩放累加。 | 替换。已进入实测 Prefill 与 Decode | 每阶段各 80 个任务。第 0 层上投影案例 524,288 个值中，差异从 181,796 降至 0。`gmm-exact/RESULT.md` |
| 词表输出 | LM head 原来走通用 `QuantBatchMatmulV4444`。 | `X90ExactLmHead` 保留原 W4 权重。末位置的 248,320 个词按原分组次序计算，投影写 FP16，再按模型接口返回 FP32。 | 专用实现。已进入实测 Prefill 与 Decode | `lm-head-precise/RESULT.md` |
| 归一化、SiLU | allops 已提供 `RmsnormPatch`、`SiluPatch`。原代码含 `CAST_ODD` 输出转换。 | 两个基础适配把输出舍入改成 `CAST_RINT`。整网另接 `X90OffsetRmsnorm` 处理原始偏移权重，按参考次序归约平方和、舍入平方根和倒数。也修正注意力 Q/K 的归一化。 | 调整原实现＋专用内核。已上板 | 40 层两种 Prefill 长度共 6,640 行 RMS 单算子验证。`prefill-rms-cpro-ieee-stages/summary.json` |
| GDN 卷积 | 原 allops 的 `op_kernel` 清单中没有 `TargetGdnConv4`。 | 新增 `TargetGdnConv4` 执行来自模型的四点逐通道因果卷积，配合显式状态窗口。 | 新增。已进入实测 Prefill 与 Decode | 每阶段 30 个任务。板端逐算子 CSV |
| GDR 递推与衰减 | allops 已有 `ChunkGatedDeltaRule`、`SoftplusPatch`。 | `X90FloatGateGdr` 按有效 token 顺序用 FP32 更新状态，最后写回。`X90GdrDecayFp32` 保留 FP32 衰减系数，修正 Softplus 中的指数、对数和补偿求和舍入。 | 从原 GDR 演进＋专用衰减核。已上板 | 两种 Prefill 长度、30 层，共 122,880 个衰减系数与 CPU 一致。`gdr-source-identity.json`。`all-prefill-decay-cpro-sumexact/summary.json` |
| GDN 输出门控 | 原模型为门控归一化、SiLU、乘法的组合。 | Prefill 用 `TargetGdnGateTable` 让 FP16 门控输入对应参考 SiLU 值。Decode 轨迹实际使用 `TargetGdnGate`。 | 新增专用核。已进入实测 Prefill 与 Decode | 每阶段 30 个任务。板端逐算子 CSV |
| MoE 路由与汇总 | `MoeGatingTopKSoftmax`、`MoeFinalizeRoutingV2`。原 allops 也提供 `MoeInitRoutingV3`。 | `X90MainRouter` 用 FP32 对全部 256 个专家做 softmax，再选 8 个归一化。`X90WeightedExpertSum` 按槽位次序用 FP32 加权汇总。 | 替换路由与汇总。初始化沿用 | 每阶段各 40 次。120 组真实路由输入的专家及权重对齐。 |
| 专家内部及共享门控 | 专家 gate/up 拆分、SiLU 和乘法为多步。共享门控投影走通用 MatMul。 | `TargetExpertSwiGlu` 融合专家激活与乘法。`X90SharedGateDot` 按参考累加顺序算共享门控投影，写出 FP16 给 sigmoid。 | 新增。已进入实测 Prefill 与 Decode | `l1-precise-attribution/shared-dot/RESULT.md`。`expert-swiglu-fused/README.md` |
| 分页注意力、K/V 写回 | `AdnFusedInferAttention` 原入口调用 FIAS。`CacheUpdate` 使用原有缓存更新接口。 | 蓝区适配的 `X90` 注意力内核直接读取分页 K/V，整行被 mask 时输出零。`X90PagedCacheUpdate` 按页号和页内位置写回新 K/V，同时保留其他位置。 | 替换实现。已进入实测 Prefill 与 Decode | 每阶段 10 个注意力、20 个缓存更新任务。 |
| Prefill 注意力精度修正 | 上板基线以 FP32 完成 QK 归约、softmax 与加权求和。第 19 层第 44 个 token 有 1 个 INT8 码偏差。 | 在同名注意力核中补偿 QK 累加、指数归一化及加权 V 的低位误差，消除本例的量化翻转。 | 已链接 40 层候选 OMC。整网复测待做 | 10 个注意力层用各自真实输入独立上板，core、门控、INT8、scale、投影均对齐。第 19 层原输出投影的 1,582 个差异归零。 |
| 基础算子及搬运 | 原 allops 有 `DynamicQuant`、`MoeInitRoutingV3`。原图另外包含 Concat、Sigmoid、Split 和 StridedSlice。 | `DynamicQuant`、`MoeInitRoutingV3` 的 .cpp 与原包逐字节相同。拼接和 sigmoid 绑定 `X90ConcatPair`、`X90Sigmoid`。部分静态拆分和切片由 `GatherV2` 执行。 | 沿用＋AIR 适配。已进入实测 Prefill 与 Decode | 归属依据为源码比较和实际 profile 的内核名。 |
| 外置权重与加载 | 导出图包含 FileConstant、RefData 及设备任务入口。 | 校正外置常量偏移及部分移动端 Cast 的内核入口。显式连接 80 个历史状态。全图接口核对 87 个输入、81 个输出。 | AIR／OMC 打包 | `bind_fileconstant_inputs.py`。`bind_mobile_cast_entries.py`。`bind_final_air.py` |
| 注册和编译 | 原 allops 中有面向 ascend310b 的注册项，GDR 带有旧的未用 matmul 声明。 | 适配 kirinx90 注册、生成公开工具链需要的算子描述和 vendor 布局。初版 GDR 清理旧声明。最终实测 GDR 另有前述 FP32 递推改动。 | 构建适配 | `gdr-source-identity.json`。`stage_opp.sh`。`allops-overlay.log` |

## 原始 Python 文件核对

下表用 SHA-256 比较归档的原始 CPro 文件和当前 Prefill 导出目录。

<details>
<summary>展开 9 个文件的完整 SHA-256</summary>

| 文件 | 比较结果 | 原始文件 SHA-256 | 当前文件 SHA-256 |
| --- | --- | --- | --- |
| `export_glm_model_qwen3_5_moe.py` | 有改动 | `7ef1710a301b88a8f9f8201f95b97b62d22ac80f43a1c5bfffe710e1b39d21f6` | `3d105c14c62178c1b37b6991f0a8b820779344256ed28479b20e4734897aa2f9` |
| `inference.py` | 相同 | `c4f045ce8bcb37349ed80fa62c4c230623b74e569ccf75e85315d64709c628c2` | `c4f045ce8bcb37349ed80fa62c4c230623b74e569ccf75e85315d64709c628c2` |
| `inference_segment.py` | 相同 | `e177403ae13effd3d304be1fd78acab9a13714173fb4e0a6c8f2319870b6d6ed` | `e177403ae13effd3d304be1fd78acab9a13714173fb4e0a6c8f2319870b6d6ed` |
| `quant.py` | 相同 | `463c679558c018fe02d96fa4a0da80751c9e2540d48fbc597e8e815a3ce2a94b` | `463c679558c018fe02d96fa4a0da80751c9e2540d48fbc597e8e815a3ce2a94b` |
| `utils.py` | 有改动 | `1cb30f12ac584c52443e0fe8f6dbbbc33c55defffd1630cd8931d37ff248a005` | `e28bcf4acfe111b0247802e5b34a2b77ea69065cc3e33d65483f9d5138d3d9b8` |
| `configuration_qwen3_5_moe.py` | 相同 | `ccb8650dd756981f93e90e1a5e95afc885c43bc7d343da569bb53abe8276238e` | `ccb8650dd756981f93e90e1a5e95afc885c43bc7d343da569bb53abe8276238e` |
| `export_model_wrapper_qwen3_5_moe.py` | 相同 | `adffc184d14b606641ceb61db2628c886608996ead4f0abc21c9e9aa36903cf2` | `adffc184d14b606641ceb61db2628c886608996ead4f0abc21c9e9aa36903cf2` |
| `modeling_qwen3_5_moe_hiai_cpro.py` | 有改动 | `bd716718818b6b152ece5a2e345a5b674f091f53ba82059c86cd37060511f07d` | `35ef18e98a9335e0e9b7ce4af605c4fbef9ccc042606548e53c444b81b0055cb` |
| `modeling_qwen3_5_moe_hiai_nz.py` | 有改动 | `fc64d3075cc4c13b6e61e3ed3ed47b882e9b2265d32d2a0692804c5aad6567c1` | `fffd72689fada8d826dd88e83362fdf4a044dde5eb59dcaf1b70f66a8643fdd6` |

</details>

相关文档可参阅[项目进展](2026-11-28-prefill40-accuracy.html)和[模型复现说明](../model-reproduction.md)。
