# 在 32 GB Kirin 9030 PC 上部署 Qwen3.5-35B-A3B 与 DFlash

评估对象是 CHS PC，芯片为 Kirin 9030，内存为 32 GB。旧 4B、0.8B 的 CHS 证据来自 16 GB 手机。35B 的正确性参考和时延基线来自 KirinX90 CPro。本文是迁移设计与条件估算，35B 在 CHS PC 上的精度、驻留和速度仍待实测。

## 可行性与第一版范围

**建议先做完整量化 Target 与六层 Draft，优先尝试一份常驻 Target 权重加一个常驻 Draft。** 冻结 T1 的参考 sidecar 共 19,183,985,664 B（17.87 GiB），CPro 最终内嵌 Draft 文件 1,792,992,298 B（1.67 GiB）。两者的文件体积合计 19.54 GiB。32 GB 改善了这两份模型同时驻留的可能性。Prefill、Decode、Verify 如果各自加载全套 Target 权重，两份 Target 文件就超过 35 GiB。能否共享要用 PC 的加载器、物理布局和实际内存增长确认。内容相同的张量在两张图中也可能有不同偏移。

CPro 某次 release-pair 请求采样 216 次，系统可用内存最大下降 22.69 GiB，同期进程高水位约 1.07 GiB，两者统计范围不同。CHS 首轮分别记录启动前、加载 T64、切到 T1、加载 Draft、切到 Verify、首次运行及多轮生成后的系统可用内存、进程 PSS/RSS、可取得的设备分配和加载时峰值。用两图交替执行且从同一状态继续生成来检验共驻。可先释放仅用于提示词的 T64 执行器。旧手机的换图与快照路径可作精度对照，PC 的实际驱动、固件、功耗档和内存通道另行记录。[0.8B 手机的执行器与回滚](../targets/chs/runtime/llm_engine/dflash_scheduler.h)

## 从 CPro 带到 CHS 的内容

| 范围 | 可复用 | CHS 上的工作 |
|---|---|---|
| 输入和参考 | Target 和 Draft 的 checkpoint 版本、tokenizer、模板、停止符、输入 ID、贪心算法、独立 PyTorch 比较器和十领域题目 | 用同一量化 checkpoint 先跑通 CHS 普通 Target，冻结它的 token、停止原因、逐层状态和八层真实特征。CPro 快照用于跨平台定位 |
| 40 层 Target | 30 层 GDR、10 层 GQA，256 选 8 加共享专家。可带走逻辑 W4 值、K256 分组和 scale、逐 token 动态量化及专家映射 | 按 9030 的 W4 载荷、scale 类型、激活舍入和专家排序重新打包并注册。从第一个真实 token 对照单专家 W13、W2、加权和及共享分支 |
| 六层 FP16 Draft | 时间优先拼接第 1、6、11、16、22、27、32、37 层的输出（从 0 计），每行宽 16384。块宽 16，anchor 加 15 个候选，全词表 248320。蓝区实现缓存 192 行，滑窗后仍用绝对 RoPE 位置 | 适配导出器、词表头、窗口掩码和六对 K/V。CPro 19 入、14 出可作为端口映射参考。保留 PyTorch 源码中的模型语义，通过 CHS 支持的前端直接编译，读回 IR 检查，不在导出后用脚本补语义 |
| 前缀调度 | 在位置 i 比较 Target 第 i 行预测与第 i 个候选。仅接受首个分歧前的连续前缀。接受 a 个时，本轮状态消费旧 anchor 和这 a 个候选 | 新 correction 或全接受时的 bonus 只发一次。按已消费行提交卷积历史、GDR 状态、分页 KV 和供 Draft 使用的特征，处理 EOS 与预算尾块 |
| 执行器和产物 | 配对测量脚本的统计逻辑、逐层探针、token 和状态比对方法 | 按 PC 的 DDK、插件、运行时重建 Host tiling、内核、OMC、外置权重描述和执行器绑定。核查量化常量、设备任务、回退分区和状态别名。X90 的 OMC、设备二进制、权重偏移、buffer 大小及流水线事件均属原平台 |

模型与量化出处见 [Target 配置](../specs/target-config.json)、[Draft 配置](../specs/draft-config.json)、[真实特征采集接口](../model/qwen35_moe_dflash/target_features.py) 和 [原始量化权重约定](../model/qwen35_moe_dflash/reference/quantization.py)。两平台的 NPU 架构编号分别为 X90 3003、9030 3113。[华为 CANN Kit 迁移指南](https://developer.huawei.com/consumer/cn/doc/HarmonyOS-Guides/cannkit-migration-guidance-overview/)

## 旧 9030 算子逐项评估

[4B](../targets/chs/operators/4b) 与 [0.8B](../targets/chs/operators/0.8b) 的 9030 源码随本分支提供。4B 的 [Ascend 310P chunk 实现](https://github.com/day8reak/qwen3.5-4B-dflash/tree/feature/gdr-chunk-verify) 另作算法参考。下表中的“可先用原源码”表示接口匹配，仍需用 PC 的工具链编译并用 35B 数据验证。

| 35B 使用处 | 旧项目与实际边界 | 迁移决定 |
|---|---|---|
| Verify 后的逐行贪心 | 4B `Qwen35Top1T16Vocab` 读有限 FP16 `[16,248320]`，输出 16 个 INT32，同值取最小 ID | **可先用原源码**。用完整词表、跨块并列最大值和临界近似相等的 logits 对照普通 Target。若权威 logits 为 FP32，先保持 FP32 归约，核实提前转 FP16 的影响。[Top1 合同](../targets/chs/operators/4b/Qwen35W4A8Projection/op_host/qwen35_top1_t16_vocab.cpp) |
| Draft 的六个 Q 和六个 gate/up 投影 | 0.8B 的维护版 `MatMulFp16Nz` 接受 M16、K2048，两个 N=4096、12288 均满足 host 检查。导入的旧快照同名文件缺 M16 档 | **可先用维护版源码**。按该源码的 NZ 排布准备 35B 权重，用单位置选取向量和真实行验完整输出；与标准 MatMul 同场对照。该入口没有 M15、M32 和 K4096/6144/16384 档。[Host](../targets/chs/operators/0.8b/op_host/language/mat_mul_fp16_nz.cpp) · [Kernel](../targets/chs/operators/0.8b/op_kernel/mat_mul_fp16_nz.cpp) |
| Draft 的词表投影与长 K 投影 | 0.8B 融合 `MatMulFp16NzTop1` 写死 K1024。4B 的特征投影曾在手机验证 M16、K20480、N2560，该算子稳态单调用中位数 37.48 ms | **借用分 K 累加和词表分块归约，适配形状及布局**。35B 的 head 是 M15、K2048、N248320，feature 是 M16、K16384、N2048，下投影 K6144、O 投影 K4096。先对照标准 GEMM 加完整 argmax。对 32 行 KV 可先按两块 M16 回放，单列重复读权重的代价。[融合头源码](../targets/chs/operators/0.8b/op_host/language/mat_mul_fp16_nz_top1.cpp) · [4B 特征投影核](../targets/chs/operators/4b/Qwen35ProjectionTileProbe/op_kernel/qwen35_d_flash_projection_tile_packed_m16_k20480_n2560_native_cube.cpp) |
| Draft 的注意力 | 4B `Qwen35DFlashAttentionCore` 的 32Q/8KV/D128、T16 与 35B 相同。旧正确性版 P128 的因果与双向各 10 次通过；后续 Cube 版是独立候选。旧接口 K144/272 且每行仅接受连续有效前缀 | **保留头分组、改 K208 和 mask**。35B 已提交区最多 192 行，后接固定 16 个块位置；未满窗时两段可见区之间有空洞。测冷窗、半满、满窗、早停候选数、首层和末层。旧 QKV Prepare 固定前 128 行可提交也要改。[注意力 ABI](../targets/chs/operators/4b/Qwen35DFlashAttentionCore/op_host/qwen35_dflash_attention_core.cpp) · [版本与板测](chs-source-evidence.json) · [QKV 准备](../targets/chs/operators/4b/qwen35-dflash-qkv-prepare) |
| Target 的 GDR、卷积与 gated RMS | 4B `Qwen35GdnDecode` 有 8192 通道、16 个 K 头、32 个 V 头及 128×128 状态；`Qwen35GdnRmsNormGateH128` 覆盖 T16。旧 T64 chunk 探针只覆盖单头模拟器 | **优先复用 Decode 与 H128 Gate**。显式对齐 conv 轴序、状态载荷/实际精度、gate 的直接权重、scale/epsilon 及前缀输出。以 CHS 连续 T1 为标准。T16 块算法需对 1–16 每个提交长度验算，调度参考 4B chunk。[Decode](../targets/chs/operators/4b/Qwen35GdnDecode) · [Gate](../targets/chs/operators/4b/Qwen35GdnRmsNormGateH128) · [Chunk 探针边界](../targets/chs/operators/4b/Qwen35GdnChunk64Probe) |
| Target 的全注意力与分页 KV | 4B `Qwen35FullAttentionCore` 的 Q16/D256、部分 RoPE 可参考，旧接口为 4 个 KV 头；35B 只有 2 个，对应每 8 个 Q 头共享 1 个 KV 头 | **适配 KV 分组、页表和有效历史**。保留完整 1K 以上上下文。旧固定 W255 窗口改变可见范围。验证同页、跨页、末页和被拒行，比较未写区原始字节。[Target GQA 合同](../targets/chs/operators/4b/Qwen35FullAttentionCore) |
| 35B 路由、W4A8 专家和共享专家 | 4B 的 `Qwen35W4A8ProjectionScaledPackedSlab` 只接 K128 分组、零 bias 和经过变换的 deq，底层是单矩阵乘。原 35B 权重每 K256 含一组 scale | **重新实现或组合 35B 专家路径**。从单专家投影扩到每行八个显式专家 ID、W13、激活量化、W2、路由加权与共享支路。可试将同一个 K256 scale 对应到两个 K128 子组，必须验证量化、部分和舍入及反量化次序，避免重复量化。旧 EFF 路由探针只证明能调度。[W4 合同](../targets/chs/operators/4b/Qwen35W4A8Projection/op_host/qwen35_w4_a8_projection_scaled_packed_slab.cpp) · [EFF 路径证据](../targets/chs/operators/4b/Qwen35W4A8Projection/op_host/qwen35_eff_w4_route_probe.cpp) |
| Draft 的 RMS、SwiGLU、缓存与静态切片 | 0.8B 的专用 DFlash RMS 仅含 16/1024、64/256、128/256 三种行数/宽度，SwiGLU 固定宽 3584；35B Draft 残差宽 2048、MLP 宽 6144 | 先用 9030 标准算子作参考，再按热点增加对应档位。KV 的连续覆盖与静态通道切片可带走索引公式；在 PC 上检验是否真的省掉整窗搬运，以及未写区是否逐位保留。[RMS Host](../targets/chs/operators/0.8b/op_host/language/d_flash_rms_norm.cpp) · [SwiGLU Host](../targets/chs/operators/0.8b/op_host/language/swi_glu.cpp) |
| 主机 DFlash 调度 | 0.8B `VerifyDFlashDrafts` 已按 15 个提案和 16 个 Target 预测取连续前缀及 correction；设备 wrapper 按五层、五个 tap、十个 KV 工作 | **可直接复用纯 C++ 决策函数**，给 35B 重绑八个 tap、十二个 Draft K/V、80 个 Target 状态。首版拒绝可从私有起始快照用 T1 重放已消费行，对照快速提交；流式输出端处理提前 EOS 和预算。[决策源码](../targets/chs/runtime/dflash_scheduler.cpp) · [设备封装边界](../.skills/speculative-decoding-kirin9030/references/experience-matrix.md) |

旧 4B 的 MoE8/top4 路径使用从稠密层构造的专家及 CPU GGUF/KleidiAI。可借用路由记录和校验方法；其权重定义、执行设备及专家数均与 35B 上的 NPU 路由投影不同。[4B W4A8 手机经验](../.skills/optimize-qwen35-kirin9030-w4a8/SKILL.md)

## 性能估算

[CHS / CPro 带宽与算力、35B 时延估算和假设](chs-performance.md)

## 端到端实施顺序

1. **冻结普通 CHS Target。** 先取真实 4 层（3 GDR + 1 GQA）核对算子及量化边界，再做 40 层 T64 Prefill 和 T1。对齐 63/64/65 token 尾块与 1,024 输入，保存首步 logits、八层特征、逐 ID、停止原因及 80 状态。单独验证 CHS 普通模型相对原量化参考的质量。
2. **独立接入 Draft。** 用同一普通轨迹回放六层，测空窗、满 192 行、一行及多行新特征、滑窗后绝对位置、下一轮候选和十二份 KV 的未写区。蓝区优化次序是小 M 投影与逐头 MatMul、长 K 分块与窗口 softmax、连续 KV 写回、静态通道切片和双块 KV 投影；蓝区真实新行下四版完整 p50 为 204.71、154.30、89.48、39.85 ms。换后端按热帧重新排序。旧 0.8B 的完整 Draft 固定用例 RunSync 曾为 885.988 ms，首版适配复用正确源码也可能远慢于表中优化后情景。[0.8B 实测边界](chs-source-evidence.json)
3. **验证 T16 再扩层。** 用同一初态分别跑逐行 T1 和并行 T16，先核查四层的真实激活、路由 ID、W13、W2、稀疏加权和与八份状态。强制首拒、部分/全接受、EOS、跨页、末页和预算截断；拒绝后至少再生成一步。CPro 的广播专家索引曾使 W13 全零，显式传入八个 ID 后小图 44/44 缓冲逐位通过，实际整图仍要重跑。四层通过后再编 40 层，连续跟踪 80 份状态及八个 tap。
4. **在 PC 缩窄估计。** 先热测 1 GB 真实权重的 M15 全词表头，再测同一层生产 top8 W13/W2 在 T1/T16 下的低重合和高重合路由，随后测 4 层 T16 与对应四层 T1。记录可见 KV 长度、物理补行、实际设备核、W4 解包、温度及驻留。上下文 1024、1120、1200 交替运行同场 40 层 T1/T16，两个同步边界一致。最终关闭 profiling 跑 1,024 有效输入、200 实发（自然 EOS 单列）；报告首到末 199 间隔、在线十领域每轮提案/接受/实发数、提交开销、峰值内存和完整回答。另开相同输入的完整 profile。
