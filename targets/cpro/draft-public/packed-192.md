# CPro 六层 Draft 的 39.85 ms 参考版本

KirinX90 上固定六层、FP16、满 192 行缓存，每轮新增一行真实 Target 特征并一次提议 15 个 token。七个连续窗口完整同步调用中位 **39.846 ms**，范围 37.835–40.791 ms；其中 NNRT RunSync 中位数 **35.420 ms**。零新增 case18 的 24 次热调用为 37.863 ms。独立/反馈两种回放有效行分别为 84/86 个 top1 匹配，未写缓存各 228/228 项通过。报告中的用户可见吞吐还需要完整的 Verify 与提交。[七窗样本、图哈希和设备算子清单](../../../docs/chs-source-evidence.json)

| 主要改动 | X90 设备任务 | 单轮完整 p50 |
|---|---|---:|
| 每层 Q、gate/up 及全词表头改小 M NZ 搬运，逐 KV 头做 QK/PV | 13 个 CustomMatmul，96 个 MatMulV3 | 204.713 ms |
| 直接以 16×16384 的行做特征投影，K 分块覆盖 feature、O 与 MLP down，接窗口 softmax | 13 个 DraftSplitGemm，6 个 DraftWindowSoftmax | 154.303 ms |
| 用连续写回更新六层 K/V 的已提交行 | 12 个 DraftCacheSplice | 89.481 ms |
| 静态切开 RoPE 半区、K/V 通道，32 行 KV 分成两个 16 行分形，交付版本内嵌权重 | 6 个 DraftKvRowGemm；另有 6 个 SwiGlu、1 个 StableArgMax | **39.846 ms** |

七窗的最后两版 105/105 个候选 ID 一致。原团队的另一套构建从约 61.5 ms 降到 43.96–44.20 ms，其中约 40.08–40.33 ms 为算子累计。以上表格全部使用蓝区一行真实新特征的完整调用时延。

在已激活的 X90 9.3.0 环境中，用原导出器和参数可还原图的定义。`PREPARED` 是六层 FP16 权重目录，`X90_FRONTEND_PYTHON`、`X90_UPSTREAM`、`RUN` 及 `ASCEND_CUSTOM_OPP_PATH` 来自该机器配置。在自定义包中分别注册 CustomMatmul、DraftSplitGemm、DraftKvRowGemm、DraftCacheSplice、DraftWindowSoftmax 和 StableArgMax。对应实现见[设备与 host 源码](operators)、[StableArgMax](../ops/draft-top1)和[PyTorch 前端](../../../model/qwen35_moe_dflash/draft/incremental)。编译器消费同一导出的 IR 和权重，无中间脚本改写 AIR。

```bash
export SOC_VERSION=KirinX90
mkdir -p "$RUN/x90-packed"
PYTHONPATH="$X90_UPSTREAM/torch_delegate:$X90_UPSTREAM${PYTHONPATH:+:$PYTHONPATH}" \
  "$X90_FRONTEND_PYTHON" targets/cpro/draft-public/export_packed.py \
  "$PREPARED" "$RUN/x90-packed/compiler-inputs" --positions absolute --cache-capacity 192 \
  --projections cube-mobile --attention-products head-mm --split-k down out feature \
  --cache-update splice --kv32-gemm --channel-layout sliced
(
  cd "$RUN/x90-packed"
  unset GE_EXTERNAL_WEIGHT
  SAVE_AIR_FILE="$PWD/draft.air" cann_lm_compile compiler-inputs/ep_json_with_ascend_ir.json compiler-inputs/weight_info.json draft
)
```

X90 的原始 CustomMatmul 在前端限制 M≤16、K≤2048 且 K 为 32 的倍数。较大的 K 和 32 行投影走单独的核。在 CHS 上优先使用 9030 的 tiling 与 L0 容量；旧手机 NZ 源码可接六层 Q 和 gate/up。原 X90 编译注册、事件、GM 权重顺序及设备产物仅用作对照。参考端口和跨窗提交见[缓存与同步计时 C 源码](window-runtime)及[35B 移植表](../../../docs/chs-9030-dflash-migration.md)。
