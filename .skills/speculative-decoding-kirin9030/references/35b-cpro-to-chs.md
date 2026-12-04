# Port the 35B-A3B DFlash pair to a Kirin 9030 PC

Use for the 40-layer text Target with 256 routed experts, top 8 plus shared, and its trained six-layer FP16 Draft. Resolve the actual PC's firmware, SDK, available memory and executor API. The donor profile `kirin9030-next-6.0.1.0` describes a 16 GB phone. The 32 GB PC needs its own residency and timing measurements.

## Start with the source and the ordinary target

Freeze the tokenizer, chat template, quantized checkpoint with K256 scales, sampling/stopping rules and 1K ordinary trajectory. Collect the post-layer outputs at zero-based layers 1, 6, 11, 16, 22, 27, 32 and 37. Concatenate by time, then layer, then channel, giving 16,384 features per token. Check T64 tails and the transition to T1 against the same platform's ordinary model. Decode physical state carriers before comparing semantic state; compare inactive cache bytes exactly.

Express the accepted model in PyTorch, including quantization, weight preparation, masks and state updates. Implement backend operations through the selected compiler's frontend bindings. On CPro the validated path emitted AIR and OMC directly. On 9030 use the PC's supported route and build the CHS graph from source. Inspect generated IR and executable task bindings read-only. Historical ONNX patch scripts can identify intended operations and roles.

## Select source by the contract

Use the archived [4B operator families](../../../targets/chs/operators/4b) and [maintained 0.8B language operators](../../../targets/chs/operators/0.8b). Read the host shape checks, kernel, weight pack and validation report for the exact variant.

| Donor | First 35B check |
|---|---|
| `MatMulFp16Nz` | The maintained implementation admits M16/K2048/N4096 or N12288 (six Q and six gate/up projections). Verify physical NZ lane order with a one-hot signed input, then replay checkpoint rows. The older imported snapshot omits M16. M15, M32 and K4096/6144/16384 need their own schedule or baseline. |
| `Qwen35Top1T16Vocab` | Finite FP16 logits [16,248320] yield 16 INT32 IDs. Verify same minimum-ID tie rule and same logits precision as the ordinary reference. The 0.8B fused head takes K1024; 35B Draft needs K2048 and 15 outputs. |
| `Qwen35DFlashAttentionCore` | Reuse 32Q/8KV/D128, T16. Adapt 144/272 KV rows to 208 and test two disjoint visible regions for a partially filled 192-row cache. The confirmed P128 phone baseline and later Cube variants have separate qualifications. Check causal layers and the final bidirectional proposal block. |
| `Qwen35GdnDecode`, `Qwen35GdnRmsNormGateH128` | 16 key heads, 32 value heads, D128 fit the Target. Bind the exact state precision, conv axis order, decay, gate scale and epsilon. Compare every committed prefix against repeated T1. The single-head T64 chunk probe supplies an algorithm reference. |
| `Qwen35FullAttentionCore`, `Qwen35W4A8ProjectionScaledPackedSlab` | The dense 4B attention uses four KV heads, 35B uses two. The slab projection accepts K128 scales, 35B carries K256. Verify physical pack, scale and summation order, then build per-token top8 dispatch, W13/W2 and the shared branch. A passing dense GEMM covers only the selected single matrix. |
| 0.8B `dflash_scheduler_runtime/dflash_scheduler.cpp` | Reuse the pure 15-proposal/16-prediction prefix decision. Bind the 35B PC runtime for 80 Target states, eight tap outputs and twelve Draft K/V. Test partial block, EOS and budget in the emission loop. |

## Bring up Draft, Verify and resident execution

1. Run Draft on true Target rows. Preserve the original absolute RoPE coordinate across window eviction. Compare cold catch-up, steady 192 rows plus one new row, and multirow append. Check all 15 IDs, hidden output, valid K/V and unchanged prefix/suffix. CPro evidence used 19 inputs and 14 outputs. Its 39.846 ms p50 covered host preparation, device sync, readback and KV writeback.
2. Keep `[anchor, proposals...]` on a private Verify state. For a consecutive matches, commit exactly the anchor and those a consumed inputs. Emit the correction or bonus once. Compare the next step after every rejection against CHS T1. Isolate four real layers (three GDR, one GQA, real MoE) and their eight states before compiling the 40-layer candidate. Use actual route IDs, including duplicates across tokens. A CPro broadcast produced zero W13 outputs on real activations despite an isolated kernel pass. If a chunk is inaccurate, probe zero initial state with per-row value basis vectors to locate lost triangular dependencies.
3. Start the residency check with one Target weight set. Measure loaded executors, weight import and first-use peak, system available memory, process footprint and steady workspace. Separate T64-to-generation transition from the recurring Draft/Verify path. The CPro Target sidecar plus embedded Draft occupied about 19.54 GiB on disk. Prove actual shared allocation by incremental load and successful alternating forwards.
4. Compare full-sync Draft, T1 and 40-layer T16 with the same PC, state, thermal/power setting, width and host boundaries. For 1,024 valid input tokens and 200 emitted tokens use 199 first-to-last intervals. Record all IDs, stop reason, peak memory and one separate profiled run. On ten real prompts report proposals, accepted prefix, emitted tokens and rounds per prompt. Frozen teacher-forced windows measure proposal quality; online rejection also exercises state commit and changes the next window.

For planning, separate dense weight-streaming, routed W4A8, state/mask movement and host work. Label phone microbenchmarks, CPro operator service times and new PC assumptions individually. Retest the 1 GB vocabulary head and a real layer's routed W13/W2 on PC before narrowing throughput estimates. The [35B migration report](../../../docs/chs-9030-dflash-migration.md) contains the source links, baseline, equations and calibration cases.
