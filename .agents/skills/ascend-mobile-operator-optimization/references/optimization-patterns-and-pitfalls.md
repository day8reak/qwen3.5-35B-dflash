# Reusable Operator Optimization Patterns & Real-Silicon Pitfalls Catalog

Battle-tested Ascend C / MicroAPI patterns and negative results applicable across LLM families (Qwen3.5, Qwen4, MoE, hybrid GDN/SSM + GQA/MLA, dense models) and Ascend mobile NPUs (KirinX90, CHS / Kirin 9030, etc.).

---

## 1. Reusable High-Impact Operator Recipes

### Pattern 1 — Multi-Tile L0B Weight Reuse + Quarter-Paced Post-Processing (Grouped MoE)
**Applies to**: Any grouped MoE `Gate+Up+SwiGLU+Quant` or `Down` W4A8/W8A8 GEMM (`X90ExpertUpQuant`, `X90RoutedGmmFp32`).
- **Pre-scan counts once**: load `counts[E]` into UB, scan as `uint64_t` pairs into a compact packed tile list `uint32_t list[400]` (`(expert<<16) | (row<<5) | (valid-1)` — 1.6 KiB stack, encodes `valid ∈ [1..32]` in 5 bits).
- **Multi-tile L0B reuse (`17..31/32` rows)**: load `m0=16` into `ca[0]` and `m1=valid-16` into `ca[1]`; load each `32 KiB` weight slice into `cb[bSlot]` **ONCE** and run both `mad(cc[0], ca[0], cb)` and `mad(cc[1], ca[1], cb)`, cutting weight DDR traffic in half for active experts.
- **2-row scale reuse + FP32 intermediate (`UpPairQuarterVF`)**:
  - Process 2 rows `(r0, r1)` in the same 16-row chunk together so each group weight scale is loaded from UB ONCE for both rows (`-50%` scale VLDs).
  - Keep intermediate FP16-rounded activations in FP32 UB (`2 × 512 × 4 B = 4 KiB`, `Cast<half,float> -> Cast<float,half>`) so Pass 2 INT8 quant reads aligned FP32 directly with 2× unrolling (`j += 128`, 4 independent streams), eliminating 16 `DIST_UNPACK_B16` + 16 `VCAST(h→f)` per pair.
- **Quarter-paced `UpPostUnit` scheduler + cross-pair prefetch**:
  - Never execute all 4 quarters (`~1.6 us` synchronous Scalar lockup) inside one weight `step`! Split each pair into 4 `UpPostUnit` quarters (`q=0..3`) and odd rows into 2 halves (`q=0..1`), pacing **1 quarter per weight step** so Scalar continuously feeds `MTE2` (`32 KiB` weight fetches every `~350–450 ns`), and prefetch `dotUB[u+2]` across pair boundaries to eliminate cold `MTE1` stalls.
  - Remember explicit `if (q > 0) PipeBarrier<PIPE_V>();` between back-to-back `__simd_vf__` quarters reading `mp0`/`rp0`!
- **Measured gain**: cut 40L T256 `X90ExpertUpQuant` from `663 ms → 538.2 ms` (`-125 ms`, `Up/Down = 2.20×` vs `2.00×` theoretical weight floor!).

### Pattern 2 — Cross-Layer Boundary Fusion (`Residual + NextLayerRMSNorm + DynamicQuant`)
**Applies to**: Any Transformer/MoE/Hybrid layer boundary (`layer i` residual output → `layer i+1` input norm + dynamic quant).
- Keep the first layer's standalone `RmsNormQuant` and the final layer's standalone `ResidualAdd`; replace all `N_layers - 1` middle boundaries with a single fused op (`X90ExpertSumGatedResidualRmsQuant`).
- **Register-fuse Loop 1 + Loop 2**: accumulate FP32 sum-of-squares right after rounding `hidden` to FP16 in registers (eliminating `32 VST + LocalMemBar + 32 VLD` per row).
- **Zero-`V_S` single-row dynamic quant (`ExactScaleAndFastQuantOneRowVF`)**: eliminate per-row `V→S` flushes in the 64-row loop; record rare (`<0.8%`) exact-tie `signif % 127 == 0` flags in an isolated metadata `TBuf` and fix up only flagged rows once per 64-row block.
- **Measured gain**: eliminates `39` kernel launches + `39 × [T, H]` FP16 DDR roundtrips per chunk (`281.8 us/layer` vs `312+ us` unfused on T256).

### Pattern 3 — Continuous Multi-Block Shared-Input Projections (`X90MoeInputProjections`)
**Applies to**: Any multi-head/multi-branch projection sharing one quantized input (e.g., `gate + up + router`, `Q + K + V`).
- Stage `x[64, K]` to L1 ONCE (`StageA`). Interleave `gate[c], up[c]` tiles; write `gate` directly into `actFull` and update `actFull` in-place on `up` (eliminating `16 KiB` `gateStrip` buffer).
- **Zero inter-block `PipeBarrier<PIPE_ALL>()`**: double-buffer `tok[2]`, run a continuous `globalTile` index (`tSlot = globalTile & 1`, `shSlot = globalTile % 3`), prefetch `nextBlock`'s `StageA + tok + FetchTile(0)` (`256 KiB` MTE2) BEFORE draining `router[1]`, and overlap `prevBlock`'s `QuantizeActFull` (`Vector + 32 KiB MTE3`) inside `nextBlock`'s `tIdx == 0` Cube loop (where Vector would otherwise sit 100% idle!).
- **Measured gain**: `-14.2%` CAModel cycles, `-14.9%` on real silicon (`207.7 us → 176.7 us`), 100% bit-exact across `T64/T128/T256`.

### Pattern 4 — Linear-Attention / GDN / SSM Chunk Kernel (`X90FloatGateGdr`)
**Applies to**: Hybrid linear-attention / delta-rule / Mamba / SSM recurrence blocks.
- **Share Q/K across grouped value heads**: process 2+ value heads per Q/K head, running `KK` and `QK` Cube matmuls ONCE per group.
- **Exact FP32 blocked forward substitution**: replace iterative FP16 Newton-Schulz with 4-row-blocked FP32 `(I + L)^{-1}` via `Reg::MulAddDst` + `Reg::ExpSub` (both faster AND higher accuracy).
- **Overlap `L1→UB` (`MTE1`) & Vector decay with Cube matmuls**: hoist independent `DataCopy(ub, l1_q/k)` BEFORE `MatMul(kcumdecay, avchunk)` using a free `V_MTE1` event ID so `MTE1` overlaps `UB2L1_ND2NZ` and Vector `q_gexp`/`k_decay` runs concurrently with Cube.
- **Phase-boundary safety**: always `PipeBarrier<PIPE_ALL>()` between multi-chunk Cube phase and sequential tail-token phase (`ProcessSequentialFP32Range`) so async `MTE3` never races with next-phase `MTE2`.

### Pattern 5 — Vectorized Hardware-Transpose Top-K Router (`X90MainRouter`)
**Applies to**: Any MoE router (`N_experts = 64..512`, `topK = 2..8`).
- Use hardware `TransDataTo5HD<half>` (`64×256 → 256×64`, 0 B stack scratch), a non-aliasing 9-register `Reg::Max`/`Reg::Min` insertion network (`<= 18/32` VRegs, zero register spills), and `Gather` output transpose.
- **Tie-breaking warning**: falling back to scalar `SelectEight` on exact FP16 rank-7/8 ties triggers on `~25%` of real tokens and adds `+5×` latency (`5.3 ms → 31.1 ms`!). Break exact FP16 ties deterministically in vector by smallest `expert_id` (matching `torch.topk`), reserving scalar fallback only for non-finite/overflow edge cases.

### Pattern 6 — Full-Row Single-VF Window Softmax (`X90WindowSoftmax`)
**Applies to**: Causal/windowed/paged attention softmax.
- Fuse `max`, `Reg::ExpSub`, running vector `sumVec`, and in-register `Reg::Div(recip, one, den)` into one `__simd_vf__` with zero `V_S` / `GetValue()` stalls.

### Pattern 7 — High-Occupancy W4A8 Linear (`X90QLinearFp32Token` / `X90QLinearSmallFp32Token`)
**Applies to**: Dense Q/K/V/O projections, FFN projections, LM head.
- Keep `MBlk >= 64` and `W = 128` (`K=2048`) or `W = 64` (`K=4096`), 4-row interleaved `ReduceChunk8VF` (`rHalf = 0..1`, `<= 4` base ptrs, `DSB == 0`), and `Reg::MulAddDst` (`vmula`) inside the `g = 1..G-1` group loop.

### Pattern 8 — Context-Agnostic Fused Paged FlashAttention (`X90FlashGqaPrefill`)
**Applies to**: Long-context (`4K–128K+`) paged GQA/MHA Prefill without materializing `[T, max_context]` score or `attention_mask` tensors.
- Fuse `PackGqa + WindowQk + WindowSoftmax + WindowPv` into a single paged online-softmax kernel reading native `FRACTAL_NZ` paged KV (`[max_pages, C1, page_size, C0]`) directly via a compact `pagesBuf` (`16 KiB` covers `4,096` pages = `128K`), pruning `attention_mask` completely from the Prefill graph (`effective_length` + `allQLen` define causal bounds).
- On `dav-l300` where FP16×FP16 `Mmad` natively writes FP16 L0C, keep `L0C_S`/`L0C_dO` and double-buffered `L1_S[2]`/`L1_dO[2]` in `half`, and keep the cross-block online-softmax accumulator `L1_O[8]` in **FP32** (`512 KiB`) for exact rescaling across up to `2,048` KV blocks.
- Run an 8-head Cube/Vector software pipeline (overlap Cube `QK(h+1)` with Vector `Softmax(h)`, and Cube `PV(h)` with Vector `RescaleAccum(h-1)`), double-buffer Q prologue and K/V L1 prefetch, and keep every `__simd_vf__` `<= 7` scalar params (single `PUSH_PB`).
- **Measured gain**: cut CAModel steady-state latency from `4,888 → 2,192` cycles/head (`2.23×`), achieving `40.7 µs` per 16-head 64-token KV block on real KirinX90 silicon and eliminating 71 graph tasks across 40L (`814 → 743`).

### Pattern 9 — Cube-Accelerated Long-Context FlashDecode (`AdnFusedInferAttention/decode`)
**Applies to**: Long-context (`4K–64K+`) paged GQA/MHA `T=1` Decode where pure-Vector QK/PV stalls on Vector compute & DDR latency.
- **Native Cube QK + PV (`M=16, N=64, K=256` & `M=16, N=256, K=64`)**: tile 8 GQA query heads per KV head into a single `M=16` (padded) resident `L0A` query block (`l0aQ`) loaded ONCE per KV head; stream 2 KV pages (`64` tokens = `64 KiB` K + `64 KiB` V) in double-buffered `GM→L1` slots so `MTE2` stays saturated (`~95%` active span = DDR bandwidth ceiling).
- **Local block-max normalization to prevent 64K FP16 underflow**: on `dav-l300` where FP16×FP16 `Mmad` consumes FP16 probabilities, normalize each 64-token block by its **local** max (`p_local = exp(s - mBlk)` so `max(p_local) == 1.0`, never underflowing in FP16 even after attending over 65K tokens!), run Cube `PV` on `p_local`, then accumulate in FP32 UB as `O = O * exp(mOld - mNew) + float(dO_half) * exp(mBlk - mNew)` (`cos = 1.00000000` at `n = 4096`).
- **One-time UB NaN-tail sanitization**: on the partial final V page (`validTokens < 64`), mask uninitialized tail rows in UB to `0.0` before Cube `PV` so `0.0 * NaN` never poisons output. Keep `M_MTE1` event IDs restricted to `4` (never `0/1/2`), `DSB == 0`, and `PUSH_PB <= 1` per VF.
- **Measured gain**: `6.12×` faster than legacy 2K Decode at `1K` (`775k → 127k` CAModel cycles) and `2.78×` faster than pure-Vector FlashDecode at `4K` (`1,297k → 466k` cycles); on 40L KirinX90 (`64K` context, `SetCacheStatus(4)` + fused `X90PrefillPartialRope T=1` + shared `DynamicQuant`), delivers **`12.47 tok/s`** at `1K` (faster than old 2K!), **`11.93 tok/s`** at `4K`, **`11.75 tok/s`** at `8K`, **`10.32 tok/s`** at `32K`, and **`8.97 tok/s`** at **`64K`**!

---

## 2. Battle-Tested Negative Results & Real-Silicon Pitfalls (DO NOT REPEAT!)

| # | Pitfall / Abandoned Idea | What Happened | Rule to Follow |
|---|---|---|---|
| 1 | **`HardEvent::M_MTE1(0, 1, 2)` with `TPipe`** | Passed CAModel; deadlocked real silicon (`AICORE_TIMEOUT`, `AIC_ERROR=0`) inside `~TPipe()`. | Always use `HardEvent::M_MTE1(4, 5)`; never touch `0, 1, 2` or auto-sync `#7`. |
| 2 | **Double-setting any `HardEvent` ID before `WaitFlag`** | Passed CAModel (multi-bit counters); deadlocked/corrupted real silicon (1-bit hardware latch). | Enforce strict 1-to-1 `SetFlag` ↔ `WaitFlag` alternation (max depth `<= 1`). |
| 3 | **Shrinking `MBlk 64→32` in `X90QLinearFp32Token` (`4096×2048`)** | CAModel showed `-22.6%` (halved MTE2), but real silicon regressed **`+19 ms`** because Cube launches doubled (`2048→4096`) while real DRAM is `3.3×` faster than CAModel! | Never shrink `MBlk < 64` or `W < 64` on compute/launch-sensitive W4A8 linears; always verify on real silicon. |
| 4 | **8-row `ReduceChunk8VF` (vs 4-row)** | Cut `RVECEX` `-5%` & `RVECLD` `-20%`, yet inflated `VF_LAUNCH` `+17.8%` (`210k→247k`) & total `+26.5%` from scalar address-gen / vector-issue window overflow. | Stick to **4-row** (`sum0..sum3`) accumulator width in W4A8 linear reduction VFs. |
| 5 | **4-row `upRunPostQuad` in `X90ExpertUpQuant` (vs 2-row)** | Bit-equal, `DSB=0`, but `+21.8k` slower `VF_LAUNCH` (`168.4k` vs `146.7k`) due to `2×` MTE1 cmds (`3,292`) and UB bank contention (`RVECLD 82.3k`). | Keep **2-row** (`UpPairQuarterVF`) with quarter-paced `UpPostUnit` scheduling. |
| 6 | **Single-shot `512 KiB` (`16384`-block) `DataCopy(A1, GM, 524288)`** | Passed CAModel 100% bit-equal; corrupted routed MoE tokens on real KirinX90 silicon (`state-2 cos=0.70`, `pad1!=pad33`). | Never issue single `DataCopy` > `128 KiB` (`4095` blocks) to L1; chunk via `DataCopyParams` or stream through UB. |
| 7 | **Missing `PipeBarrier<PIPE_V>()` between consecutive `__simd_vf__` calls sharing UB** | `WaitFlag<MTE1_V>` only syncs `MTE1`, not prior `RVECST`; VF #2's `RVECLD` can read stale `mp0`/`rp0` on real silicon. | Always insert `PipeBarrier<PIPE_V>()` whenever a subsequent VF reads UB written by a previous VF. |
| 8 | **Missing `PipeBarrier<PIPE_ALL>()` on phase switches (GDR multi-chunk → tail)** | Async `MTE3` on `head=31` raced with tail `MTE2` on aliased UB -> intermittent `pad65` non-determinism (`max_abs=56320`)! | Always drain `MTE3` with `PipeBarrier<PIPE_ALL>()` before switching phases; always gate with 3–5× repeatability! |
| 9 | **Post-loop slow-row reload on already-97%-saturated Vector op (`X90AddRmsNormQuantGate`)** | Baseline already achieved `96.9%` `VF_LAUNCH` span util; deferring slow-row reload added `+15k` ticks whenever `~1%` of rows triggered reload. | Check CAModel `VF_LAUNCH` span util first; if `>= 95%`, do not add post-loop reload paths. |
| 10 | **Breaking L0B double-buffering to widen Cube tiles (`adjacent-pairs` on `X90ExpertUpQuant`)** | Hurt MTE2-bound kernel (`95%+` MTE2 util, `13%` Cube util). | Never sacrifice L0B ping-pong on bandwidth-bound MoE kernels. |
| 11 | **Large stack arrays (`> 8–12 KiB`) in Scalar routing loops** | Caused `155k+` D-cache lines / `55k`-tick scalar startup stall on `X90RouteQuantizedRows`. | Keep scalar stack compact (`uint16_t` histograms, `<= 6 KiB`), use 4-way unrolled `uint64_t` UB loads. |
| 12 | **FP16-tie scalar fallback (`r8`) in `X90MainRouter`** | Triggered on `~25%` of real tokens, inflating router `5.3 ms → 31.1 ms` (`+25.8 ms` regression!). | Break exact FP16 ties deterministically in vector by smallest expert ID. |
| 13 | **Evaluating truncated 4L `top1` on exact-tie logits without checking 40L R2 gate** | On 4-layer truncated models, top-3 logits can be `0.2` apart and 1-ULP FP16 pairwise sum reordering flips 4L `top1` while remaining 100% deterministic. | Check layer-0 state `cos >= 0.9999999`, 4L determinism + `pad1==pad33`, and treat 40L R2 `4/4 top1` + `200`-token decode as the true semantic gate. |
| 14 | **Concurrent `atc` builds on `<= 16 GiB` host VM** | Swap thrashing (`17 GiB+` swap) stalls compilation for hours. | Strictly serialize `atc` builds (`TE_PARALLEL_COMPILER=2` for 40L, `4` for 4L). |
| 15 | **Compiling `>5 GiB` `--external_weight=2` models with stock CANN 9.3.0 `libge_common_base.so`** | Fails board load (`ccGetUpdateBaseAddrTbe failed for opid:0, offset:16`). | Always use source-patched `libge_common_base.so` + live `/proc/maps` check + post-ATC `raw_var_args==0` audit. |
| 16 | **`AscendC::Mmad(LocalTensor<float>, half, half)` on `dav-l300`** | Silently compiles to **0 instructions** (`MmadCal(__cc__ float*, ...)` is an assert stub on `dav-l300`), leaving garbage in L0C! | Use native `half` L0C (`Mmad(LocalTensor<half>, ...)` + `Fixpipe<half, half, CFG_ROW_MAJOR>`) and promote to FP32 in UB/L1 when accumulating across blocks. |
| 17 | **4 back-to-back `DIST_PACK_B32` `VSTI` instructions in one `VLOOPV2` body** | Freezes `veccore0` on `dav-l300` (seen in `FinalizeNormalize16x256VF`). | Keep `<= 2` `DIST_PACK_B32` `VSTI`s per `VLOOPV2` iteration (use a clean inner loop). |
| 18 | **`> 7` scalar parameters on `__simd_vf__` on `dav-l300`** | Compiler emits 2 back-to-back `PUSH_PB` instructions and hangs `dav-l300`! | Keep every `__simd_vf__` `<= 7` scalar params (fold derived pointers/constants inside VF; verify 1 `PUSH_PB` via `llvm-objdump -d`). |
| 19 | **Unaligned 4-byte UB `RV_VSTI` (`DIST_NORM_B32`) inside VF** | `RV_VSTI` requires 32-byte UB alignment even with `MaskPattern::VL1` (unlike `RV_VLDI` `DIST_BRC_B32` which accepts 4-byte offsets). | Accumulate scalar row results in vector registers via `Reg::Select` + vector row counter (`vRow += 1/2`, never scalar loop counter `r` inside `VLOOPV2`) and issue a single 64-lane vector epilogue. |
| 20 | **`VEXP.f32(-INF)` on `dav-l300`** | Produces `NaN`, which `VCVTFF SAT` converts to `+65504.0`! | Initialize online-softmax running max to `-1e20f` (never `-FLT_MAX`) and clamp `exp` inputs `>= -88.0f`. |
| 21 | **Running large persistent KV/state tensors without `SetCacheStatus(4)` — OR using `SetCacheStatus(2)` on Decode!** | Without it (`CS=-1`/`0`), `OH_NNExecutor_RunSync` flushes full static buffers every step (`+65 ms/tok` on 40L 64K Decode: `6.89` vs `12.47 tok/s`!). Worse, **`SetCacheStatus(2)` silently CORRUPTS consecutive Decode steps** on KirinX90 silicon even though pure Prefill passes! | Always use **`INDTensorBuffer::SetCacheStatus(4)`** (true NPU-resident zero-CPU-cache-maintenance mode) + `cpu_dirty` initial flush + `sync_states_to_cpu` on final Prefill chunk; always verify `CS=4 == CS=-1` bit-exactness on BOTH Prefill and Decode! |
| 22 | **40L long-context OMC with `zero_copy` IO offsets `>= 4.000 GiB` (`128K` → `5.06 GiB`)** | Passes 4L gate cleanly (`0.5 GiB < 4 GiB`) and compiles cleanly with 64-bit OMC offsets, yet KirinX90 board ROM `hiaiserver` truncates any `Data`/`NetOutput` `zero_copy` offset `>= 4.000 GiB` to `uint32_t`, corrupting every `RefData` state above `4.000 GiB` with NaNs/garbage! | Enforce `io_offsets_ge_4gib == 0` in `audit_omc.py` / `build.py`; cap 40L Qwen3.5-35B-A3B at **`64K` (`65,536` tokens, `memory_size = 2.67 GiB << 4 GiB`)**! |
| 23 | **Zero-trip dynamic loop (`N == 0`) inside a `dav-l300` VF (`VLOOPV2`)** | `bisheng` can emit an unguarded `VLOOPV2 Sn` with `Sn == 0`, causing hardware underflow/65,536-iteration hang (`BAR.ALL` stuck in CAModel and silicon). | Guarantee trip count `>= 1` before entering any VF, or split constant-trip hot loops (`FullVF`) from guarded tail loops (`TailVF`). |
| 24 | **Passing a partial predicate mask to `Reg::MulAddDst(..., mask)` on `dav-l300`** | `MulAddDst` on `dav-l300` uses **ZEROING** semantics (not MERGING), silently zeroing inactive accumulator lanes! | Apply the partial mask during `Reg::Cast<float, half, MaskMergeMode::ZEROING>(vf, vh, mCur)` (also neutralizing NaN/Inf tail slots to `+0.0f`), then accumulate with `Reg::MulAddDst(acc, vf, w, all)`. |
| 25 | **Unary `-x` (`torch.neg`) in PyTorch exported graphs for KirinX90** | Lowers to AICPU `Neg` (`libcpu_kernels.so`), which KirinX90 `hiaiserver` rejects at model `Init()` (`rtGetFunctionByName failed, 0x56080001`). | Replace `-x` with `x * (-1.0)` (native AICore `Mul`, bit-exact IEEE-754 sign flip) or fuse into a custom Ascend C op (e.g., `X90PrefillPartialRope` for `T=1` too). Never exempt `libcpu_kernels.so` in `audit_omc.py`. |
| 26 | **Unfused mixed-precision subgraphs generating dozens of `trans_Cast` under `TE_PARALLEL_COMPILER=2`** | On 40L Decode with 80 GE auto-inserted `trans_Cast` nodes across mixed shapes, CANN 9.3.0 `atc.bin` bound 5 `trans_Cast` tasks to wrong-direction / wrong-size `te_cast_*` kernels (caught by `audit_omc.py` `mismatches=5`!). | Fuse mixed-precision subgraphs (e.g., `X90PrefillPartialRope` for `T=1` drops 40L Decode `Cast` from `101 → 1` and tasks `2,182 → 1,712`), compile full Decode with `--te-parallel-compiler 1`, and strictly enforce `kernel_mismatches == 0`. |
