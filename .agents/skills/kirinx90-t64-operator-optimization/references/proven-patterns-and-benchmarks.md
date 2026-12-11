# Proven KirinX90 T64 Prefill Optimization Patterns & Measured Benchmarks

All numbers below were measured on real KirinX90 silicon (power mode `600`, `EXTREME_HIGH`/`UNSET`) on Qwen3.5-35B-A3B (1,024-token prompt).

## 1. End-to-End Optimization Progression

| Milestone | Key Changes | 4L Unprofiled (ms) | 4L Tasks | 4L Device Ops (ms) | Proj 40L Device Ops (ms) |
|---|---|---:|---:|---:|---:|
| `4l-baseline` | Dec-4 baseline | 984.7 | 150 | 930.44 | ~7,968 |
| `4l-step2-gqa-w2scale` | Remove 3 Full-Attn `Transpose` ops, remove `[live, 2048)` GQA zeroing, compact `w2_scale` to FP32 | 734.7 | 147 | — | 5,518.2 |
| `4l-step3-v3` | Pipelined `QLinear`, `QLinearSmall`, `ExactLmHead`, `PrefillGdnQkv`, `ExpertSumResidual`, `TargetGdnGate`, `RouteQuantizedRows`, `Sigmoid`, `OffsetRmsnorm`, `DynamicQuant`, `SiluPatch` | 532.9 | 147 | — | 4,309.7 |
| `4l-step4-gdr-router` | `X90FloatGateGdr::ProcessFast64()` (2-vhead shared Q/K + 4-row-blocked FP32 `(I+L)^{-1}` + fused state update) + vectorized `X90MainRouter` (`keysT[10,64]`, `Reg::Scatter`) | 457.0 | 147 | 419.00 | 3,702.6 |
| `4l-step5b-piped-moe` | Tile-pipelined `X90ExpertUpQuant` & `X90RoutedGmmFp32` (`HardEvent::M_MTE1(4,5)`, base `LocalTensor`, packed `uint32_t` tiles) + single-`LocalMemBar` `X90ExpertSumResidual` | 450.9 | 147 | 395.15 | 3,465.4 |
| `4l-step6-fusions` | `X90RmsNormQuant` + `X90RmsNormQuantGate` + `X90MoeInputProjections` (fused SwiGLU+Quant) + `X90ExpertSumGatedResidual` + fused `X90WindowSoftmax` | 444.0 | **107** | **385.28** | **3,362.9** |
| **`cand40-v2` (Full 40L T64, Stock `cann-local-lm`)** | Full 40-layer production OMC (`1,007` tasks/chunk, `17.40 GiB` weight, source-patched GE `libge_common_base.so`, `fc_ok=1266/1266, raw_var=0`) | — | **1,007** (40L) | **2,972.26** (40L) | **3,188.7 ms median** (`3,098.4 / 3,188.7 / 3,231.1 ms` unprofiled) |
| **`cand40-t64-v3` (Full 40L T64, Optimized)** | `X90AddRmsNormQuantGate`, `X90GdnGateQuant`, `X90MergeGqaGateQuant`, GDR L1-resident multi-chunk, QLinear `MulAddDst`, `853` tasks/chunk | — | **853** (40L) | **2,871.11** (40L) | **3,052.3 ms median** (`3,106.3 / 3,049.4 / 3,052.3 ms` unprofiled, `4.00×` vs R2) |
| **`cand40-t128` (Full 40L T128, 8 chunks)** | Multi-width T64/T128/T256 generalization + Multi-Tile MoE L0B reuse (`batch<=30` Up / `<=32` Down) + `X90MainRouter` `TransDataTo5HD`+`Min/Max`+`Gather` + full-width `QLinear` + GDR sync fixes | — | **853** (40L) | **2,254.39** (40L) | **2,376.2 ms median** (`2,376.2 / 2,346.8 / 2,382.6 ms` unprofiled, `5.13×` vs R2) |
| **`cand40-t256` (Full 40L T256, 4 chunks)** | Same unified 23-op multi-width codebase (`17.34 GiB` shared weight, `fc_ok=1158/1158, raw_var=0`), bit-exact vs T64 & T128 | — | **853** (40L) | **1,885.56** (40L) | **1,946.0 ms median** (`1,938.3 / 1,945.9 / 1,951.6 ms` unprofiled, `6.27×` vs R2) |
| **`cand40-v3-t64` (Full 40L T64, 24-op Cross-Layer + Quarter-Paced Up)** | Cross-layer `X90ExpertSumGatedResidualRmsQuant` (`814` tasks), quarter-paced `UpPostUnit` + cross-pair `dotUB` prefetch (`moe_opt5.h`), continuous multi-block `X90MoeInputProjections`, hoisted `X90FloatGateGdr` `V_MTE1(1)`, fast `X90MainRouter` (`6.12 ms`) | — | **814** (40L) | **2,578.39** (40L) | **2,802.3 ms median** (`2,810.3 / 2,802.3 / 2,757.1 ms` unprofiled, **`4.35×`** vs R2, `-250.0 ms` vs `cand40-t64-v3`) |
| **`cand40-v3-t128` (Full 40L T128, 8 chunks)** | Same unified 24-op multi-width codebase & identical `17.34 GiB` weight | — | **814** (40L) | **1,943.28** (40L) | **2,044.4 ms median** (`2,038.1 / 2,073.4 / 2,044.4 ms` unprofiled, **`5.97×`** vs R2, `-331.8 ms` vs `cand40-t128`) |
| **`cand40-v3-t256` (Full 40L T256, 4 chunks)** | Same unified 24-op multi-width codebase & identical `17.34 GiB` weight (`fc_ok=1158/1158, raw_var=0`), 100% bit-exact `T64 == T128 == T256` | — | **814** (40L) | **1,573.50** (40L) | **1,647.1 ms median / 1,625.5 ms best** (`1,652.1 / 1,647.1 / 1,625.5 ms` unprofiled, **`7.40×`** vs R2, `-298.9 ms` vs `cand40-t256`) |

### Latest Full 40-Layer Real-Board Verification (`cand40-v3-{t64,t128,t256}`, 24 Active Ops, `814` Tasks, Power Mode `600`, Profiling OFF)
- **Headline 1,024-Token Prefill Scaling (Same Unified 24-Op Source & Identical `17.34 GiB` `SubGraph_2db6cabd...weight`)**:
  - **R2 Stock T64**: `12,195.4 ms` (`12.20 s`)
  - **T64 (`cand40-v3-t64`, 16 chunks)**: **`2,810.3 / 2,802.3 / 2,757.1 ms`** (median **`2,802.3 ms`**, best `2,757.1 ms`, `2,578.39 ms` device, **`4.35×`** vs R2, `-250.0 ms` vs prior T64, `min_MemAvailable = 5.99 GiB`)
  - **T128 (`cand40-v3-t128`, 8 chunks)**: **`2,038.1 / 2,073.4 / 2,044.4 ms`** (median **`2,044.4 ms`**, `1,943.28 ms` device, **`5.97×`** vs R2, `-331.8 ms` vs prior T128, `min_MemAvailable = 6.57 GiB`)
  - **T256 (`cand40-v3-t256`, 4 chunks)**: **`1,652.1 / 1,647.1 / 1,625.5 ms`** (median **`1,647.1 ms`**, best **`1,625.5 ms`**, `1,573.50 ms` device, **`7.40×`** vs R2, `-298.9 ms` vs prior T256, `min_MemAvailable = 6.54 GiB`)
- **Cross-Width Bit-Exactness & Zero-Randomness Determinism (4L & 40L)**:
  - **4L Stress Gate (`4l-step15b`)**: `39/39` consecutive runs across T64/T128/T256 (`5×` 1024-token + `5×` `pad65 p1` + `3×` `pad65 p33` each) -> **100% bit-exact** (`eq=True, max_abs=0`) on full `logits.f32` + all 8 states; `T64 == T128 == T256` bit-exact.
  - **40L Verification**: All 3 widths produce **200/200 identical greedy decode tokens** (`first_token = 248068`, deterministic across 3 passes, `DECODE_TOKENS_PER_SEC = 11.4–12.2 tok/s`), **3× repeat `pad65` bit-exact FP32 logits** (`eq=True, max_abs=0`), **`pad1 vs pad33` bit-equal**, **`T64 == T128 == T256` bit-equal (`max_abs=0`) on all 4 × 248,320 FP32 logits**, and **`4/4` top1 matches vs R2** (`cos = 0.9944–0.9964`).
- **40L T256 Real-Board `.prof` Top Ops (`1,573.50 ms` across 4 chunks / 3,256 tasks)**:
  - `x90expertupquant` (`160` calls): `538.22 ms` (`34.21%`, down **`-125.0 ms`** from `663.26 ms`, `Up/Down = 2.20×`)
  - `x90qlinearfp32token` (`440` calls): `246.92 ms` (`15.69%`, down `-16.3 ms`)
  - `x90routedgmmfp32` (`160` calls): `244.69 ms` (`15.55%`, down `-6.5 ms`)
  - `x90floatgategdr` (`120` calls): `161.66 ms` (`10.27%`, down `-18.5 ms`)
  - `x90prefillgdnqkv` (`120` calls): `59.68 ms` (`3.79%`, down `-7.2 ms`)
  - `x90expertsumgatedresidualrmsquant` (`156` calls): `43.95 ms` (`2.79%`, replaces `ExpertSumGatedResidual` + next-layer `RmsNormQuant` on layers `0..38`)
  - `x90gdngatequant` (`120` calls): `40.61 ms` (`2.58%`, down `-20.5 ms`) | `x90windowsoftmax` (`80`): `31.95 ms` | `x90moeinputprojections` (`160`): `28.28 ms` (`-14.9%`) | `x90mainrouter` (`160`): `5.32 ms` (down **`-95.4 ms`** from `100.75 ms`!)

### Full 40-Layer Multi-Width Real-Board Verification (`cand40-t64-v3`, `cand40-t128`, `cand40-t256`, Power Mode `600`, Profiling OFF)
- **Headline 1,024-Token Prefill Scaling (Same Unified 23-Op Source & Identical `17.34 GiB` Weight Sidecar)**:
  - **R2 Stock T64**: `12,195.4 ms` (`12.20 s`)
  - **Optimized T64 (`cand40-t64-v3`, 16 chunks)**: median **`3,052.3 ms`** (`2,871.11 ms` device; MoE `60.8%` at physical LPDDR ceiling)
  - **Chunked T128 (`cand40-t128`, 8 chunks)**: median **`2,376.2 ms`** (`2,254.39 ms` device; `1.28×` faster than T64, `5.13×` vs R2; `min_MemAvailable = 6.61 GiB`)
  - **Chunked T256 (`cand40-t256`, 4 chunks)**: median **`1,946.0 ms`** (`1,885.56 ms` device; `1.57×` faster than T64, **`6.27×`** vs R2; `min_MemAvailable = 6.48 GiB`)
- **Cross-Width Bit-Exactness & Zero-Randomness Determinism (40L & 4L)**:
  - **4L Stress Gate**: `39/39` consecutive runs across T64/T128/T256 (`5×` 1024-token + `5×` `pad65 p1` + `3×` `pad65 p33` each) -> **100% bit-exact** (`eq=True, max_abs=0`) on full `logits.f32` + all 8 states, and cross-width `T64 == T128 == T256` bit-exact.
  - **40L Verification**: All 3 widths produce **200/200 identical greedy decode tokens** (`first_token = 248068`, deterministic across 3 passes, `DECODE_TOKENS_PER_SEC = 11.7–12.25 tok/s`), **3× repeat `pad65` bit-exact FP32 logits** (`eq=True, max_abs=0`), **`pad1 vs pad33` bit-equal**, **`T64 == T128 == T256` bit-equal on all 4 × 248,320 FP32 logits**, and **`4/4` top1 matches vs R2** (`cos = 0.9950–0.9962`).
- **40L T256 Real-Board `.prof` Top Ops (`1,885.56 ms` across 4 chunks / 3,412 tasks)**:
  - `x90expertupquant` (`160` calls): `663.26 ms` (`35.18%`, down `-542.6 ms` from T64's `1,205.82 ms`)
  - `x90qlinearfp32token` (`440` calls): `263.22 ms` (`13.96%`, down `-34.3 ms` from T64's `297.54 ms`)
  - `x90routedgmmfp32` (`160` calls): `251.22 ms` (`13.32%`, down `-287.7 ms` from T64's `538.88 ms`)
  - `x90floatgategdr` (`120` calls): `180.11 ms` (`9.55%`)
  - `x90mainrouter` (`160` calls): `100.75 ms` (`5.34%`, down `-18.4 ms` from T64's `119.11 ms`)
  - `x90prefillgdnqkv` (`120` calls): `66.84 ms` | `x90gdngatequant` (`120` calls): `61.06 ms` | `x90exactlmhead` (`4` calls): `14.46 ms` (down `-43.1 ms` from T64's `57.57 ms`)

### Full 40-Layer Real-Board Verification (`cand40-v2`, Power Mode `600`, Profiling OFF)
- **Baseline Comparison**:
  - R2 Stock `cann-local-lm`: `12,195.4 ms` (`12.20 s`)
  - Historical Fastest (Patched Engine): `9,254.2 ms` (`9.25 s`)
  - **`cand40-v2` (Stock `cann-local-lm`, Profiling OFF)**: **`3,231.1 / 3,188.7 / 3,098.4 ms`** (median **`3,188.7 ms`**, **`3.82×`** faster than R2 stock, **`811 ms`** below the 4.0 s target)
  - `DECODE_TOKENS_PER_SEC`: `12.13–12.44 tok/s` (`200` tokens, deterministic across all 3 passes, `first_token = 248068` matches v23 reference, coherent reasoning output)
- **65-Token Pad Invariance (`pad 1 vs 33`)**: **100% bit-equal** (`eq=True, max_abs=0, cos=1.00000000`) on all 4 steps (`step-0..3`); vs R2 reference: `cos = 0.9939–0.9960`, `4/4` exact `top1` matches (`1710, 271, 2, 220`).
- **Memory Telemetry**: `peak VmHWM = 115,308 KB` (`112.6 MiB`), `peak VmRSS = 97,472 KB` (`95.2 MiB`), `min MemAvailable = 6,246,400 KB` (`5.96 GiB`).
- **Real-Board 40-Layer Profiled Device Breakdown (`2,972.26 ms` across 16 chunks / 16,112 tasks)**:
  - `x90expertupquant` (`640` calls): `1,184.13 ms` (`39.84%`, `1850.2 us/call`)
  - `x90routedgmmfp32` (`640` calls): `525.11 ms` (`17.67%`, `820.5 us/call`)
  - `x90qlinearfp32token` (`1760` calls): `300.66 ms` (`10.12%`, `170.8 us/call`)
  - `x90floatgategdr` (`480` calls): `260.91 ms` (`8.78%`, `543.6 us/call`)
  - `x90mainrouter` (`640` calls): `137.47 ms` (`4.63%`, `214.8 us/call`)
  - `x90prefillgdnqkv` (`480` calls): `67.04 ms` (`2.26%`, `139.7 us/call`)
  - `x90exactlmhead` (`16` calls): `55.13 ms` (`1.85%`, `3445.3 us/call`)
  - `targetgdngate` (`480` calls): `39.58 ms` (`1.33%`, `82.5 us/call`)
  - `x90moeinputprojections` (`640` calls): `38.10 ms` (`1.28%`, `59.5 us/call`)
  - `x90qlinearsmallfp32token` (`1920` calls): `35.04 ms` (`1.18%`, `18.3 us/call`)
  - `x90routequantizedrows` (`640` calls): `32.15 ms` (`1.08%`, `50.2 us/call`)
  - Remaining 19 op families (`6,816` calls): `297.0 ms` (`10.00%`, incl. `x90expertsumgatedresidual 28.1 ms`, `x90rmsnormquantgate 27.5 ms`, `x90windowsoftmax 27.0 ms`, `x90rmsnormquant 23.2 ms`)
  - *(Note: 40L `x90expertupquant`/`x90routedgmmfp32` beat 4L projections because middle/late layers activate slightly fewer unique experts per 64-token chunk than layers 0–3.)*

## 2. Per-Operator Winning Recipes (Before → After in 40L)

1. **`X90FloatGateGdr` (`699.2 ms → 261.8 ms`, `-437.4 ms`, `2.67×`)**:
   - Process 2 value heads per Q/K head (`16` groups instead of `32`), loading Q/K once and running `KK` and `QK` Cube matmuls once per pair.
   - Replace 3-iteration FP16 Newton-Schulz with 4-row-blocked exact FP32 forward substitution `A = (I + L)^{-1}` using `Reg::MulAddDst` and `Reg::ExpSub`.
   - Keep `g`/`beta` and `l1_ls_raw` resident in L1; fuse FP32 state update via `Reg::MulDstAdd`.
   - Accuracy improves over baseline Newton-Schulz (`core cos=0.999999`, `state cos=1.000000` vs exact FP32 sequential CPU reference).

2. **`X90RoutedGmmFp32` (`882.8 ms → 662.4 ms`, `-220.4 ms`, `1.33×`, bit-exact)**:
   - Identified via Tier-2 CAModel waveform: baseline `lowerTile` had only `80.1%` MTE2 span utilization (losing `14.2%` to `countsU64.GetValue()` UB stalls and inter-tile `PipeBarrier<PIPE_ALL>()`).
   - Pre-scan `counts` once into packed `uint32_t list[320]` (`(expert<<16)|(row<<5)|valid`, 1,280 B stack).
   - Double-buffer `lhs[2]`, `a[2]`, `b[2]`, `c[2]`, `relay[2]` (512 KiB L1), `dot[2]`, `out[2]`, and triple-buffer `scales[3]` in UB (`111 KiB <= 128 KiB`).
   - Overlap tile `t`'s 16 weight fragments + Cube + Fixpipe with tile `t-1`'s `downRunChunk` Vector dequant + MTE3 stores.
   - Use **`HardEvent::M_MTE1(4, 5)`** (never `0, 1, 2`) and pass base `LocalTensor` references (never arrays).

3. **`X90MainRouter` (`250.0 ms → 109.6 ms`, `-140.4 ms`, `2.28×`, bit-exact)**:
   - Transpose top-k sort workspace to `keysT[10, 64]`, vectorize `ProcessTop9Batch`, use `Reg::Scatter` with **element offsets**, and stack-backed `SelectEight`.

4. **`X90MoeInputProjections` (fused `shared_gate + shared_up + router + SiluPatch + Mul + DynamicQuant`, `~-50 ms` + `-3,200` ops in 40L, bit-exact)**:
   - Stage `x[64, 2048]` into L1 ONCE (`StageA()`).
   - Pipeline all 10 `W=128` tiles interleaved as `gate[0], up[0], ..., gate[3], up[3], router[0], router[1]` using `SmallProjectionOpt` (`M_MTE1(4,5)`).
   - Keep `gateStrip[64, 128]` (`16 KiB`) and `actFull[64, 512]` (`64 KiB`) directly inside UB (using `Rows=4`, `dot[2]=32 KiB`, total UB `121.75 KiB <= 128 KiB`).
   - Fuse `SiluPatch(gate) * up` into `up[c]`'s `ReduceChunk` (zero DDR writes/reads for `gate`, `up`, `silu(gate)`, `act`!), then run exact `DynamicQuant` on `actFull` in UB reusing the now-free `32 KiB` `dotBase` for `shared_codes[64, 512]`.

5. **`X90RmsNormQuant` + `X90RmsNormQuantGate` + `X90ExpertSumGatedResidual` (`-3,200` ops & `-480 MiB` DDR in 40L, bit-exact)**:
   - `input_layernorm` (`X90RmsNormQuant`): register-fused double-buffered RMSNorm → in-place FP16 normalized → exact `DynamicQuant` (`codes, scales`) with ZERO FP16 `normalized` DDR output.
   - `post_attention_layernorm` (`X90RmsNormQuantGate`): computes `shared_gate[64] = sigmoid(half(dot(norm_h, w_gate)))` in-register during the RMSNorm pass while `norm_h` is already in register! Eliminates `X90OffsetRmsnorm`, `DynamicQuant`, `X90SharedGateDot`, `X90Sigmoid`, and `256 KiB/layer` of FP16 DDR traffic.
   - `X90ExpertSumGatedResidual`: inlines `shVec *= sgVec` (`DIST_BRC_B16` broadcast) into the single-`LocalMemBar` FP16 residual-add pass, eliminating `Mul(shared_gate * shared_out)`.

6. **`X90WindowSoftmax` (`41.1 ms → 27.1 ms`, `-14.0 ms`, `1.51×`, bit-exact)**:
   - Fused `ExponentiateWindowRows` + `NormalizeWindowRow` into a single `SoftmaxWindowRows` VF; replaced 32 per-block `ReduceSum` + `DataCopyUnAlign` + `V_S` + `denominators.GetValue()` + 4 extra VF launches with `sumVec += v`, `Reg::ExpSub`, and in-register `Reg::Div(recip, one, den)`.

7. **`X90ExpertSumResidual` (`40.0 ms → 29.5 ms`, `-10.5 ms`, `1.35×`, bit-exact)**:
   - Split the 16-column loop into a routed-sum store pass, ONE single `LocalMemBar<VEC_STORE, VEC_LOAD>()` per row (down from 16), and a full-width 128-lane FP16 `shared + residual` add pass.

8. **Multi-Tile MoE L0B Weight Reuse (`X90ExpertUpQuant` & `X90RoutedGmmFp32` on T128/T256, `-182 ms` on 4L Proj40 / `-830 ms` combined T64→T256, bit-exact)**:
   - Encode `valid ∈ [1..32]` as `(valid - 1)` in the existing 5-bit `packTile` field.
   - `runPipelinedUp` (`relayRows = 30`, `lhs 64 KiB + relay 960 KiB = 1024 KiB` exact L1): pack experts in batches up to `30` (`rem <= 30 ? rem : (rem <= 32 ? 16 : 30)`). When `curr.valid > 16`, load `m0=16` into `ca[0]` and `m1=valid-16` into `ca[1]`, load each `32 KiB` weight slice into `cb[bSlot]` ONCE for both `cc[0]` and `cc[1]`, and flush `codesDst` at `r==15` and `r==valid-1` (`-16.6%` CAModel cycles, `-105.5 ms` real silicon on 4L T256).
   - `runPipelinedDown`: pack experts in batches up to `32`; existing `512 KiB` `relay` holds all `32` rows × `2` panels × `2` groups simultaneously. Execute panel-first (Panel 0 Cube → Panel 1 Cube overlapped with Panel 0 Vector → Panel 1 Vector overlapped with next tile prefetch), cutting DDR weight reads in half for `17..32`-token experts (`-30.3%` CAModel cycles, `-76.4 ms` real silicon on 4L T256).

9. **`X90MainRouter` Zero-Scratch `TransDataTo5HD` + 9-Register `Min/Max` + `Gather` (`100.75 ms → 5.32 ms` in 40L T256, `6.12 ms` in 40L T64, bit-exact)**:
   - Replace scalar/scatter `RowKeysBatch` with 4 hardware `TransDataTo5HD<half>` calls (`64×256 → 256×64`, 0 B scratch stack), a clean non-aliasing 9-register `Reg::Max`/`Reg::Min` insertion network (`lo0/hi0/lo1/hi1`, 18/32 vector regs, zero spills), and 2-instruction `Gather` output transpose (keeping exact scalar fallback only for rows failing rounding-margin/tie checks, including `r8` boundary tie detection!).
10. **Quarter-Paced `UpPostUnit` + Cross-Pair `dotUB` Prefetch in `X90ExpertUpQuant` (`663.26 ms → 538.22 ms` in 40L T256, `1,205.8 ms → 1,085.6 ms` in 40L T64, bit-exact)**:
    - Issuing all 4 vector quarters (`~1.6 us`) synchronously inside a single weight `step` starved `MTE2` on real silicon (where `32 KiB` weight fetch takes only `~420 ns`).
    - Split post-processing into 1 quarter per weight `step` + cross-pair `dotUB[u+2]` prefetch + FP32 `roundedTmp` (`4 KiB`, total work UB `126 KiB <= 128 KiB`) + 2×-unrolled Pass 2 + explicit `if (q > 0U) PipeBarrier<PIPE_V>()` between back-to-back `__simd_vf__` quarters (`DSB == 0`). Cut `-125.0 ms` on 40L T256 and `-120.2 ms` on 40L T64.
11. **Continuous Multi-Block Pipeline in `X90MoeInputProjections` (`-14.9%` real silicon, `28.28 ms` in 40L T256, bit-exact)**:
    - Deleted `16 KiB gateStrip` (reusing `actFull` in place), overlapping `StageA + tok + FetchTile(0)` (`256 KiB` MTE2) with `router[1]` drain AND overlapping `QuantizeActFull` (`Vector + 32 KiB MTE3`) with `nextBlock`'s `tIdx==0` Cube.
12. **Cross-Layer Fusion `X90ExpertSumGatedResidualRmsQuant` (`853 → 814` tasks/chunk, `43.95 ms` across 156 calls in 40L T256, bit-exact)**:
    - Fuse layer `L`'s MoE residual combine (`X90ExpertSumGatedResidual`) with layer `L+1`'s `X90RmsNormQuant` (leaving only layer 0 `X90RmsNormQuant` and layer 39 `X90ExpertSumGatedResidual`) with fused Loop 1+2 and zero-`V_S` `ExactScaleAndFastQuantOneRowVF`.
13. **Hoisted `V_MTE1(1)` `l1_q/k` Loads in `X90FloatGateGdr` (`180.11 ms → 161.66 ms` in 40L T256, `175.20 ms` in 40L T64, bit-exact)**:
    - Hoist `DataCopy(ub_temp0/4, l1_q/k)` before `MatMul(kcumdecay, avchunk)` using the free `V_MTE1(1)` event slot to hide L1→UB latency behind Cube execution.

## 3. Proven Negative Results & Real-Silicon Pitfalls (Do NOT Repeat)

11. **`512 KiB` Single-Shot `GM→L1` `DataCopy` Fails Silently on Real KirinX90 Silicon (CAModel False Positive!)**:
    - An experimental `X90RouteQuantizedRows` variant using a single `512 KiB` (`16,384` blocks = `0x4000`) `DataCopy(A1, GM)` passed CAModel 100% bit-equal on T64/T128/T256, yet silently corrupted real-silicon Layer 0 MoE (`state-2 cos=0.70`, `pad1 != pad33`). Keep `GM→L1` `DataCopy` chunks well below `512 KiB` (e.g. `<= 256 KiB`).
12. **Missing `PipeBarrier<PIPE_V>()` Between Back-to-Back `__simd_vf__` Calls**:
    - `WaitFlag<MTE1_V>` only synchronizes `MTE1`, NOT a prior VF's `RVECST` UB store. Always place `PipeBarrier<PIPE_V>()` between consecutive `__simd_vf__` calls that share or alias UB regions.
13. **CAModel vs Real-Silicon DRAM Bandwidth Ratio (~3.3×)**:
    - CAModel models ~`3.3×` faster DRAM relative to AI Core clock than real KirinX90 silicon (`~80 GB/s`). Changes that trade extra DDR reads for fewer Cube/Vector cycles (e.g. `MBlk 64→32` in `X90QLinearFp32Token`, or deferring ~1% slow-row reloads in `X90AddRmsNormQuantGate`) can look neutral/better in CAModel while regressing on real silicon. Always validate bandwidth-sensitive changes on 4L real silicon.
14. **Router `r8` Tie Boundary Fallback**:
    - In `X90MainRouter`, when the 8th-largest logit ties with the 9th (`r8`), fast FP16 register sorting can differ from exact tie-breaking; keep exact scalar fallback whenever a row fails the tie/margin guard including `r8`.

6. **Broken `VST ..., A_reg, #5` Codegen in `VLOOPV2` (`DIST_FIRST_ELEMENT_B32` + Indexed Pointer)**:
   - Avoid indexed `DIST_FIRST_ELEMENT_B32` stores inside vector loops where `ccec` emits `VST` with address-register stride `#5`; use contiguous transposed writes + `Gather` instead (verified via `llvm-objdump -d`).
7. **Missing `V→MTE2` and `MTE3→MTE2` Barriers Across Multi-Chunk GDR Phases (Real-Silicon Non-Determinism!)**:
   - In `X90FloatGateGdr::ProcessFastMultiChunk`, missing a barrier at the end of Phase 0 `for (c = 0; c < fullChunks; ++c)` allowed `c=1` `MTE2` to overwrite `ub_temp0`/`ub_temp_half_2` while `c=0` `PIPE_V` was reading them (only triggers for `fullChunks >= 2`, i.e., T128/T256).
   - Missing `PipeBarrier<PIPE_ALL>()` at the end of `ProcessFastMultiChunk` allowed `ProcessSequentialFP32Range`'s leading `DataCopy(ub_temp4, gFloatGlobal[...])` (`PIPE_MTE2`) to stomp on `ub_temp_half_4` while `head = 31`'s async `lsGlobal` `PIPE_MTE3` store was still draining (`max_abs = 56320` on `head 31`, intermittent on `pad65`!). Always drain `MTE3` with `PipeBarrier<PIPE_ALL>()` before switching execution phases.
8. **Shrinking Cube Tile Width (`W=128→64` or `MBlk=64→32`) in Compute-Bound `X90QLinearFp32Token` (REGRESSION)**:
   - On `K=4096, N=2048` and `K=2048, N=8192/4096` for T128/T256, `MBlk=64, W=128` (`K=2048`) and `MBlk=64, W=64` (`K=4096`) are already compute/vector-bound. Halving `W` or `MBlk` to fit more rows into L1 regressed T256 `X90QLinearFp32Token` by `+25–37 ms` (restoring `MBlk=64, W=128` looped across `NumMB=2` recovered `-37.1 ms` immediately).
9. **Running Concurrent `atc` Jobs on 11 GiB RAM WSL VM**:
   - Two concurrent `atc` jobs (`TE_PARALLEL_COMPILER=8`) caused 17 GiB swap thrashing. Always run ATC jobs strictly sequentially (`TE_PARALLEL_COMPILER=4` for 4L, `2` for 40L).
10. **Stock `measure_backend_default` Ignores `X90_PROFILE_DIR`**:
    - Always capture 4L/40L `.prof` traces via `bench_4layer` (which invokes `HMS_HiAIOptions_SetOmOptions(HIAI_OM_TYPE_PROFILING, ...)` when `X90_PROFILE_DIR` is set).

1. **`adjacent-pairs.patch` on `X90ExpertUpQuant` (ABANDONED)**:
   - Trying to pack 2 adjacent weight slices into all 64 KiB of L0B to reduce Cube calls breaks L0B ping-pong. Tier-2 CAModel waveform proved `X90ExpertUpQuant` is already `94.4% -> 98.6%` MTE2-bound (Cube only `9.4%`), so breaking L0B double buffering hurts throughput.
2. **Tuning `X90QLinearFp32Token` compute/Cube (ABANDONED)**:
   - Tier-2 CAModel waveform proved `99.9%` active-span MTE2 utilization — already at the physical DDR ceiling.
3. **Using `HardEvent::M_MTE1(0, 1, 2)` with `TPipe` (DEADLOCK ON REAL SILICON)**:
   - Passes CAModel (multi-bit flag counters) but hangs on real KirinX90 silicon (`AICORE_TIMEOUT`, `errCode=0x56060020`, `AIC_ERROR=0`) inside `~TPipe()` (`kernel_tpipe_impl.h:101-132, 588-609`). Always use `M_MTE1(4, 5)`.
4. **Misattributing `RunSync` IPC overhead to inter-task dispatch**:
   - Real-board `.prof` timestamp gaps between consecutive tasks are only **`~0.14 us/task`** (`0.33 ms` across 2,352 tasks in 4L -> `~2.4 ms` in 40L). The `~45–55 ms` difference between `bench_4layer` wall-clock and device op sum is constant 16-chunk `RunSync` IPC + host buffer copy overhead (`1×`, NOT `10×`).
5. **Compiling >5 GiB `--external_weight=2` 40-Layer Models with Stock CANN 9.3.0 `libge_common_base.so` (FAILS BOARD LOAD)**:
   - Stock CANN 9.3.0 `RemapVarAddrArgsToWeightAddr` only remaps `FileConstant` args inside `0xc0_0000_0000 .. 0xc0_0000_0000 + 5 GiB`, leaving all refs above `0xc1_4000_0000` un-remapped (`ccGetUpdateBaseAddrTbe failed for opid:0, offset:16` at board load).
   - Always compile 40L models via `atc.bin` with the source-patched `libge_common_base.so` (`ge-9.3-mobile-fileconstant.patch` in `base/common/helper/mobile_model_helper.cc`, verified via `/proc/<pid>/maps`) and audit `raw_var_args == 0` before pushing to the board.
