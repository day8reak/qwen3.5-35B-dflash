---
name: ascend-mobile-operator-optimization
description: >-
  General-purpose Ascend C & PyTorch/TorchAir operator and graph optimization
  playbook for LLMs (dense, MoE, GQA/MLA, GDN/SSM, Qwen3.5, Qwen4) on Ascend
  mobile/edge NPUs (KirinX90/dav-l300, CHS/Kirin 9030, and future Ascend SoCs).
  Use when profiling whole-model bottlenecks, choosing prefill chunk widths,
  fusing operators, pipelining Cube/Vector/MTE engines, tuning MicroAPI VFs,
  calibrating CAModel waveforms against real silicon, or avoiding hardware
  synchronization and compiler codegen traps.
---

# Ascend Mobile NPU Operator & Graph Optimization Playbook

A reusable, chip-agnostic and model-agnostic optimization methodology distilled from cutting 40-layer W4A8 MoE+GDN+GQA Prefill by `7.4×` (`12.20 s → 1.63–1.65 s`) on Ascend mobile silicon.

## 1. Step 0 — Roofline & Chunk-Width Analysis (Before Touching Code)

Never optimize blindly. Start every optimization campaign with a **whole-model real-board `.prof` breakdown** and a **roofline calculation**:

1. **Rank by Full-Model Cost**: sort operators by `full_model_ms` and `call_count`. Focus on the top 80% of runtime.
2. **Compute Theoretical Bandwidth Floor per Op**:
   - `DDR_floor_ms = (read_bytes + write_bytes) / measured_chip_GBps`
   - Compare actual `.prof` time against `DDR_floor_ms`:
     - **`actual ≈ 1.0–1.15× DDR_floor`**: bandwidth-bound! Only **weight reuse** (larger chunk width `T`, multi-tile L0B reuse, operator fusion to cut DDR roundtrips, or compact scale dtypes) can move the needle — **do NOT waste time tuning Cube/Vector math**.
     - **`actual >> 1.25× DDR_floor`**: pipeline/Vector/Cube/Scalar-bound! Big wins exist in fusion, double buffering, VF efficiency, and eliminating `MTE2` starvation bubbles.
3. **Choose Optimal Prefill Chunk Width (`T64 / T128 / T256 / T512`)**:
   - Increasing `T` amortizes **per-chunk weight reads** (especially MoE expert weights & `LMHead` weights) and cuts `RunSync` host overhead (`16 → 8 → 4` chunks for `1024` tokens).
   - **Diminishing-returns knee**: once `T` makes most experts hit `16..32` rows (e.g., `T=256` on 256-expert top-8 MoE -> avg `8` rows/expert, up to `~31` rows/tile), doubling further to `T=512` gives shrinking weight amortization while blowing up activation/KV memory, `O(T^2)` attention/GDR buffers, and padding waste on short prompts. Validate multi-width `T64/T128/T256` sharing **one identical weight sidecar**.

## 2. Mandatory Two-Tier Optimization Workflow

### Tier 1 — High-Leverage Experience Optimizations (Apply First!)
1. **Graph & Layout Cleanup (PyTorch / TorchAir level)**:
   - Eliminate all layout `Transpose` / `Contiguous` / `Gather` axis mismatches at the model level (e.g., `axis=0` embedding/RoPE gather instead of transposed gather; make custom kernels consume/emit natural layouts directly).
   - Remove dead zeroing of invalid padding tails that downstream attention/recurrent kernels never read.
   - Compact weight/scale dtypes where bit-exact (e.g., FP32/FP16 scales vs 64-bit scales).
2. **High-Leverage Operator Fusion** (cut DDR roundtrips + host task launches):
   - **Cross-layer boundary fusion**: fuse `ResidualAdd + NextLayerRMSNorm + DynamicQuant` (`X90ExpertSumGatedResidualRmsQuant`), deleting intermediate `[T, H]` FP16 DDR writes/reads AND removing `N_layers - 1` kernel dispatches.
   - **Post-attention fusion**: fuse `ResidualAdd + RMSNorm + DynamicQuant + GateDot + Sigmoid` in one register pass (`X90AddRmsNormQuantGate`), computing scalar gate dots while `norm_h` is already in registers.
   - **Shared-input multi-projection fusion**: fuse projections sharing one quantized activation (e.g., `shared_gate + shared_up + router` in `X90MoeInputProjections`), staging `x` to L1 ONCE, fusing `Silu(gate) * up` in-UB with zero DDR roundtrip, and pipelining `DynamicQuant` across multi-64-row blocks.
   - **Attention/SSM micro-fusions**: fuse `Gate + Norm + Quant`, `Softmax` exp+sum+normalize into a single VF, and share Q/K loads & `KK`/`QK` Cube matmuls across grouped value heads.
3. **Multi-Pipe Ping-Pong Pipelining (`MTE2 / MTE1 / CUBE / FIX / V / MTE3`)**:
   - Eliminate `PipeBarrier<PIPE_ALL>()` inside loops via fine-grained `HardEvent` double/triple buffering.
   - Overlap tile `t`'s `MTE2 + Cube + Fixpipe` with tile `t-1`'s `L1→UB + Vector + MTE3` via an L1 `relay` ping-pong buffer.
   - **Smooth fine-grained pacing (CRITICAL for MTE2-bound Cube+Vec kernels!)**: never block the Scalar core inside a multi-VF synchronous post-processing call while only one small weight tile (`32 KiB`) is in flight on `MTE2`! Slice post-processing into small units (e.g., **1 quarter VF per weight step** in `UpPostUnit`) so Scalar keeps `MTE2` continuously fed with zero starvation bubbles, and prefetch `dotUB` across row-pair boundaries.
4. **Register-Fused MicroAPI (`__simd_vf__` + `Reg::`) & Scalar Stall Elimination**:
   - Promote FP16→FP32 inside registers (`DIST_UNPACK_B16` → `Reg::MulAddDst` → `DIST_PACK_B32`) to eliminate FP32 UB roundtrips.
   - Replace per-element `LocalTensor::GetValue()`/`SetValue()` in inner loops with `Reg::` reductions, `TransDataTo5HD`+`Min/Max`+`Gather`, or 4-way unrolled 64-bit (`uint64_t`) UB scans.
   - Eliminate per-tile `V→S` pipeline drains (`SetFlag<V_S>; WaitFlag<V_S>`) inside dynamic-quant loops by running the fast branchless path unconditionally in-loop and fixing up rare (`<0.8%`) exact-tie rows once per block/op (when `V_S` dominates; verify via CAModel first!).
   - Keep `__simd_vf__` parameters `<= 10` (derive paired offsets inside VF) to guarantee `DSB == 0` and zero UB parameter spill.

### Tier 2 — Single-Operator CAModel Waveform Profiling (After Tier 1 Plateaus)
Only drop to instruction-level CAModel waveforms (via `kirinx90-msprof-simulator-waveform` or target SoC simulator) AFTER Tier-1 levers are applied:
1. Build a standalone single-op harness comparing `ref` vs `opt` outputs (**assert `cmp -s` 100% bit-equal** across all supported chunk widths `T64/T128/T256`!).
2. Inspect `PIPE` active cycles, span utilization, `Top CCU Stalls`, `DSB` count, and `Top Idle Bubbles`.
3. **CRITICAL — Real-Silicon vs CAModel Calibration Rule**:
   - **CAModel DRAM (`MTE2`) is often ~2.5–3.5× SLOWER relative to Cube/Vector than real silicon** (measured `~3.3×` on KirinX90)!
   - Therefore:
     - Never shrink Cube tile `MBlk` or `W` (e.g., `MBlk 64 → 32`) just because CAModel rewards halving `MTE2` weight reads: on real silicon, doubling `LoadData + mad + Fixpipe` launches can cause a **real-silicon regression** even when CAModel predicts `-20%`!
     - Conversely, shaving Vector/Scalar overhead or eliminating synchronous Scalar-blocks-MTE2 bubbles on a "95% MTE2-bound" CAModel kernel CAN yield huge real-silicon gains (`-28 to -55 ms` on 40L!) because real silicon hits Vector/Scalar ceilings much sooner than CAModel!
   - Always validate every candidate on real silicon (4L fast gate) before promoting.

## 3. Hard Real-Silicon Hardware Safety Rules (Mandatory Audit Before Testing)

Verify EVERY modified kernel against this checklist — violations often pass CAModel yet hang or corrupt data on real silicon:

1. **1-Bit Hardware Event Latches**: real silicon uses 1-bit event flags (NOT counters like CAModel). Every `HardEvent` ID MUST have max in-flight depth `<= 1` (strict 1-to-1 `SetFlag` ↔ `WaitFlag` alternation).
2. **Reserved Event IDs**: NEVER use `HardEvent::M_MTE1(0, 1, 2)` (reserved by `TPipe::Init()`/`~TPipe()`) or ANY `HardEvent` ID `7` (reserved by `--cce-auto-sync`). Use `M_MTE1(4, 5)`.
3. **Back-to-Back `__simd_vf__` Ordering**: if VF #2 reads UB written by VF #1, insert explicit `PipeBarrier<PIPE_V>()` between them (`WaitFlag<MTE1_V>` only orders `MTE1`, NOT prior `RVECST`!).
4. **Phase-Switch Drain**: always call `PipeBarrier<PIPE_ALL>()` before switching kernel execution phases that reuse UB via `MTE2` after async `MTE3` stores.
5. **Auto-Sync Aliasing Isolation**: put scalar-read metadata (`sflags`, `counts`, `scalesPad`) in a separate `TBuf` from `MTE2`/`MTE3` data buffers so `--cce-auto-sync` never inserts false `WAIT_FLAGI.MTE3.S #7` stalls.
6. **DMA Alignment, Block Limits & Headroom**:
   - `DataCopy` requires 32B-aligned offsets and lengths (use `DataCopyPad` for unaligned tails).
   - Keep single `DataCopy` transfers `<= 128 KiB` (`<= 4095` 32B blocks) — giant single-shot `512 KiB` (`16384`-block) `GM→L1` `DataCopy` can silently fail/wrap on real silicon while passing CAModel!
   - Keep total UB `InitBuffer` `<= 126 KiB` (on 128 KiB UB) and scalar stack `< 12 KiB` (on 16 KiB stack; beware D-cache thrashing on large stack arrays!).

See [references/optimization-patterns-and-pitfalls.md](./references/optimization-patterns-and-pitfalls.md) for full reusable operator recipes and the catalog of proven negative results.
