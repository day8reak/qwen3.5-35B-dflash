---
name: kirinx90-t64-operator-optimization
description: Proven KirinX90 (dav-l300) Ascend C operator and PyTorch/TorchAir graph optimization playbook for Qwen3.5-35B-A3B T64 Prefill and DFlash Verify workloads. Covers the mandatory two-tier workflow (Tier-1 experience optimizations first, Tier-2 CAModel waveform profiling second), double buffering, pipeline scheduling, operator fusion, MicroAPI idioms, and real-silicon pitfalls.
---

# KirinX90 (`dav-l300`) T64 Prefill & Verify Operator Optimization Playbook

## 1. Mandatory Two-Tier Optimization Workflow

Follow this strict sequence to maximize speedup per engineering hour:

### Tier 1: Apply Proven Experience Optimizations First (Fastest, Highest Leverage)
Always inspect the whole-model real-board `.prof` breakdown first, rank ops by **40-layer projected device time** + **call count**, and apply these proven Tier-1 levers BEFORE launching CAModel simulation:

1. **Eliminate useless graph work & transposes at the PyTorch/model level**:
   - Remove redundant layout transposes (`(B,S,H,D) <-> (B,H,S,D)`) by making custom kernels consume/emit the natural layout directly.
   - Eliminate dead padding zeroing (e.g., `[live, 2048)` KV mask tails that downstream window attention never reads).
   - Compact weight/scale storage where feasible (e.g., FP32 `w2_scale` instead of 64-bit `int64` scales to halve DDR scale traffic).
2. **Eliminate `PipeBarrier<PIPE_ALL>()` via fine-grained `HardEvent` ping-pong double buffering**:
   - Overlap `MTE2` (GM→L1/UB), `MTE1` (L1→L0/UB), `M` (Cube `mad`), `FIX` (L0C→L1), `V` (Vector), and `MTE3` (UB→GM).
   - For Cube+Vector kernels (`X90QLinearFp32Token`, `X90QLinearSmallFp32Token`, `X90RoutedGmmFp32`, `X90ExpertUpQuant`), overlap tile `t`'s MTE2+Cube+Fixpipe with tile `t-1`'s L1→UB+Vector+MTE3 post-processing (`relay` double buffer in L1).
   - **CRITICAL SILICON RULE**: Never use `HardEvent::M_MTE1` IDs **`0, 1, 2`** (reserved by `TPipe::Init()` / `~TPipe()` on KirinX90 silicon) or any `HardEvent` ID **`7`** (reserved by `--cce-auto-sync`). Always use **`HardEvent::M_MTE1(4, 5)`**!
3. **Register-fused MicroAPI (`__VEC_SCOPE__` + `Reg::`) & scalar stall removal**:
   - Eliminate intermediate FP32 UB tile buffers by promoting FP16→FP32 in vector registers (`DIST_UNPACK_B16` → compute → `DIST_PACK_B32`).
   - Replace `LocalTensor::GetValue()` / `SetValue()` inside inner loops (causes `V_S` + scalar UB stalls) with vectorized `Reg::` reductions, `Reg::Scatter`, or packed 64-bit scans (`countsU64.GetValue(pair)`).
   - Collapse repeated `__VEC_SCOPE__` launches and `LocalMemBar<VEC_STORE, VEC_LOAD>()` barriers out of inner loops (e.g., one `LocalMemBar` per row instead of 16; fused `SoftmaxWindowRows` instead of 5 launches + `V_S` per tile).
   - Remove `LocalTensor` arrays (`LocalTensor<T> buf[2]`) — slice from base `LocalTensor<T>&` references instead so `ccec` knows `TPosition::VECCALC` statically and does not emit runtime `TPosition` dispatch branches.
   - Keep stack allocations well below the 16 KiB limit (e.g., pack tile structs `{expert, row, valid}` into `uint32_t`).
4. **High-leverage operator fusions (PyTorch schema + Meta + TorchAir converter + Ascend C)**:
   - Fuse **RMSNorm + DynamicQuant** (`X90RmsNormQuant`) and **RMSNorm + DynamicQuant + SharedGateDot + Sigmoid** (`X90RmsNormQuantGate`) to eliminate intermediate FP16 `[64, 2048]` DDR write/read roundtrips (`256 KiB/layer`).
   - Fuse **multi-projection shared-input W4A8 matmuls + activation + quant** (`X90MoeInputProjections`: shares ONE `StageA()` across `shared_gate + shared_up + router`, interleaves `gate[c]/up[c]` tiles in UB to compute `Silu(gate)*up` in-UB with zero DDR traffic, and runs exact `DynamicQuant` directly in UB).
   - Inline scalar gating (`shared_gate * shared`) into the residual combiner (`X90ExpertSumGatedResidual`), and fuse cross-layer `ExpertSumGatedResidual` + next-layer `RmsNormQuant` (`X90ExpertSumGatedResidualRmsQuant`, cutting 40L tasks from `853 → 814`).
   - Pace multi-quarter vector post-processing (`UpPostUnit` in `X90ExpertUpQuant`: 1 quarter per weight step + `PipeBarrier<PIPE_V>()` between consecutive VFs) so synchronous Scalar/Vector never starves real-silicon `MTE2`.
   - Keep `GM→L1` `DataCopy` transfers well below `512 KiB` (`<= 256 KiB` — `512 KiB` single-shot `DataCopy` passes CAModel yet silently corrupts real KirinX90 silicon!).
   - Share common Q/K loads & Cube matmuls across grouped value heads (e.g., `X90FloatGateGdr` shares Q/K + `KK`/`QK` Cube matmuls across each 2 value heads; 4-row-blocked FP32 forward substitution `(I+L)^{-1}` via `Reg::MulAddDst`/`Reg::ExpSub`; hoist `l1_q/k` loads via free `V_MTE1(1)`).

### Tier 2: Single-Operator CAModel Waveform Profiling (Only After Tier 1 Plateaus)
Once Tier-1 optimizations are applied on a top hotspot, isolate that **single operator** with the companion skill `kirinx90-msprof-simulator-waveform` to inspect exact per-pipe utilization and bubbles:
- If **`MTE2` active-span utilization >= 95%**, the op is at the KirinX90 DDR bandwidth ceiling (~80 GB/s) — **stop tuning compute/Cube tiles** (trading L0B ping-pong for wider Cube tiles hurts MTE2-bound kernels, as proven when rejecting `adjacent-pairs.patch` on `X90ExpertUpQuant`).
- If **`MTE2` active-span utilization < 85%** on a memory-bound op, inspect `Top Bubbles` and `Top CCU Stalls` to eliminate remaining synchronization gaps (this is how `X90RoutedGmmFp32` jumped from `80.1%` → `94.2%` MTE2 util and saved **`-216 ms`** in 40L).

## 2. KirinX90 (`dav-l300`) Hardware & MicroAPI Quick Reference

- **Capacities (1 unified Cube+Vector AI Core)**:
  `L1 = 1024 KiB`, `UB = 128 KiB`, `L0A = 64 KiB`, `L0B = 64 KiB`, `L0C = 128 KiB`, `stack = 16 KiB`.
- **Event ID Reservation Rules**:
  - `HardEvent::M_MTE1` IDs `0, 1, 2`: **FORBIDDEN** (reserved by `TPipe::Init()` / `~TPipe()` in `tikcfw/impl/kernel_tpipe_impl.h:101-132, 588-609`). Real silicon has 1-bit event flags and hangs with `AICORE_TIMEOUT` (`errCode=0x56060020`, `AIC_ERROR=0`), while CAModel's multi-bit counters silently hide the bug! Always use `M_MTE1(4, 5)`.
  - Any `HardEvent` ID `7`: **FORBIDDEN** (reserved by `--cce-auto-sync`).
- **CANN 9.3.0 `Reg::` MicroAPI Gotchas**:
  - `Reg::MulAddDst(dst, s0, s1, mask)` → `vmula` (`dst += s0 * s1`, accumulator is `dst`).
  - `Reg::MulDstAdd(dst, s0, s1, mask)` → `vmadd` (`dst = dst * s0 + s1`).
  - `Reg::ExpSub(dst, s0, s1, mask)` → `vexpdif` (`dst = exp(s0 - s1)`).
  - `Reg::Scatter(dst, src, idx, mask)`: `idx` uses **element offsets**, NOT byte offsets!
  - `Reg::Cast<half, float, f2h>` with `RegLayout::ZERO` places 64 halfs in even lanes `0, 2, ..., 126` and `0` in odd lanes — you can directly run `Reg::Mul(half)` or `Reg::And(uint16, 0x7fff)` + `Reg::Max` on it in-register before `DIST_PACK_B32`!
  - `DataCopy` requires 32B-aligned lengths/offsets (non-32B lengths silently drop tail bytes — use `DataCopyPad` for unaligned tails!).
- **CANN 9.3.0 >5 GiB `--external_weight=2` `FileConstant` Relocation Bug**:
  - Stock CANN 9.3.0 `libge_common_base.so` (`RemapVarAddrArgsToWeightAddr` and `ConstructSecondaryAddrContext` in `base/common/helper/mobile_model_helper.cc`) gates `var_addr_to_file_offset` lookup with `IsVarMemoryAddr(arg_val)` (`0xc0_0000_0000 .. 0xc0_0000_0000 + 5 GiB`). For full 40-layer models (`~17–19 GiB` external weights), all `FileConstant` refs above `0xc1_4000_0000` are left un-remapped and fail on board load with `ccGetUpdateBaseAddrTbe failed for opid:0, offset:16`.
  - **Fix (never patch OMC post-compile)**: Build `libge_common_base.so` from GE 9.3.0 source with `ge-9.3-mobile-fileconstant.patch` (check `var_addr_to_file_offset.find(arg_val)` before `IsVarMemoryAddr`) and pass it to `atc.bin` via `LD_LIBRARY_PATH` (verifying live `/proc/<pid>/maps` binding).
  - **Mandatory Post-ATC Audit**: Before pushing a 17+ GiB model to the board, inspect `part type=2` kernel args via `inspect_compiled_constants.model_details` and assert `raw_var_args == 0` and `ok_fc_refs == total_fc_refs`!
- **Debugging Real-Silicon Hangs**:
  Pull `/data/log/bbox/history.log` and `/data/hisi_logs/<timestamp>/bbox_split_bin/NPU` to read the exact faulting `PC` and `AIC_ERROR`, extract the failing kernel ELF via `extract_omc_elf.py`, and disassemble at `(PC - base)` with `llvm-objdump -d`!

## 3. Proven Benchmark Results & Validation Checklist

See [references/proven-patterns-and-benchmarks.md](references/proven-patterns-and-benchmarks.md) for detailed before/after 4-layer and 40-layer real-board timings, per-operator pattern recipes, and lessons learned (including negative results to avoid repeating).

### Mandatory Verification Gate (4-Layer First, Then 40-Layer)
0. **Zero-Randomness / Multi-Pass Determinism Rule (HARD BLOCKER)**:
   - Missing async pipeline barriers (`V→MTE2`, `MTE3→MTE2`, `FIX→MTE1`, or uninitialized UB/GM reads) frequently cause **intermittent non-determinism** on real KirinX90 silicon that a single passing run can mask.
   - **Never trust a single run.** Every 4L and 40L candidate MUST pass repeated-run **bit-exact determinism** checks (`np.array_equal == True, max_abs == 0`) on BOTH full-chunk inputs (1024 tokens) and partial-chunk/tail inputs (65 tokens, `pad=1` and `pad=33`), comparing full raw FP32 logits and all state tensors across multiple runs (≥ 3–5 passes on 4L, ≥ 3 passes on 40L). Any single non-deterministic deviation is a **hard blocker** that must be root-caused and eliminated before promotion.
1. **4-Layer Fast Gate**: Compile OMC (`missing=0, mismatches=0`), verify unprofiled 1024-token wall-clock, **multi-pass (≥3–5×) bit-exact determinism** on 1024-token AND 65-token inputs (full `logits.f32` + all 8 states), bit/cosine accuracy vs reference, 65-token pad invariance (`pad 1 vs 33` bit-equal), and `.prof` per-op breakdown.
2. **40-Layer Production Gate**: Fresh `allops/build_vendor.sh` from source → 40L `torch.export` → `atc.bin --external_weight=2` with source-patched GE 9.3.0 `libge_common_base.so` (fixes the 5 GiB `variable_size` FileConstant relocation cap) → OMC + FileConstant relocation audit (`missing=0, mismatches=0, fc_ok=total, raw_var=0`) → real-board stock `cann-local-lm` unprofiled run (power mode `600`, profiling OFF, ≥3 passes with bit-identical 200-token greedy decode) + **repeated multi-pass `pad65` bit-exact FP32 logits determinism** + `pad1 vs pad33` bit-invariance + logits vs reference + memory telemetry + separate profiled `.prof` breakdown (via `bench_4layer` with `X90_PROFILE_DIR`).
