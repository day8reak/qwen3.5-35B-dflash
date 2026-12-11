---
name: ascend-mobile-llm-deploy
description: >-
  General-purpose end-to-end deployment, verification, and release playbook for
  large language models (e.g., Qwen3.5, Qwen4, dense/MoE/hybrid-attention LLMs)
  on Ascend mobile/edge NPUs (KirinX90/dav-l300, CHS/Kirin 9030, and future
  Ascend mobile SoCs). Use when setting up CANN/DDK/OHOS environments, porting
  or compiling PyTorch -> TorchAir AIR -> ATC/OMG OMC models, patching GE/compiler
  limits, auditing external weights, running multi-pass board accuracy/determinism
  gates, or assembling clean production source and deployment delivery packages.
---

# Ascend Mobile NPU LLM End-to-End Deployment Playbook

A chip-agnostic, model-agnostic workflow for taking an LLM from quantized PyTorch weights to a verified, production-packaged OMC deployment on Ascend mobile/edge NPUs (KirinX90, CHS / Kirin 9030, and future SoCs).

## 1. Phase 0 — Environment Setup & New-SoC Reconnaissance

Before modifying any model or operator on a new device (e.g., porting from KirinX90 to CHS / Kirin 9030, or onboarding Qwen4):

1. **Separate Source, Build Artifacts, Runs, and Caches**:
   - Keep all artifact directories (`BUILD_ROOT`, `RUNS_ROOT`, `PROF_ROOT`, `HF_CHECKPOINT`, `W4_CHECKPOINT`) configurable via environment variables or CLI flags, organized by run ID. Never hardcode machine-local paths or drive letters into repo files.
   - Before starting a full-model export/compile, verify the target output volume is writable and has sufficient free space (`>= 40–60 GiB` for a ~18 GiB external-weight LLM).
   - Keep host `TMPDIR`, `ASCEND_CACHE_PATH`, and vendor build dirs on fast native Linux filesystem (`ext4`/`xfs`) rather than slow FUSE/network/NTFS mounts.
   - **Never run concurrent `atc` / `omg` jobs on memory-constrained hosts/VMs** (`<= 16 GiB` RAM): run strictly sequentially with `MULTI_THREAD_COMPILE=0` and `TE_PARALLEL_COMPILER=2..4`.
2. **Verify Toolchain & Device Connectivity**:
   - Activate host CANN/DDK environment, TorchAir/PyTorch venv, OHOS Native SDK (for cross-compiling C++ board runners), and `hdc` device connection.
   - Read and lock board power/performance mode (e.g., `mode 600` on KirinX90; record actual PC/phone power mode and thermal state on CHS) BEFORE and AFTER every benchmark.
3. **Probe Target SoC Hardware Capabilities First** (mandatory when moving to a new chip like CHS / Kirin 9030):
   - Measure actual on-chip SRAM sizes (`L1`, `UB`, `L0A`, `L0B`, `L0C`, scalar stack) and practical user-usable `UB` headroom (typically reserve `>= 2 KiB` below physical `UB` capacity).
   - Benchmark raw contiguous vs strided DRAM bandwidth (`GM→L1`, `GM→UB`, `UB→GM`), Cube throughput (`FP16`, `INT8`, `W4A8`), and Vector throughput to determine the chip's real **compute-to-bandwidth knee** and **W4/INT8 hardware packing & scale-grouping contract** (e.g., `K128` vs `K256`).
   - Confirm whether the chip's runtime loader supports **weight sharing** across multi-width graphs (`Prefill T64/T128/T256`, `Decode T1`, `Verify`) and measure actual system `MemAvailable` drop vs process `VmHWM`/`VmRSS`.

See [references/environment-and-compiler-patches.md](./references/environment-and-compiler-patches.md) for exact environment recipes, GE compiler patches (including the CANN 9.3.0 >5 GiB `FileConstant` relocation fix), and real-board crash forensics.

## 2. Phase 1 — Single-Source PyTorch → AIR → OMC Pipeline

Keep **all model semantics, quantization math, caching, and fusions strictly inside PyTorch / custom ops / TorchAir converters**:

1. **Custom Operator Contract**:
   - Define PyTorch op schema (`torch.library`) → register `Meta` implementation (exact output shapes/dtypes) → register TorchAir converter → implement Ascend C `op_host` (tiling + InferShape) & `op_kernel` → invoke explicitly in `model.forward()`.
   - Eager, `torch.export`, and deployed OMC paths must share identical **valid-length, cache-update, padding, and shared-quantization** semantics.
2. **Forbidden Anti-Patterns & Compiler-Bug Escalation**:
   - **NEVER** rewrite exported AIR files with post-export scripts or patch OMC task arguments to fix model semantics or compiler bugs (applies equally to Target Prefill/Decode/Verify AND multi-layer Draft models).
   - When hitting a PyTorch→OMC conversion or compiler defect, first produce a **minimal reproducer** and record the **affected CANN/GE version**, prioritize fixing it in the **converter or GE source**, verify live library binding (`/proc/<pid>/maps`), and add a **regression test**.
3. **Production Build Chain (Target & Draft)**:
   - Fresh `build_vendor.sh` from clean committed source (active ops only) → `torch.export` + TorchAir (`mapped_weights=True`, saving AIR and generating OMC in the same compile invocation for Draft/Target) → `atc.bin --external_weight=2` (with any required source-patched GE `.so`) → **Mandatory Post-ATC Audit**:
     - `missing_count == 0` and `len(kernel_mismatches) == 0`
     - `ok_fc_refs == total_fc_refs` and `raw_var_args == 0` (confirms every `FileConstant` kernel arg was remapped to external weight offsets, zero leaked `0xc0_0000_0000+` variable addresses).
4. **Engine Boundary (`cann-local-lm`)**:
   - Adapt to the stock public `cann-local-lm` API in the model package first; explicitly record in every board report whether tests ran a **bare executor** (e.g., `bench_4layer`) or the **full request pipeline**.
   - Tensor contracts, quantization configs, and deployment limits belong to the model package. If an engine patch is unavoidable, keep it at upstream-mergeable granularity with stock reproducer, rationale, and regression results; use **behavior-descriptive names** for generic interfaces, tag model-specific code with applicable **model & format**, and document **valid-length and state-ownership** conventions in comments.

## 3. Phase 2 — Layered Verification Gate (Truncated 4L → Full Model)

Never iterate directly on a 1–2 hour full-model compile. Always use a **two-stage validation ladder**:

### Stage A — Fast Truncated-Model Gate (e.g., 4-Layer Slice, ~5–15 min/cycle)
Export the first `N` layers (covering at least 1 complete repeating block — e.g., 3 linear-attn + 1 full-attn = 4 layers for hybrid models, or 2–4 layers for dense/MoE models) using real production weights, routing, shared experts, and actual chunk/verify widths (`T64/T128/T256` or Verify width):
1. **OMC Audit**: `missing=0, mismatches=0`.
2. **Multi-Pass Bit-Exact Determinism (HARD BLOCKER — Zero Randomness Tolerated)**:
   - Run **3–5× consecutively** on real silicon for BOTH a full-chunk prompt (e.g., `1024` tokens) AND a partial/tail prompt (e.g., `65` tokens with `pad=1` and `pad=33`).
   - Assert **100% bit-exact equality** (`np.array_equal == True, max_abs == 0`) across all repeats on full raw `logits.f32` AND **every state tensor** (conv states, recurrent states, KV caches). Common root causes of intermittent jitter are missing `V→MTE2`, `MTE3→MTE2`, `FIX→MTE1` barriers or uninitialized buffer reads — **any single intermittent deviation is a hard blocker** and must be root-caused and eliminated before promotion.
   - Assert **`pad=1` vs `pad=33` bit-exact invariance** on `logits.f32`, recurrent/conv states, and all valid KV positions `[0..valid-1]`.
   - When shipping multiple chunk widths (`T64/T128/T256`), assert **cross-width bit-exactness** (`T64 == T128 == T256`) on `1024`-token outputs/states and valid `pad65` outputs/states.
3. **Speculative Decoding / Verify Additional `N`-Layer Gate** (when deploying DFlash / MTP / tree-verify):
   - Export the `N`-layer Verify graph from the same PyTorch implementation with production weights, routing, shared experts, and actual verify width.
   - Compare on board against step-by-step `T1` Decode from identical inputs and initial states: verify **token predictions, accepted prefix length, all committed states, and `N`-layer Draft tap features**. Record the `N`-layer OMC, reference, and accuracy report before building the full-layer Verify OMC (full-layer still requires independent acceptance), and re-verify the affected `N`-layer gate on every op, weight-layout, or prefix-commit change.
4. **Separate Timing & Profiling**:
   - Measure unprofiled wall-clock (`env -u X90_PROFILE_DIR`) first; capture `.prof` in a **separate** run to rank per-op full-model-projected cost.

### Stage B — Full-Model Production Acceptance Gate
1. Fresh vendor build from committed source → full-layer export → ATC compile with verified GE library → OMC + `FileConstant` relocation audit (`fc_ok == total, raw_var == 0`).
2. **Unprofiled Real-Board Run** (`mode` verified before & after, profiling OFF, `>= 3` passes):
   - Record `PREFILL_READY_TO_FIRST_TOKEN_MS`, `PREFILL_LOAD_MS`, `GRAPH_SWITCH_MS`, `DECODE_TOKENS_PER_SEC`, and `200`-token greedy decode sequence.
   - Assert **`passes_deterministic == True`** (identical 200-token output across all passes) and coherent decoded text.
   - Sample concurrent memory telemetry (`VmHWM`, `VmRSS`, `min MemAvailable`).
3. **Full-Model Multi-Pass `pad65` Determinism & Accuracy vs Reference**:
   - Repeat `pad=1` (`>= 3×`) and `pad=33`: assert **100% bit-exact FP32 logits** across all decode steps (`rep1`, `rep2`, and `pad1 vs pad33`).
   - Compare against frozen stock/CPU reference (`top1` exact match across decode steps, cosine similarity, `top5` overlap).
   - For multi-width deliveries, verify identical 200-token decode IDs and `pad65` FP32 logits across `T64`, `T128`, `T256`.
4. **Separate Profiled `.prof` Breakdown**: capture device task durations and verify zero regressions across all supported widths.
5. **Board Cleanup**: remove temporary test OMCs/weights from `/data/local/tmp/<work>` without touching other projects' directories.

## 4. Phase 3 — Clean Packaging, Delivery & GitHub Hygiene

Strictly separate the **Production Source Package** (reproducible source) from the **Deployment Delivery Bundle** (compiled OMCs + external weights), and delete superseded/dead code synchronously as you work.

- Before archiving or pushing to GitHub, run the full self-check in [references/delivery-and-packaging-checklist.md](./references/delivery-and-packaging-checklist.md), including **unzipping the source archive to a clean directory and smoke-testing `build_vendor.sh`** to prove zero missing files or hidden dependencies.
- For operator-level performance engineering, activate the companion skill `ascend-mobile-operator-optimization` (and `kirinx90-msprof-simulator-waveform` for Tier-2 single-op waveforms).
