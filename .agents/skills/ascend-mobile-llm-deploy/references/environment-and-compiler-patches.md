# Environment Setup, Compiler Patches & Real-Board Forensics

Concrete toolchain recipes, compiler patches, and debugging procedures verified on Ascend mobile NPU deployments (CANN 9.3.0 / KirinX90 / Kirin 9030 / OHOS).

---

## 1. Host & Board Environment Configuration

### Configurable Directory Layout (No Hardcoded Local Drives in Repo)
Use environment variables in all build/export/test scripts:
```bash
export SRC_ROOT="/path/to/model-source"
export BUILD_ROOT="/path/to/fast-large-volume/build"   # AIR, OMC, converted weights, atc-work
export RUNS_ROOT="/path/to/fast-large-volume/runs"     # logs, dumps, memory telemetry, decoded text
export PROF_ROOT="/path/to/fast-large-volume/prof"     # raw .prof, parsed op tables
export HF_CHECKPOINT="/path/to/hf-base-checkpoint"     # tokenizer, config, FP16 embeddings/norms
export W4_CHECKPOINT="/path/to/w4-quant-checkpoint"    # quantized linear/MoE weights
export TMPDIR="/tmp/ascend_build_tmp"                  # keep on fast native Linux ext4!
export ASCEND_CACHE_PATH="/path/to/ext4/atc-cache"     # keep on ext4, NOT NTFS/FUSE
export PYTHONDONTWRITEBYTECODE=1                       # prevents __pycache__/*.pyc pollution
```

### Toolchain Activation Patterns
- **CANN 9.3.0 / KirinX90 style**:
  ```bash
  source "${CANN_ROOT}/activate.sh"
  export ASCEND_CUSTOM_OPP_PATH="${VENDOR_DIR}"
  export MULTI_THREAD_COMPILE=0
  export TE_PARALLEL_COMPILER=2   # 2 for 40L (~11 GiB WSL VM), 4 for 4L
  ```
- **DDK / CHS / Kirin 9030 style**:
  ```bash
  conda activate "${ENV_NAME}"
  source "${DDK_ROOT}/tools/tools_ascendc/set_ascendc_env.sh"
  # Only supplement project/board vars not exported by set_ascendc_env.sh:
  export OHOS_NATIVE_SDK="/path/to/openharmony/native"
  export HDC_SERVER="127.0.0.1:8710"
  export DEVICE_SN="<device-serial>"
  ```
  *Never* feed the host compiler's `LD_LIBRARY_PATH` into the target OHOS device runner.

### Host Memory Safety (WSL / Container VMs)
- Compiling a 40-layer LLM with `atc.bin` peaks at ~6–9 GiB RAM per process. Running two `atc` jobs concurrently on an 11–16 GiB VM causes >15 GiB swap thrashing and multi-hour stalls.
- Always run `atc.bin` jobs strictly **one at a time**, and keep `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1` during `torch.export`.

### Board Execution Environment
- **Power mode lock**: verify board power/frequency mode before AND after every timed run (e.g., `./read_mode` == `600` on KirinX90).
- **Profiling isolation**:
  - Timed runs MUST unset `X90_PROFILE_DIR` (`env -u X90_PROFILE_DIR`) so profiler hooks do not distort wall-clock latency.
  - Note: stock `cann-local-lm` benchmark binaries (`measure_backend_default`) often ignore `X90_PROFILE_DIR`; capture `.prof` in a separate pass with a runner that invokes `HMS_HiAIOptions_SetOmOptions(HIAI_OM_TYPE_PROFILING, ...)` when `X90_PROFILE_DIR` is set, and ensure the board prof dir is writable by `hiaiserver:hiaiserver` (`chmod 777` + `chown hiaiserver:hiaiserver`).
- **OHOS runtime preload**: pass `LD_PRELOAD=/system/lib64/platformsdk/libintl_util.z.so` when required by the board's `libcann_lm_engine.so` / HiAI stack.
- **Memory readiness wait**: between heavy 40L runs (~18 GiB weights), poll `/proc/meminfo` until `MemAvailable` recovers (e.g., `>= 20 GiB` on 32 GiB boards) before launching the next pass.
- **WSL `drvfs` `TMPDIR` trap**: when `--out` resides on a Windows/WSL `drvfs` mount (e.g., `/mnt/e`), keep `TMPDIR` on native Linux `/tmp` so `atc`'s Python `multiprocessing.Manager` `AF_UNIX` sockets never fail with `OSError: [Errno 95] Operation not supported`.

### HiAI Runtime & Long-Context (`32K–128K`) State/KV Rules (Stock `cann-local-lm`)
1. **`HIAI_HCL_ModelManager_InitV2` descriptor ordering**: NEVER call `model_->GetInputTensorDescs()` BEFORE `manager_->Init(options, model_, nullptr)`. Calling `GetInputTensorDescs()` first triggers lazy default-options init inside HiAI, causing `manager_->Init()` to unload and fail (`compiledModel null`). Always call `manager_->Init()` first, inspect descriptors, adapt/shrink state buffers if transitioning between contexts, then call `manager_->InitWeights()`.
2. **Single-bank in-place KV aliasing**: when `X90PagedCacheUpdate` skips copying when `input == input_ref`, alias `banks[1][gqa] = banks[0][gqa]` to cut KV cache RAM in half (e.g., `5.0 → 2.50 GiB` for 40L 128K on 32 GiB boards) and reduce cache-copy overhead to `0 ms` (always gate bit-exactness against dual-bank on 4L real silicon).
3. **`NDTensorBuffer::SetCacheStatus(2)` for NPU-resident state buffers**: stock `cann-local-lm` exposes `INDTensorBuffer::SetCacheStatus(uint8_t)` (wrapping `HMS_HiAITensor_SetCacheStatus`). Without it, `OH_NNExecutor_RunSync` performs full-buffer CPU cache maintenance on all persistent state tensors every chunk (`~10–14 ms/chunk` per `256 MiB`, adding `~100+ ms/chunk` on 40L 128K and severely regressing `1K` latency!). Calling `SetCacheStatus(2)` on persistent `RefData` state buffers after chunk 0 completely eliminates this overhead (proven bit-exact on KirinX90 logits and all state tensors; e.g., 4L 128K T64 1K dropped `636.8 → 404.1 ms`, beating old 2K `452.1 ms`).
4. **`HMS_HiAITensor_CreateKVCache` 3-axis page-mapping behavior**: verified via `mincore` on KirinX90 ROM `libhiai_foundation.so` that `CreateKVCacheBuffer(desc, kvCacheNum, tileSize)` maps physical pages over `dims[0] × dims[1] × tileSize` and **ignores `dims[2]`** (so 4D paged `{4096, 32, 32, 16}` only maps `4 MiB / 128 MiB`), while `OH_NNExecutor_RunSync` strictly enforces 4D shape equality against the compiled OMC. To use `CreateKVCacheBuffer` + `ResizeKVCacheBuffer` for on-demand physical KV memory, the OMC's `RefData` descriptor itself must use `dims[2] == 1` (e.g., `{max_pages*1024, 1, 1, 16}` → contiguous `runs=1`, `1 MiB` at 1K, `32 MiB` at 32K, `128 MiB` at 128K); otherwise use single-bank static KV + `SetCacheStatus(2)` or shared-weight multi-context OMCs (`2K / 32K / 128K`).

---

## 2. Critical Compiler & Toolchain Patches

### Patch 1 — CANN 9.3.0 GE `>5 GiB` `--external_weight=2` `FileConstant` Relocation Cap
- **Affected workloads**: Any full LLM whose `--external_weight=2` sidecar exceeds **5 GiB** (e.g., 17–19 GiB W4A8 35B MoE, or >=10B FP16/W4 models).
- **Symptom on board**: `atc` succeeds silently, but loading the OMC on device fails immediately with:
  `ccGetUpdateBaseAddrTbe failed for opid:0, offset:16`
- **Root Cause**:
  In `base/common/helper/mobile_model_helper.cc` inside `libge_common_base.so`, both `RemapVarAddrArgsToWeightAddr` and `ConstructSecondaryAddrContext` gate `var_addr_to_file_offset` lookup with `IsVarMemoryAddr(arg_val)`, which checks `addr < kVarMemoryLogicBase + kMemoryVarManagerMallocSize` (`0xc0_0000_0000 + 5 GiB = 0xc1_4000_0000`). All `FileConstant` weights assigned logical addresses above `5 GiB` skip relocation and keep raw `0xc1_4000_0000+` addresses inside OMC partition 2 kernel args.
- **Source Fix (do NOT patch OMC binary post-compile)**:
  In `base/common/helper/mobile_model_helper.cc`, look up `var_addr_to_file_offset.find(arg_val)` **BEFORE** checking `IsVarMemoryAddr(arg_val)`:
  ```cpp
  const auto it = var_addr_to_file_offset.find(arg_val);
  if ((it == var_addr_to_file_offset.end()) && !IsVarMemoryAddr(arg_val)) {
    continue;
  }
  GE_ASSERT_TRUE(it != var_addr_to_file_offset.end(), ...);
  args[j] = weight_addr + it->second;
  ```
- **Safe Invocation & Live Verification**:
  1. Place the rebuilt `libge_common_base.so` in a per-run override directory prepended to `LD_LIBRARY_PATH` when launching `atc.bin` directly (`${ASCEND_HOME_PATH}/bin/atc.bin`, NOT the wrapper script that resets `LD_LIBRARY_PATH`).
  2. Pre-check with `/lib64/ld-linux-x86-64.so.2 --list atc.bin` AND verify live `/proc/<pid>/maps` while `atc.bin` runs to confirm `(st_dev, st_ino)` matches the source-patched `.so`.
  3. Record library `sha256` in `manifest.json` / `audit.json`.

### Mandatory Post-ATC OMC & Relocation Audit (Run Before Every Board Push)
Inspect the compiled `.omc` partitions (`type=0` GE graph, `type=2` packed kernel task args) against `export.air`:
1. Every device task resolves to a valid custom/system kernel (`missing_count == 0`, `kernel_mismatches == 0`).
2. Every `FileConstant` input edge in the GE graph has its packed `uint64_t` kernel arg equal to `task_gen_weight_addr + src.attr["offset"].i` (`ok_fc_refs == total_fc_refs`).
3. Zero kernel args remain in the un-remapped variable address range `0xc0_0000_0000 <= arg < 0xd0_0000_0000` (`raw_var_args == 0`).

### Patch 2 — `bisheng` / `ccec` Compiler Codegen Traps (Avoid in Kernel Source)
1. **Broken `VST ..., A_reg, #5` in `VLOOPV2`**:
   - Indexed `Reg::DataCopy<T, DIST_FIRST_ELEMENT_B32>(ptr + idx, ...)` inside vector loops can miscompile to `VST` with address-register stride `#5`. Fix: write contiguously into transposed UB layout and transpose with hardware `Gather` / `TransDataTo5HD`. Always verify suspicious loops with `llvm-objdump -d`.
2. **VF Parameter Spill (`DSB` / `WAIT_FLAGI.V.S #7`)**:
   - Inline `__VEC_SCOPE__` blocks or `__simd_vf__` functions referencing `> 10–16` live base pointers/scalars spill parameters through UB (`DSB` + auto-sync `#7` stall). Fix: extract hot loops into standalone `__simd_vf__` functions taking `<= 10` pointer parameters, computing derived offsets (`rp1 = rp0 + 512`) inside the VF, and disabling outer loop unrolling (`#pragma clang loop unroll(disable)`) so the compiler doesn't multiply base pointers.
3. **`LocalTensor` Array Runtime Dispatch**:
   - Never declare `LocalTensor<T> buf[2];` in hot loops — `ccec` loses static `TPosition` knowledge and emits runtime position-check branches. Slice directly from a base `LocalTensor<T>&` (`bufBase[slot * stride]`).
4. **External Weight Deduplication / Page Alignment**:
   - Shared external weights across multi-width OMCs (`T64/T128/T256`) require identical weight tensor contents, dtypes, and graph ordering so ATC hashes produce the exact same `SubGraph_<sha256>.weight` sidecar (cutting board storage & push time by `3×`).

---

## 3. Real-Board Crash & Hang Forensics

When a kernel passes CAModel simulation cleanly yet hangs (`AICORE_TIMEOUT`, `errCode=0x56060020`, `AIC_ERROR=0`) or faults on real silicon:

1. **Pull NPU Blackbox Logs**:
   - Inspect `/data/log/bbox/history.log` and `/data/hisi_logs/<timestamp>/bbox_split_bin/NPU` to read:
     - `AIC_ERROR` bitmask (`0` = sync deadlock / event wait hang; non-zero = illegal address, UB/L1 OOB, misaligned DMA, or invalid instruction).
     - Exact faulting `PC` and kernel base load address.
2. **Extract & Disassemble the Failing Kernel ELF**:
   - Extract the kernel ELF from the `.omc` container (`extract_omc_elf.py` or partition-2 ELF dump), compute `offset = PC - base`, and run `llvm-objdump -d <kernel.o>` around `offset`.
3. **Top 5 Causes of "Passes CAModel, Fails Real Silicon"**:
   - **1-bit hardware event latch overflow**: CAModel implements event flags as multi-bit counters, while real silicon uses **1-bit latches**! Double-setting any `HardEvent` ID before its `WaitFlag`, or using reserved `HardEvent::M_MTE1(0, 1, 2)` (touched by `TPipe::Init()`/`~TPipe()`), causes instant real-silicon deadlock inside `~TPipe()` or pipeline drain.
   - **Missing `PipeBarrier<PIPE_V>()` between back-to-back `__simd_vf__` calls**: on real silicon, a second VF's `RVECLD` can read UB before the first VF's `RVECST` drains unless `PipeBarrier<PIPE_V>()` separates them (`WaitFlag<MTE1_V>` only synchronizes `MTE1`, NOT prior `RVECST`!).
   - **Missing `PipeBarrier<PIPE_ALL>()` before phase transitions**: async `MTE3` writes still draining UB can be stomped by a subsequent phase's `MTE2` load into aliased UB, producing intermittent non-determinism on tail chunks.
   - **`DataCopy` alignment or `blockLen` hardware limits**: non-32B lengths silently drop tail bytes (use `DataCopyPad`), and giant single-shot `DataCopy` transfers (`>= 16,384` 32B blocks = `512 KiB`) can exceed hardware `blockLen` field width on real silicon while passing CAModel! Chunk large L1 DMA loads into `<= 128 KiB` blocks (`DataCopyParams`).
   - **UB headroom overflow**: keep total `TPipe::InitBuffer` UB allocation `<= 126 KiB` (on 128 KiB UB chips) so system/compiler scratch at top of UB is never clobbered.
