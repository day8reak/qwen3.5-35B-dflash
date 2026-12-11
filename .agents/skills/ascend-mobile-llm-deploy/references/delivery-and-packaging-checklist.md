# Production Source Package, Deployment Delivery & GitHub Upload Checklist

Reusable standard for separating source deliverables from binary deployment deliverables across any LLM (Qwen3.5, Qwen4, etc.) and Ascend mobile SoC (KirinX90, CHS / Kirin 9030, etc.).

---

## 1. Deployment Delivery Bundle (`部署交付清单`)

Everything needed to deploy and reproduce real-board accuracy/latency measurements:

1. **Compiled OMC Models & External Weight Sidecars**
   - Full-layer Prefill OMCs for all delivered chunk widths (e.g., `T64`, `T128`, `T256`) + `T1` Decode OMC (+ Draft/Verify OMCs if speculative decoding is included).
   - Explicit mapping table linking each `.omc` to its exact `weight/SubGraph_*.weight` directory, byte size, and SHA-256 (explicitly note when multiple widths share one identical weight file).
   - Attached `audit.json` / `build.json` proving `missing_count == 0`, `kernel_mismatches == 0`, `ok_fc_refs == total_fc_refs`, `raw_var_args == 0`, `io_offsets_ge_4gib == 0`, and compiler/GE library provenance (`sha256` + live `/proc/maps`).
2. **Inference Engine Patch (`cann-local-lm`, Optional) & Stock Reproducibility**
   - **Zero-patch stock reproducibility target**: the delivery bundle MUST be directly reproducible by any third party who only has **stock upstream `cann-local-lm`** — no hidden scripts, no custom engine forks, no workstation-specific paths or device serial numbers.
   - Explicitly label in every board test report whether measurements used a **bare executor** or the **full request pipeline**.
   - When running on **stock `cann-local-lm`**: record the exact verified upstream commit/version, include the self-contained model adapter (`runtime/*.{h,cpp}` + `CMakeLists.txt`) calling only public `hiai::` / `cann_local_lm::engine` APIs, and provide copy-pasteable build and run commands.
   - Only if engine changes are strictly unavoidable: attach minimal upstream-mergeable patches, applicable upstream commit, stock reproducer, rationale, and regression results. Keep generic interfaces named by behavior, tag model-specific code with applicable model & format, and document valid-length and state-ownership contracts in comments.
3. **Board Runner Scripts, Source & Exact Reproducible Commands**
   - Commands covering: power mode verification, model + external weight loading, Prefill → Decode state handoff, unprofiled `PREFILL_READY_TO_FIRST_TOKEN_MS` & `DECODE_TOKENS_PER_SEC` benchmarking (`>= 3` passes), multi-pass `pad65` determinism (`pad=1` repeats + `pad=1 vs pad=33`), reference logits comparison, memory telemetry, and separate `.prof` capture.

---

## 2. Production Source Package (`生产源码包`)

Everything needed to reproduce `PyTorch → TorchAir AIR → ATC/OMG OMC` cleanly from source — **MUST NOT include compiled `.omc` binaries, converted `.weight` sidecars, or `.prof` dumps**:

```text
<ReleaseName>-Source/
├── README.md                    # Architecture, env vars, exact build/export/compile/board commands, verified metrics
├── SHA256SUMS                   # Per-file SHA-256 manifest of all included source files
├── .gitignore
├── allops/
│   ├── build_vendor.sh          # One-command vendor OPP builder
│   ├── phase_sources.py         # Active op family registry (ONLY ops actually invoked by current model!)
│   ├── op_host/                 # Active op tiling/InferShape + shared include/
│   └── op_kernel/               # Active op Ascend C kernels (ZERO superseded/dead kernels!)
├── pytorch/
│   ├── export.py / export_driver.py / check_op_schema.cpp
│   └── models/                  # Model definitions, custom op schemas, Meta impls, TorchAir converters
├── runtime/                     # Model adapter for stock cann-local-lm + CMakeLists.txt + run script
├── tests/                       # Board latency/padding runners, .prof parser, verification scripts
├── patches/                     # Optional: GE compiler patch (e.g., ge-9.3-mobile-fileconstant.patch) / engine patch
└── weights/
    └── checkpoints.json         # Exact upstream checkpoint versions & acquisition/env-var config (NO weights!)
```

### Mandatory Source-Package Smoke Test
Before publishing any release zip/tarball:
1. Unzip the package into a brand-new temporary directory (`/tmp/smoke_pkg_check`).
2. Verify `SHA256SUMS` (`sha256sum -c SHA256SUMS`).
3. Run `allops/build_vendor.sh` directly from the unzipped directory (using `phase_sources.py`) for **every shipped phase** (e.g., both `prefill` and `decode`) and confirm it compiles **every active op family** with exit code `0` — proving zero missing headers, zero broken relative paths, and zero stale op references.
4. Remove `/tmp/smoke_pkg_check` afterward.

---

## 3. Code Cleanliness & GitHub Upload Rules

1. **Synchronous Dead-Code Deletion**: whenever an op is fused or replaced (e.g., `RmsNorm + DynamicQuant` replaced by `X90RmsNormQuant`, or an older kernel replaced by a newer VF), delete the unused kernel/host files, registrations, and dead helper functions in the same change. History lives in Git, not parallel dead copies in the source tree.
2. **Active-Only Exports**: `allops/op_host/`, `allops/op_kernel/`, and `phase_sources.py` in GitHub and source packages must match the exact set of ops called by the current model graph.
3. **Zero Build Junk or Local Paths**:
   - No `__pycache__/`, `*.pyc`, `*.o`, `*.omc`, `*.weight`, `*.prof`, temporary logs, or `aicore_binary.*` dumps.
   - No hardcoded workstation drive letters or absolute local paths (`<drive>:\`, `/mnt/<vol>/`, `/home/<user>/...`) in committed scripts or docs — use CLI flags / environment variables with clean defaults.

---

## 4. Pre-Release Gate Checklist

- [ ] **4L Multi-Pass Determinism**: `>= 3–5×` repeats on full chunk (`1024tok`) and tail (`pad65`, `pad=1` & `pad=33`), all logits + states `bit_equal=True, max_abs=0`; `pad=1 == pad=33` on logits + states + valid KV; cross-width `T64 == T128 == T256` bit-equal.
- [ ] **Full-Model Compilation & Audit**: fresh source vendor → full-layer export → ATC with verified GE `.so` → `missing=0, mismatches=0, fc_ok==total, raw_var=0, io_offsets_ge_4gib=0`.
- [ ] **Full-Model Real-Board Acceptance**: power mode locked before & after, profiling OFF, `>= 3` passes deterministic 200-token decode, `>= 3×` repeat `pad65` bit-exact FP32 logits, `pad1 == pad33`, `top1` accuracy vs reference, memory telemetry, separate `.prof` table, zero regressions across all supported widths.
- [ ] **Stock `cann-local-lm` End-to-End Reproducibility**: anyone with stock upstream `cann-local-lm` (at the documented commit) can compile `runtime/` via `CMakeLists.txt` and run model + external weight loading, Prefill → Decode state handoff, and greedy generation using only the delivered bundle & README commands (zero hardcoded local paths/SNs).
- [ ] **Clean Packaging & Smoke Test**: `SHA256SUMS` verified, unzipped `build_vendor.sh` smoke test passed, no `.omc`/`.weight` inside source zip, no `__pycache__`/`*.pyc`/dead ops in GitHub commit.
