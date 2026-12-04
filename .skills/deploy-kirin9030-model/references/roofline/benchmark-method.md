# Hardware calibration method

## Purpose and claim boundary

Measure sustained capacity of one declared CCE resource path on one locked
physical device. The result is a scoped empirical roofline input, not a nominal
chip specification, a mathematical proof of the absolute hardware ceiling, or
end-to-end model performance. Workload-slope linearity proves stable achieved
service for that implementation; it does not by itself prove that no different
schedule or geometry can run faster.

## Core capability portrait

The reusable Kirin9030 baseline measures hardware capability classes, not one
case per CCE instruction. Its formal core matrix is:

| Axis | Core cases | Question answered |
|---|---|---|
| Cube dtype | tile-friendly FP16, INT8, and INT4 MAD | sustained compute and dtype scaling |
| Vector dtype | one representative FP16 and FP32 arithmetic loop | general arithmetic scale, not every function |
| MTE2 GM→UB | 120 KiB, one 32 B transaction, 60-burst 32 B+32 B gap, 60-burst 1 KiB+1 KiB gap | large/small and strided-read behavior |
| MTE3 UB→GM | the same four geometries | large/small and strided-write behavior |
| hierarchy/layout | GM→L1 contiguous and ND2NZ, UB↔L1, L1→L0 | hierarchy bandwidth and fused layout path |
| result drain | FP16 L0C→UB FIX | output conversion/drain capacity |

The three Cube cases are one easy-to-saturate reference per dtype, not a claim
that every M/N/K geometry sustains that rate. They answer the hardware-level
FP16/INT8/INT4 scale question. A tight bound for a materially different small,
tail-heavy, tall/skinny, or short-K matmul requires a bounded geometry-class or
exact-geometry supplemental case; retain the core dtype reference under its
original resource ID.

Keep each direction, hierarchy, and geometry under a distinct resource ID. A
large contiguous capacity cannot represent thousands of independent 32 B
transactions; a fused transform cannot silently replace a contiguous copy.

Add a bounded supplemental case only when material operator work cannot map to
the core matrix: special functions, reductions, casts, dependency chains,
tail-heavy or transpose geometries, a different quantized path, or instruction
support uncertainty. A new operator does not by itself justify rerunning the
whole portrait. The supplemental suite must keep the same target, device,
timing, source semantics, and gates and retain its own evidence hash.

For a dependency-heavy path, benchmark the smallest reusable composite chain
that preserves the true dependency, such as row reduction plus exp/reciprocal
or a complete LayerNorm row. Label a single chain as latency and several
independent interleaved chains as throughput. Do not multiply a representative
Vector arithmetic rate by the instruction count of exp/reduce/reciprocal, and
do not create one case per instruction unless support itself is the question.

## Kernel construction

- Keep source operands resident at the level immediately before the resource
  under test. Move setup and final checksum work outside the repeated loop.
- Use enough independent register/accumulator chains to saturate throughput.
  Label a single dependency chain as latency, not throughput.
- Make the final output depend on the repeated work and compare it. Keep output
  deterministic across native rounds.
- Count useful and physical operations separately. The calibrated metric uses
  physical issued work; operator estimates report both and charge padding.
- Keep each longest point comfortably below the device watchdog and long
  enough that latency growth is several times larger than observed jitter.

## Timing and fit

Freeze at least four monotonically increasing work-loop counts. Collect at
least ten passing effective samples at every point. For the Kirin fresh-process
runner, collect three consecutive raw replicates per effective sample, take the
median, and retain all raw values. For a runner whose process and model are
reloaded on every sample, fit:

```text
latency_ms = intercept_ms + slope_ms_per_work_unit * work_units
capacity = metric_units_per_work_unit / (slope_ms_per_work_unit * 1e-3)
```

The intercept is diagnostic only. It must not be divided by work or presented
as kernel throughput. Retain point medians, all raw samples, CV, robust spread,
OLS slope/intercept/R-squared, pairwise-slope distribution, and signal-to-noise
ratio. Use the optimistic capacity bound for stop decisions so measurement
uncertainty makes stopping harder, not easier.

Freeze acceptance before collection. The Kirin9030 core portrait uses no fewer
than four points and ten effective samples, R-squared at least 0.97, point CV
no greater than 0.15, signal-to-noise at least 5, and forward/reverse capacity
delta no greater than 0.15. Never lower a frozen gate after seeing results.

## Correctness and identity

Every required resource needs:

- the exact benchmark source and built OMC hash;
- 10/10 native success at the correctness point;
- exact output byte count, finite/numerical compare, and stable output hash;
- the same device, firmware, profile manifest, runner, power policy, and timing
  scope for every fitted point;
- raw logs and samples below the active run.

If DVFS or thermal state cannot be locked, record the warm-up policy and repeat
the suite in at least two orders. A material order-dependent capacity remains
`OBSERVED` and cannot authorize an optimization stop.

When one case alone lacks enough fitted signal, preserve that rejected result
and increase only its workload range. Merge matching forward/reverse evidence,
then use `run_hardware_benchmark.py replace-cases` to create a composite input.
Replacement is valid only when identity fields, case/source characteristics,
and acceptance gates match; the composite must retain every component path,
hash, and replaced resource. This is bounded resampling, not post-hoc gate
relaxation.

## Publication

Publish only a compact profile and evidence hashes to knowledge. Keep OMCs,
inputs, outputs, logs, and raw reports in the active run/archive. The catalog
entry must list missing/unsupported resources and cannot claim a complete
profile while a required resource is absent or failed.

Publish limitations with the numbers. Representative Vector arithmetic does
not qualify exp, reciprocal, reductions, casts, or dependency-heavy chains.
If an integer Cube capacity case proves compiled stable workload-scaled
execution but does not independently compare the L0C integer result, say so;
it is capacity evidence, not numerical qualification of integer matmul
semantics.
