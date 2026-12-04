# MTP / DFlash / DFlash2 experience matrix

Use this file after the main workflow selects a lane. It records reusable contracts,
not a promise that every checkpoint or prompt has the same acceptance or speed.

## Contract matrix

| Lane | Draft topology | Head / output | State rule | Evidence boundary |
| --- | --- | --- | --- | --- |
| MTP | Main checkpoint NEXTN block; current deployable verify gear S=2 | Full-vocab Top1, or approved draft-only 16K mapped Top1 | Private inactive checkpoint bank; DMA complete before next mutation; swap only after accept | Exact token equality and post-rejection state equality required; mapped-head performance is workload-scoped |
| 0.8B DFlash | 5 layers, block 16, independent checkpoint | Full-vocab `MatMulFp16NzTop1`, 15 rows, N=248320; 16-row compact KV | Preserve FP32 attention/RMSNorm boundaries and exact cache slice writeback | Locked-fixture full graph/top1/cache exactness; no broad quality or speed claim |
| 35B-A3B DFlash | 6 layers, 8 Target taps, block 16, retained Draft history 192 | Full-vocab FP16 projection, 15 proposals, twelve Draft K/V | Commit the old anchor and the accepted prefix across 80 Target states. Advance absolute positions after Draft window eviction | CPro has a timed Draft. The 9030 PC needs its own ordinary, Draft, Verify and complete-request validation. See [35B migration](35b-cpro-to-chs.md) |
| DFlash2 | DFlash backbone + 10 two-tap/group-16 dynamic-conv wrappers + rank-256 selector | Full-vocab `MatMulFp16NzTopK16`; selector IDs/candidates/lattice | 10 compact-cache outputs, exact `[7,23)`-style slice and sentinels | Identity ONNX→OMC→phone structure only until real 81-tensor trained checkpoint |

## DFlash2 ABI

The target runtime's reliable physical TopK16 task is a single INT32 carrier, not mixed
logical outputs:

```text
carrier: int32 [M*32]
row:     ids[0:16] + uint32-zero-extended-fp16-bits[16:32]
M:       1..64 (production 15)
K:       1024
N:       248320, complete FRACTAL_NZ head
```

The selector inputs are carrier, hidden `[M,1024]`, projection `[256,1024]`, two full
codebooks `[248320,256]`, and anchor `[1]`. Outputs are selected IDs `[M]`, candidate
IDs `[M,16]`, and FP32 lattice `[M,16,16]`. Use FP32 accumulation then one FP16 RNE
boundary; use strict-greater earliest-index tie behavior.

## Deployment facts

The validated DFlash2 graph has 612 nodes and zero standard MatMul nodes:

```text
56 MatMulFp16AccFp32
10 MatMulFp16BatchedHiLo
22 DFlashRMSNorm
10 RepeatKvFp16
20 DFlash2GroupedDynamicConv
 1 MatMulFp16NzTopK16
 1 DFlash2Selector
```

The complete post-fold NPUCL map has 588 configured nodes, 120 implementation-7 custom
nodes, and excludes 24 compiler-folded FP16 boundary Casts. NEXT 6.0.1.0 accepts the
map through `--cl_customization`, and selector format matching may require both ND and
NCHW contiguous declarations.

## Failure signatures and response

- **Divergence only after rejection**: suspect checkpoint DMA/state-bank aliasing;
  hash the complete input/state tuple, wait before the first subsequent mutation, and
  compare `r=0..K` rollback cases.
- **Mixed-output task fails before Process**: suspect physical task ABI, not TopK
  arithmetic; run a zero-writer probe and use the reversible INT32 carrier.
- **OMC reports missing Cast/node**: compiler folded it before NPUCL parsing; keep it
  in ONNX but exclude it from `nodes_info`.
- **Multi-output selector fails during constant prebuild**: add equivalent ND/NCHW
  contiguous format configs without changing logical shapes or arithmetic.
- **Operator is fast but network is not**: measure acceptance, verify gear, cache/state
  movement, and host scheduling; operator/CAModel timing is not an end-to-end claim.
- **Identity output looks plausible**: label it structural-only and do not use tokens,
  acceptance, or latency as learned-model evidence.

### DFlash “zero acceptance” split test

Do not infer a broken DFlash graph from one zero-accept prompt. First run the
pinned framework checkpoint on the exact prompt and on at least one
target-matched prompt. Then exercise that positive-accept fixture on device.

- Framework zero plus target-matched positive means checkpoint/domain mismatch,
  not necessarily ONNX/OMC corruption.
- If the phone completes zero-accept requests but fails only when acceptance is
  positive, inspect the commit/replay gear after S16 verification. An S1/S16-only
  main OMC cannot replay accepted prefixes with S2/S3/S4, even if the generic
  scheduler exposes those enum values. Replay accepted drafts one-by-one with
  S1 or compile and validate every replay gear.
- Dump the exact DFlash activation/cache tuple at the scheduler boundary and
  replay it with a standalone runner. If it passes, the draft OMC is exonerated;
  continue at the target commit/replay boundary.
- After a zero-accept round, disable speculation for the rest of that request.
  Also skip a next draft block when fewer than one verify block of output slots
  remains. Both are exact target-verified fallback policies.

Evidence example: Qwen3.5-0.8B run
`20260824T060551Z-13262-31745a` changed a Kirin phone case from positive-accept
`RunSync` failure to stable `2/15` acceptance with target-only-identical tokens
across ten fresh native processes by replacing grouped replay with S1 replay.

### Exact prefix-reveal refinement

When stock DFlash gets the early prefix right but diverges later, a bounded
second pass can raise acceptance without changing weights or weakening target
verification:

1. snapshot the complete DFlash cache before the stock pass;
2. run the stock all-mask block and retain its first `r` proposal IDs;
3. restore the snapshot, replace proposal noise rows `1..r` with those token
   embeddings, and rerun the same DFlash graph;
4. retain the stock first `r` IDs, take only the refined suffix, then perform
   the unchanged full-target verification and rollback/commit policy.

Treat `r` as a measured workload choice. On the bounded Qwen3.5-0.8B math
matrix, `r=4` raised mean acceptance length `5.4375→6.25`, while full
self-conditioning often destroyed early-token agreement and was rejected.
Kirin phone controls raised `4/15→6/15` and `9/15→15/15` with target-only-
identical token streams. This technique cannot repair a wrong first proposal,
so it is not a substitute for target-matched training on Chinese/general chat
or a different prompt mode. It costs one additional drafter RunSync; keep it
opt-in unless whole-network timing also improves.

Evidence example: Qwen3.5-0.8B run
`20260824T065053Z-23104-d97a27`,
`evidence/dflash-acceptance-improvement.md`.
