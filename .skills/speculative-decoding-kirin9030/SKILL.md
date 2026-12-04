---
name: speculative-decoding-kirin9030
description: Implement, port, validate, diagnose, or package ONNX/OMC speculative decoding on Kirin 9030 using MTP, DFlash, or DFlash2. Use when a task involves draft/verify scheduling, recurrent-state rollback, full-vocabulary or mapped TopK heads, compact-cache writeback, custom Ascend operators, NPUCL/OMG conversion, phone validation, acceptance accuracy, or end-to-end speed measurement.
---

# Speculative decoding on Kirin 9030

Use this skill to keep speculative decoding mathematically exact, deployable, and
honest about evidence. Treat MTP, DFlash, and DFlash2 as separate artifact lanes;
share validation infrastructure only where their contracts really match.

## Non-negotiable boundaries

- Do not edit an imported upstream snapshot or shared DDK/plugin profile.
- Resolve checkpoint, toolchain, and output roots through the workspace/model locks.
- Keep ONNX external data, OMC, binaries, logs, and evidence under the active run.
- Preserve an ordinary path plus verified MTP/DFlash rollback artifacts before changing
  a draft lane.
- Never call identity/zero warm-start output accuracy, acceptance, language quality,
  or acceleration evidence. It proves only graph, ABI, OMC, and device structure.
- Do not silently replace full vocabulary with a shortlist, quantize, prune rows, or
  change the approved topology. Such changes require an explicit separate approval.

## Workflow

### 1. Select and freeze the lane

Identify the lane before editing a graph:

- **MTP**: main checkpoint's NEXTN/MTP tensors; normally one proposal because the
  available main verification gear is S=2.
- **DFlash**: take the layer count, taps, masks and KV roles from the paired
  checkpoints. The 0.8B example has five Draft layers. For the six-layer
  35B-A3B migration from CPro to a Kirin 9030 PC, read
  [the donor interfaces and deployment sequence](references/35b-cpro-to-chs.md).
- **DFlash2**: DFlash backbone plus ten two-tap/group-16 dynamic-convolution wrappers,
  full-vocabulary TopK16, and a rank-256 selector. It needs 81 tensors; an ordinary
  58-tensor DFlash checkpoint is not a trained DFlash2 checkpoint.

Freeze before conversion: greedy versus sampling, proposal count and position
alignment, sequence gears, checkpoint/schema, dtype, weight sharing, LM-head range,
accept/reject tie rules, state banks, and the exact output ABI. Record the ordinary
fallback and the evidence required for each gate.

### 2. Establish a numerical reference

Run a framework/reference implementation for ordinary decode, draft-only steps,
catch-up, main verification, rejection at every `r=0..K`, and state commit. Compare
token IDs and state tensors, not only final text. For a head, compare against an
independent full-vocabulary matmul on the target; a CPU accumulator alone is not a
target numerical reference.

For every rejected proposal:

1. write checkpoint outputs into a private inactive bank;
2. wait for outstanding checkpoint DMA before the next token mutates its UB source;
3. swap active/inactive state only after acceptance is known;
4. continue at least one token after rejection and compare the full state tuple.

Repeat identical input tuples and state hashes to detect executor reuse, stale buffers,
or aliasing. A stream that diverges one token later is a state bug even if the current
token looks correct.

### 3. Adapt the deployable graph

Use strict, shape-guarded fusers rather than broad pattern rewrites. Preserve explicit
FP16 rounding boundaries:

- `MatMulFp16AccFp32` for dense/dynamic projections whose graph boundary is FP16;
- `MatMulFp16BatchedHiLo` for DFlash attention FP32 boundaries carried through two
  reversible FP16 tensors;
- `DFlashRMSNorm` for FP32 reduction/rsqrt followed by the source graph's FP16
  midpoint and direct gamma;
- `RepeatKvFp16` and compact-cache outputs with exact runtime slice writeback;
- DFlash2 grouped dynamic convolution and selector only after their static contracts
  are proven.

For NEXT 6.0.1.0, generate NPUCL assignments from the compiler-preprocessed graph.
Exclude compiler-folded boundary Cast nodes from `nodes_info` while retaining them in
ONNX. Pass the public OMG option `--cl_customization=<json>`; `cl_conf` is an internal
property name, not the public flag. For multi-output selector tasks advertise both
equivalent ND and NCHW contiguous configurations when format inference requires it.
Use managed compose/verify overlays, never last-build-wins registration.

### 4. Respect the physical ABI

When mixed-dtype multi-output tasks fail before kernel execution, isolate the task ABI
with a no-op writer before changing arithmetic. The board-proven DFlash2 TopK16 carrier
is one flat INT32 tensor `[M*32]`: per row, 16 global IDs followed by 16 zero-extended
raw FP16 score bit patterns. It is reversible and exact, not quantization.

The DFlash2 selector consumes:

```text
topk_carrier       int32 [M*32]
head_hidden        fp16  [M,1024]
hidden_projection  fp16  [256,1024]
predecessor_codebook fp16 [248320,256]
successor_codebook   fp16 [248320,256]
anchor_token_id    int32 [1]
```

It emits selected IDs `[M]`, candidate IDs `[M,16]`, and FP32 transition lattice
`[M,16,16]`. Accumulate hidden projection in FP32, round once to FP16 at the graph
boundary, and use strict `>` with earliest-index ties.

### 5. Validate in gates

Run gates in order and stop at the first failed layer:

1. checkpoint/schema and framework reference;
2. ONNX checker, strict shape inference, output order, and external-data extents;
3. deterministic unit/golden tests, including ties and tile boundaries;
4. custom-op host/device build and registration;
5. OMC conversion with complete NPUCL map and weight layout;
6. standalone phone numerical comparison and repeated byte stability;
7. compact-cache exact slice plus unchanged prefix/suffix sentinels;
8. ordinary-versus-speculative whole-network token equality and rejection rollback;
9. paired end-to-end performance with acceptance counters.

Do not infer a later gate from an earlier one: OMC success does not prove kernel
arithmetic, operator latency does not prove network speed, and identity phone output
does not prove a learned selector.

### 6. Measure performance only after exactness

Use the same device, prompt, tokenizer, generation parameters, requested token count,
and warmup policy for ordinary and speculative modes. Report prefill, draft, verify,
rollback/state, decode loop, request total, drafted count, accepted count, mean, and
median. Confirm no silent ordinary fallback. Analyze

```text
steady ms per emitted token = measured steady elapsed ms / actually emitted tokens
```

Count consecutive accepted proposals separately from emitted correction or bonus
tokens. Use the measured critical path when draft and verify overlap. For a
first-to-last rate, divide the number of emission intervals by elapsed seconds.
Low acceptance, expensive full-vocabulary heads, unsuitable verify gears, cache copies,
or host round trips can make a smaller draft slower. Keep each speed claim scoped to
the locked checkpoint, prompt set, device, and software revision.

## Lane-specific rules

- **MTP**: keep main final hidden and all recurrent checkpoint outputs aligned by
  position. A draft-only 16K mapped head may reduce draft work, but main verification
  remains full vocabulary and a shortlist miss can only reject.
- **0.8B DFlash**: preserve five layers/block 16, full 248,320-row FP16 NZ Top1, FP32
  attention/RMSNorm boundaries, and ten compact KV writes. Treat locked-fixture exactness
  as scoped evidence, not a general quality claim.
- **DFlash2**: keep the original five layers, 20 wrapper boundaries, full TopK16, and
  selector lattice. Identity warm-start is structural-only until a real 81-tensor
  trained checkpoint passes framework, ONNX, OMC, phone numerical, acceptance, rollback,
  and paired performance gates.

## Reusable references

Read the [contract and failure matrix](references/experience-matrix.md) and [35B migration note](references/35b-cpro-to-chs.md) for the lane being ported.
