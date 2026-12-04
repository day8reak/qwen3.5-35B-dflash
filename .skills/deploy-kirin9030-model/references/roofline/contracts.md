# JSON contracts

## Calibration results

`roofline.py calibrate` consumes schema version 1:

```json
{
  "schema_version": 1,
  "suite_id": "kirin9030-cce-capability-core-v2",
  "status": "PASS",
  "collection_orders": ["forward", "reverse"],
  "target_profile": {
    "id": "kirin9030-next-6.0.1.0",
    "manifest_sha256": "<sha256>"
  },
  "device": {
    "id": "<serial-or-scoped-id>",
    "firmware": "<identity>",
    "power_policy": "<identity>"
  },
  "timing": {
    "scope": "fresh_process_first_process",
    "method": "workload_slope",
    "runner_sha256": "<sha256>"
  },
  "acceptance": {
    "min_points": 4,
    "min_samples_per_point": 10,
    "min_r_squared": 0.97,
    "max_point_cv": 0.15,
    "min_signal_to_noise": 5.0,
    "max_order_capacity_delta_fraction": 0.15
  },
  "required_resources": ["cube.fp16.mad"],
  "cases": [
    {
      "case_id": "cube-fp16-mad-m64n64k64",
      "resource": "cube.fp16.mad",
      "module": "cube",
      "pipeline": "cube",
      "metric": {
        "kind": "physical_ops",
        "unit": "op",
        "per_work_unit": 524288
      },
      "characteristics": {
        "dtype": "fp16",
        "geometry": "M128K128N128",
        "capability_class": "tile-friendly-cube"
      },
      "source_sha256": "<sha256>",
      "order_consistency": {
        "status": "PASS",
        "capacities_units_per_second": {
          "forward": 1.0,
          "reverse": 1.0
        },
        "capacity_delta_fraction": 0.0,
        "max_capacity_delta_fraction": 0.15
      },
      "points": [
        {
          "work_units": 8192,
          "artifact_sha256": "<sha256>",
          "correctness": {
            "status": "PASS",
            "rounds": 10,
            "all_compare_pass": true,
            "output_stable": true,
            "output_sha256": "<sha256>"
          },
          "latencies_ms": [12.3, 12.4, 12.3, 12.4, 12.3, 12.4, 12.3, 12.4, 12.3, 12.4]
        }
      ]
    }
  ],
  "evidence": {
    "run_id": "<run-id>",
    "path": ".work/<model>/<run-id>/out/hardware-benchmark",
    "sha256": "<optional aggregate sha256>"
  }
}
```

Use four or more distinct `points`; one is shown only to keep the example
short. Every resource must have exactly one case in a suite.

`characteristics` carries the matching dimensions needed by an operator
ledger, such as dtype, hierarchy, direction, block/segment/gap bytes, layout,
and geometry. It is evidence identity: a bounded supplemental replacement must
match the original case characteristics and source semantics.

For a recollected resource, record the measurement identity and updated workload range in a separate profile. Preserve the raw observations for the previous range.

## Operator workload

`roofline.py estimate` consumes schema version 1:

```json
{
  "schema_version": 1,
  "operator_id": "example-op",
  "stage": "pre-generation",
  "logic_revision": "sha256:<contract-hash>",
  "shape_case": "b1-m64-n64-k64-fp16",
  "target_profile": {
    "id": "kirin9030-next-6.0.1.0",
    "manifest_sha256": "<sha256>"
  },
  "timing_scope": "operator-process-call",
  "dependency_evidence": "source/graph path and hash proving declared phase order",
  "phases": [
    {
      "id": "matmul",
      "fixed_seconds": 0.0,
      "overlap_evidence": "double-buffer source schedule and matched timeline; fill/drain included",
      "demands": [
        {
          "resource": "mte.gm_to_l1.contiguous.512kib",
          "amount": 524288,
          "unit": "byte",
          "characteristics": {"block_bytes": 524288, "burst_count": 1, "gap_bytes": 0}
        },
        {
          "resource": "cube.fp16.mad",
          "amount": 4194304,
          "unit": "op",
          "characteristics": {"dtype": "fp16", "m": 128, "k": 128, "n": 128}
        },
        {"resource": "fix.fp16.l0c_to_ub", "amount": 8192, "unit": "byte"}
      ]
    }
  ],
  "useful_work": {"ops": 524288, "physical_ops": 524288},
  "unmapped_work": [],
  "measurement": null,
  "optimization_state": {
    "credible_candidates": [],
    "estimated_remaining_gain_fraction": 0.0,
    "noise_floor_fraction": 0.02
  }
}
```

For `pre-optimization` or `convergence`, supply `measurement`:

```json
{
  "status": "PASS",
  "latencies_ms": [1.0, 1.01, 1.0, 1.02, 1.0, 1.01, 1.0, 1.01, 1.0, 1.01],
  "correct_rounds": 10,
  "output_stable": true,
  "artifact_locked": true,
  "same_target_profile": true,
  "scope": "operator-process-call",
  "artifact_sha256": "<sha256>"
}
```

Each demand unit must match the calibrated resource. Declare the actual demand
`characteristics`; all keys published by the profile resource must match for a
geometry-qualified bound. Extra workload keys are allowed. A missing or
different key changes the mapping to `UNDECLARED_CHARACTERISTICS` or
`REPRESENTATIVE_PEAK_ONLY`: the service value remains a rough peak reference,
but roofline efficiency/headroom and `STOP_ELIGIBLE` are unavailable.

Phases serialize in declared order. `dependency_evidence` must identify the
source or graph evidence that proves this ordered decomposition; omitting it
makes the result partial and blocks stopping. Split mandatory producer/consumer,
reduction, barrier, and special-function chains into separate phases. Within a
phase, demands on the same `pipeline` serialize. Different pipelines use
`max` as a qualified bound only when nonempty `overlap_evidence` names the
source schedule or timeline proof and accounts for material fill/drain. Without
that evidence, the estimator still emits the mathematical ideal-overlap
reference but marks the bound partial and blocks stopping; its separate
dependency-aware planning point conservatively sums those pipeline services.

Demand mapping must also match the resource characteristics. Record a special
function, reduction, cast, dependency-heavy chain, or mismatched MTE geometry
in `unmapped_work` until a bounded case exists; do not map it to representative
Vector arithmetic or large-block MTE capacity by convenience.

For each phase, the estimator computes:

```text
resource service = amount / optimistic capacity
pipeline service = sum(resource services on that pipeline)
phase optimistic reference = max(pipeline services)
phase fully serialized reference = sum(pipeline services)
phase planning reference = optimistic reference when overlap is evidenced,
                           otherwise fully serialized reference
operator optimistic reference = sum(dependency-serialized phase optimistic references)
operator planning reference = sum(dependency-serialized phase planning references)
operator fully serialized reference = sum(dependency-serialized phase serialized references)
```

The result JSON exposes `dependency_aware_planning_reference_seconds` and a
`dependency_aware_planning_reference` object containing its kind, confidence,
coverage, conservatively serialized phase IDs, and the optimistic-to-serialized
range. This is the single latency value used for planning when the benchmark
reference policy is enabled. It is not a theoretical floor: lack of overlap
evidence can make it conservative, while unmapped work can make it optimistic
for the full operator. Report both conditions instead of hiding them.

The optimistic reference is a qualified operator floor only when
characteristic mapping, phase decomposition, and overlap evidence are complete.
Otherwise it is a partial optimistic peak reference, not a prediction of
theoretical latency. Even a qualified result is an empirical reference based
on measured achieved capacity, not a mathematical or nominal absolute hardware
ceiling.

After a matched correct baseline, a workflow may additionally report
`candidate dependency reference + (baseline device median - baseline dependency
reference)` as an empirically calibrated planning projection. Keep the raw
dependency reference and measurement range beside it. Use the residual only
for an unchanged target, timing scope, formula/schedule family, dependency
structure, launch model, and residual work; never feed it into roofline
efficiency or `STOP_ELIGIBLE`.

If measured latency is already close to the MTE2 service floor, any retained
credible candidate should state how it reduces MTE2 bytes, changes reuse,
layout, residency, transaction geometry, or valid pipeline mapping. The same
rule applies to whichever pipeline is dominant. A near-floor result with such
a candidate still present must remain `CONTINUE`.

`fixed_seconds` is permitted for an explanatory design budget, but it is not a
calibrated hardware resource. Any positive value blocks `STOP_ELIGIBLE`; do
not use it to back-fill launch, scalar, barrier, or model-load time.

Geometry-specific supplemental Cube resources should include their geometry in
the resource ID (for example `cube.fp16.mad.m80k160n96`) so the reusable
tile-friendly dtype reference remains in the profile. Add only material
operator geometries; do not create an exhaustive M/N/K catalog.
