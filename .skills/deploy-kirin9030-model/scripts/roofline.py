#!/usr/bin/env python3
"""Calibrate CCE resource capacities and estimate operator latency floors."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Iterable


class RooflineError(RuntimeError):
    """Raised when an evidence or workload contract is invalid."""


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RESOURCE_RE = re.compile(r"^[a-z0-9](?:[a-z0-9._-]{0,126}[a-z0-9])?$")
ALLOWED_STAGES = {"pre-generation", "pre-optimization", "convergence"}
MIN_POINTS = 4
MIN_SAMPLES = 10
MIN_R2 = 0.95
MAX_CV = 0.20
MIN_SIGNAL_TO_NOISE = 4.0
CAST_DERIVED_RESOURCES = (
    "vector.cast.fp16_to_fp32",
    "vector.cast.fp32_to_fp16",
)
CAST_MIX_RESOURCES = (
    "vector.cast.fp16_fp32.mix_2f1r",
    "vector.cast.fp16_fp32.mix_1f2r",
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RooflineError(f"{label} does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise RooflineError(f"{label} is invalid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RooflineError(f"{label} must be a JSON object")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RooflineError(f"{label} must be an object")
    return value


def require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise RooflineError(f"{label} must be an array")
    return value


def require_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RooflineError(f"{label} must be a nonempty string")
    return value.strip()


def require_sha(value: Any, label: str) -> str:
    text = require_string(value, label)
    if not SHA256_RE.fullmatch(text):
        raise RooflineError(f"{label} must be a lowercase SHA-256")
    return text


def finite_number(value: Any, label: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RooflineError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise RooflineError(f"{label} must be finite")
    if positive and number <= 0:
        raise RooflineError(f"{label} must be positive")
    if nonnegative and number < 0:
        raise RooflineError(f"{label} must be nonnegative")
    return number


def validate_characteristics(value: Any, label: str) -> dict[str, Any]:
    """Validate descriptive benchmark axes carried into the capacity profile."""
    characteristics = require_object(value, label)
    if not characteristics:
        raise RooflineError(f"{label} must be nonempty")
    for key, item in characteristics.items():
        if not isinstance(key, str) or not key.strip():
            raise RooflineError(f"{label} keys must be nonempty strings")
        item_label = f"{label}.{key}"
        if isinstance(item, bool):
            continue
        if isinstance(item, str):
            require_string(item, item_label)
            continue
        if isinstance(item, (int, float)):
            finite_number(item, item_label)
            continue
        raise RooflineError(f"{item_label} must be a string, boolean, or finite number")
    return characteristics


def classify_demand_mapping(
    profile_characteristics: Any,
    demand_characteristics: Any,
    label: str,
) -> dict[str, Any]:
    """Classify whether an operator demand matches its calibrated case geometry.

    A resource without explicit profile characteristics is scoped by its resource
    identifier alone.  Once a profile publishes characteristics, the workload
    must declare the corresponding actual values; silently borrowing a
    tile-friendly capacity for another geometry is only a representative peak
    reference and cannot support a tight roofline or convergence decision.
    """
    expected: dict[str, Any] = {}
    if profile_characteristics is not None:
        expected = validate_characteristics(
            profile_characteristics, f"{label}.profile_characteristics"
        )

    actual: dict[str, Any] | None = None
    if demand_characteristics is not None:
        actual = validate_characteristics(
            demand_characteristics, f"{label}.characteristics"
        )

    if not expected:
        return {
            "status": "RESOURCE_ID_MATCH",
            "tight_bound_eligible": True,
            "profile_characteristics": expected,
            "demand_characteristics": actual,
            "mismatches": {},
            "claim": "The calibrated resource has no additional characteristic keys.",
        }

    if actual is None:
        return {
            "status": "UNDECLARED_CHARACTERISTICS",
            "tight_bound_eligible": False,
            "profile_characteristics": expected,
            "demand_characteristics": None,
            "mismatches": {key: {"expected": value, "actual": None} for key, value in expected.items()},
            "claim": (
                "Capacity is used only as a representative peak reference because "
                "the workload did not declare its actual geometry/characteristics."
            ),
        }

    mismatches = {
        key: {"expected": expected_value, "actual": actual.get(key)}
        for key, expected_value in expected.items()
        if key not in actual or actual[key] != expected_value
    }
    if mismatches:
        return {
            "status": "REPRESENTATIVE_PEAK_ONLY",
            "tight_bound_eligible": False,
            "profile_characteristics": expected,
            "demand_characteristics": actual,
            "mismatches": mismatches,
            "claim": (
                "The demand geometry differs from the calibrated case; service time "
                "is a rough peak-capacity reference, not a geometry-qualified floor."
            ),
        }

    return {
        "status": "EXACT_CHARACTERISTIC_MATCH",
        "tight_bound_eligible": True,
        "profile_characteristics": expected,
        "demand_characteristics": actual,
        "mismatches": {},
        "claim": "All calibrated characteristic keys match the declared demand.",
    }


def percentile(values: Iterable[float], fraction: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise RooflineError("cannot take a percentile of an empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def sample_summary(values: list[float]) -> dict[str, float | int]:
    mean = statistics.fmean(values)
    pstdev = statistics.pstdev(values)
    return {
        "count": len(values),
        "min": min(values),
        "p05": percentile(values, 0.05),
        "median": statistics.median(values),
        "p95": percentile(values, 0.95),
        "max": max(values),
        "mean": mean,
        "population_stdev": pstdev,
        "cv": pstdev / mean if mean else 0.0,
    }


def linear_fit(xs: list[float], ys: list[float]) -> dict[str, Any]:
    if len(xs) != len(ys) or len(xs) < 2:
        raise RooflineError("linear fit needs at least two paired points")
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    denominator = sum((x - x_mean) ** 2 for x in xs)
    if denominator <= 0:
        raise RooflineError("linear fit work units are not distinct")
    slope = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
    intercept = y_mean - slope * x_mean
    predicted = [intercept + slope * x for x in xs]
    residual_sum = sum((y - y_hat) ** 2 for y, y_hat in zip(ys, predicted))
    total_sum = sum((y - y_mean) ** 2 for y in ys)
    r_squared = 1.0 - residual_sum / total_sum if total_sum > 0 else 1.0
    pair_slopes = [
        (ys[j] - ys[i]) / (xs[j] - xs[i])
        for i in range(len(xs))
        for j in range(i + 1, len(xs))
        if xs[j] != xs[i] and (ys[j] - ys[i]) / (xs[j] - xs[i]) > 0
    ]
    if not pair_slopes:
        raise RooflineError("no positive pairwise latency slope exists")
    robust_slope = statistics.median(pair_slopes)
    optimistic_slope = max(percentile(pair_slopes, 0.10), slope * 0.5)
    return {
        "slope_ms_per_work_unit": slope,
        "intercept_ms": intercept,
        "r_squared": r_squared,
        "residual_sum_squares": residual_sum,
        "robust_pairwise_slope_ms_per_work_unit": robust_slope,
        "optimistic_slope_ms_per_work_unit": optimistic_slope,
        "positive_pairwise_slope_count": len(pair_slopes),
        "pairwise_slope_p10": percentile(pair_slopes, 0.10),
        "pairwise_slope_p50": percentile(pair_slopes, 0.50),
        "pairwise_slope_p90": percentile(pair_slopes, 0.90),
        "predicted_medians_ms": predicted,
    }


def validate_profile_identity(document: dict[str, Any], label: str) -> tuple[str, str]:
    target = require_object(document.get("target_profile"), f"{label}.target_profile")
    profile_id = require_string(target.get("id"), f"{label}.target_profile.id")
    manifest_sha = require_sha(
        target.get("manifest_sha256"), f"{label}.target_profile.manifest_sha256"
    )
    return profile_id, manifest_sha


def parse_acceptance(document: dict[str, Any]) -> dict[str, float | int]:
    acceptance = require_object(document.get("acceptance"), "results.acceptance")
    min_points = int(finite_number(acceptance.get("min_points"), "acceptance.min_points", positive=True))
    min_samples = int(
        finite_number(
            acceptance.get("min_samples_per_point"),
            "acceptance.min_samples_per_point",
            positive=True,
        )
    )
    min_r2 = finite_number(acceptance.get("min_r_squared"), "acceptance.min_r_squared")
    max_cv = finite_number(acceptance.get("max_point_cv"), "acceptance.max_point_cv", positive=True)
    min_snr = finite_number(
        acceptance.get("min_signal_to_noise"),
        "acceptance.min_signal_to_noise",
        positive=True,
    )
    max_order_delta = finite_number(
        acceptance.get("max_order_capacity_delta_fraction", 0.15),
        "acceptance.max_order_capacity_delta_fraction",
        positive=True,
    )
    if min_points < MIN_POINTS:
        raise RooflineError(f"acceptance.min_points cannot be below {MIN_POINTS}")
    if min_samples < MIN_SAMPLES:
        raise RooflineError(f"acceptance.min_samples_per_point cannot be below {MIN_SAMPLES}")
    if min_r2 < MIN_R2 or min_r2 > 1.0:
        raise RooflineError(f"acceptance.min_r_squared must be in [{MIN_R2}, 1]")
    if max_cv <= 0 or max_cv > MAX_CV:
        raise RooflineError(f"acceptance.max_point_cv must be in (0, {MAX_CV}]")
    if min_snr < MIN_SIGNAL_TO_NOISE:
        raise RooflineError(
            f"acceptance.min_signal_to_noise cannot be below {MIN_SIGNAL_TO_NOISE}"
        )
    if max_order_delta > 0.50:
        raise RooflineError(
            "acceptance.max_order_capacity_delta_fraction must be in (0, 0.50]"
        )
    return {
        "min_points": min_points,
        "min_samples_per_point": min_samples,
        "min_r_squared": min_r2,
        "max_point_cv": max_cv,
        "min_signal_to_noise": min_snr,
        "max_order_capacity_delta_fraction": max_order_delta,
    }


def validate_correctness(value: Any, label: str) -> dict[str, Any]:
    correctness = require_object(value, label)
    if correctness.get("status") != "PASS":
        raise RooflineError(f"{label}.status must be PASS")
    rounds = int(finite_number(correctness.get("rounds"), f"{label}.rounds", positive=True))
    if rounds < MIN_SAMPLES:
        raise RooflineError(f"{label}.rounds must be at least {MIN_SAMPLES}")
    if correctness.get("all_compare_pass") is not True:
        raise RooflineError(f"{label}.all_compare_pass must be true")
    if correctness.get("output_stable") is not True:
        raise RooflineError(f"{label}.output_stable must be true")
    require_sha(correctness.get("output_sha256"), f"{label}.output_sha256")
    return correctness


def calibrate_case(
    case: dict[str, Any],
    acceptance: dict[str, Any],
    *,
    require_order_consistency: bool = False,
) -> dict[str, Any]:
    case_id = require_string(case.get("case_id"), "case.case_id")
    resource = require_string(case.get("resource"), f"case[{case_id}].resource")
    if not RESOURCE_RE.fullmatch(resource):
        raise RooflineError(f"invalid resource ID: {resource}")
    module = require_string(case.get("module"), f"case[{case_id}].module")
    pipeline = require_string(case.get("pipeline"), f"case[{case_id}].pipeline")
    metric = require_object(case.get("metric"), f"case[{case_id}].metric")
    metric_kind = require_string(metric.get("kind"), f"case[{case_id}].metric.kind")
    metric_unit = require_string(metric.get("unit"), f"case[{case_id}].metric.unit")
    per_work = finite_number(
        metric.get("per_work_unit"),
        f"case[{case_id}].metric.per_work_unit",
        positive=True,
    )
    source_sha = require_sha(case.get("source_sha256"), f"case[{case_id}].source_sha256")
    characteristics: dict[str, Any] | None = None
    if case.get("characteristics") is not None:
        characteristics = validate_characteristics(
            case.get("characteristics"), f"case[{case_id}].characteristics"
        )
    composition: dict[str, float] | None = None
    if case.get("composition") is not None:
        raw_composition = require_object(
            case.get("composition"), f"case[{case_id}].composition"
        )
        if not raw_composition:
            raise RooflineError(f"case[{case_id}].composition must be nonempty")
        composition = {}
        for component, coefficient in raw_composition.items():
            if not isinstance(component, str) or not RESOURCE_RE.fullmatch(component):
                raise RooflineError(
                    f"case[{case_id}].composition has invalid resource {component!r}"
                )
            composition[component] = finite_number(
                coefficient,
                f"case[{case_id}].composition.{component}",
                positive=True,
            )
    order_consistency: dict[str, Any] | None = None
    if require_order_consistency or case.get("order_consistency") is not None:
        order_consistency = require_object(
            case.get("order_consistency"), f"case[{case_id}].order_consistency"
        )
        order_delta = finite_number(
            order_consistency.get("capacity_delta_fraction"),
            f"case[{case_id}].order_consistency.capacity_delta_fraction",
            nonnegative=True,
        )
        if order_consistency.get("status") != "PASS":
            raise RooflineError(f"case[{case_id}] collection-order consistency is not PASS")
        if order_delta > acceptance["max_order_capacity_delta_fraction"]:
            raise RooflineError(
                f"case[{case_id}] order capacity delta={order_delta:.6f} exceeds "
                f"{acceptance['max_order_capacity_delta_fraction']:.6f}"
            )
    points = require_list(case.get("points"), f"case[{case_id}].points")
    if len(points) < acceptance["min_points"]:
        raise RooflineError(
            f"case[{case_id}] has {len(points)} points; needs {acceptance['min_points']}"
        )

    point_records: list[dict[str, Any]] = []
    seen_work: set[float] = set()
    for index, raw_point in enumerate(points):
        point = require_object(raw_point, f"case[{case_id}].points[{index}]")
        work_units = finite_number(
            point.get("work_units"),
            f"case[{case_id}].points[{index}].work_units",
            positive=True,
        )
        if work_units in seen_work:
            raise RooflineError(f"case[{case_id}] has duplicate work_units={work_units}")
        seen_work.add(work_units)
        artifact_sha = require_sha(
            point.get("artifact_sha256"),
            f"case[{case_id}].points[{index}].artifact_sha256",
        )
        correctness = validate_correctness(
            point.get("correctness"), f"case[{case_id}].points[{index}].correctness"
        )
        raw_latencies = require_list(
            point.get("latencies_ms"), f"case[{case_id}].points[{index}].latencies_ms"
        )
        latencies = [
            finite_number(value, f"case[{case_id}].points[{index}].latencies_ms", positive=True)
            for value in raw_latencies
        ]
        if len(latencies) < acceptance["min_samples_per_point"]:
            raise RooflineError(
                f"case[{case_id}] work_units={work_units:g} has {len(latencies)} samples; "
                f"needs {acceptance['min_samples_per_point']}"
            )
        summary = sample_summary(latencies)
        if summary["cv"] > acceptance["max_point_cv"]:
            raise RooflineError(
                f"case[{case_id}] work_units={work_units:g} CV={summary['cv']:.6f} "
                f"exceeds {acceptance['max_point_cv']:.6f}"
            )
        point_records.append(
            {
                "work_units": work_units,
                "artifact_sha256": artifact_sha,
                "correctness": correctness,
                "latencies_ms": latencies,
                "summary_ms": summary,
            }
        )

    point_records.sort(key=lambda item: item["work_units"])
    xs = [float(item["work_units"]) for item in point_records]
    ys = [float(item["summary_ms"]["median"]) for item in point_records]
    fit = linear_fit(xs, ys)
    if fit["slope_ms_per_work_unit"] <= 0:
        raise RooflineError(f"case[{case_id}] fitted slope is not positive")
    if fit["r_squared"] < acceptance["min_r_squared"]:
        raise RooflineError(
            f"case[{case_id}] R2={fit['r_squared']:.6f} is below "
            f"{acceptance['min_r_squared']:.6f}"
        )
    spreads = [
        float(item["summary_ms"]["p95"]) - float(item["summary_ms"]["p05"])
        for item in point_records
    ]
    signal = max(ys) - min(ys)
    noise = max(max(spreads), 1e-12)
    signal_to_noise = signal / noise
    if signal_to_noise < acceptance["min_signal_to_noise"]:
        raise RooflineError(
            f"case[{case_id}] signal_to_noise={signal_to_noise:.6f} is below "
            f"{acceptance['min_signal_to_noise']:.6f}"
        )

    slope_seconds = fit["slope_ms_per_work_unit"] * 1e-3
    optimistic_slope_seconds = fit["optimistic_slope_ms_per_work_unit"] * 1e-3
    calibrated = {
        "status": "PASS",
        "case_id": case_id,
        "resource": resource,
        "module": module,
        "pipeline": pipeline,
        "metric": {
            "kind": metric_kind,
            "unit": metric_unit,
            "per_work_unit": per_work,
        },
        "source_sha256": source_sha,
        "points": point_records,
        "fit": {**fit, "signal_to_noise": signal_to_noise},
        "capacity": {
            "sustained_units_per_second": per_work / slope_seconds,
            "optimistic_units_per_second": per_work / optimistic_slope_seconds,
            "bound_uses": "optimistic_units_per_second",
            "unit": f"{metric_unit}/s",
        },
    }
    if order_consistency is not None:
        calibrated["order_consistency"] = order_consistency
    if composition is not None:
        calibrated["composition"] = composition
    if characteristics is not None:
        calibrated["characteristics"] = characteristics
    return calibrated


def _resource_capacity(
    record: dict[str, Any],
    capacity_kind: str,
    order: str | None,
) -> float:
    resource = require_string(record.get("resource"), "resource.resource")
    if order is None:
        capacity = require_object(record.get("capacity"), f"resource[{resource}].capacity")
        return finite_number(
            capacity.get(f"{capacity_kind}_units_per_second"),
            f"resource[{resource}].capacity.{capacity_kind}_units_per_second",
            positive=True,
        )
    consistency = require_object(
        record.get("order_consistency"), f"resource[{resource}].order_consistency"
    )
    capacities = require_object(
        consistency.get("capacities_units_per_second"),
        f"resource[{resource}].order_consistency.capacities_units_per_second",
    )
    return finite_number(
        capacities.get(order),
        f"resource[{resource}].order_consistency.capacities_units_per_second.{order}",
        positive=True,
    )


def _case_seconds_per_work(
    record: dict[str, Any],
    capacity_kind: str,
    order: str | None,
) -> float:
    if order is not None:
        per_work = finite_number(
            require_object(record.get("metric"), "resource.metric").get("per_work_unit"),
            "resource.metric.per_work_unit",
            positive=True,
        )
        return per_work / _resource_capacity(record, capacity_kind, order)
    fit = require_object(record.get("fit"), "resource.fit")
    slope_field = (
        "slope_ms_per_work_unit"
        if capacity_kind == "sustained"
        else "optimistic_slope_ms_per_work_unit"
    )
    return finite_number(fit.get(slope_field), f"resource.fit.{slope_field}", positive=True) * 1e-3


def _solve_cast_deconvolution(
    resources: dict[str, Any],
    capacity_kind: str,
    order: str | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    equations: list[tuple[float, float, float]] = []
    equation_records: list[dict[str, Any]] = []
    for mix_resource in CAST_MIX_RESOURCES:
        mix = require_object(resources.get(mix_resource), f"resources.{mix_resource}")
        composition = require_object(
            mix.get("composition"), f"resources.{mix_resource}.composition"
        )
        coefficients = [
            finite_number(
                composition.get(resource),
                f"resources.{mix_resource}.composition.{resource}",
                positive=True,
            )
            for resource in CAST_DERIVED_RESOURCES
        ]
        total_seconds = _case_seconds_per_work(mix, capacity_kind, order)
        anchored_seconds = 0.0
        anchors: dict[str, float] = {}
        for component, raw_coefficient in composition.items():
            if component in CAST_DERIVED_RESOURCES:
                continue
            coefficient = finite_number(
                raw_coefficient,
                f"resources.{mix_resource}.composition.{component}",
                positive=True,
            )
            anchor = require_object(resources.get(component), f"resources.{component}")
            contribution = coefficient / _resource_capacity(
                anchor, capacity_kind, order
            )
            anchors[component] = contribution
            anchored_seconds += contribution
        residual_seconds = total_seconds - anchored_seconds
        if residual_seconds <= 0:
            suffix = f" for order {order}" if order is not None else ""
            raise RooflineError(
                f"cast deconvolution residual for {mix_resource}{suffix} is not positive"
            )
        equations.append((coefficients[0], coefficients[1], residual_seconds))
        equation_records.append(
            {
                "mixture_resource": mix_resource,
                "coefficients": dict(zip(CAST_DERIVED_RESOURCES, coefficients)),
                "total_seconds_per_work": total_seconds,
                "anchored_seconds_per_work": anchored_seconds,
                "anchor_contributions_seconds_per_work": anchors,
                "residual_seconds_per_work": residual_seconds,
            }
        )

    a, b, first_residual = equations[0]
    c, d, second_residual = equations[1]
    determinant = a * d - b * c
    determinant_scale = max(abs(a * d), abs(b * c), 1.0)
    if abs(determinant) <= determinant_scale * 1e-12:
        raise RooflineError("cast deconvolution equations are singular")
    seconds_per_element = {
        CAST_DERIVED_RESOURCES[0]: (first_residual * d - b * second_residual)
        / determinant,
        CAST_DERIVED_RESOURCES[1]: (a * second_residual - first_residual * c)
        / determinant,
    }
    invalid = [
        resource
        for resource, seconds in seconds_per_element.items()
        if not math.isfinite(seconds) or seconds <= 0
    ]
    if invalid:
        suffix = f" for order {order}" if order is not None else ""
        raise RooflineError(
            "cast deconvolution produced nonpositive per-element time"
            f"{suffix}: {', '.join(invalid)}"
        )
    return seconds_per_element, equation_records


def derive_cast_resources(
    resources: dict[str, Any],
    acceptance: dict[str, Any],
    collection_orders: list[str],
    require_order_consistency: bool,
) -> dict[str, Any]:
    compositions = [
        require_object(resources[name], f"resources.{name}").get("composition")
        for name in CAST_MIX_RESOURCES
        if name in resources
    ]
    mentions_cast = any(
        isinstance(value, dict)
        and any(resource in value for resource in CAST_DERIVED_RESOURCES)
        for value in compositions
    )
    if not mentions_cast:
        return {}
    if any(resource in resources for resource in CAST_DERIVED_RESOURCES):
        raise RooflineError(
            "cast resources cannot be both directly calibrated and composition-derived"
        )
    missing_mixes = [resource for resource in CAST_MIX_RESOURCES if resource not in resources]
    if missing_mixes:
        raise RooflineError(
            "cast deconvolution is missing mixture resources: " + ", ".join(missing_mixes)
        )

    sustained_times, sustained_equations = _solve_cast_deconvolution(
        resources, "sustained"
    )
    optimistic_times, optimistic_equations = _solve_cast_deconvolution(
        resources, "optimistic"
    )
    order_times: dict[str, dict[str, float]] = {}
    if require_order_consistency:
        for order in collection_orders:
            order_times[order], _ = _solve_cast_deconvolution(
                resources, "sustained", order
            )

    source_material = {
        resource: {
            "source_sha256": resources[resource].get("source_sha256"),
            "composition": resources[resource].get("composition"),
        }
        for resource in CAST_MIX_RESOURCES
    }
    source_sha = hashlib.sha256(
        json.dumps(source_material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    derived: dict[str, Any] = {}
    for resource in CAST_DERIVED_RESOURCES:
        sustained_capacity = 1.0 / sustained_times[resource]
        raw_optimistic_capacity = 1.0 / optimistic_times[resource]
        optimistic_capacity = max(sustained_capacity, raw_optimistic_capacity)
        record: dict[str, Any] = {
            "status": "PASS",
            "case_id": "derived-" + resource.replace(".", "-"),
            "resource": resource,
            "module": "vector",
            "pipeline": "vector",
            "metric": {
                "kind": "derived_physical_work",
                "unit": "element",
                "per_work_unit": 1.0,
            },
            "source_sha256": source_sha,
            "derivation": {
                "method": "anchored_linear_deconvolution_2x2",
                "mixture_resources": list(CAST_MIX_RESOURCES),
                "anchor_resources": ["vector.fp16.add", "vector.fp32.add"],
                "sustained_equations": sustained_equations,
                "optimistic_equations": optimistic_equations,
                "sustained_seconds_per_element": sustained_times[resource],
                "optimistic_seconds_per_element": optimistic_times[resource],
            },
            "capacity": {
                "sustained_units_per_second": sustained_capacity,
                "optimistic_units_per_second": optimistic_capacity,
                "raw_deconvolved_optimistic_units_per_second": raw_optimistic_capacity,
                "bound_uses": "optimistic_units_per_second",
                "unit": "element/s",
            },
        }
        if require_order_consistency:
            order_capacities = {
                order: 1.0 / values[resource] for order, values in order_times.items()
            }
            capacity_values = list(order_capacities.values())
            order_delta = (
                max(capacity_values) - min(capacity_values)
            ) / min(capacity_values)
            if order_delta > acceptance["max_order_capacity_delta_fraction"]:
                raise RooflineError(
                    f"derived cast resource {resource} order capacity delta={order_delta:.6f} "
                    f"exceeds {acceptance['max_order_capacity_delta_fraction']:.6f}"
                )
            record["order_consistency"] = {
                "status": "PASS",
                "capacities_units_per_second": order_capacities,
                "capacity_delta_fraction": order_delta,
                "max_capacity_delta_fraction": acceptance[
                    "max_order_capacity_delta_fraction"
                ],
            }
        derived[resource] = record
    return derived


def calibrate_document(results: dict[str, Any], source_path: Path) -> dict[str, Any]:
    if results.get("schema_version") != 1:
        raise RooflineError("calibration results schema_version must be 1")
    if results.get("status") != "PASS":
        raise RooflineError("calibration results status must be PASS")
    suite_id = require_string(results.get("suite_id"), "results.suite_id")
    profile_id, manifest_sha = validate_profile_identity(results, "results")
    device = require_object(results.get("device"), "results.device")
    require_string(device.get("id"), "results.device.id")
    require_string(device.get("firmware"), "results.device.firmware")
    power_policy = require_string(device.get("power_policy"), "results.device.power_policy")
    timing = require_object(results.get("timing"), "results.timing")
    scope = require_string(timing.get("scope"), "results.timing.scope")
    method = require_string(timing.get("method"), "results.timing.method")
    if method != "workload_slope":
        raise RooflineError("results.timing.method must be workload_slope")
    require_sha(timing.get("runner_sha256"), "results.timing.runner_sha256")
    acceptance = parse_acceptance(results)
    raw_orders = results.get("collection_orders", [])
    collection_orders = [
        require_string(value, "results.collection_orders[]")
        for value in require_list(raw_orders, "results.collection_orders")
    ]
    if len(collection_orders) != len(set(collection_orders)):
        raise RooflineError("results.collection_orders must be unique")
    requires_order_consistency = any(
        marker in power_policy.lower()
        for marker in ("unlocked", "thermal-state-uncontrolled")
    )
    if requires_order_consistency and len(collection_orders) < 2:
        raise RooflineError(
            "unlocked/thermally-uncontrolled calibration requires at least two collection orders"
        )
    required_resources_raw = require_list(
        results.get("required_resources"), "results.required_resources"
    )
    required_resources = [require_string(value, "required_resources[]") for value in required_resources_raw]
    if not required_resources or len(required_resources) != len(set(required_resources)):
        raise RooflineError("required_resources must be nonempty and unique")
    for resource in required_resources:
        if not RESOURCE_RE.fullmatch(resource):
            raise RooflineError(f"invalid required resource ID: {resource}")

    cases_raw = require_list(results.get("cases"), "results.cases")
    cases: list[dict[str, Any]] = []
    case_errors: list[str] = []
    for index, value in enumerate(cases_raw):
        raw_case = require_object(value, f"results.cases[{index}]")
        case_label = str(raw_case.get("case_id", f"index-{index}"))
        try:
            cases.append(
                calibrate_case(
                    raw_case,
                    acceptance,
                    require_order_consistency=requires_order_consistency,
                )
            )
        except RooflineError as exc:
            case_errors.append(f"{case_label}: {exc}")
    if case_errors:
        raise RooflineError(
            "calibration case gates failed:\n- " + "\n- ".join(case_errors)
        )
    resources: dict[str, Any] = {}
    for case in cases:
        resource = case["resource"]
        if resource in resources:
            raise RooflineError(f"duplicate calibration case for resource {resource}")
        resources[resource] = case
    missing = sorted(set(required_resources) - set(resources))
    extra = sorted(set(resources) - set(required_resources))
    if missing:
        raise RooflineError("missing required calibration resources: " + ", ".join(missing))
    if extra:
        raise RooflineError("undeclared calibration resources: " + ", ".join(extra))

    derived_resources = derive_cast_resources(
        resources,
        acceptance,
        collection_orders,
        requires_order_consistency,
    )
    resources.update(derived_resources)
    profile_required_resources = required_resources + sorted(derived_resources)

    evidence = require_object(results.get("evidence"), "results.evidence")
    require_string(evidence.get("run_id"), "results.evidence.run_id")
    require_string(evidence.get("path"), "results.evidence.path")
    if evidence.get("sha256") is not None:
        require_sha(evidence.get("sha256"), "results.evidence.sha256")

    return {
        "schema_version": 1,
        "kind": "cce-hardware-capacity-profile",
        "status": "PASS",
        "profile_id": f"{profile_id}:{suite_id}",
        "suite_id": suite_id,
        "collection_orders": collection_orders,
        "created_utc": utc_now(),
        "target_profile": {"id": profile_id, "manifest_sha256": manifest_sha},
        "device": device,
        "timing": timing,
        "acceptance": acceptance,
        "required_resources": profile_required_resources,
        "resources": resources,
        "stop_policy": {
            "efficiency_threshold": 0.90,
            "floor_violation_tolerance_fraction": 0.05,
            "minimum_measurement_rounds": 10,
        },
        "evidence": evidence,
        "source_results": {
            "path": str(source_path),
            "sha256": sha256_file(source_path),
        },
        "claim": (
            "Measured sustained capacities for the exact target/device/method scope; "
            "not a nominal hardware specification or model latency."
        ),
    }


def validate_hardware_profile(profile: dict[str, Any]) -> dict[str, Any]:
    if profile.get("schema_version") != 1 or profile.get("kind") != "cce-hardware-capacity-profile":
        raise RooflineError("hardware profile must be schema-v1 cce-hardware-capacity-profile")
    if profile.get("status") != "PASS":
        raise RooflineError("hardware profile status must be PASS")
    validate_profile_identity(profile, "profile")
    resources = require_object(profile.get("resources"), "profile.resources")
    required = require_list(profile.get("required_resources"), "profile.required_resources")
    if set(required) != set(resources):
        raise RooflineError("profile resources do not exactly match required_resources")
    for resource, raw in resources.items():
        if not RESOURCE_RE.fullmatch(resource):
            raise RooflineError(f"invalid profile resource ID: {resource}")
        record = require_object(raw, f"profile.resources.{resource}")
        if record.get("status") != "PASS" or record.get("resource") != resource:
            raise RooflineError(f"profile resource {resource} is not a matching PASS record")
        require_string(record.get("pipeline"), f"profile.resources.{resource}.pipeline")
        metric = require_object(record.get("metric"), f"profile.resources.{resource}.metric")
        require_string(metric.get("unit"), f"profile.resources.{resource}.metric.unit")
        capacity = require_object(record.get("capacity"), f"profile.resources.{resource}.capacity")
        finite_number(
            capacity.get("optimistic_units_per_second"),
            f"profile.resources.{resource}.capacity.optimistic_units_per_second",
            positive=True,
        )
        if record.get("characteristics") is not None:
            validate_characteristics(
                record.get("characteristics"),
                f"profile.resources.{resource}.characteristics",
            )
    policy = require_object(profile.get("stop_policy"), "profile.stop_policy")
    threshold = finite_number(
        policy.get("efficiency_threshold"), "profile.stop_policy.efficiency_threshold", positive=True
    )
    if threshold < 0.85 or threshold > 1.0:
        raise RooflineError("profile stop efficiency threshold must be in [0.85, 1.0]")
    return profile


def estimate_document(profile: dict[str, Any], workload: dict[str, Any], profile_path: Path, workload_path: Path) -> dict[str, Any]:
    validate_hardware_profile(profile)
    if workload.get("schema_version") != 1:
        raise RooflineError("workload schema_version must be 1")
    operator_id = require_string(workload.get("operator_id"), "workload.operator_id")
    stage = require_string(workload.get("stage"), "workload.stage")
    if stage not in ALLOWED_STAGES:
        raise RooflineError("workload.stage must be pre-generation, pre-optimization, or convergence")
    logic_revision = require_string(workload.get("logic_revision"), "workload.logic_revision")
    shape_case = require_string(workload.get("shape_case"), "workload.shape_case")
    timing_scope = require_string(workload.get("timing_scope"), "workload.timing_scope")
    dependency_evidence: str | None = None
    if workload.get("dependency_evidence") is not None:
        dependency_evidence = require_string(
            workload.get("dependency_evidence"), "workload.dependency_evidence"
        )
    workload_profile_id, workload_manifest_sha = validate_profile_identity(workload, "workload")
    profile_profile_id, profile_manifest_sha = validate_profile_identity(profile, "profile")
    if workload_profile_id != profile_profile_id or workload_manifest_sha != profile_manifest_sha:
        raise RooflineError("workload target profile identity does not match the hardware profile")

    resources = require_object(profile.get("resources"), "profile.resources")
    raw_phases = require_list(workload.get("phases"), "workload.phases")
    if not raw_phases:
        raise RooflineError("workload.phases must not be empty")
    phase_ids: set[str] = set()
    phase_records: list[dict[str, Any]] = []
    aggregate_pipeline_seconds: dict[str, float] = {}
    total_floor = 0.0
    total_serial = 0.0
    total_dependency_aware = 0.0
    total_fixed_seconds = 0.0
    demand_count = 0
    mapping_issues: list[dict[str, Any]] = []
    assumed_overlap_phases: list[str] = []
    conservatively_serialized_phases: list[str] = []

    for phase_index, raw_phase in enumerate(raw_phases):
        phase = require_object(raw_phase, f"workload.phases[{phase_index}]")
        phase_id = require_string(phase.get("id"), f"workload.phases[{phase_index}].id")
        if phase_id in phase_ids:
            raise RooflineError(f"duplicate workload phase ID: {phase_id}")
        phase_ids.add(phase_id)
        fixed_seconds = finite_number(
            phase.get("fixed_seconds", 0.0),
            f"workload.phases[{phase_index}].fixed_seconds",
            nonnegative=True,
        )
        demands = require_list(phase.get("demands"), f"workload.phases[{phase_index}].demands")
        if not demands and fixed_seconds == 0:
            raise RooflineError(f"workload phase {phase_id} has no demands or fixed time")
        overlap_evidence: str | None = None
        if phase.get("overlap_evidence") is not None:
            overlap_evidence = require_string(
                phase.get("overlap_evidence"),
                f"workload.phases[{phase_index}].overlap_evidence",
            )
        pipeline_seconds: dict[str, float] = {}
        demand_records: list[dict[str, Any]] = []
        for demand_index, raw_demand in enumerate(demands):
            demand = require_object(raw_demand, f"workload.phases[{phase_index}].demands[{demand_index}]")
            resource = require_string(demand.get("resource"), f"phase[{phase_id}].demand.resource")
            if resource not in resources:
                raise RooflineError(f"workload references uncalibrated resource: {resource}")
            amount = finite_number(demand.get("amount"), f"phase[{phase_id}].demand.amount", nonnegative=True)
            unit = require_string(demand.get("unit"), f"phase[{phase_id}].demand.unit")
            resource_record = require_object(resources[resource], f"profile.resources.{resource}")
            expected_unit = require_string(
                require_object(resource_record.get("metric"), f"profile.resources.{resource}.metric").get("unit"),
                f"profile.resources.{resource}.metric.unit",
            )
            if unit != expected_unit:
                raise RooflineError(
                    f"workload resource {resource} unit {unit!r} does not match {expected_unit!r}"
                )
            pipeline = require_string(resource_record.get("pipeline"), f"profile.resources.{resource}.pipeline")
            mapping = classify_demand_mapping(
                resource_record.get("characteristics"),
                demand.get("characteristics"),
                f"phase[{phase_id}].demand[{demand_index}]",
            )
            if not mapping["tight_bound_eligible"]:
                mapping_issues.append(
                    {
                        "phase_id": phase_id,
                        "resource": resource,
                        "status": mapping["status"],
                        "mismatches": mapping["mismatches"],
                    }
                )
            capacity = finite_number(
                require_object(resource_record.get("capacity"), f"profile.resources.{resource}.capacity").get(
                    "optimistic_units_per_second"
                ),
                f"profile.resources.{resource}.capacity.optimistic_units_per_second",
                positive=True,
            )
            seconds = amount / capacity
            pipeline_seconds[pipeline] = pipeline_seconds.get(pipeline, 0.0) + seconds
            demand_records.append(
                {
                    "resource": resource,
                    "amount": amount,
                    "unit": unit,
                    "capacity_units_per_second": capacity,
                    "pipeline": pipeline,
                    "service_seconds": seconds,
                    "mapping": mapping,
                }
            )
            demand_count += 1
        active_pipeline_count = sum(seconds > 0 for seconds in pipeline_seconds.values())
        if active_pipeline_count <= 1:
            overlap_status = "SINGLE_PIPELINE"
        elif overlap_evidence is not None:
            overlap_status = "EVIDENCED"
        else:
            overlap_status = "ASSUMED_IDEAL"
            assumed_overlap_phases.append(phase_id)
        phase_pipeline_floor = max(pipeline_seconds.values(), default=0.0)
        phase_floor = fixed_seconds + phase_pipeline_floor
        phase_serial = fixed_seconds + sum(pipeline_seconds.values())
        if overlap_status == "ASSUMED_IDEAL":
            phase_dependency_aware = phase_serial
            planning_basis = "CONSERVATIVE_SERIALIZATION_WITHOUT_OVERLAP_EVIDENCE"
            conservatively_serialized_phases.append(phase_id)
        elif overlap_status == "EVIDENCED":
            phase_dependency_aware = phase_floor
            planning_basis = "EVIDENCED_CROSS_PIPELINE_OVERLAP"
        else:
            phase_dependency_aware = phase_floor
            planning_basis = "SINGLE_PIPELINE_SERVICE"
        total_floor += phase_floor
        total_serial += phase_serial
        total_dependency_aware += phase_dependency_aware
        total_fixed_seconds += fixed_seconds
        for pipeline, seconds in pipeline_seconds.items():
            aggregate_pipeline_seconds[pipeline] = aggregate_pipeline_seconds.get(pipeline, 0.0) + seconds
        phase_records.append(
            {
                "id": phase_id,
                "fixed_seconds": fixed_seconds,
                "demands": demand_records,
                "pipeline_service_seconds": pipeline_seconds,
                "optimistic_overlapped_reference_seconds": phase_floor,
                "fully_serialized_reference_seconds": phase_serial,
                "dependency_aware_planning_reference_seconds": phase_dependency_aware,
                "dependency_aware_planning_basis": planning_basis,
                "ideal_overlapped_seconds": (
                    phase_floor if overlap_status != "ASSUMED_IDEAL" else None
                ),
                "serialized_service_seconds": phase_serial,
                "overlap": {
                    "status": overlap_status,
                    "evidence": overlap_evidence,
                    "claim": (
                        "Distinct pipeline services may use max only as a tight bound "
                        "when overlap, dependency ordering, and material fill/drain are evidenced."
                    ),
                },
                "critical_pipeline": (
                    max(pipeline_seconds, key=pipeline_seconds.get) if pipeline_seconds else "fixed"
                ),
            }
        )

    if demand_count == 0:
        raise RooflineError("workload contains no calibrated resource demand")
    unmapped_raw = require_list(workload.get("unmapped_work"), "workload.unmapped_work")
    unmapped = [
        require_string(item, f"workload.unmapped_work[{index}]")
        for index, item in enumerate(unmapped_raw)
    ]
    mapping_complete = not mapping_issues and not unmapped
    overlap_complete = not assumed_overlap_phases
    dependency_complete = dependency_evidence is not None
    bound_complete = (
        mapping_complete
        and overlap_complete
        and dependency_complete
        and total_fixed_seconds == 0
    )
    bound_kind = (
        "GEOMETRY_AND_DEPENDENCY_QUALIFIED_EMPIRICAL_REFERENCE"
        if bound_complete
        else "PARTIAL_OPTIMISTIC_PEAK_REFERENCE"
    )
    planning_coverage_complete = (
        mapping_complete and dependency_complete and total_fixed_seconds == 0
    )
    if not planning_coverage_complete:
        planning_reference_kind = "PARTIAL_MAPPED_WORK_PLANNING_REFERENCE"
        planning_reference_confidence = "PARTIAL"
    elif conservatively_serialized_phases:
        planning_reference_kind = "CONSERVATIVE_NO_UNPROVEN_OVERLAP_REFERENCE"
        planning_reference_confidence = "CONSERVATIVE"
    else:
        planning_reference_kind = "EVIDENCED_DEPENDENCY_SCHEDULE_REFERENCE"
        planning_reference_confidence = "EVIDENCED"
    useful_work = require_object(workload.get("useful_work"), "workload.useful_work")
    useful_ops = finite_number(useful_work.get("ops", 0), "workload.useful_work.ops", nonnegative=True)
    physical_ops = finite_number(
        useful_work.get("physical_ops", useful_ops),
        "workload.useful_work.physical_ops",
        nonnegative=True,
    )
    if physical_ops < useful_ops:
        raise RooflineError("physical_ops cannot be smaller than useful ops")
    padding_fraction = (physical_ops - useful_ops) / physical_ops if physical_ops else 0.0

    policy = require_object(profile.get("stop_policy"), "profile.stop_policy")
    threshold = float(policy["efficiency_threshold"])
    floor_tolerance = finite_number(
        policy.get("floor_violation_tolerance_fraction"),
        "profile.stop_policy.floor_violation_tolerance_fraction",
        nonnegative=True,
    )
    minimum_rounds = int(
        finite_number(
            policy.get("minimum_measurement_rounds"),
            "profile.stop_policy.minimum_measurement_rounds",
            positive=True,
        )
    )
    if minimum_rounds < MIN_SAMPLES:
        raise RooflineError(f"profile minimum measurement rounds cannot be below {MIN_SAMPLES}")

    measurement = workload.get("measurement")
    measurement_record: dict[str, Any] | None = None
    reference_efficiency: float | None = None
    distance_to_reference: float | None = None
    roofline_efficiency: float | None = None
    headroom: float | None = None
    decision = "ESTIMATE_ONLY"
    reasons: list[str] = []
    if measurement is not None:
        measured = require_object(measurement, "workload.measurement")
        if measured.get("status") != "PASS":
            reasons.append("measurement status is not PASS")
        latencies_raw = require_list(measured.get("latencies_ms"), "workload.measurement.latencies_ms")
        latencies = [
            finite_number(value, "workload.measurement.latencies_ms[]", positive=True)
            for value in latencies_raw
        ]
        if len(latencies) < minimum_rounds:
            reasons.append(f"measurement has {len(latencies)} rounds; needs {minimum_rounds}")
        correct_rounds = int(
            finite_number(
                measured.get("correct_rounds"),
                "workload.measurement.correct_rounds",
                nonnegative=True,
            )
        )
        if correct_rounds != len(latencies):
            reasons.append("correct_rounds does not equal the latency sample count")
        for field in ("output_stable", "artifact_locked", "same_target_profile"):
            if measured.get(field) is not True:
                reasons.append(f"measurement.{field} is not true")
        measured_scope = require_string(measured.get("scope"), "workload.measurement.scope")
        if measured_scope != timing_scope:
            reasons.append("measurement scope does not match workload timing_scope")
        require_sha(measured.get("artifact_sha256"), "workload.measurement.artifact_sha256")
        summary = sample_summary(latencies)
        measured_seconds = float(summary["median"]) * 1e-3
        if measured_seconds <= 0:
            raise RooflineError("measured median must be positive")
        reference_efficiency = total_floor / measured_seconds
        distance_to_reference = 1.0 - reference_efficiency
        if bound_complete:
            roofline_efficiency = reference_efficiency
            headroom = distance_to_reference
        measurement_record = {**measured, "latencies_ms": latencies, "summary_ms": summary}
        if bound_complete and measured_seconds + total_floor * floor_tolerance < total_floor:
            decision = "INVALID"
            reasons.append("measured median is implausibly below the modeled optimistic floor")
        else:
            optimization_state = require_object(
                workload.get("optimization_state"), "workload.optimization_state"
            )
            candidates = require_list(
                optimization_state.get("credible_candidates"),
                "workload.optimization_state.credible_candidates",
            )
            remaining_gain = finite_number(
                optimization_state.get("estimated_remaining_gain_fraction"),
                "workload.optimization_state.estimated_remaining_gain_fraction",
                nonnegative=True,
            )
            noise_floor = finite_number(
                optimization_state.get("noise_floor_fraction"),
                "workload.optimization_state.noise_floor_fraction",
                nonnegative=True,
            )
            if noise_floor > 0.10:
                reasons.append("noise floor exceeds the maximum 10% convergence allowance")
            if unmapped:
                reasons.append("unmapped work remains in the operator ledger")
            if mapping_issues:
                reasons.append(
                    "one or more demands use undeclared or mismatched benchmark characteristics"
                )
            if assumed_overlap_phases:
                reasons.append(
                    "cross-pipeline overlap lacks dependency/timeline evidence in phases: "
                    + ", ".join(assumed_overlap_phases)
                )
            if dependency_evidence is None:
                reasons.append(
                    "declared serial phase order lacks source/graph dependency evidence"
                )
            if total_fixed_seconds > 0:
                reasons.append(
                    "uncalibrated fixed_seconds cannot support STOP_ELIGIBLE"
                )
            if roofline_efficiency is None:
                reasons.append(
                    "the bound is partial, so roofline efficiency and realizable headroom are undefined"
                )
            elif roofline_efficiency < threshold:
                reasons.append(
                    f"roofline efficiency {roofline_efficiency:.6f} is below threshold {threshold:.6f}"
                )
            if candidates:
                reasons.append("credible untested optimization candidates remain")
            if remaining_gain > noise_floor:
                reasons.append("estimated remaining gain exceeds the frozen noise floor")
            if reasons:
                decision = "CONTINUE"
            else:
                decision = "STOP_ELIGIBLE"
    elif stage != "pre-generation":
        reasons.append(f"{stage} requires a matched repeated device measurement")
        decision = "INVALID"

    critical_pipeline = max(
        aggregate_pipeline_seconds, key=aggregate_pipeline_seconds.get
    )
    return {
        "schema_version": 1,
        "kind": "cce-operator-roofline-estimate",
        "status": "PASS" if decision in {"ESTIMATE_ONLY", "STOP_ELIGIBLE", "CONTINUE"} else "FAIL",
        "created_utc": utc_now(),
        "operator_id": operator_id,
        "stage": stage,
        "logic_revision": logic_revision,
        "shape_case": shape_case,
        "target_profile": {"id": workload_profile_id, "manifest_sha256": workload_manifest_sha},
        "timing_scope": timing_scope,
        "profile_input": {"path": str(profile_path), "sha256": sha256_file(profile_path)},
        "workload_input": {"path": str(workload_path), "sha256": sha256_file(workload_path)},
        "phases": phase_records,
        "aggregate_pipeline_service_seconds": aggregate_pipeline_seconds,
        "critical_pipeline": critical_pipeline,
        "bound_kind": bound_kind,
        "bound_completeness": "COMPLETE" if bound_complete else "PARTIAL",
        "mapping": {
            "status": "COMPLETE" if mapping_complete else "PARTIAL",
            "issues": mapping_issues,
        },
        "overlap_model": {
            "status": "EVIDENCED" if overlap_complete else "ASSUMED_IDEAL",
            "assumed_phases": assumed_overlap_phases,
            "dependency_model": "PHASES_SERIALIZE_IN_DECLARED_ORDER",
            "dependency_status": "EVIDENCED" if dependency_complete else "UNDECLARED",
            "dependency_evidence": dependency_evidence,
            "claim": (
                "Phase floors add in declared dependency order. Distinct pipelines use max "
                "only where overlap evidence is supplied; otherwise the value is an optimistic reference."
            ),
        },
        "optimistic_peak_reference_seconds": total_floor,
        "fully_serialized_reference_seconds": total_serial,
        "dependency_aware_planning_reference_seconds": total_dependency_aware,
        "dependency_aware_planning_reference": {
            "seconds": total_dependency_aware,
            "kind": planning_reference_kind,
            "confidence": planning_reference_confidence,
            "coverage_complete": planning_coverage_complete,
            "conservatively_serialized_phases": conservatively_serialized_phases,
            "range_seconds": {
                "optimistic_overlapped": total_floor,
                "fully_serialized": total_serial,
            },
            "claim": (
                "Ordered phases add. A phase uses max only with overlap evidence; "
                "otherwise this planning point conservatively sums its pipelines. "
                "Unmapped work and uncalibrated fixed time make the point partial."
            ),
        },
        "ideal_overlapped_floor_seconds": total_floor if bound_complete else None,
        "serialized_service_seconds": total_serial,
        "uncalibrated_fixed_seconds": total_fixed_seconds,
        "optimistic_reference_overlap_ratio": (
            total_serial / total_floor if total_floor else 1.0
        ),
        "ideal_overlap_ratio": (
            total_serial / total_floor if total_floor and bound_complete else None
        ),
        "useful_work": {
            "ops": useful_ops,
            "physical_ops": physical_ops,
            "padding_fraction": padding_fraction,
        },
        "unmapped_work": unmapped,
        "measurement": measurement_record,
        "mapped_peak_reference_efficiency": reference_efficiency,
        "distance_to_optimistic_reference_fraction": distance_to_reference,
        "roofline_efficiency": roofline_efficiency,
        "headroom_fraction": headroom,
        "headroom_is_realizable_gain": False,
        "critical_pipeline_is_qualified": bound_complete,
        "critical_path": [
            {
                "phase_id": phase["id"],
                "critical_pipeline": phase["critical_pipeline"],
                "optimistic_reference_seconds": phase[
                    "optimistic_overlapped_reference_seconds"
                ],
                "dependency_aware_planning_reference_seconds": phase[
                    "dependency_aware_planning_reference_seconds"
                ],
                "dependency_aware_planning_basis": phase[
                    "dependency_aware_planning_basis"
                ],
                "qualified": bound_complete,
            }
            for phase in phase_records
        ],
        "capacity_ceiling_claim": (
            "The profile contains measured achieved capacities with an optimistic fit "
            "allowance; it is an empirical optimization reference, not a mathematical "
            "or nominal absolute hardware ceiling."
        ),
        "compatibility_fields": {
            "claim": (
                "schema-v1 ideal_overlapped fields are retained for consumers but are null "
                "when characteristic or overlap evidence is incomplete"
            )
        },
        "interpretation": (
            "A partial optimistic peak reference is not the operator's theoretical latency, "
            "and its distance from measured latency is not promised realizable speedup."
            if not bound_complete
            else
            "Even for a qualified empirical reference, headroom is a reference distance, not a promised gain; "
            "a candidate must identify which critical service demand it changes."
        ),
        "stop_decision": {
            "status": decision,
            "efficiency_threshold": threshold,
            "reasons": reasons,
            "claim": (
                "STOP_ELIGIBLE permits a boundary-converged lifecycle conclusion only; "
                "it is not correctness, device, promotion, or release evidence."
            ),
        },
    }


def command_calibrate(args: argparse.Namespace) -> int:
    results_path = Path(args.results).expanduser().resolve()
    results = load_json(results_path, "calibration results")
    profile = calibrate_document(results, results_path)
    write_json(Path(args.output).expanduser().resolve(), profile)
    print(json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def command_estimate(args: argparse.Namespace) -> int:
    profile_path = Path(args.profile).expanduser().resolve()
    workload_path = Path(args.workload).expanduser().resolve()
    profile = load_json(profile_path, "hardware profile")
    workload = load_json(workload_path, "operator workload")
    estimate = estimate_document(profile, workload, profile_path, workload_path)
    write_json(Path(args.output).expanduser().resolve(), estimate)
    print(json.dumps(estimate, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if estimate["status"] == "PASS" else 1


def command_validate_profile(args: argparse.Namespace) -> int:
    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_json(profile_path, "hardware profile")
    validate_hardware_profile(profile)
    print(json.dumps({"status": "PASS", "profile": str(profile_path), "sha256": sha256_file(profile_path)}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Calibrate CCE hardware capacities and estimate operator rooflines."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser("calibrate", help="fit a hardware profile from locked suite results")
    calibrate.add_argument("--results", required=True)
    calibrate.add_argument("--output", required=True)
    calibrate.set_defaults(func=command_calibrate)
    estimate = commands.add_parser("estimate", help="estimate an operator latency floor")
    estimate.add_argument("--profile", required=True)
    estimate.add_argument("--workload", required=True)
    estimate.add_argument("--output", required=True)
    estimate.set_defaults(func=command_estimate)
    validate = commands.add_parser("validate-profile", help="validate a generated hardware profile")
    validate.add_argument("--profile", required=True)
    validate.set_defaults(func=command_validate_profile)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except RooflineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
