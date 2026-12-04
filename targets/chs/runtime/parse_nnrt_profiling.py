#!/usr/bin/env python3
"""Validate and normalize HIAI NNRT model/op profiling CSV artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any


MODEL_HEADER = ("item event", "enter time", "total time(us)")
OP_HEADER = ("op name", "start time", "total time(us)", "device type")
REQUIRED_MODEL_EVENTS = (
    "load begin",
    "load end",
    "inference begin",
    "inference end",
    "unload begin",
    "unload end",
)
OP_TYPE_RE = re.compile(r"^(?P<node>.+)\((?P<op_type>[^()]*)\)$")


class ProfileCsvError(RuntimeError):
    """A profiling CSV is malformed or incomplete."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean_row(row: list[str]) -> tuple[str, ...]:
    return tuple(value.strip() for value in row)


def read_rows(path: Path, expected_header: tuple[str, ...]) -> list[tuple[str, ...]]:
    if not path.is_file() or path.stat().st_size == 0:
        raise ProfileCsvError(f"profiling CSV is missing or empty: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        rows = [clean_row(row) for row in reader if any(value.strip() for value in row)]
    if not rows:
        raise ProfileCsvError(f"profiling CSV has no rows: {path}")
    if rows[0] != expected_header:
        raise ProfileCsvError(
            f"unexpected CSV header in {path}: expected={expected_header} actual={rows[0]}"
        )
    width = len(expected_header)
    for index, row in enumerate(rows[1:], start=2):
        if len(row) != width:
            raise ProfileCsvError(
                f"CSV row {index} in {path} has {len(row)} columns, expected {width}"
            )
    return rows[1:]


def parse_nonnegative_us(value: str, path: Path, row_number: int) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise ProfileCsvError(
            f"invalid integer duration at {path}:{row_number}: {value!r}"
        ) from exc
    if parsed < 0:
        raise ProfileCsvError(f"negative duration at {path}:{row_number}: {parsed}")
    return parsed


def parse_clock_us(value: str) -> int | None:
    match = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2})\.(\d{1,6})", value)
    if not match:
        return None
    hour, minute, second, fraction = match.groups()
    microseconds = int(fraction.ljust(6, "0"))
    return (
        ((int(hour) * 60 + int(minute)) * 60 + int(second)) * 1_000_000
        + microseconds
    )


def unwrap_clock(value: int, reference: int) -> int:
    day_us = 24 * 60 * 60 * 1_000_000
    while value < reference:
        value += day_us
    return value


def parse_model_csv(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    rows = read_rows(path, MODEL_HEADER)
    events: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for index, (name, enter_time, duration) in enumerate(rows, start=2):
        if not name or not enter_time:
            raise ProfileCsvError(f"blank model event field at {path}:{index}")
        if name in by_name:
            raise ProfileCsvError(f"duplicate model event {name!r} in {path}")
        record = {
            "event": name,
            "enter_time_raw": enter_time,
            "total_us": parse_nonnegative_us(duration, path, index),
        }
        events.append(record)
        by_name[name] = record
    missing = [name for name in REQUIRED_MODEL_EVENTS if name not in by_name]
    if missing:
        raise ProfileCsvError(f"model profiling CSV is missing events: {missing}")
    return events, by_name


def parse_operator_csv(path: Path) -> list[dict[str, Any]]:
    rows = read_rows(path, OP_HEADER)
    if not rows:
        raise ProfileCsvError(f"operator profiling CSV has no operator rows: {path}")
    operators: list[dict[str, Any]] = []
    for index, (name, start_time, duration, device_type) in enumerate(rows, start=2):
        if not name or not start_time or not device_type:
            raise ProfileCsvError(f"blank operator field at {path}:{index}")
        parsed_name = OP_TYPE_RE.fullmatch(name)
        total_us = parse_nonnegative_us(duration, path, index)
        operators.append(
            {
                "index": index - 1,
                "name": name,
                "node_name": parsed_name.group("node") if parsed_name else name,
                "operator_type": parsed_name.group("op_type") if parsed_name else "unknown",
                "start_time_raw": start_time,
                "total_us": total_us,
                "total_ms": total_us / 1000.0,
                "device_type": device_type,
            }
        )
    return operators


def aggregate(operators: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, Any]] = {}
    for operator in operators:
        value = str(operator[key])
        record = grouped.setdefault(value, {key: value, "count": 0, "total_us": 0})
        record["count"] += 1
        record["total_us"] += operator["total_us"]
    result = sorted(grouped.values(), key=lambda item: (-item["total_us"], item[key]))
    for record in result:
        record["total_ms"] = record["total_us"] / 1000.0
    return result


def build_optimization_analysis(
    operators: list[dict[str, Any]],
    inference_us: int,
    operator_total_us: int,
    coverage_target_percent: float = 80.0,
) -> dict[str, Any]:
    ranked_types = aggregate(operators, "operator_type")
    cumulative_us = 0
    candidates: list[dict[str, Any]] = []
    for rank, record in enumerate(ranked_types, start=1):
        cumulative_us += record["total_us"]
        enriched = {
            **record,
            "rank": rank,
            "operator_sum_percent": (
                record["total_us"] / operator_total_us * 100.0
                if operator_total_us
                else None
            ),
            "model_inference_percent": (
                record["total_us"] / inference_us * 100.0 if inference_us else None
            ),
            "cumulative_operator_sum_percent": (
                cumulative_us / operator_total_us * 100.0
                if operator_total_us
                else None
            ),
            "representative_nodes": [
                operator["node_name"]
                for operator in sorted(
                    (
                        item
                        for item in operators
                        if item["operator_type"] == record["operator_type"]
                    ),
                    key=lambda item: (-item["total_us"], item["index"]),
                )[:3]
            ],
        }
        if operator_total_us and (
            not candidates
            or candidates[-1]["cumulative_operator_sum_percent"]
            < coverage_target_percent
        ):
            candidates.append(enriched)

    return {
        "selection_basis": "operator_type total_us Pareto ranking",
        "coverage_target_percent": coverage_target_percent,
        "prioritized_candidates": candidates,
        "claim_boundary": (
            "Candidates are ranked by measured duration contribution, not by critical "
            "path, overlap, utilization, or predicted speedup. Confirm graph mapping and "
            "diagnose one bounded operator or fused region before changing code."
        ),
        "next_step_protocol": [
            "Freeze the passing full-model OMC, ordered inputs, output comparator, target profile, and profiling artifacts.",
            "Choose the highest-ranked bounded operator type; when it repeats, verify that the nodes share one implementation before treating it as one optimization target.",
            "Create a matched single-operator or fused-region baseline, record hardware_reference_policy, and use develop-custom-operators plus cce-operator-optimization-patterns for measured diagnosis and bounded exact experiments.",
            "After promotion, rebuild the complete OMC and repeat correctness, a fresh-process NNRT latency distribution with per-sample output proofs, and the one-call HIAI operator profile; accept only a measured end-to-end improvement without hotspot displacement regression.",
        ],
    }


def timestamps_within_inference(
    model_by_name: dict[str, dict[str, Any]], operators: list[dict[str, Any]]
) -> bool | None:
    begin = parse_clock_us(model_by_name["inference begin"]["enter_time_raw"])
    end = parse_clock_us(model_by_name["inference end"]["enter_time_raw"])
    starts = [parse_clock_us(operator["start_time_raw"]) for operator in operators]
    if begin is None or end is None or any(value is None for value in starts):
        return None
    end = unwrap_clock(end, begin)
    unwrapped = [unwrap_clock(int(value), begin) for value in starts]
    return all(begin <= value <= end for value in unwrapped)


def build_summary(model_csv: Path, op_csv: Path) -> dict[str, Any]:
    model_events, model_by_name = parse_model_csv(model_csv)
    operators = parse_operator_csv(op_csv)
    inference_us = model_by_name["inference end"]["total_us"]
    operator_total_us = sum(operator["total_us"] for operator in operators)
    timestamp_check = timestamps_within_inference(model_by_name, operators)
    return {
        "schema_version": 1,
        "status": "PASS",
        "sources": {
            "model_csv": {
                "path": str(model_csv.resolve()),
                "bytes": model_csv.stat().st_size,
                "sha256": sha256_file(model_csv),
            },
            "op_csv": {
                "path": str(op_csv.resolve()),
                "bytes": op_csv.stat().st_size,
                "sha256": sha256_file(op_csv),
            },
        },
        "model_events": model_events,
        "model_summary": {
            "load_us": model_by_name["load end"]["total_us"],
            "inference_us": inference_us,
            "unload_us": model_by_name["unload end"]["total_us"],
        },
        "operator_summary": {
            "count": len(operators),
            "total_us": operator_total_us,
            "total_ms": operator_total_us / 1000.0,
            "inference_coverage_percent": (
                operator_total_us / inference_us * 100.0 if inference_us else None
            ),
            "unattributed_us": inference_us - operator_total_us,
            "by_operator_type": aggregate(operators, "operator_type"),
            "by_device_type": aggregate(operators, "device_type"),
            "top_by_duration": sorted(
                operators, key=lambda item: (-item["total_us"], item["index"])
            )[:10],
        },
        "optimization_analysis": build_optimization_analysis(
            operators, inference_us, operator_total_us
        ),
        "operators": operators,
        "timestamp_validation": {
            "operator_starts_within_model_inference_window": timestamp_check,
            "claim": (
                "Use total_us for per-operator attribution. Do not infer execution order, "
                "serialization, or overlap from start_time_raw unless this check is true and "
                "a matching vendor timing contract is retained."
            ),
        },
    }


def write_normalized_csv(path: Path, operators: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "index",
                "node_name",
                "operator_type",
                "total_us",
                "total_ms",
                "device_type",
                "start_time_raw",
            )
        )
        for operator in operators:
            writer.writerow(
                (
                    operator["index"],
                    operator["node_name"],
                    operator["operator_type"],
                    operator["total_us"],
                    f"{operator['total_ms']:.6f}",
                    operator["device_type"],
                    operator["start_time_raw"],
                )
            )


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model-csv", type=Path, required=True)
    result.add_argument("--op-csv", type=Path, required=True)
    result.add_argument("--json-out", type=Path)
    result.add_argument("--normalized-csv", type=Path)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        summary = build_summary(args.model_csv.resolve(), args.op_csv.resolve())
        if args.normalized_csv:
            write_normalized_csv(args.normalized_csv.resolve(), summary["operators"])
        payload = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if args.json_out:
            args.json_out.resolve().parent.mkdir(parents=True, exist_ok=True)
            args.json_out.resolve().write_text(payload, encoding="utf-8")
        print(payload, end="")
        return 0
    except (OSError, ProfileCsvError) as exc:
        print(f"ERROR: {exc}", file=__import__("sys").stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
