"""Summarize the CPro /proc/meminfo samples from one stage and one run."""
import argparse
import csv
import json
from pathlib import Path


def summarize(samples):
    with samples.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2 or rows[0]['stage'] != 'before' or rows[-1]['stage'] != 'after':
        raise ValueError('Expected before and after samples')
    active = rows[1:-1]
    if any(row['stage'] != 'running' for row in active):
        raise ValueError('Unexpected sample stage')
    times = [float(row['uptime_s']) for row in rows]
    intervals = [b - a for a, b in zip(times, times[1:])]
    if any(interval < 0 for interval in intervals):
        raise ValueError('Samples are out of order')
    totals = {int(row['mem_total_kib']) for row in rows}
    if len(totals) != 1 or min(totals) <= 0:
        raise ValueError('Inconsistent device memory total')
    before = int(rows[0]['mem_available_kib'])
    minimum = min((int(row['mem_available_kib']) for row in active), default=None)
    high_water = [int(row['runner_hwm_kib']) for row in active if row['runner_hwm_kib']]
    return dict(total_kib=totals.pop(), available_before_kib=before,
                minimum_available_when_running_kib=minimum, available_drop_kib=(before-minimum if minimum is not None else None),
                available_after_kib=int(rows[-1]['mem_available_kib']), running_samples=len(active),
                nominal_sleep_s=0.25, maximum_sample_gap_s=round(max(intervals),3),
                maximum_observed_runner_hwm_kib=max(high_water, default=None))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('samples', type=Path)
    print(json.dumps(summarize(parser.parse_args().samples), indent=2))
