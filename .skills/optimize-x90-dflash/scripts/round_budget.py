"""Report an observed request's post-first-token round budget at a target throughput."""
import argparse
import json
import math
from pathlib import Path


def round_budget(summary, target_rate):
    if not summary.get('complete') or summary.get('profile_enabled') is not False:
        raise ValueError('Use a completed engine run with profiling disabled.')
    timestamps = summary['timestamps']
    count = summary['generated_tokens']
    if count < 2 or len(timestamps) != count or [r[0] for r in timestamps] != list(range(1, count + 1)):
        raise ValueError('Incomplete emitted-token timestamps.')
    times = [float(r[2]) for r in timestamps]
    if not all(map(math.isfinite, times)) or any(a > b for a, b in zip(times, times[1:])):
        raise ValueError('Invalid emitted-token timestamps.')
    elapsed = times[-1] - times[0]
    rounds = int(summary['calls'])
    if rounds <= 0 or rounds != summary['calls'] or elapsed <= 0 or not math.isfinite(target_rate) or target_rate <= 0:
        raise ValueError('Invalid round count, elapsed time or target rate.')
    emitted_per_round = (count - 1) / rounds
    return dict(post_first_emissions=count-1, rounds=rounds, emitted_per_round=emitted_per_round,
                measured_tok_s=(count-1)*1000/elapsed, observed_ms_per_round=elapsed/rounds,
                budget_ms_per_round=emitted_per_round*1000/target_rate,
                target_tok_s=target_rate)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--target-tok-s', type=float, required=True)
    args = parser.parse_args()
    print(json.dumps(round_budget(json.loads(args.summary.read_text()),args.target_tok_s),indent=2))
