#!/usr/bin/env python3
"""Parse KirinX90 HiAI .prof captures, map to OMC device tasks, and summarize per-op latency."""
import json
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "compiler"))
from audit_omc import audit_omc


def capture_records(trace: bytes):
    names = {}
    events = []
    timer_hz = set()
    block = struct.Struct("<IIQQ")
    index = 64
    if trace[:4] != b"FORP":
        raise ValueError(f"Bad .prof header: {trace[:4]!r}")
    while index < len(trace):
        magic, kind, stamp, size = block.unpack_from(trace, index)
        if magic != 0x5A5A5A5A:
            raise ValueError(f"Bad block magic {magic:#x} at offset {index}")
        start = index + block.size
        index = start + size
        payload = trace[start:index]
        if kind == 10:
            _, session, task, _, sz = struct.unpack_from("<IIIII", payload)
            if sz != len(payload) - 20 or payload[-1] != 0:
                raise ValueError("Malformed kernel name record in .prof")
            names[session, task] = payload[20:-1].decode()
        elif kind == 5:
            task = struct.unpack_from("<H", payload, 6)[0]
            ticks, session = struct.unpack_from("<QI", payload, 8)
            events.append((session, task, ticks, stamp))
        elif kind == 9:
            source, hz = struct.unpack("<II", payload)
            if source == 1:
                timer_hz.add(hz)
    if index != len(trace) or len(timer_hz) != 1:
        raise ValueError("Truncated .prof or ambiguous timer frequency")
    return names, events, timer_hz.pop()


def main():
    if len(sys.argv) < 3:
        print("Usage: parse_prof.py <prefill.omc> <prof_dir> [layers=40]", file=sys.stderr)
        sys.exit(2)
    omc = Path(sys.argv[1])
    prof_dir = Path(sys.argv[2])
    layers = int(sys.argv[3]) if len(sys.argv) > 3 else 40

    meta = audit_omc(omc, include_tasks=True)
    tasks = meta["device_tasks"]
    profs = [f for f in sorted(prof_dir.glob("*.prof")) if "_client" not in f.name]
    if not profs:
        raise FileNotFoundError(f"No non-client .prof files found in {prof_dir}")
    prof_file = max(profs, key=lambda p: p.stat().st_size)
    names, events, hz = capture_records(prof_file.read_bytes())
    if len(events) % 2 != 0:
        raise ValueError("Unpaired start/end events in .prof")
    num_ev = len(events) // 2
    runs = num_ev // len(tasks) if tasks else 0
    print(f"Prof: {prof_file.name}, tasks_per_run={len(tasks)}, total_events={num_ev}, runs={runs}, hz={hz}")
    if num_ev != runs * len(tasks):
        raise ValueError(f"Event count {num_ev} is not a multiple of OMC tasks {len(tasks)}")

    op_us = defaultdict(float)
    op_calls = Counter()
    node_us = defaultdict(float)
    per_run_us = []
    for r in range(runs):
        r_sum = 0.0
        for t_idx, task in enumerate(tasks):
            ev_i = (r * len(tasks) + t_idx) * 2
            b, e = events[ev_i], events[ev_i + 1]
            if b[:2] != e[:2]:
                raise ValueError(f"Mismatched event pair at run {r}, task {t_idx}")
            us = (e[2] - b[2]) * 1e6 / hz
            kernel = names[b[:2]]
            m = re.fullmatch(r"te_(\w+?)_[a-f0-9]{64}__kernel\d+", kernel)
            fam = m.group(1) if m else kernel
            op_us[fam] += us
            op_calls[fam] += 1
            node_us[(fam, task["node"])] += us
            r_sum += us
        per_run_us.append(r_sum)

    total_us = sum(op_us.values())
    print(f"Total device op time across {runs} runs: {total_us/1000:.2f} ms "
          f"(per-run ms: {[round(x/1000, 2) for x in per_run_us]})")
    proj40_us = 0.0
    print(f"\n{'Op Family':<32} {'Calls':>6} {'Total(ms)':>10} {'Avg(us)':>10} {'Share%':>7} {'Proj40(ms)':>11}")
    print("-" * 82)
    rows = []
    for fam, us in sorted(op_us.items(), key=lambda kv: -kv[1]):
        calls = op_calls[fam]
        if layers == 4:
            f_proj = 0.0
            for (f2, node), nus in node_us.items():
                if f2 != fam:
                    continue
                fl, nl = fam.lower(), node.lower()
                if ("exactlmhead" in fl or "lm_head" in nl
                        or (fl == "x90offsetrmsnorm" and node == "X90OffsetRmsnorm_10")
                        or (fl == "dynamicquant" and node == "DynamicQuant_16")
                        or (fl == "cast" and node == "Cast_1")
                        or (fl == "gatherv2" and node in ("GatherV2", "GatherV2_7"))):
                    scale = 1.0
                else:
                    scale = 10.0
                f_proj += nus * scale
        else:
            f_proj = us
        proj40_us += f_proj
        print(f"{fam:<32} {calls:>6} {us/1000:>10.2f} {us/calls:>10.1f} {100*us/total_us:>6.2f}% {f_proj/1000:>11.2f}")
        rows.append(dict(op=fam, calls=calls, total_ms=round(us / 1000, 3), avg_us=round(us / calls, 2),
                         share_pct=round(100 * us / total_us, 2), proj40_ms=round(f_proj / 1000, 3)))
    print("-" * 82)
    print(f"{'TOTAL':<32} {sum(op_calls.values()):>6} {total_us/1000:>10.2f} {'':>10} 100.00% {proj40_us/1000:>11.2f}")
    out_json = prof_dir / "summary.json"
    out_json.write_text(json.dumps(dict(
        runs=runs, layers=layers, total_ms=total_us / 1000,
        proj40_ms=proj40_us / 1000, per_run_ms=[x / 1000 for x in per_run_us], ops=rows,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
