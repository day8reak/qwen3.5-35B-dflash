#!/usr/bin/env python3
"""KirinX90 (dav-l300) instruction-level pipeline waveform & swimlane analyzer.

Parses CAModel / `msprof op simulator` dump logs:
  - core0.cubecore0.ccu_log.dump
  - core0.cubecore0.instr_popped_log.dump / instr_log.dump
  - core0.veccore0.instr_popped_log.dump / instr_log.dump
  - optional ELF (`aicore_binary.o` or extracted `.omc` ELF) via `llvm-objdump -d -l`

Outputs:
  1. Per-pipe utilization, overlap, active span, execution & queue-wait statistics
  2. Top CCU stall hotspots (WAIT_FLAG / BAR / ISSQUE_FULL / HAZARD) mapped to asm + C++ file:line
  3. Top pipeline bubbles on the dominant bottleneck pipe with root-cause attribution
  4. Terminal ASCII multi-pipe swimlane waveform (+ optional zoomed window)
  5. Optional Chrome Trace / Perfetto JSON (`--json swimlane.json`)
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
from collections import defaultdict


PIPE_ORDER = [
    "MTE2",
    "MTE1",
    "CUBE",
    "FIXP",
    "MTE3",
    "RVECEX",
    "RVECLD",
    "RVECST",
    "VF_LAUNCH",
    "CCU_STALL",
    "SCALAR",
]

DENSITY_CHARS = " ░▒▓█"


def find_dump_dir(path: str) -> str:
    if os.path.isfile(os.path.join(path, "core0.cubecore0.ccu_log.dump")):
        return path
    for sub in ("dump", "device0/*/0/dump", "OPPROF_*/dump", "OPPROF_*/device0/*/0/dump"):
        matches = sorted(glob.glob(os.path.join(path, sub)))
        for m in matches:
            if os.path.isfile(os.path.join(m, "core0.cubecore0.ccu_log.dump")):
                return m
    raise FileNotFoundError(f"No core0.cubecore0.ccu_log.dump found under {path}")


def find_llvm_objdump() -> str | None:
    candidates = [shutil.which("llvm-objdump")]
    for env_key in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME"):
        base = os.environ.get(env_key)
        if base:
            candidates.append(os.path.join(base, "bin", "llvm-objdump"))
    candidates.extend([
        os.path.expanduser("~/.local/share/cann-x90/9.3.0/Ascend/cann-9.3.0/bin/llvm-objdump"),
        "/usr/local/Ascend/ascend-toolkit/latest/bin/llvm-objdump",
    ])
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    return None


def parse_objdump(elf_path: str) -> dict[int, tuple[str, str]]:
    """Return dict: pc_offset -> (asm_mnemonic, src_file:line)."""
    objdump = find_llvm_objdump()
    if not objdump or not elf_path or not os.path.isfile(elf_path):
        return {}
    try:
        out = subprocess.check_output(
            [objdump, "-d", "-l", elf_path],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return {}

    pc_map: dict[int, tuple[str, str]] = {}
    cur_src = ""
    re_src = re.compile(r"^(/[^\s:]+:\d+)\s*$")
    re_ins = re.compile(r"^\s*([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{2}\s+|[0-9a-fA-F]{8}\s+)+(.+?)\s*$")
    for line in out.splitlines():
        m_src = re_src.match(line.strip())
        if m_src:
            raw = m_src.group(1)
            parts = raw.split("/")
            cur_src = "/".join(parts[-2:]) if len(parts) >= 2 else raw
            continue
        m_ins = re_ins.match(line)
        if m_ins:
            off = int(m_ins.group(1), 16)
            asm = re.sub(r"\s+", " ", m_ins.group(2)).strip()
            pc_map[off] = (asm, cur_src)
    return pc_map


def parse_instr_pipe_log(path: str) -> dict[str, list[int]]:
    """Parse instr_popped_log.dump or instr_log.dump -> pipe -> list of ticks."""
    res: dict[str, list[int]] = defaultdict(list)
    if not os.path.isfile(path):
        return res
    re_line = re.compile(r"\[(\d+)\]\s+\(PC:\s*0x[0-9a-fA-F]+\)\s+([A-Z0-9_]+)")
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = re_line.search(line)
            if m:
                res[m.group(2)].append(int(m.group(1)))
    return res


def parse_ccu_log(path: str):
    """Parse core0.cubecore0.ccu_log.dump.

    Returns:
      base_pc: int
      total_ticks: int
      pushed: dict[pipe, list[dict(issue_tick, name, pc, id)]]
      stalls: list[dict(start, end, dur, reason, name, pc, id)]
    """
    re_issue = re.compile(
        r"\[info\]\s+(\d+):\s+\[ISSUE INSTR\]\s+instr\.name=(\S+)\s+instr\.pc=0x([0-9a-fA-F]+)\s+instr\.id=(\d+)"
    )
    re_exec = re.compile(
        r"\[info\]\s+(\d+):\s+\[EXECUTE INSTR\]\s+instr\.name=(\S+)\s+instr\.pc=0x([0-9a-fA-F]+)\s+instr\.id=(\d+)"
    )
    re_push = re.compile(
        r"\[info\]\s+(\d+):\s+ccu push instr to que success,\s+instr name:(\S+),\s+instr pipe:([A-Z0-9_]+)\."
    )
    re_issfull = re.compile(
        r"\[info\]\s+(\d+):\s+issque full ccu push instr to que failed,\s+instr name:(\S+),\s+instr pipe:([A-Z0-9_]+)"
    )

    min_pc = None
    max_tick = 0
    active_issue: dict[int, list] = {}
    last_issue_id: int | None = None
    last_exec: tuple[int, str, int, int] | None = None

    pushed: dict[str, list[dict]] = defaultdict(list)
    stalls: list[dict] = []

    with open(path, "r", errors="replace") as f:
        for line in f:
            if "[ISSUE INSTR]" in line:
                m = re_issue.search(line)
                if m:
                    tick = int(m.group(1))
                    name = m.group(2)
                    pc = int(m.group(3), 16)
                    iid = int(m.group(4))
                    if tick > max_tick:
                        max_tick = tick
                    if min_pc is None or pc < min_pc:
                        min_pc = pc
                    rec = active_issue.get(iid)
                    if rec is None:
                        default_reason = (
                            "WAIT_FLAG" if name == "WAIT_FLAG"
                            else ("BAR" if name == "BAR" else "ISSUE_STALL")
                        )
                        active_issue[iid] = [tick, tick, name, pc, default_reason]
                    else:
                        rec[1] = tick
                    last_issue_id = iid
                elif "general hazard failed" in line and last_issue_id is not None:
                    rec = active_issue.get(last_issue_id)
                    if rec is not None and rec[4] == "ISSUE_STALL":
                        rec[4] = "HAZARD"
                continue

            if "issque full" in line:
                m = re_issfull.search(line)
                if m and last_issue_id is not None:
                    tick = int(m.group(1))
                    if tick > max_tick:
                        max_tick = tick
                    rec = active_issue.get(last_issue_id)
                    if rec is not None:
                        rec[1] = tick
                        rec[4] = f"ISSQUE_FULL:{m.group(3)}"
                continue

            if "[EXECUTE INSTR]" in line:
                m = re_exec.search(line)
                if m:
                    tick = int(m.group(1))
                    name = m.group(2)
                    pc = int(m.group(3), 16)
                    iid = int(m.group(4))
                    if tick > max_tick:
                        max_tick = tick
                    last_exec = (tick, name, pc, iid)
                    rec = active_issue.pop(iid, None)
                    if rec is not None:
                        dur = rec[1] - rec[0]
                        if dur >= 1:
                            stalls.append({
                                "start": rec[0],
                                "end": rec[1],
                                "dur": dur,
                                "reason": rec[4],
                                "name": rec[2],
                                "pc": rec[3],
                                "id": iid,
                            })
                continue

            if "ccu push instr to que success" in line:
                m = re_push.search(line)
                if m:
                    tick = int(m.group(1))
                    name = m.group(2)
                    pipe = m.group(3)
                    if tick > max_tick:
                        max_tick = tick
                    pc = last_exec[2] if last_exec and last_exec[1] == name else 0
                    iid = last_exec[3] if last_exec and last_exec[1] == name else -1
                    pushed[pipe].append({
                        "issue_tick": tick,
                        "name": name,
                        "pc": pc,
                        "id": iid,
                    })
                continue

    for iid, rec in active_issue.items():
        dur = rec[1] - rec[0]
        if dur >= 1:
            stalls.append({
                "start": rec[0],
                "end": rec[1],
                "dur": dur,
                "reason": rec[4],
                "name": rec[2],
                "pc": rec[3],
                "id": iid,
            })

    stalls.sort(key=lambda x: x["start"])
    base_pc = (min_pc & ~0xFFF) if min_pc is not None else 0
    return base_pc, max_tick, pushed, stalls


def merge_intervals(intervals: list[tuple[int, int]], max_gap: int = 0) -> list[tuple[int, int]]:
    if not intervals:
        return []
    iv = sorted(intervals)
    merged = [iv[0]]
    for s, e in iv[1:]:
        ps, pe = merged[-1]
        if s <= pe + max_gap:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def pair_pipe_events(
    pipe: str,
    popped: list[int],
    retired: list[int],
    pushed: list[dict] | None,
    base_pc: int,
    pc_map: dict[int, tuple[str, str]],
) -> list[dict]:
    n = min(len(popped), len(retired))
    events = []
    for i in range(n):
        s = popped[i]
        e = retired[i]
        if e < s:
            e = s + 1
        meta = pushed[i] if (pushed and i < len(pushed)) else None
        pc = meta["pc"] if meta else 0
        off = (pc - base_pc) if (pc >= base_pc and pc != 0) else 0
        asm, src = pc_map.get(off, ("", ""))
        issue = meta["issue_tick"] if meta else s
        name = meta["name"] if meta else pipe
        events.append({
            "pipe": pipe,
            "start": s,
            "end": e,
            "dur": max(1, e - s),
            "issue": issue,
            "qwait": max(0, s - issue),
            "name": name,
            "pc_off": off,
            "asm": asm,
            "src": src,
        })
    return events


def render_ascii_swimlane(
    pipe_intervals: dict[str, list[tuple[int, int]]],
    t0: int,
    t1: int,
    width: int = 100,
) -> str:
    span = max(1, t1 - t0)
    bin_w = span / width
    lines = []
    lines.append(f"Pipeline Swimlane [{t0:,} .. {t1:,}] ({span:,} ticks, ~{bin_w:.0f} ticks/col)")
    ruler = [" "] * width
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        pos = min(width - 1, int(frac * (width - 1)))
        ruler[pos] = "|"
    lines.append(f"{'PIPE':<10} " + "".join(ruler))
    tick_hdr = (
        f"{t0:<12,}"
        + f"{int(t0 + 0.25 * span):^25,}"
        + f"{int(t0 + 0.50 * span):^25,}"
        + f"{int(t0 + 0.75 * span):^25,}"
        + f"{t1:>13,}"
    )
    lines.append(f"{'ticks':<10} " + tick_hdr[:width])

    for pipe in PIPE_ORDER:
        ivs = pipe_intervals.get(pipe, [])
        if not ivs:
            continue
        merged = merge_intervals(ivs)
        cols = [0.0] * width
        for s, e in merged:
            if e <= t0 or s >= t1:
                continue
            cs = max(s, t0)
            ce = min(e, t1)
            b0 = int((cs - t0) / bin_w)
            b1 = min(width - 1, int((ce - t0) / bin_w))
            for b in range(b0, b1 + 1):
                bs = t0 + b * bin_w
                be = bs + bin_w
                ov = max(0.0, min(ce, be) - max(cs, bs))
                cols[b] += ov / bin_w
        bar = []
        active_in_win = 0.0
        for occ in cols:
            occ = min(1.0, occ)
            active_in_win += occ * bin_w
            if occ <= 0.001:
                bar.append(" ")
            elif occ < 0.25:
                bar.append(DENSITY_CHARS[1])
            elif occ < 0.50:
                bar.append(DENSITY_CHARS[2])
            elif occ < 0.80:
                bar.append(DENSITY_CHARS[3])
            else:
                bar.append(DENSITY_CHARS[4])
        pct = 100.0 * active_in_win / span
        lines.append(f"{pipe:<10} {''.join(bar)} {pct:5.1f}%")
    return "\n".join(lines)


def write_chrome_trace(
    out_path: str,
    pipe_events: dict[str, list[dict]],
    vec_merged: dict[str, list[tuple[int, int]]],
    stalls: list[dict],
    base_pc: int,
    pc_map: dict[int, tuple[str, str]],
    scalar_merged: list[tuple[int, int]],
):
    trace_events = []
    pid = 1
    trace_events.append({"name": "process_name", "ph": "M", "pid": pid, "args": {"name": "KirinX90 Core0"}})

    tid_map = {name: i + 1 for i, name in enumerate(PIPE_ORDER)}
    for name, tid in tid_map.items():
        trace_events.append({
            "name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}
        })
        trace_events.append({
            "name": "thread_sort_index", "ph": "M", "pid": pid, "tid": tid, "args": {"sort_index": tid}
        })

    for pipe in ("MTE2", "MTE1", "CUBE", "FIXP", "MTE3", "VF_LAUNCH"):
        tid = tid_map[pipe]
        for ev in pipe_events.get(pipe, []):
            label = ev["name"]
            if ev["src"]:
                label = f"{label} ({ev['src']})"
            trace_events.append({
                "name": label,
                "cat": pipe,
                "ph": "X",
                "ts": ev["start"],
                "dur": ev["dur"],
                "pid": pid,
                "tid": tid,
                "args": {
                    "pc_off": f"0x{ev['pc_off']:x}",
                    "asm": ev["asm"],
                    "src": ev["src"],
                    "issue_tick": ev["issue"],
                    "queue_wait_cycles": ev["qwait"],
                    "exec_cycles": ev["dur"],
                },
            })

    for pipe in ("RVECEX", "RVECLD", "RVECST"):
        tid = tid_map[pipe]
        for s, e in vec_merged.get(pipe, []):
            trace_events.append({
                "name": pipe,
                "cat": pipe,
                "ph": "X",
                "ts": s,
                "dur": max(1, e - s),
                "pid": pid,
                "tid": tid,
            })

    tid = tid_map["CCU_STALL"]
    for st in stalls:
        if st["dur"] < 5:
            continue
        off = (st["pc"] - base_pc) if (st["pc"] >= base_pc and st["pc"] != 0) else 0
        asm, src = pc_map.get(off, ("", ""))
        label = f"{st['reason']}:{st['name']}"
        if src:
            label = f"{label} ({src})"
        trace_events.append({
            "name": label,
            "cat": st["reason"],
            "ph": "X",
            "ts": st["start"],
            "dur": st["dur"],
            "pid": pid,
            "tid": tid,
            "args": {
                "pc_off": f"0x{off:x}",
                "asm": asm,
                "src": src,
                "stall_cycles": st["dur"],
            },
        })

    tid = tid_map["SCALAR"]
    for s, e in scalar_merged:
        trace_events.append({
            "name": "SCALAR",
            "cat": "SCALAR",
            "ph": "X",
            "ts": s,
            "dur": max(1, e - s),
            "pid": pid,
            "tid": tid,
        })

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"displayTimeUnit": "ns", "traceEvents": trace_events}, f)
    print(f"\nWrote Chrome/Perfetto swimlane JSON ({len(trace_events):,} events): {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Analyze KirinX90 CAModel / msprof simulator instruction logs.")
    ap.add_argument("path", help="OPPROF_* dir, dump/ dir, or CAMODEL_LOG_PATH dir")
    ap.add_argument("--elf", default=None, help="Path to kernel ELF (.o) with debug info for pc->asm/line mapping")
    ap.add_argument("--json", default=None, help="Output Chrome Trace / Perfetto JSON swimlane path")
    ap.add_argument("--zoom", default=None, help="Optional tick window START:END for zoomed swimlane + event dump")
    ap.add_argument("--width", type=int, default=100, help="ASCII swimlane width (default 100)")
    ap.add_argument("--bubble-pipe", default="AUTO", help="Pipe to inspect bubbles on (AUTO|MTE2|CUBE|RVECEX|...)")
    ap.add_argument("--top-stalls", type=int, default=12, help="Number of top stall hotspots to print")
    ap.add_argument("--top-bubbles", type=int, default=8, help="Number of top bubbles to print")
    args = ap.parse_args()

    dump_dir = find_dump_dir(args.path)
    elf_path = args.elf
    if elf_path is None:
        cand = os.path.join(dump_dir, "aicore_binary.o")
        if os.path.isfile(cand):
            elf_path = cand
    pc_map = parse_objdump(elf_path) if elf_path else {}

    ccu_path = os.path.join(dump_dir, "core0.cubecore0.ccu_log.dump")
    cube_pop = parse_instr_pipe_log(os.path.join(dump_dir, "core0.cubecore0.instr_popped_log.dump"))
    cube_ret = parse_instr_pipe_log(os.path.join(dump_dir, "core0.cubecore0.instr_log.dump"))
    vec_pop = parse_instr_pipe_log(os.path.join(dump_dir, "core0.veccore0.instr_popped_log.dump"))
    vec_ret = parse_instr_pipe_log(os.path.join(dump_dir, "core0.veccore0.instr_log.dump"))

    base_pc, ccu_max_tick, pushed, stalls = parse_ccu_log(ccu_path)

    all_ticks = [ccu_max_tick]
    for d in (cube_ret, vec_ret):
        for lst in d.values():
            if lst:
                all_ticks.append(lst[-1])
    total_ticks = max(all_ticks) if all_ticks else 1

    pipe_events: dict[str, list[dict]] = {}
    pipe_intervals: dict[str, list[tuple[int, int]]] = {}

    for pipe in ("MTE2", "MTE1", "CUBE", "FIXP", "MTE3"):
        evs = pair_pipe_events(
            pipe, cube_pop.get(pipe, []), cube_ret.get(pipe, []), pushed.get(pipe, []), base_pc, pc_map
        )
        pipe_events[pipe] = evs
        pipe_intervals[pipe] = [(e["start"], e["end"]) for e in evs]

    vf_evs = pair_pipe_events(
        "VF_LAUNCH", vec_pop.get("PUSHQ", []), vec_ret.get("PUSHQ", []), None, base_pc, pc_map
    )
    pipe_events["VF_LAUNCH"] = vf_evs
    pipe_intervals["VF_LAUNCH"] = [(e["start"], e["end"]) for e in vf_evs]

    vec_merged: dict[str, list[tuple[int, int]]] = {}
    for pipe in ("RVECEX", "RVECLD", "RVECST"):
        evs = pair_pipe_events(pipe, vec_pop.get(pipe, []), vec_ret.get(pipe, []), None, base_pc, pc_map)
        pipe_events[pipe] = evs
        ivs = [(e["start"], e["end"]) for e in evs]
        pipe_intervals[pipe] = ivs
        vec_merged[pipe] = merge_intervals(ivs, max_gap=12)

    sc_evs = pair_pipe_events("SCALAR", cube_pop.get("SCALAR", []), cube_ret.get("SCALAR", []), None, base_pc, pc_map)
    pipe_events["SCALAR"] = sc_evs
    pipe_intervals["SCALAR"] = [(e["start"], e["end"]) for e in sc_evs]
    scalar_merged = merge_intervals(pipe_intervals["SCALAR"], max_gap=16)

    pipe_intervals["CCU_STALL"] = [(st["start"], st["end"]) for st in stalls if st["dur"] >= 2]

    print("=" * 108)
    print(f"KirinX90 Pipeline Waveform Analysis | dump={dump_dir}")
    if elf_path:
        print(f"ELF={elf_path} (mapped {len(pc_map):,} PCs, base_pc=0x{base_pc:x})")
    print(f"Total simulated ticks: {total_ticks:,}  (~{total_ticks / 1000.0:.2f} us @ 1.0 GHz)")
    print("=" * 108)
    print(
        f"{'PIPE':<10} {'COUNT':>7} {'ACTIVE_CYC':>11} {'UTIL%':>7} "
        f"{'SPAN_START':>10} {'SPAN_END':>10} {'SPAN_UTIL%':>10} {'AVG_EXEC':>9} {'AVG_QWAIT':>10}"
    )
    print("-" * 108)

    async_pipes = ("MTE2", "MTE1", "CUBE", "FIXP", "MTE3", "RVECEX", "RVECLD", "RVECST")
    pipe_util = {}
    first_async = total_ticks
    last_async = 0
    for pipe in PIPE_ORDER:
        ivs = pipe_intervals.get(pipe, [])
        if not ivs:
            continue
        merged = merge_intervals(ivs)
        active = sum(e - s for s, e in merged)
        util = 100.0 * active / total_ticks
        s0, s1 = merged[0][0], merged[-1][1]
        span_util = 100.0 * active / max(1, s1 - s0)
        evs = pipe_events.get(pipe, [])
        cnt = len(evs) if evs else len(ivs)
        avg_exec = (sum(e["dur"] for e in evs) / len(evs)) if evs else (active / max(1, cnt))
        avg_qwait = (
            (sum(e["qwait"] for e in evs) / len(evs))
            if (evs and pipe in ("MTE2", "MTE1", "CUBE", "FIXP", "MTE3"))
            else 0.0
        )
        if pipe in async_pipes:
            pipe_util[pipe] = util
            first_async = min(first_async, s0)
            last_async = max(last_async, s1)
        print(
            f"{pipe:<10} {cnt:>7,} {active:>11,} {util:>6.1f}% "
            f"{s0:>10,} {s1:>10,} {span_util:>9.1f}% {avg_exec:>9.1f} {avg_qwait:>10.1f}"
        )

    if last_async > first_async:
        startup = first_async
        steady = last_async - first_async
        tail = total_ticks - last_async
        print("-" * 108)
        print(
            f"Phase Breakdown: Startup [0..{first_async:,}] = {startup:,} ({100 * startup / total_ticks:.1f}%) | "
            f"Active [{first_async:,}..{last_async:,}] = {steady:,} ({100 * steady / total_ticks:.1f}%) | "
            f"Tail [{last_async:,}..{total_ticks:,}] = {tail:,} ({100 * tail / total_ticks:.1f}%)"
        )

    print("\n" + "=" * 108)
    print(f"Top {args.top_stalls} CCU Stall Hotspots (WAIT_FLAG / BAR / ISSQUE_FULL / HAZARD)")
    print("=" * 108)
    stall_agg: dict[tuple, list] = defaultdict(lambda: [0, 0, 0])
    for st in stalls:
        off = (st["pc"] - base_pc) if (st["pc"] >= base_pc and st["pc"] != 0) else 0
        key = (st["reason"], st["name"], off)
        a = stall_agg[key]
        a[0] += st["dur"]
        a[1] += 1
        if st["dur"] > a[2]:
            a[2] = st["dur"]
    ranked_stalls = sorted(stall_agg.items(), key=lambda kv: -kv[1][0])
    print(f"{'STALL_CYC':>10} {'%TOT':>6} {'HITS':>6} {'MAX':>8} {'REASON':<18} {'PC_OFF':>8}  ASM / SOURCE")
    print("-" * 108)
    for (reason, name, off), (tot, hits, mx) in ranked_stalls[: args.top_stalls]:
        asm, src = pc_map.get(off, (name, ""))
        loc = f"{asm}  @ {src}" if src else asm
        print(f"{tot:>10,} {100 * tot / total_ticks:>5.1f}% {hits:>6,} {mx:>8,} {reason:<18} 0x{off:06x}  {loc[:62]}")

    bpipe = args.bubble_pipe.upper()
    if bpipe == "AUTO":
        bpipe = max(pipe_util.items(), key=lambda kv: kv[1])[0] if pipe_util else "MTE2"
    b_merged = merge_intervals(pipe_intervals.get(bpipe, []))
    if len(b_merged) >= 2:
        gaps = []
        if b_merged[0][0] > 500:
            gaps.append((0, b_merged[0][0], b_merged[0][0]))
        for i in range(len(b_merged) - 1):
            g0, g1 = b_merged[i][1], b_merged[i + 1][0]
            if g1 - g0 > 100:
                gaps.append((g0, g1, g1 - g0))
        if total_ticks - b_merged[-1][1] > 500:
            gaps.append((b_merged[-1][1], total_ticks, total_ticks - b_merged[-1][1]))
        gaps.sort(key=lambda x: -x[2])

        print("\n" + "=" * 108)
        print(f"Top {args.top_bubbles} Idle Bubbles on Dominant Pipe [{bpipe}] (total_gap={sum(g[2] for g in gaps):,} ticks)")
        print("=" * 108)
        for g0, g1, dur in gaps[: args.top_bubbles]:
            busy = []
            for p in async_pipes:
                if p == bpipe:
                    continue
                ov = sum(max(0, min(e, g1) - max(s, g0)) for s, e in merge_intervals(pipe_intervals.get(p, [])))
                if ov > 0.1 * dur:
                    busy.append(f"{p}:{100 * ov / dur:.0f}%")
            top_st = None
            top_st_ov = 0
            for st in stalls:
                ov = max(0, min(st["end"], g1) - max(st["start"], g0))
                if ov > top_st_ov:
                    top_st_ov = ov
                    top_st = st
            st_desc = ""
            if top_st and top_st_ov > 50:
                off = (top_st["pc"] - base_pc) if (top_st["pc"] >= base_pc and top_st["pc"] != 0) else 0
                asm, src = pc_map.get(off, (top_st["name"], ""))
                st_desc = f" | stall={top_st['reason']}({top_st_ov:,}) {asm} @ {src}"
            busy_str = ",".join(busy) if busy else "SCALAR/IDLE"
            print(f"  [{g0:>8,} .. {g1:>8,}] dur={dur:>7,} ({100 * dur / total_ticks:4.1f}%) | other={busy_str}{st_desc}")

    print("\n" + "=" * 108)
    print(render_ascii_swimlane(pipe_intervals, 0, total_ticks, width=args.width))

    if args.zoom:
        z0, z1 = [int(x) for x in args.zoom.split(":")]
        print("\n" + "=" * 108)
        print(render_ascii_swimlane(pipe_intervals, z0, z1, width=args.width))
        print(f"\nAsync Instructions in [{z0:,} .. {z1:,}]:")
        win_evs = []
        for p in ("MTE2", "MTE1", "CUBE", "FIXP", "MTE3", "VF_LAUNCH"):
            for ev in pipe_events.get(p, []):
                if ev["end"] >= z0 and ev["start"] <= z1:
                    win_evs.append(ev)
        win_evs.sort(key=lambda e: e["start"])
        for ev in win_evs[:60]:
            print(
                f"  [{ev['start']:>8,}..{ev['end']:>8,}] dur={ev['dur']:>5,} qwait={ev['qwait']:>5,} "
                f"{ev['pipe']:<6} {ev['name']:<26} {ev['src']}"
            )

    if args.json:
        write_chrome_trace(args.json, pipe_events, vec_merged, stalls, base_pc, pc_map, scalar_merged)


if __name__ == "__main__":
    main()
