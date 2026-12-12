"""Summarize cold-process Target experiments and compare all generated IDs."""
import argparse
import json
from pathlib import Path
from statistics import median


def read_run(path, verify_metadata=False):
    if verify_metadata:
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["rc"] != 0 or meta["other_jobs_after"] or
                meta["power_before"] != "600" or meta["power_after"] != "600"):
            raise ValueError("Invalid run: " + str(path))
    loads, memory, samples = {}, {}, []
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        kind = fields[0]
        if kind == "IDS":
            samples[-1]["ids"] = [int(x) for x in fields[1:]]
        if kind not in ("MEM", "LOAD", "RESULT"):
            continue
        values = dict(item.split("=", 1) for item in fields[2:])
        if kind == "LOAD":
            loads[fields[1]] = values
        elif kind == "MEM":
            memory[fields[1]] = {k: int(v) for k, v in values.items()}
        else:
            mode = fields[1]
            expected = int(loads["prefill"]["id"]) if mode == "shared" else 0
            if (int(loads["decode"]["donor"]) != expected
                    or (mode == "shared" and not expected)):
                raise ValueError("Bad donor ID: " + str(path))
            sample = {k: float(v) for k, v in values.items() if k.endswith("_ms")}
            sample.update(mode=mode, check=values["check"], source=path.name,
                          rep=int(values["rep"]), tokens=int(values["tokens"]),
                          pad=int(values["pad"]), steps=int(values["steps"]),
                          states_checked=int(values["states_checked"]),
                          prefill_width=int(loads["prefill"]["rows"]),
                          layers=int(loads["prefill"]["layers"]))
            sample["cold_to_first_ms"] = sample["setup_ms"] + sample["prefill_ms"]
            sample["cold_to_last_ms"] = sample["cold_to_first_ms"] + sample["first_to_last_ms"]
            sample["ms_per_decode"] = sample["decode_ms"] / (sample["steps"]-1)
            if not sample["rep"] or mode == "serial":
                for phase, item in loads.items():
                    sample[phase + "_init_weights_ms"] = float(item["init_weights_ms"])
                if mode != "serial":
                    for end in ("decode_ready", "after_decode"):
                        delta = memory["prefill_ready"]["avail_kib"] - memory[end]["avail_kib"]
                        sample["added_" + end + "_mib"] = delta / 1024
            samples.append(sample)
    if not samples or any(len(s.get("ids", [])) != s["steps"] for s in samples):
        raise ValueError("Incomplete log: " + str(path))
    return samples


def summarize(samples):
    result = {}
    for mode in sorted({s["mode"] for s in samples}):
        group = [s for s in samples if s["mode"] == mode]
        if len(group) < 3 or any(s["rep"] or s["check"] != "none" for s in group):
            raise ValueError("Need at least three separate, unchecked timing runs per mode")
        stats = {"n": len(group)}
        for key in group[0]:
            if key.endswith(("_ms", "_mib", "ms_per_decode")):
                values = [s[key] for s in group]
                stats[key] = dict(median=median(values), min=min(values), max=max(values))
        result[mode] = stats
    first = samples[0]
    for s in samples:
        if any(s[k] != first[k] for k in ("tokens", "pad", "steps", "prefill_width", "layers", "ids")):
            raise ValueError("Workload or greedy tokens differ: " + s["source"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--metadata", action="store_true")
    args = parser.parse_args()
    samples = [row for path in args.logs for row in read_run(path, args.metadata)]
    summary = summarize(samples)
    args.out.write_text(json.dumps(dict(summary=summary, samples=samples), indent=2)+"\n")
    for mode, stats in summary.items():
        print(mode, stats["n"], {k:round(v["median"], 3) for k, v in stats.items() if k!="n"})


if __name__ == "__main__":
    main()
