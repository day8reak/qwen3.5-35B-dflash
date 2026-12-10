#!/usr/bin/env python3
"""Reproducible KirinX90 board verification for 40-layer T64/T128/T256 Prefill on cann-local-lm."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def hdc_sh(hdc_base: list[str], cmd: str) -> str:
    r = subprocess.run([*hdc_base, "shell", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"hdc shell failed ({r.returncode}): {cmd}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r.stdout


def hdc_recv(hdc_base: list[str], remote: str, local: Path):
    local.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([*hdc_base, "file", "recv", remote, str(local)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"hdc recv failed: {remote} -> {local}\n{r.stdout}\n{r.stderr}")


def wait_mem_available(hdc_base: list[str], min_kb: int = 20000000):
    hdc_sh(
        hdc_base,
        f"i=0; while [ \"$(awk '/^MemAvailable:/{{print $2}}' /proc/meminfo)\" -lt {min_kb} ] "
        f"&& [ \"$i\" -lt 45 ]; do sleep 1; i=$((i+1)); done; awk '/^MemAvailable:/{{print $0}}' /proc/meminfo",
    )


def compare_arrays(a: np.ndarray, b: np.ndarray) -> dict:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    diff = a64 - b64
    max_abs = float(np.max(np.abs(diff)))
    denom = float(np.linalg.norm(b64))
    rel_l2 = float(np.linalg.norm(diff) / denom) if denom > 0 else float(np.linalg.norm(diff))
    na, nb = float(np.linalg.norm(a64)), float(np.linalg.norm(b64))
    cos = float(np.dot(a64, b64) / (na * nb)) if na > 0 and nb > 0 else (1.0 if na == nb else 0.0)
    top5_a = np.argsort(a)[-5:][::-1].tolist()
    top5_b = np.argsort(b)[-5:][::-1].tolist()
    return dict(
        cos=cos,
        rel_l2=rel_l2,
        max_abs=max_abs,
        bit_equal=bool(np.array_equal(a, b)),
        top1_a=int(top5_a[0]),
        top1_b=int(top5_b[0]),
        top5_overlap=len(set(top5_a) & set(top5_b)),
    )


def parse_measure_output(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "GENERATED_IDS":
            out["generated_ids"] = [int(x) for x in parts[1:]]
        elif len(parts) == 2 and parts[0].isupper():
            try:
                out[parts[0]] = float(parts[1]) if "." in parts[1] else int(parts[1])
            except ValueError:
                out[parts[0]] = parts[1]
    return out


def decode_tokens(tokenizer_json: Path, ids: list[int]) -> str:
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tokenizer_json)).decode(ids, skip_special_tokens=False)
    except Exception:
        data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        inv = {v: k for k, v in data["model"]["vocab"].items()}
        for item in data.get("added_tokens", []):
            inv[item["id"]] = item["content"]
        return "".join(inv.get(i, f"<{i}>") for i in ids).replace("Ġ", " ").replace("Ċ", "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdc", required=True, help="Path to hdc binary")
    ap.add_argument("--target", required=True, help="Board serial (-t)")
    ap.add_argument("--server", default=None, help="Optional hdc server (-s host:port)")
    ap.add_argument("--runtime-dir", required=True, help="Board directory containing measure_target_latency, capture_padding_logits, libcann_lm_engine.so")
    ap.add_argument("--measure-bin", default="measure_target_latency", help="Timing binary name inside --runtime-dir")
    ap.add_argument("--prefill-omc", required=True, help="Board path to prefill.omc")
    ap.add_argument("--prefill-weight", required=True, help="Board path to prefill weight dir")
    ap.add_argument("--decode-omc", required=True, help="Board path to decode.omc")
    ap.add_argument("--decode-weight", required=True, help="Board path to decode weight dir")
    ap.add_argument("--prompt1024", required=True, help="Board path to 1024-token int32 prompt file")
    ap.add_argument("--prompt65", default=None, help="Optional board path to 65-token int32 prompt file for pad invariance")
    ap.add_argument("--ref-pad1-dir", default=None, help="Optional board directory containing reference step-{0..3}.f32")
    ap.add_argument("--tokenizer", type=Path, default=None, help="Optional local tokenizer.json for decoding 200-token output")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, required=True, help="Local directory to write logs and summary.json")
    ap.add_argument("--remote-tmp", default="/data/local/tmp/cpro_verify_tmp")
    args = ap.parse_args()

    hdc_base = [args.hdc] + (["-s", args.server] if args.server else []) + ["-t", args.target]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hdc_sh(hdc_base, f"mkdir -p {args.remote_tmp}")

    cmd_stock = (
        f"env -u X90_PROFILE_DIR -u CANN_LM_PROFILE_PREFILL -u CANN_LM_PROFILE_DECODE "
        f"-u CANN_LM_X90_PROFILE_DIR -u CANN_LM_X90_PROFILE -u HIAI_PROFILING "
        f"LD_PRELOAD=/system/lib64/platformsdk/libintl_util.z.so "
        f"LD_LIBRARY_PATH={args.runtime_dir} {args.runtime_dir}/{args.measure_bin} "
        f"{args.prefill_omc} {args.prefill_weight} {args.decode_omc} {args.decode_weight} {args.prompt1024}"
    )

    results = {"passes": []}
    for p in range(args.passes):
        wait_mem_available(hdc_base)
        print(f"=== Unprofiled Pass {p} ===", flush=True)
        if p < args.passes - 1:
            out = hdc_sh(hdc_base, cmd_stock)
        else:
            mem_cmd = (
                f"rm -f {args.remote_tmp}/mem.log {args.remote_tmp}/last.log; "
                f"({cmd_stock} > {args.remote_tmp}/last.log 2>&1) & PID=$!; "
                f"while kill -0 $PID 2>/dev/null; do "
                f"  HWM=$(awk '/^VmHWM:/{{print $2}}' /proc/$PID/status 2>/dev/null || echo 0); "
                f"  RSS=$(awk '/^VmRSS:/{{print $2}}' /proc/$PID/status 2>/dev/null || echo 0); "
                f"  AV=$(awk '/^MemAvailable:/{{print $2}}' /proc/meminfo); "
                f"  echo \"VmHWM: $HWM VmRSS: $RSS MemAvailable: $AV\" >> {args.remote_tmp}/mem.log; "
                f"  sleep 0.25; "
                f"done; wait $PID; cat {args.remote_tmp}/last.log"
            )
            out = hdc_sh(hdc_base, mem_cmd)
            hdc_recv(hdc_base, f"{args.remote_tmp}/mem.log", args.out_dir / "memory.log")
        (args.out_dir / f"unprofiled-pass{p}.log").write_text(out)
        parsed = parse_measure_output(out)
        results["passes"].append(parsed)
        print(
            f"Pass {p}: PREFILL_READY_TO_FIRST_TOKEN_MS={parsed.get('PREFILL_READY_TO_FIRST_TOKEN_MS')} ms | "
            f"DECODE_TOKENS_PER_SEC={parsed.get('DECODE_TOKENS_PER_SEC')} | "
            f"OUTPUT_TOKENS={parsed.get('OUTPUT_TOKENS')}",
            flush=True,
        )

    gen_ids = results["passes"][0].get("generated_ids", [])
    results["passes_deterministic"] = all(p.get("generated_ids") == gen_ids for p in results["passes"])
    if args.tokenizer and args.tokenizer.is_file() and gen_ids:
        (args.out_dir / "decoded_200tokens.txt").write_text(decode_tokens(args.tokenizer, gen_ids), encoding="utf-8")

    if (args.out_dir / "memory.log").is_file():
        hwms, rsss, avails = [], [], []
        for line in (args.out_dir / "memory.log").read_text().splitlines():
            m = re.search(r"VmHWM:\s*(\d+)\s+VmRSS:\s*(\d+)\s+MemAvailable:\s*(\d+)", line)
            if m:
                hwms.append(int(m.group(1)))
                rsss.append(int(m.group(2)))
                avails.append(int(m.group(3)))
        if hwms:
            results["memory_kb"] = {
                "peak_VmHWM_kb": max(hwms),
                "peak_VmRSS_kb": max(rsss),
                "min_MemAvailable_kb": min(avails),
                "max_MemAvailable_kb": max(avails),
            }

    if args.prompt65:
        print("=== 65-Token Pad Invariance & Multi-Pass FP32 Logits Determinism ===", flush=True)
        for run_tag, pad in (("pad1", 1), ("pad1_rep1", 1), ("pad1_rep2", 1), ("pad33", 33)):
            wait_mem_available(hdc_base)
            pdir = f"{args.remote_tmp}/{run_tag}"
            out = hdc_sh(
                hdc_base,
                f"rm -rf {pdir} && mkdir -p {pdir} && cd {pdir} && "
                f"env -u X90_PROFILE_DIR LD_PRELOAD=/system/lib64/platformsdk/libintl_util.z.so "
                f"LD_LIBRARY_PATH={args.runtime_dir} {args.runtime_dir}/capture_padding_logits "
                f"{args.prefill_omc} {args.prefill_weight} {args.decode_omc} {args.decode_weight} {args.prompt65} {pad}",
            )
            (args.out_dir / f"{run_tag}.log").write_text(out)
            for s in range(4):
                hdc_recv(hdc_base, f"{pdir}/step-{s}.f32", args.out_dir / run_tag / f"step-{s}.f32")
        if args.ref_pad1_dir:
            for s in range(4):
                hdc_recv(hdc_base, f"{args.ref_pad1_dir}/step-{s}.f32", args.out_dir / "ref_pad1" / f"step-{s}.f32")
        pad_det, pad_inv, vs_ref = [], [], []
        for s in range(4):
            a = np.fromfile(args.out_dir / "pad1" / f"step-{s}.f32", "<f4")
            a1 = np.fromfile(args.out_dir / "pad1_rep1" / f"step-{s}.f32", "<f4")
            a2 = np.fromfile(args.out_dir / "pad1_rep2" / f"step-{s}.f32", "<f4")
            b = np.fromfile(args.out_dir / "pad33" / f"step-{s}.f32", "<f4")
            d1 = compare_arrays(a, a1)
            d2 = compare_arrays(a, a2)
            pi = compare_arrays(a, b)
            pad_det.append({"rep1": d1, "rep2": d2})
            pad_inv.append(pi)
            print(f"  step-{s} pad1 repeat determinism: rep1 eq={d1['bit_equal']} max_abs={d1['max_abs']:.6g} | rep2 eq={d2['bit_equal']} max_abs={d2['max_abs']:.6g}", flush=True)
            print(f"  step-{s} pad1 vs pad33: eq={pi['bit_equal']} max_abs={pi['max_abs']:.6g} cos={pi['cos']:.8f}", flush=True)
            if args.ref_pad1_dir:
                r = np.fromfile(args.out_dir / "ref_pad1" / f"step-{s}.f32", "<f4")
                vr = compare_arrays(a, r)
                vs_ref.append(vr)
                print(f"  step-{s} cand vs ref: cos={vr['cos']:.8f} top1={vr['top1_a']}/{vr['top1_b']} top5={vr['top5_overlap']}/5", flush=True)
        results["pad65_determinism"] = pad_det
        results["pad65_invariance"] = pad_inv
        if vs_ref:
            results["pad65_vs_ref"] = vs_ref

    hdc_sh(hdc_base, f"rm -rf {args.remote_tmp}")
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Verification summary written to {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
