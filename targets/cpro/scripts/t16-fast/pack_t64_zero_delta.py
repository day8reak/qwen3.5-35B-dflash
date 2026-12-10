#!/usr/bin/env python3
"""Generate zero-delta on-board assembly plans for staged T64 Prefill blocks.
Matches ~99.95% of each 3.23 GiB SubGraph_*.weight against board-resident
repacked40/*.weight and scales40/*.scale (including low-word FP32 compaction for
expert int64 scales), leaving only ~1-2 MB of delta bytes per block to transfer!
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "targets/cpro/prefill-t64-under4s/compiler"))
from audit_omc import read_container, _load_model_def


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_board_index(packed_dir: Path, board_root: str):
    manifest = json.loads((packed_dir / "manifest.json").read_text())
    copy_by_hash = {}
    compact_by_hash = {}
    for rec in manifest["tensors"]:
        stem = Path(rec["source_record"]).stem
        folder = packed_dir / stem
        if rec["kind"] in ("linear_int4", "expert_int4"):
            w = rec["weights"]
            copy_by_hash[(w["bytes"], w["sha256"])] = f"{board_root}/repacked40/{stem}.weight"
            s = rec["scales"]
            copy_by_hash[(s["bytes"], s["sha256"])] = f"{board_root}/scales40/{stem}.scale"
            if rec["kind"] == "expert_int4":
                # Also index compacted FP32 (low 32-bit word of each int64)
                raw = np.fromfile(folder / s["path"], dtype=np.int64)
                comp = np.ascontiguousarray(raw.view(np.uint32)[::2]).tobytes()
                chash = hashlib.sha256(comp).hexdigest()
                compact_by_hash[(len(comp), chash)] = f"{board_root}/scales40/{stem}.scale"
        elif rec["kind"] == "embedding_int8":
            w = rec["weights"]
            copy_by_hash[(w["bytes"], w["sha256"])] = "/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_weight.bin"
            s = rec["scales"]
            copy_by_hash[(s["bytes"], s["sha256"])] = "/data/local/weights/Qwen3.5-35B-A3B_quant_4bit/qwen3_5_moe_embdedding_scale.bin"
    print(f"Indexed board weights: direct={len(copy_by_hash)} compact_expert_scales={len(compact_by_hash)}", flush=True)
    return copy_by_hash, compact_by_hash


def pack_block(block_idx: int, stage_dir: Path, board_root: str, t64_prefix: str,
               copy_by_hash: dict, compact_by_hash: dict):
    blk = stage_dir / f"t64_block{block_idx}"
    omc = blk / f"t64_block{block_idx}.omc"
    wfile = next((blk / "weight").glob("SubGraph_*.weight"))
    wsize = wfile.stat().st_size

    c = read_container(omc)
    p0 = next(p for p in c["partitions"] if p["type"] == 0)
    mdef = _load_model_def(c["raw"][p0["offset"]:p0["offset"] + p0["bytes"]])

    # Deduplicate FileConstant (off, len) spans
    span_map = {}
    for g in mdef.graph:
        for op in g.op:
            if op.type == "FileConstant":
                off = op.attr["offset"].i
                ln = op.attr["length"].i
                if off in span_map:
                    assert span_map[off] == ln, (off, span_map[off], ln)
                span_map[off] = ln

    spans = sorted(span_map.items())
    # Verify non-overlapping and all gaps are zero bytes
    board_dir = f"{board_root}/{t64_prefix}-t64_block{block_idx}"
    delta_board = f"{board_dir}/delta.bin"
    delta_local = blk / "delta.bin"
    plan_local = blk / "assemble.plan"

    lines = [f"TRUNC {wsize}"]
    n_copy = n_compact = n_delta = 0
    b_copy = b_compact = b_delta = 0
    delta_off = 0

    with wfile.open("rb") as wf, delta_local.open("wb") as df:
        prev_end = 0
        for off, ln in spans:
            assert off >= prev_end, f"Overlapping spans: {prev_end} > {off}"
            if off > prev_end:
                wf.seek(prev_end)
                gap = wf.read(off - prev_end)
                if any(gap):
                    # Unexpected non-zero gap -> put into delta!
                    df.write(gap)
                    lines.append(f"SLICE {delta_board} {delta_off} {prev_end} {len(gap)}")
                    delta_off += len(gap)
                    b_delta += len(gap)
                    n_delta += 1
            wf.seek(off)
            data = wf.read(ln)
            h = hashlib.sha256(data).hexdigest()
            key = (ln, h)
            if key in copy_by_hash:
                lines.append(f"COPY {copy_by_hash[key]} {off} {ln}")
                n_copy += 1
                b_copy += ln
            elif key in compact_by_hash:
                lines.append(f"COMPACT {compact_by_hash[key]} {off} {ln}")
                n_compact += 1
                b_compact += ln
            else:
                df.write(data)
                lines.append(f"SLICE {delta_board} {delta_off} {off} {ln}")
                delta_off += ln
                b_delta += ln
                n_delta += 1
            prev_end = off + ln
        if prev_end < wsize:
            wf.seek(prev_end)
            tail = wf.read(wsize - prev_end)
            if any(tail):
                df.write(tail)
                lines.append(f"SLICE {delta_board} {delta_off} {prev_end} {len(tail)}")
                delta_off += len(tail)
                b_delta += len(tail)
                n_delta += 1

    wsha = sha256_file(wfile)
    plan_local.write_text("\n".join(lines) + "\n")
    (blk / "weight_sha256.txt").write_text(f"{wsha}  {wfile.name}\n")
    print(
        f"[block {block_idx}] {wfile.name} ({wsize/(1<<30):.2f}GiB) sha256={wsha[:16]}... "
        f"COPY={n_copy}({b_copy/(1<<30):.2f}GiB) COMPACT={n_compact}({b_compact/(1<<20):.1f}MiB) "
        f"DELTA={n_delta}({b_delta/(1<<20):.2f}MiB)",
        flush=True,
    )


def pack_single(model_dir: Path, name: str, board_subdir: str, board_root: str,
                copy_by_hash: dict, compact_by_hash: dict):
    omc = model_dir / f"{name}.omc"
    wfile = next((model_dir / "weight").glob("SubGraph_*.weight"))
    wsize = wfile.stat().st_size

    c = read_container(omc)
    p0 = next(p for p in c["partitions"] if p["type"] == 0)
    mdef = _load_model_def(c["raw"][p0["offset"]:p0["offset"] + p0["bytes"]])

    span_map = {}
    for g in mdef.graph:
        for op in g.op:
            if op.type == "FileConstant":
                off = op.attr["offset"].i
                ln = op.attr["length"].i
                if off in span_map:
                    assert span_map[off] == ln, (off, span_map[off], ln)
                span_map[off] = ln

    spans = sorted(span_map.items())
    board_dir = f"{board_root}/{board_subdir}"
    delta_board = f"{board_dir}/delta.bin"
    delta_local = model_dir / "delta.bin"
    plan_local = model_dir / "assemble.plan"

    lines = [f"TRUNC {wsize}"]
    n_copy = n_compact = n_delta = 0
    b_copy = b_compact = b_delta = 0
    delta_off = 0

    with wfile.open("rb") as wf, delta_local.open("wb") as df:
        prev_end = 0
        for off, ln in spans:
            assert off >= prev_end, f"Overlapping spans: {prev_end} > {off}"
            if off > prev_end:
                wf.seek(prev_end)
                gap = wf.read(off - prev_end)
                if any(gap):
                    df.write(gap)
                    lines.append(f"SLICE {delta_board} {delta_off} {prev_end} {len(gap)}")
                    delta_off += len(gap)
                    b_delta += len(gap)
                    n_delta += 1
            wf.seek(off)
            data = wf.read(ln)
            h = hashlib.sha256(data).hexdigest()
            key = (ln, h)
            if key in copy_by_hash:
                lines.append(f"COPY {copy_by_hash[key]} {off} {ln}")
                n_copy += 1
                b_copy += ln
            elif key in compact_by_hash:
                lines.append(f"COMPACT {compact_by_hash[key]} {off} {ln}")
                n_compact += 1
                b_compact += ln
            else:
                df.write(data)
                lines.append(f"SLICE {delta_board} {delta_off} {off} {ln}")
                delta_off += ln
                b_delta += ln
                n_delta += 1
            prev_end = off + ln
        if prev_end < wsize:
            wf.seek(prev_end)
            tail = wf.read(wsize - prev_end)
            if any(tail):
                df.write(tail)
                lines.append(f"SLICE {delta_board} {delta_off} {prev_end} {len(tail)}")
                delta_off += len(tail)
                b_delta += len(tail)
                n_delta += 1

    wsha = sha256_file(wfile)
    plan_local.write_text("\n".join(lines) + "\n")
    (model_dir / "weight_sha256.txt").write_text(f"{wsha}  {wfile.name}\n")
    print(
        f"[{name}] {wfile.name} ({wsize/(1<<30):.2f}GiB) sha256={wsha[:16]}... "
        f"COPY={n_copy}({b_copy/(1<<30):.2f}GiB) COMPACT={n_compact}({b_compact/(1<<20):.1f}MiB) "
        f"DELTA={n_delta}({b_delta/(1<<20):.2f}MiB)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-dir", type=Path, default=None)
    ap.add_argument("--single-dir", type=Path, default=None)
    ap.add_argument("--single-name", default="")
    ap.add_argument("--single-board-subdir", default="")
    ap.add_argument("--packed-dir", type=Path,
                    default=Path(os.environ["DFLASH_PACKED_WEIGHTS"]) if os.environ.get("DFLASH_PACKED_WEIGHTS") else None,
                    required=not bool(os.environ.get("DFLASH_PACKED_WEIGHTS")),
                    help="Board-aligned packed weights dir (or set DFLASH_PACKED_WEIGHTS)")
    ap.add_argument("--board-root", default=os.environ.get("DFLASH_BOARD_ROOT", "/data/local/tmp/dflash-deploy"))
    ap.add_argument("--t64-prefix", default="t64p")
    ap.add_argument("--blocks", type=int, default=5)
    args = ap.parse_args()

    copy_idx, compact_idx = build_board_index(args.packed_dir, args.board_root)
    if args.single_dir is not None:
        pack_single(args.single_dir, args.single_name, args.single_board_subdir, args.board_root, copy_idx, compact_idx)
    else:
        for b in range(args.blocks):
            pack_block(b, args.stage_dir, args.board_root, args.t64_prefix, copy_idx, compact_idx)


if __name__ == "__main__":
    main()
