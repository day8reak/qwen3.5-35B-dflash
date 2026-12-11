#!/usr/bin/env python3
"""Export portable INT8 + FP32 CPU embedding binaries required by dflash_cann_lm_bench.

Produces:
  <out_dir>/qwen3_5_moe_embdedding_weight.bin  (int8   [248320, 2048] = 508,559,360 B)
  <out_dir>/qwen3_5_moe_embdedding_scale.bin   (fp32   [248320]       =     993,280 B)

Note: the legacy filename `embdedding` matches KirinX90 board deployments; dflash_cann_lm_bench
auto-searches both `embdedding` and `embedding` under `<models_dir>/embed/` and `../embed/`.

Usage:
  # Option 1 (fast, exact copy from packed board-aligned weights):
  python3 export_cpu_embed.py --packed-dir "$DFLASH_PACKED_WEIGHTS" --out-dir "$OUT/models/embed"

  # Option 2 (from raw HuggingFace Qwen3.5-35B-A3B checkpoint safetensors):
  python3 export_cpu_embed.py --hf-dir "$QWEN35_TARGET_CKPT" --out-dir "$OUT/models/embed"
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_from_packed(packed_dir: Path, out_dir: Path) -> None:
    manifest = json.loads((packed_dir / "manifest.json").read_text())
    rec = next((r for r in manifest["tensors"] if r["key"] == "target.embed_tokens.weight"), None)
    if rec is None:
        raise RuntimeError(f"target.embed_tokens.weight not found in {packed_dir / 'manifest.json'}")
    folder = packed_dir / Path(rec["source_record"]).stem
    src_w = folder / rec["weights"]["path"]
    src_s = folder / rec["scales"]["path"]
    dst_w = out_dir / "qwen3_5_moe_embdedding_weight.bin"
    dst_s = out_dir / "qwen3_5_moe_embdedding_scale.bin"
    shutil.copy2(src_w, dst_w)
    shutil.copy2(src_s, dst_s)
    print(f"COPIED weight: {dst_w} ({dst_w.stat().st_size} B, sha256={sha256_file(dst_w)[:16]})")
    print(f"COPIED scale : {dst_s} ({dst_s.stat().st_size} B, sha256={sha256_file(dst_s)[:16]})")


def export_from_hf(hf_dir: Path, out_dir: Path) -> None:
    import torch
    from safetensors import safe_open

    index_path = hf_dir / "model.safetensors.index.json"
    tensor_key = None
    shard_path = None
    if index_path.is_file():
        wmap = json.loads(index_path.read_text())["weight_map"]
        for cand in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
            if cand in wmap:
                tensor_key = cand
                shard_path = hf_dir / wmap[cand]
                break
    else:
        for p in sorted(hf_dir.glob("*.safetensors")):
            with safe_open(str(p), framework="pt", device="cpu") as f:
                for cand in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                    if cand in f.keys():
                        tensor_key = cand
                        shard_path = p
                        break
            if tensor_key:
                break
    if not tensor_key or not shard_path:
        raise RuntimeError(f"embed_tokens.weight not found under {hf_dir}")

    print(f"Loading {tensor_key} from {shard_path} ...")
    with safe_open(str(shard_path), framework="pt", device="cpu") as f:
        emb = f.get_tensor(tensor_key).float()  # [248320, 2048]
    vocab, hidden = emb.shape
    assert vocab == 248320 and hidden == 2048, (vocab, hidden)

    # Row-wise symmetric int8 quantization: scale[r] = max(|row|) / 127.0
    dst_w = out_dir / "qwen3_5_moe_embdedding_weight.bin"
    dst_s = out_dir / "qwen3_5_moe_embdedding_scale.bin"
    q_arr = np.empty((vocab, hidden), dtype=np.int8)
    s_arr = np.empty((vocab,), dtype=np.float32)
    chunk = 8192
    for i in range(0, vocab, chunk):
        j = min(vocab, i + chunk)
        blk = emb[i:j].numpy()
        amax = np.max(np.abs(blk), axis=1)
        sc = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(blk / sc[:, None]), -127.0, 127.0).astype(np.int8)
        q_arr[i:j] = q
        s_arr[i:j] = sc
    q_arr.tofile(dst_w)
    s_arr.tofile(dst_s)
    print(f"EXPORTED weight: {dst_w} ({dst_w.stat().st_size} B, sha256={sha256_file(dst_w)[:16]})")
    print(f"EXPORTED scale : {dst_s} ({dst_s.stat().st_size} B, sha256={sha256_file(dst_s)[:16]})")


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--packed-dir", type=Path, help="DFLASH_PACKED_WEIGHTS directory with manifest.json")
    src.add_argument("--hf-dir", type=Path, help="HuggingFace Qwen3.5-35B-A3B safetensors directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (e.g. <bundle>/models/embed)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.packed_dir:
        export_from_packed(args.packed_dir, args.out_dir)
    else:
        export_from_hf(args.hf_dir, args.out_dir)


if __name__ == "__main__":
    main()
