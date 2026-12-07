"""Prepare pinned weights, two runtime inputs and independent FP16 PyTorch references."""
import argparse
import json
from pathlib import Path
import sys

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "ops/draft/stable_arg_max/scripts"
sys.path.insert(0, str(SCRIPTS))
from public_draft_logits import ROOT, DFlashDraftModel, audit_dflash_checkpoint, target_tensors


def write(path, tensor):
    path.write_bytes(tensor.detach().contiguous().numpy().tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("draft", "target", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    audit = audit_dflash_checkpoint(args.draft, verify_model_hash=True)
    if audit["status"] != "PASS" or audit["model_sha256"] != "c5eb7950fbd0df0424d0447f2e91c6c1790b405fe620e5df3a14281abdceb3bf":
        raise ValueError("Draft checkpoint differs from the pinned release")
    model = DFlashDraftModel.from_pretrained(args.draft, dtype=torch.float16)
    cfg = model.config
    if cfg.output_multiplier != 1 or cfg.final_logit_softcapping is not None:
        raise ValueError("The board LM head expects unscaled, uncapped logits")
    revision = json.loads((ROOT / "specs/upstream.lock.json").read_text())[0]["revision"]
    head, rows = target_tensors(args.target, cfg, 1, revision)
    args.out.mkdir(parents=True, exist_ok=False)
    # Use the same raw BF16 matrix for full-shard and range-fetched checkpoints.
    raw = args.target / "lm_head.bf16"
    if raw.is_file() and not (args.target / "model.safetensors.index.json").is_file():
        (args.out / "lm_head.bf16").symlink_to(raw.resolve())
    else:
        with (args.out / "lm_head.bf16").open("wb") as stream:
            for tile in head.split(8192):
                stream.write(tile.contiguous().view(torch.uint16).numpy().tobytes())
    noise = (torch.stack([rows[0]] + [rows[1]] * 15)[None] * cfg.input_embedding_scale).half()
    positions = torch.arange(32)[None]
    cosine, sine = model.rotary(positions, torch.float16)
    blocked = ~model.layers[0].self_attn._attention_mask(16, 16, device=positions.device, position_ids=positions)
    for seed in (17, 23):
        case = args.out / str(seed)
        case.mkdir()
        x = torch.randn(1, 16, cfg.feature_size, generator=torch.Generator().manual_seed(seed)).bfloat16().half()
        for name, value in (("features", x), ("noise", noise), ("cos", cosine), ("sin", sine), ("blocked", blocked)):
            write(case / (name + ".bin"), value)
        with torch.inference_mode():
            hidden = model(x, noise, positions)
            logits = torch.cat([model.compute_logits(hidden[:, 1:], w.half()) for w in head.split(8192)], dim=-1)
            assert torch.isfinite(logits).all() and logits.shape == (1, 15, 248320)
            write(case / "ref-hidden.bin", hidden)
            write(case / "ref-logits.bin", logits)
            write(case / "ref-tokens.bin", logits.argmax(-1).int())


if __name__ == "__main__":
    main()
