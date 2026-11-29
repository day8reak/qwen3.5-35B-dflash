"""Create a full-vocabulary StableArgMax case with the released six-layer DFlash draft."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "model"))
from qwen35_moe_dflash.model import DFlashDraftModel
from qwen35_moe_dflash.reference.weights import audit_dflash_checkpoint, sha256_file

HEAD = "lm_head.weight"
EMBEDDING = "model.language_model.embed_tokens.weight"
TARGET_SHARD_SHA256 = "8fa6a375dd539822b19ad18ad002f8acedd4920ff770bc284cfb428a213c9f17"


def target_tensors(root, cfg, anchor, revision):
    shape = (cfg.vocab_size, cfg.hidden_size)
    index = root / "model.safetensors.index.json"
    ids = [anchor, cfg.mask_token_id]
    if index.is_file():
        pin = json.loads((ROOT / "specs/upstream.lock.json").read_text())[0]
        if hashlib.sha256(index.read_bytes()).hexdigest() != pin["files"][index.name]["sha256"]:
            raise ValueError("Target index differs from the locked upstream revision")
        mapping = json.loads(index.read_text())["weight_map"]
        if mapping[HEAD] != mapping[EMBEDDING] or sha256_file(root / mapping[HEAD]) != TARGET_SHARD_SHA256:
            raise ValueError("Target shard differs from the pinned upstream release")
        with safe_open(root / mapping[HEAD], framework="pt", device="cpu") as shard:
            head = shard.get_tensor(HEAD)
        with safe_open(root / mapping[EMBEDDING], framework="pt", device="cpu") as shard:
            table = shard.get_slice(EMBEDDING)
            if tuple(table.get_shape()) != shape or table.get_dtype() != "BF16":
                raise ValueError("Unexpected target embedding shape or dtype")
            rows = [table[token] for token in ids]
        if tuple(head.shape) != shape or head.dtype != torch.bfloat16:
            raise ValueError("Unexpected target head shape or dtype")
        return head, rows

    # Range-fetched checkpoint tensors can also be stored without the full Target.
    source = json.loads((root / "source.json").read_text())
    if (source["revision"] != revision or source["head_tensor"]["shape"] != list(shape)
            or source.get("shard_lfs_sha256") != TARGET_SHARD_SHA256
            or source["head_tensor"]["dtype"] != "BF16" or not set(ids) <= set(source["selected_embedding_rows"])):
        raise ValueError("Target tensor slice manifest does not match this case")

    def map_bf16(path, count):
        if path.stat().st_size != count * 2:
            raise ValueError(f"Unexpected BF16 payload length: {path}")
        return torch.from_file(str(path), size=count, dtype=torch.bfloat16)

    if sha256_file(root / "lm_head.bf16") != source["head_sha256"]:
        raise ValueError("Target head differs from the recorded slice")
    head = map_bf16(root / "lm_head.bf16", shape[0] * shape[1]).view(shape)
    rows = [map_bf16(root / f"embed-{token}.bf16", shape[1]) for token in ids]
    return head, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("draft", type=Path, help="Pinned z-lab Draft checkpoint directory")
    parser.add_argument("target", type=Path, help="Pinned Qwen Target snapshot or selected BF16 tensor slices")
    parser.add_argument("output", type=Path, help="New directory for logits and expected indices")
    args = parser.parse_args()
    locks = json.loads((ROOT / "specs/upstream.lock.json").read_text())
    audit = audit_dflash_checkpoint(args.draft, verify_model_hash=True)
    if audit["status"] != "PASS" or audit["model_sha256"] != "c5eb7950fbd0df0424d0447f2e91c6c1790b405fe620e5df3a14281abdceb3bf":
        raise ValueError("Draft checkpoint does not match the pinned BF16 release")
    model = DFlashDraftModel.from_pretrained(args.draft).eval()
    cfg = model.config
    anchor = 1
    head, rows = target_tensors(args.target, cfg, anchor, locks[0]["revision"])
    noise = torch.stack([rows[0]] + [rows[1]] * (cfg.block_size - 1))[None] * cfg.input_embedding_scale
    features = torch.randn(1, 16, cfg.feature_size, generator=torch.Generator().manual_seed(17)).bfloat16()
    positions = torch.arange(features.shape[1] + cfg.block_size)[None]
    with torch.inference_mode():
        hidden = model.draft_hidden(features, noise, positions)
        logits = model.compute_logits(hidden, head)
        if tuple(logits.shape) != (1, 15, 248320) or not torch.isfinite(logits).all():
            raise ValueError("Draft produced invalid logits")
        values = logits.half().contiguous()
        if not torch.isfinite(values).all() or not torch.equal(values.argmax(-1), logits.argmax(-1)):
            raise ValueError("FP16 conversion changed the top-1 case")
        tokens = values.float().argmax(-1).int()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "input.bin").write_bytes(values.numpy().tobytes())
    (args.output / "expected.bin").write_bytes(tokens.numpy().tobytes())
    record = dict(draft_revision=locks[1]["revision"], draft_weight_sha256=audit["model_sha256"],
                  target_revision=locks[0]["revision"], parameter_count=audit["parameter_count"],
                  layers=len(model.layers), backend="PyTorch BF16 CPU", input="synthetic Target features",
                  seed=17, anchor_id=anchor, mask_id=cfg.mask_token_id, hidden_shape=list(hidden.shape),
                  logits_shape=list(logits.shape), logits_dtype="float16", top1=tokens.tolist()[0])
    (args.output / "cpu.json").write_text(json.dumps(record, indent=2) + "\n")
    print(tokens.tolist()[0])


if __name__ == "__main__":
    main()
