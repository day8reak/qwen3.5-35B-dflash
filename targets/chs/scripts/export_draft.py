"""Export a six-layer CHS reference Draft directly from the prepared FP16 weights."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch_delegate import LiteConfig, export_to_epair, lite_export_context

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "model"))
from qwen35_moe_dflash.draft.incremental.projections_x90 import CubeLinear, FeatureGemmDraft
from qwen35_moe_dflash.draft.incremental.torch_model import IncrementalDraft, load_prepared


class ChsReferenceDraft(FeatureGemmDraft):
    """Time-major features, absolute RoPE and the unfused PyTorch SwiGLU."""
    gate_activation = staticmethod(IncrementalDraft.gate_activation)


class ChsNzDraft(ChsReferenceDraft):
    """Use the maintained 9030 FP16 NZ operator for twelve supported projections."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for layer in self.draft.layers:
            layer.self_attn.q_proj = CubeLinear(layer.self_attn.q_proj)
            layer.mlp.gate_up_proj = CubeLinear(layer.mlp.gate_up_proj)


def register_nz():
    import torchair
    from torchair._ge_concrete_graph.compat_ir import ge_op

    @torchair.register_fx_node_ge_converter(torch.ops.qwen35_x90.custom_matmul.default)
    def lower(x, packed_weight, meta_outputs=None):
        return ge_op(op_type="MatMulFp16Nz", inputs={"x": x, "weight": packed_weight},
                     attrs={}, outputs=["y"])


def export(prepared, output, projections):
    # Register the Torch schemas consumed by the upstream GE converter registry.
    from cann_local_lm.models.fused_ops import ops  # noqa: F401
    from cann_local_lm.converter.export.epair_utils import consolidated_weights_save
    from cann_local_lm.converter.export.ge_converters import register_ge_converters

    model_type = ChsNzDraft if projections == "nz" else ChsReferenceDraft
    model = load_prepared(prepared, model_type=model_type,
                          optimization="packed-spatial-host-embedding", context_rows=16,
                          cache_capacity=192, max_draft_tokens=15).eval().requires_grad_(False)
    with torch.inference_mode(), lite_export_context(LiteConfig(target_soc="Kirin9030", allow_hf32=False)):
        register_ge_converters()
        if projections == "nz":
            register_nz()
        program = torch.export.export(model, model.example_inputs())
        abi = model.abi()
        abi["projections"] = projections
        signature = program.graph_signature
        for key, symbols in (("inputs", signature.user_inputs), ("outputs", signature.user_outputs)):
            if len(abi[key]) != len(symbols):
                raise ValueError(f"Exported {key} differ from the Draft ABI")
            for port, name in zip(abi[key], symbols):
                port["torch_name"] = name
        bundle = export_to_epair(program)
    output.mkdir(parents=True, exist_ok=True)
    consolidated_weights_save(bundle, output, save_weights=True, max_file_size=512 * 1024 * 1024)
    (output / "draft-abi.json").write_text(json.dumps(abi, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--projections", choices=("reference", "nz"), default="reference")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.prepared, args.output, args.projections)
