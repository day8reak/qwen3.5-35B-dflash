"""Export the 35B packed Draft with the public KirinX90 PyTorch frontend."""

import argparse
import json
from pathlib import Path
import sys

import torch
from torch_delegate import LiteConfig, export_to_epair, lite_export_context

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "targets/cpro/ops/draft-top1/python"))

from qwen35_moe_dflash.draft.incremental.packed_x90 import AbsolutePositionPackedDraft, PackedX90Draft, register_packed_swiglu
from qwen35_moe_dflash.draft.incremental.torch_model import load_prepared
from stable_arg_max import stable_arg_max


def export(prepared, output, capacity, absolute, projections="spatial", attention_products="batched", split_k=(), cache_update="indexed", kv32_gemm=False, channel_layout="indexed"):
    from cann_local_lm.models.fused_ops import ops
    from cann_local_lm.converter.export.epair_utils import consolidated_weights_save
    from cann_local_lm.converter.export.ge_converters import register_ge_converters

    model_type = AbsolutePositionPackedDraft if absolute else PackedX90Draft
    if split_k and (projections != "cube-mobile" or attention_products != "head-mm"):
        raise ValueError("The measured K-block projection combination requires head-mm attention")
    if attention_products != "batched" and projections != "cube-mobile":
        raise ValueError("Per-head products require the mobile 192-row Draft")
    if projections != "spatial":
        if not absolute:
            raise ValueError("The time-major projection variants require absolute RoPE inputs")
        from qwen35_moe_dflash.draft.incremental.projections_x90 import (
            CustomProjectionDraft, FeatureGemmDraft, register_custom_matmul,
        )
        if projections == "cube-mobile":
            from qwen35_moe_dflash.draft.incremental.mobile_window import HeadProductDraft, MobileWindowDraft
            model_type = HeadProductDraft if attention_products == "head-mm" else MobileWindowDraft
            if split_k:
                from qwen35_moe_dflash.draft.incremental.split_projection_x90 import SplitHeadProductDraft
                model_type = SplitHeadProductDraft
        else:
            model_type = {"gemm": FeatureGemmDraft, "cube": CustomProjectionDraft}[projections]
    output.mkdir(parents=True, exist_ok=True)
    model = load_prepared(
        prepared, context_rows=16, cache_capacity=capacity, max_draft_tokens=15,
        optimization="packed-spatial-host-embedding",
        rms=torch.ops.cann_local_lm.rms_norm.default, top1_kernel=stable_arg_max,
        model_type=model_type,
    )
    if split_k:
        model.replace_projections(split_k)
    if cache_update == "splice":
        if projections != "cube-mobile":
            raise ValueError("Contiguous cache updates require the 192-row mobile Draft")
        from qwen35_moe_dflash.draft.incremental.cache_splice import register as register_splice
        model.contiguous_cache = True
    if kv32_gemm:
        if projections != "cube-mobile" or capacity != 192:
            raise ValueError("The native KV projection requires the 192-row mobile Draft")
        from qwen35_moe_dflash.draft.incremental.kv_projection_x90 import use_kv32, register_converter
        use_kv32(model)
    if channel_layout == "sliced":
        if projections != "cube-mobile" or capacity != 192:
            raise ValueError("Sliced channels require the static mobile 192-row Draft")
        model.sliced_channels = True
    model.eval().requires_grad_(False)
    with torch.inference_mode(), lite_export_context(LiteConfig(target_soc="KirinX90", allow_hf32=False)):
        import torchair
        from torchair._ge_concrete_graph.compat_ir import ge_op
        register_ge_converters()
        register_packed_swiglu(torchair)
        if kv32_gemm:
            register_converter()
        if projections in ("cube", "cube-mobile"):
            register_custom_matmul(torchair, ge_op)
        if projections == "cube-mobile":
            from qwen35_moe_dflash.draft.incremental.mobile_window import register_mobile_window
            register_mobile_window(torchair, ge_op)
            if cache_update == "splice":
                register_splice(torchair, ge_op)
            if split_k:
                from qwen35_moe_dflash.draft.incremental.split_projection_x90 import register_split_gemm
                register_split_gemm(torchair, ge_op)

        @torchair.register_fx_node_ge_converter(torch.ops.custom_ops.stable_arg_max.default)
        def stable_indices(x, meta_outputs=None):
            return ge_op(op_type="StableArgMax", inputs={"x": x}, outputs=["indices"], attrs={})

        program = torch.export.export(model, model.example_inputs())
        boundary = model.abi()
        boundary.setdefault("feature_layout", "spatial_c16")
        boundary["projections"] = projections
        boundary["cache_update"] = cache_update
        boundary["channel_layout"] = channel_layout
        if kv32_gemm:
            boundary["kv32_gemm"] = True
        boundary["attention_products"] = attention_products
        if split_k:
            boundary["split_k"] = sorted(set(split_k))
        signature = program.graph_signature
        for ports, symbols in ((boundary["inputs"], signature.user_inputs),
                               (boundary["outputs"], signature.user_outputs)):
            if len(ports) != len(symbols):
                raise ValueError("Exported graph and Draft ABI have different port counts")
            for port, symbol in zip(ports, symbols):
                port["torch_name"] = symbol
        print("PyTorch graph exported", flush=True)
        package = export_to_epair(program)
        print("PyTorch graph lowered", flush=True)
    consolidated_weights_save(package, output, save_weights=True, max_file_size=512 * 1024 * 1024)
    (output / "draft-abi.json").write_text(json.dumps(boundary, indent=2) + "\n")
    print("Compiler inputs ready", output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache-capacity", type=int, default=192)
    parser.add_argument("--positions", choices=("absolute", "local"), default="absolute")
    parser.add_argument("--projections", choices=("spatial", "gemm", "cube", "cube-mobile"), default="spatial")
    parser.add_argument("--attention-products", choices=("batched", "head-mm"), default="batched")
    parser.add_argument("--split-k", nargs="+", choices=("down", "out", "feature"), default=())
    parser.add_argument("--cache-update", choices=("indexed", "splice"), default="indexed")
    parser.add_argument("--kv32-gemm", action="store_true")
    parser.add_argument("--channel-layout", choices=("indexed", "sliced"), default="indexed")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.prepared, args.output, args.cache_capacity, args.positions == "absolute", args.projections, args.attention_products, args.split_k, args.cache_update, args.kv32_gemm, args.channel_layout)
