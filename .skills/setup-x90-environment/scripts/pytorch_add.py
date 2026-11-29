"""Export a real PyTorch Add graph and its CPU reference for the CPro replay."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch_delegate import EpairConfig, LiteConfig, export_to_epair, lite_export_context


class Add(torch.nn.Module):
    def forward(self, x):
        return torch.add(x, x)


def write_air(serialized, options, *, op_type):
    # TorchAir supplies a serialized GE ModelDef at its native file writer boundary.
    from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef

    graph = ModelDef.FromString(serialized)
    if len(graph.graph) != 1 or [op.type for op in graph.graph[0].op] != ["Data", op_type, "NetOutput"]:
        raise ValueError(f"Unexpected graph for {op_type}")
    output = Path(options["export_path_dir"]) / options["export_name"]
    output.write_bytes(serialized)


def export_air(model, x, directory, *, name="add", op_type="Add", register=None):
    # CPU tensors need the public PyTorch device predicate consulted by TorchAir.
    torch.utils.rename_privateuse1_backend("npu")
    torch.utils.generate_methods_for_privateuse1_backend(
        for_tensor=True, for_module=False, for_packed_sequence=False
    )
    with lite_export_context(LiteConfig(target_soc="KirinX90")):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        import torchair
        from torchair.core import _torchair

        config = torchair.CompilerConfig()
        config.experimental_config.pattern_fusion_pass = False
        # The public Lite context omits the native export sink. Persist exactly the
        # bytes TorchAir supplies. Operator conversion and shape inference stay upstream.
        if register is not None:
            register(torchair)
        with patch.object(_torchair, "export", partial(write_air, op_type=op_type), create=True):
            torchair.dynamo_export(
                x, model=model, config=config, export_path=str(directory), export_name=name, dynamic=False
            )


def export_epair(model, x, directory):
    from cann_local_lm.converter.export.epair_utils import consolidated_weights_save

    exported = torch.export.export(model, (x,), strict=True)
    torch.export.save(exported, directory / "add.pt2")
    print(exported.graph_module.code, flush=True)
    with lite_export_context(LiteConfig(target_soc="KirinX90")):
        epair = export_to_epair(exported, EpairConfig())
    consolidated_weights_save(epair, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=["air", "epair"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    model = Add().eval()
    x = ((torch.arange(4096) % 113 - 56).float() / 8).half().reshape(1, 16, 16, 16)
    with torch.inference_mode():
        expected = model(x)
    (directory / "input.bin").write_bytes(x.numpy().tobytes())
    (directory / "expected.bin").write_bytes(expected.numpy().tobytes())
    if args.format == "air":
        export_air(model, x, directory)
    else:
        export_epair(model, x, directory)


if __name__ == "__main__":
    main()
