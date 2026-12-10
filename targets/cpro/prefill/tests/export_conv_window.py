"""Export a two-input window so the same AIR can be tested at several valid lengths."""
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch_delegate import LiteConfig, lite_export_context
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pytorch"))
from models.conv_state import last_conv_state, register_converter


class Window(torch.nn.Module):
    def forward(self, joined, effective_length):
        return last_conv_state(joined, 4, effective_length)


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    torch.utils.rename_privateuse1_backend("npu")
    torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=False, for_packed_sequence=False)
    with lite_export_context(LiteConfig(target_soc="KirinX90")):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        import torchair
        from torchair.core import _torchair
        from torchair._ge_concrete_graph.fx2ge_converter import lite_converter_mode

        with lite_converter_mode():
            register_converter()
        def write_air(serialized, options):
            (Path(options["export_path_dir"]) / options["export_name"]).write_bytes(serialized)
        cfg = torchair.CompilerConfig()
        cfg.experimental_config.pattern_fusion_pass = False
        with patch.object(_torchair, "export", write_air, create=True):
            torchair.dynamo_export(torch.zeros((1, 8192, 68), dtype=torch.float16),
                                  torch.tensor([1], dtype=torch.int16), model=Window(), config=cfg,
                                  export_path=str(directory), export_name="window", dynamic=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
