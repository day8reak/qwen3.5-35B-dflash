"""Export 3-node Draft W4 LM Head: DynamicQuant -> X90VerifyLmHead (8-core) -> StableArgMax."""
from pathlib import Path
from unittest.mock import patch
import json, math, os
import torch
from torch_delegate import LiteConfig, lite_export_context
from qwen35_moe_dflash.draft.incremental.torch_weight_export import external_weight_export
from target_t16 import ops, register_converters

PACKED = Path(os.environ.get('DFLASH_PACKED_WEIGHTS', str(Path(os.environ.get('DFLASH_WORK_DIR', '.')) / 'weights-forty-board-aligned')))

class DraftW4Head(torch.nn.Module):
    def __init__(self, packed_dir: Path):
        super().__init__()
        # Use board-aligned lm_head (stem 00691) if ready, else fall back to weights-four-layers (identical after repack? NO: check board-repack40!)
        # Actually, we can load straight from weights-forty-board-aligned/00691 OR pass weight & scale as inputs OR embed as FileConstant!
        # Using FileConstant from weights-forty-board-aligned/00691 lets us assemble external weight on board by symlinking repacked40/00691.weight + scales40/00691.scale!
        folder = packed_dir / '00691'
        w_path = folder / 'weight.bin'
        s_path = folder / 'scale.bin'
        w = torch.from_file(str(w_path), shared=False, size=2048 * 31040, dtype=torch.int32).reshape(2048, 31040)
        s = torch.from_file(str(s_path), shared=False, size=8 * 248320, dtype=torch.float16).reshape(8, 248320)
        self.register_parameter('w', torch.nn.Parameter(w, requires_grad=False))
        self.register_parameter('s', torch.nn.Parameter(s, requires_grad=False))

    def forward(self, hidden):
        q, tok_scale = ops.DynamicQuant(hidden)
        logits = ops.X90VerifyLmHead(q, self.w, self.s, tok_scale)
        top1 = ops.StableArgMax(logits)
        return top1

def main():
    # If 00691 is already in weights-forty-board-aligned, use it; otherwise use weights-four-layers/00691?
    # Better: check weights-forty-board-aligned/00691 first; if not yet written, pack ONLY 00691 cleanly?
    # Wait: we can also pass lm_head as FileConstant once 00691 is ready, OR pass weight+scale from weights-forty-board-aligned!
    ba = PACKED
    if not (ba / '00691/weight.bin').exists():
        raise RuntimeError(f'00691 not packed yet in {ba}')
    model = DraftW4Head(ba).eval()
    x = torch.zeros(16, 2048, dtype=torch.float16)
    torch.utils.rename_privateuse1_backend('npu')
    torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=False, for_packed_sequence=False)
    with lite_export_context(LiteConfig(target_soc='KirinX90')):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        import torchair
        from torchair.core import _torchair
        from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef
        register_converters()
        def save(data, options):
            graph = ModelDef.FromString(data).graph[0]
            print('DRAFT_W4_HEAD_OPS:', sorted({n.type for n in graph.op}), flush=True)
            (Path(options['export_path_dir']) / options['export_name']).write_bytes(data)
        cfg = torchair.CompilerConfig()
        cfg.experimental_config.pattern_fusion_pass = False
        with external_weight_export() as ev, patch.object(_torchair, 'export', save, create=True):
            torchair.dynamo_export(x, model=model, config=cfg, export_path='weight', export_name='draft_w4_head', dynamic=False)
        Path('external-weights.json').write_text(json.dumps(ev, indent=2) + '\n')
        print('DRAFT_W4_HEAD_EXPORTED_OK')

if __name__ == '__main__':
    main()
