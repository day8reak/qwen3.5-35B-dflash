import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from contextlib import ExitStack
def export(args):
    if getattr(args, 'context', None) is not None:
        if args.context < 64 or args.context > 131072 or (args.context % 32) != 0:
            raise ValueError(f'Unsupported --context {args.context}: expected multiple of 32 in [64, 131072]')
        os.environ['KV_CACHE_MAX_LEN'] = str(args.context)
    base = Path(__file__).resolve().parents[1]
    model_dir = Path(os.environ['HF_CHECKPOINT']).resolve(strict=True)
    quant_dir = Path(os.environ['W4_CHECKPOINT']).resolve(strict=True)
    work = Path(tempfile.mkdtemp(dir=os.environ['EXPORT_DIR'], prefix=f'export-{args.layers}layer-'))
    os.chdir(work)
    print('Working directory', work, flush=True)
    if os.getenv('TRANSFORMERS_SITE'): sys.path.append(os.environ['TRANSFORMERS_SITE'])
    sys.path[:0] = [str(base), str(base/'cpro')]
    import torch
    import yaml
    from transformers import activations, modeling_rope_utils
    from frontend_operators import define_schemas, bind_python_names
    from depth import select_native_depth

    cfg = dict(model_name='qwen35-target', model_file=str(model_dir), quanted_pth=str(quant_dir))
    select_native_depth(cfg, work, args.layers)
    (work/'config.yaml').write_text(yaml.safe_dump(cfg))
    define_schemas()
    from torch_delegate import LiteConfig, lite_export_context
    torch.utils.rename_privateuse1_backend('npu')
    torch.utils.generate_methods_for_privateuse1_backend(for_tensor=True, for_module=False, for_packed_sequence=False)
    torch.set_num_threads(2)
    with lite_export_context(LiteConfig(target_soc='KirinX90')):
        from torch_delegate.lite_context import prepare_lite_torchair
        prepare_lite_torchair()
        bind_python_names()
        from allops_fx import install_meta, install_converters
        install_meta()
        import torchair
        from torchair.core import _torchair
        from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef
        from torchair._ge_concrete_graph.ge_converter import custom
        from torchair._ge_concrete_graph.fx2ge_converter import lite_converter_mode, _get_converter
        from torchair._utils import export_utils
        from file_constant_descriptors import typed_file_constant
        from state_input_names import preserve_state_input_names
        from torchair._ge_concrete_graph.fx2ge_converter import GeConcreteGraph
        from ddk_compat import check
        from export_shared_weights import save as save_shared_weights
        import export_glm_model_qwen3_5_moe as owner
        with lite_converter_mode():
            install_converters()
            from models.conv_state import register_converter
            register_converter()
            from models.target_ops import register_converters
            register_converters()
        for name in ['npu_dynamic_quant','npu_quant_matmul','npu_grouped_matmul']:
            converter = _get_converter(getattr(torch.ops.npu, name).default)
            assert converter.__module__ == 'allops_fx', (name, converter)
        select_external_weights = export_utils._is_weight_externalized
        def use_file_weights(inputs, weight_name, graph):
            _, count = select_external_weights(inputs, weight_name, graph)
            return count > 0, count
        from collections import Counter
        import concurrent.futures
        def pool(*, max_workers):
            return concurrent.futures.ThreadPoolExecutor(max_workers=1)
        def write_air(serialized, options):
            graph = ModelDef.FromString(serialized)
            inventory = Counter(op.type for g in graph.graph for op in g.op)
            if not inventory['NetOutput'] or not (inventory['X90FloatGateGdr'] or inventory['X90StepGatesGdr']):
                raise ValueError(f'Unexpected original T64 graph: {inventory}')
            output = Path(options['export_path_dir']) / options['export_name']
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(serialized)
            (work/'ge-operators.json').write_text(json.dumps(inventory,indent=2))
            print('Original Target AIR written', output, flush=True)
        original_export = torchair.dynamo_export
        def public_export(*args, **kwargs):
            config = torchair.CompilerConfig()
            config.experimental_config.pattern_fusion_pass = False
            return original_export(*args,config=config,**kwargs)
        if args.mapped_weights:
            sys.path.insert(0,str(base))
            from host_weight_view import load_owner,quantize
            import models.export_model_wrapper_qwen3_5_moe as wrapper
            wrapper.load_npu_model=load_owner
            from expert_weight_view import bind_packed_bytes
            def prepare_owner(model,*a,**kw):
                quantize(model,*a,**kw)
                bind_packed_bytes(model)
            owner.quant_model_inplace=prepare_owner
        owner.config_data = cfg
        torch._dynamo.config.suppress_errors = False
        # The owner calls empty_cache during CPU weight loading. Public Lite has no device allocator.
        with ExitStack() as hooks:
            hooks.enter_context(patch.object(GeConcreteGraph, 'set_arg_pos_to_source',
                                            preserve_state_input_names(GeConcreteGraph.set_arg_pos_to_source)))
            file_constant = typed_file_constant(export_utils.ge.FileConstant)
            hooks.enter_context(patch.object(export_utils.ge, 'FileConstant', file_constant))
            hooks.enter_context(patch.object(export_utils, '_save_weight2file', save_shared_weights))
            hooks.enter_context(patch.object(export_utils, '_is_weight_externalized', use_file_weights))
            hooks.enter_context(patch.object(_torchair, 'check_cann_compat', check, create=True))
            hooks.enter_context(patch.object(torch.npu, 'empty_cache', lambda : None, create=True))
            hooks.enter_context(patch.object(owner, 'ThreadPoolExecutor', pool))
            hooks.enter_context(patch.object(_torchair, 'export', write_air, create=True))
            hooks.enter_context(patch.object(torchair, 'dynamo_export', public_export))
            owner.export_air(hf_model_path=cfg['model_file'], hf_model_device='cpu', hf_model_dtype=torch.float32,
                mode='export', quant_mode='enable', num_hidden_layers=args.layers, seq_len=args.rows,
                embedding_config={'embedding_in_omc':False, 'mul_twice':False}, segment='cpro',
                quant_bits=4, quanted_pth=str(quant_dir))
