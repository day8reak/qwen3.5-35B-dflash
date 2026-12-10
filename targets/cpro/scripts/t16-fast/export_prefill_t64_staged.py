#!/usr/bin/env python3
"""Export & compile modular staged T64 Prefill blocks (5x8L or 10x4L, <5 GiB/block)
using the KirinX90 T64 Prefill <4s baseline (targets/cpro/prefill-t64-under4s),
augmented with DFlash 8-layer feature outputs {1, 6, 11, 16, 22, 27, 32, 37}.

Each block takes [1, 64, 2048] FP16 hidden_states directly (using CPU CpuEmbed for
block 0 and existing staged-lm_head1 for the final token), eliminating 1.27 GB of
duplicate embed_tokens + lm_head weights and keeping every block well under CANN 9.3.0's
5 GiB stock GE FileConstant limit.
"""
import argparse
import concurrent.futures
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[4]
P64_ROOT = REPO_ROOT / "targets/cpro/prefill-t64-under4s"
FEATURE_LAYERS = (1, 6, 11, 16, 22, 27, 32, 37)
_SCHEMAS_DEFINED = False


def checksum(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_ge_schema_probe(out_dir: Path) -> Path:
    probe = out_dir / "check_op_schema"
    if probe.is_file():
        return probe
    ascend = Path(os.environ["ASCEND_HOME_PATH"]).resolve(strict=True)
    lib = ascend / "x86_64-linux/lib64"
    cmd = [
        "g++", "-std=c++17",
        str(P64_ROOT / "pytorch/cpro/check_op_schema.cpp"),
        f"-I{ascend / 'include'}",
        f"-L{lib}", f"-Wl,-rpath,{lib}",
        "-lgraph", "-lgraph_base", "-ldl",
        "-o", str(probe),
    ]
    subprocess.run(cmd, check=True)
    return probe


def create_slice_past_key_values(num_layers: int, start_layer: int, config, device, block_size: int = 32):
    import torch
    max_len = config.kv_cache_max_len
    num_kv_heads = config.num_key_value_heads
    head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
    max_blk = math.ceil(max_len / block_size)
    expand_len = num_kv_heads * head_dim // 16
    conv_dim = (
        config.linear_num_key_heads * config.linear_key_head_dim * 2
        + config.linear_num_value_heads * config.linear_value_head_dim
    )
    caches = []
    for i in range(num_layers):
        g_idx = start_layer + i
        if config.layer_types[g_idx] == "full_attention":
            k_cache = torch.zeros(max_blk, expand_len, block_size, 16, dtype=torch.float16, device=device)
            v_cache = torch.zeros(max_blk, expand_len, block_size, 16, dtype=torch.float16, device=device)
            caches.append((k_cache, v_cache))
        else:
            conv_state = torch.zeros(1, conv_dim, config.linear_conv_kernel_dim, dtype=torch.float16, device=device)
            recurrent_state = torch.zeros(
                1, config.linear_num_value_heads,
                config.linear_key_head_dim, config.linear_value_head_dim,
                dtype=torch.float16, device=device,
            )
            caches.append((conv_state, recurrent_state))
    return caches


def load_owner_slice(model_path: str, layer_num: int, start_layer_idx: int):
    """Load ONLY layers [start_layer_idx, start_layer_idx + layer_num) from HF safetensors.
    Skips embed_tokens, norm, and lm_head (handled externally by CpuEmbed and staged-lm_head1).
    Also caps max_position_embeddings to kv_cache_max_len (2048) for compact RoPE tables.
    """
    from importlib import import_module
    import torch
    from safetensors import safe_open
    from cpro.original_quant import canonicalkeys
    from cpro.host_weight_view import module_param

    source = import_module("models.export_model_wrapper_qwen3_5_moe")
    model_type = import_module("models.modeling_qwen3_5_moe_hiai_cpro").Qwen3_5MoeForCausalLM
    cfg = source._load_text_config(model_path)
    cfg.kv_cache_max_len = 2048
    cfg.max_position_embeddings = 2048
    cfg.mode_quant_enable = True
    cfg.pseudo_quant_enable = False

    original_reg = torch.nn.Module.register_parameter
    def placeholder(mod, name, param):
        if param is not None:
            param = torch.nn.Parameter(param.detach().to("meta"), requires_grad=param.requires_grad)
        return original_reg(mod, name, param)

    with patch.object(torch.nn.Module, "register_parameter", placeholder):
        model = model_type(cfg, num_layers=layer_num, start_layer_idx=start_layer_idx)

    checkpoint = Path(model_path)
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    for name, param in list(model.model.layers.named_parameters()):
        full_name = f"model.layers.{name}"
        hf_name = re.sub(r"^(\d+)\.", lambda m: f"layers.{int(m[1]) + start_layer_idx}.", name)
        if ".experts." in hf_name:
            continue
        try:
            canonicalkeys("target." + hf_name)
        except ValueError:
            pass
        else:
            continue
        matches = [k for k in ("model.language_model." + hf_name, "model." + hf_name, hf_name) if k in index]
        if len(matches) != 1:
            raise ValueError(f"cpro: cannot bind {full_name} ({hf_name}) to one HF weight: {matches}")
        key = matches[0]
        with safe_open(checkpoint / index[key], framework="pt", device="cpu") as sf:
            src = sf.get_tensor(key)
            assert tuple(src.shape) == tuple(param.shape), (full_name, src.shape, param.shape)
            ready = src.to(torch.float16).contiguous()
        module_param(model, full_name, ready)
    return model


def quantize_slice_from_packed(model, packed_dir: Path, start_layer_idx: int, qlinear_cls):
    """Bind pre-packed I4ZN W4 weights & scales directly from weights-forty-board-aligned
    via zero-copy torch.from_file() mmap. Zero repacking, ~1s per 8-layer block!
    """
    import torch

    DT = {
        "float16": torch.float16,
        "float32": torch.float32,
        "int8": torch.int8,
        "int32": torch.int32,
        "int64": torch.int64,
    }
    manifest = json.loads((packed_dir / "manifest.json").read_text())
    by_key = {rec["key"]: rec for rec in manifest["tensors"]}

    def mmap_spec(rec, role):
        spec = rec[role]
        folder = packed_dir / Path(rec["source_record"]).stem
        path = folder / spec["path"]
        dtype = DT[spec["dtype"]]
        shape = tuple(spec["shape"])
        count = math.prod(shape)
        assert path.stat().st_size == count * torch.empty((), dtype=dtype).element_size(), (rec["key"], role, path)
        return torch.from_file(str(path), shared=False, size=count, dtype=dtype).reshape(shape), path

    # Track source file paths for zero-copy linking during AIR export
    mapped_sources = {}

    linears = 0
    for full, mod in list(model.model.layers.named_modules()):
        if not isinstance(mod, torch.nn.Linear) or "shared_expert_gate" in full or "mlp.experts" in full:
            continue
        local_idx_str, rest = full.split(".", 1)
        global_idx = int(local_idx_str) + start_layer_idx
        identifier = f"target.layers.{global_idx}.{rest}.weight"
        rec = by_key[identifier]
        assert rec["kind"] == "linear_int4", (identifier, rec["kind"])
        w, wpath = mmap_spec(rec, "weights")
        s, spath = mmap_spec(rec, "scales")
        mapped_sources[w.data_ptr()] = (wpath, w.nbytes)
        if s.dtype == torch.float16:
            mapped_sources[s.data_ptr()] = (spath, s.nbytes)
        ql = qlinear_cls(W_q=w, scale=s, idx=linears)
        modparent, leaf = full.rsplit(".", 1)
        model.model.layers.get_submodule(modparent).add_module(leaf, ql)
        linears += 1

    for full, bank in list(model.model.layers.named_modules()):
        if not full.endswith(".mlp.experts"):
            continue
        local_idx_str, rest = full.split(".", 1)
        global_idx = int(local_idx_str) + start_layer_idx
        stem = f"layers.{global_idx}.{rest}"
        for label, key in (("w13", "gate_up_proj"), ("w2", "down_proj")):
            identifier = f"target.{stem}.{key}"
            rec = by_key[identifier]
            assert rec["kind"] == "expert_int4", (identifier, rec["kind"])
            packed_tensor, wpath = mmap_spec(rec, "weights")
            scale_i64, _spath = mmap_spec(rec, "scales")
            assert tuple(scale_i64.shape) == tuple(bank._parameters[label + "_scale"].shape), (identifier, scale_i64.shape)
            assert tuple(packed_tensor.shape) == tuple(bank._parameters[label + "_weight"].shape), (identifier, packed_tensor.shape)
            mapped_sources[packed_tensor.data_ptr()] = (wpath, packed_tensor.nbytes)
            for suffix, val in (
                ("weight", packed_tensor),
                ("scale", scale_i64),
                ("bias", torch.zeros(bank._parameters[label + "_bias"].shape, dtype=torch.float16)),
            ):
                bank.register_parameter(label + "_" + suffix, torch.nn.Parameter(val, requires_grad=False))
        print(f"Bound pre-packed expert bank {stem}", flush=True)

    remaining = [n for n, x in model.model.layers.named_parameters() if x.is_meta]
    if remaining:
        raise ValueError("Unbound layer parameters: " + repr(remaining))
    print(f"Bound pre-packed W4 linears={linears} for start_layer={start_layer_idx}", flush=True)
    return mapped_sources


def export_block_air(block_idx: int, layers_per_block: int, block_dir: Path, hf_dir: Path, packed_dir: Path):
    base = P64_ROOT / "pytorch"
    if os.getenv("TRANSFORMERS_SITE") and os.environ["TRANSFORMERS_SITE"] not in sys.path:
        sys.path.append(os.environ["TRANSFORMERS_SITE"])
    for p in (str(base), str(base / "cpro")):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    from transformers import activations, modeling_rope_utils
    from frontend_operators import define_schemas, bind_python_names
    from torch_delegate import LiteConfig, lite_export_context

    global _SCHEMAS_DEFINED
    if not _SCHEMAS_DEFINED:
        define_schemas()
        torch.utils.rename_privateuse1_backend("npu")
        torch.utils.generate_methods_for_privateuse1_backend(
            for_tensor=True, for_module=False, for_packed_sequence=False
        )
        _SCHEMAS_DEFINED = True

    torch.set_num_threads(2)

    air_work = block_dir / "air"
    if air_work.exists():
        shutil.rmtree(air_work)
    air_work.mkdir(parents=True)
    prev_cwd = os.getcwd()
    os.chdir(air_work)
    try:
        with lite_export_context(LiteConfig(target_soc="KirinX90")):
            from torch_delegate.lite_context import prepare_lite_torchair
            prepare_lite_torchair()
            bind_python_names()
            from allops_fx import install_meta, install_converters
            install_meta()
            import torchair
            from torchair.core import _torchair
            from torchair._ge_concrete_graph.ge_ir_pb2 import ModelDef
            from torchair._ge_concrete_graph.fx2ge_converter import (
                lite_converter_mode, _get_converter, GeConcreteGraph,
            )
            from torchair._utils import export_utils
            from file_constant_descriptors import typed_file_constant
            from state_input_names import preserve_state_input_names
            from ddk_compat import check
            from export_shared_weights import save as save_shared_weights
            from export_contracts import half_model_preserving_qlinear_scales
            from expert_weight_view import bind_packed_bytes, bind_prefill_gate_up_scales
            import export_glm_model_qwen3_5_moe as owner
            from models.modeling_qwen3_5_moe_hiai_cpro import (
                QLinear as CproQLinear,
                Qwen3_5MoeGatedDeltaNet,
            )

            with lite_converter_mode():
                install_converters()
                from models.conv_state import register_converter
                register_converter()
                from models.target_ops import register_converters
                register_converters()

            for name in ("npu_dynamic_quant", "npu_quant_matmul", "npu_grouped_matmul"):
                conv = _get_converter(getattr(torch.ops.npu, name).default)
                assert conv.__module__ == "allops_fx", (name, conv)

            start_layer = block_idx * layers_per_block
            t0 = time.time()
            model = load_owner_slice(str(hf_dir), layer_num=layers_per_block, start_layer_idx=start_layer)
            mapped_sources = quantize_slice_from_packed(model, packed_dir, start_layer_idx=start_layer, qlinear_cls=CproQLinear)
            bind_packed_bytes(model)
            half_model_preserving_qlinear_scales(model.model.layers.eval(), CproQLinear)
            bind_prefill_gate_up_scales(model)
            for module in model.model.layers.modules():
                if isinstance(module, Qwen3_5MoeGatedDeltaNet):
                    factor = -module.A_log.detach().float().exp()
                    module.register_buffer("negative_exp_A", factor)

            def fast_save_weights(inputs, file_path, weight_name, used_weight_num):
                from export_shared_weights import link_weight
                import numpy as np
                linked_b, written_b, saved = 0, 0, 0
                for param in inputs:
                    name = weight_name.get(id(param))
                    if name is None:
                        continue
                    target = Path(file_path) / name.replace(".", "_")
                    assert param.device.type == "cpu" and param.is_contiguous() and not target.exists()
                    length = param.numel() * param.element_size()
                    src_info = mapped_sources.get(param.data_ptr())
                    if src_info is not None and src_info[1] == length and src_info[0].is_file():
                        link_weight(src_info[0], target)
                        linked_b += length
                        saved += 1
                        continue
                    raw = param.detach().reshape(-1).view(torch.uint8).numpy()
                    assert raw.nbytes == length
                    raw.tofile(target)
                    written_b += length
                    saved += 1
                assert saved == used_weight_num, (saved, used_weight_num)
                print(
                    f"[block {block_idx}] Saved {saved} FileConstant weights "
                    f"(linked={linked_b / (1<<30):.2f}GiB written={written_b / (1<<20):.1f}MiB)",
                    flush=True,
                )

            feat_local = [
                i for i in range(layers_per_block) if (start_layer + i) in FEATURE_LAYERS
            ]
            feat_global = [start_layer + i for i in feat_local]
            print(
                f"[block {block_idx}] layers={start_layer}..{start_layer + layers_per_block - 1} "
                f"feat_global={feat_global} loaded in {time.time() - t0:.1f}s",
                flush=True,
            )

            class T64PrefillBlockWrapper(torch.nn.Module):
                def __init__(self, layers_mod, feat_indices):
                    super().__init__()
                    self.layers = layers_mod
                    self.feat_indices = tuple(feat_indices)

                def forward(
                    self,
                    hidden_states,
                    attention_mask,
                    position_ids,
                    past_key_values,
                    new_kv_cache_pos,
                    allQLen,
                    effective_length,
                ):
                    new_kv_cache_pos = new_kv_cache_pos.unsqueeze(1)
                    kv_caches_out = []
                    feat_outs = []
                    for idx, decoder_layer in enumerate(self.layers):
                        layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_values=past_key_values[idx],
                            output_attentions=False,
                            new_kv_cache_pos=new_kv_cache_pos,
                            use_cache=True,
                            layer_idx=idx,
                            allQLen=allQLen,
                            token_count=0,
                            export_flag=True,
                            linear_update_tensor=None,
                            effective_length=effective_length,
                        )
                        hidden_states = layer_outputs[0]
                        present_key_value = layer_outputs[1]
                        kv_caches_out.extend(present_key_value)
                        if idx in self.feat_indices:
                            feat_outs.append(hidden_states)
                    return (hidden_states, *kv_caches_out, *feat_outs)

            wrapper = T64PrefillBlockWrapper(model.model.layers, feat_local).eval()

            seq_len = 64
            max_seq_len = model.config.kv_cache_max_len
            hidden_states = torch.zeros([1, seq_len, model.config.hidden_size], dtype=torch.float16)
            attention_mask = torch.ones([1, 1, seq_len, max_seq_len], dtype=torch.float32) * float("-inf")
            position_ids = torch.arange(0, seq_len, dtype=torch.int32).unsqueeze(0)
            past_key_values = create_slice_past_key_values(
                layers_per_block, start_layer, model.config, "cpu", block_size=32
            )
            new_kv_cache_pos = torch.arange(0, seq_len, dtype=torch.int32)
            allQLen = torch.tensor([seq_len], dtype=torch.int64)
            effective_length = torch.tensor([seq_len], dtype=torch.int16)

            select_external_weights = export_utils._is_weight_externalized
            def use_file_weights(inputs, weight_name, graph):
                _, count = select_external_weights(inputs, weight_name, graph)
                return count > 0, count

            def write_air(serialized, options):
                graph = ModelDef.FromString(serialized)
                inventory = Counter(op.type for g in graph.graph for op in g.op)
                gdn_expected = layers_per_block * 3 // 4
                gqa_expected = layers_per_block // 4
                if inventory["X90FloatGateGdr"] != gdn_expected or inventory["X90PackGqa"] != 2 * gqa_expected:
                    raise ValueError(f"Unexpected T64 block graph inventory: {inventory}")
                output = Path(options["export_path_dir"]) / options["export_name"]
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(serialized)
                (air_work / "ge-operators.json").write_text(json.dumps(dict(inventory), indent=2))
                print(f"[block {block_idx}] AIR written: {output} (ops={sum(inventory.values())})", flush=True)

            export_subdir = f"t64_block{block_idx}_air"
            torch._dynamo.config.suppress_errors = False
            config = torchair.CompilerConfig()
            config.experimental_config.pattern_fusion_pass = False

            with ExitStack() as hooks:
                hooks.enter_context(patch.object(
                    GeConcreteGraph, "set_arg_pos_to_source",
                    preserve_state_input_names(GeConcreteGraph.set_arg_pos_to_source),
                ))
                file_constant = typed_file_constant(export_utils.ge.FileConstant)
                hooks.enter_context(patch.object(export_utils.ge, "FileConstant", file_constant))
                hooks.enter_context(patch.object(export_utils, "_save_weight2file", fast_save_weights))
                hooks.enter_context(patch.object(export_utils, "_is_weight_externalized", use_file_weights))
                hooks.enter_context(patch.object(_torchair, "check_cann_compat", check, create=True))
                hooks.enter_context(patch.object(torch.npu, "empty_cache", lambda: None, create=True))
                hooks.enter_context(patch.object(_torchair, "export", write_air, create=True))
                torchair.dynamo_export(
                    model=wrapper,
                    export_path=export_subdir,
                    dynamic=False,
                    config=config,
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    new_kv_cache_pos=new_kv_cache_pos,
                    allQLen=allQLen,
                    effective_length=effective_length,
                )

            air_file = air_work / export_subdir / "export.air"
            assert air_file.is_file(), f"Missing {air_file}"
            meta = {
                "block": block_idx,
                "start_layer": start_layer,
                "layers": layers_per_block,
                "feat_local": feat_local,
                "feat_global": feat_global,
                "air": str(air_file),
                "expected_inputs": 6 + 2 * layers_per_block,
                "expected_outputs": 1 + 2 * layers_per_block + len(feat_local),
            }
            (block_dir / "block_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
            del wrapper, model, past_key_values
            gc.collect()
            return air_file, meta
    finally:
        os.chdir(prev_cwd)


def _run_atc_with_ge_lib(cmd, work: Path, env: dict, log: Path, ge_lib: Path | None):
    import tempfile
    toolkit = Path(env["ASCEND_HOME_PATH"]).resolve(strict=True)
    atc_bin = toolkit / "bin/atc.bin"
    if ge_lib is None:
        with log.open("w") as lf:
            rc = subprocess.run(cmd, cwd=work, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        return rc, {"mode": "stock", "library": str(toolkit / "x86_64-linux/lib64/libge_common_base.so")}

    ge_lib = ge_lib.resolve(strict=True)
    ge_stat = ge_lib.stat()
    ovr = Path(tempfile.mkdtemp(prefix="cpro_ge_ovr_"))
    try:
        (ovr / "libge_common_base.so").symlink_to(ge_lib)
        run_env = dict(env)
        prev_ld = run_env.get("LD_LIBRARY_PATH", "")
        run_env["LD_LIBRARY_PATH"] = f"{ovr}:{toolkit / 'x86_64-linux/lib64'}:{toolkit / 'lib64'}" + (f":{prev_ld}" if prev_ld else "")
        deps = subprocess.check_output(["/lib64/ld-linux-x86-64.so.2", "--list", str(atc_bin)],
                                       env=run_env, text=True)
        resolved = None
        for line in deps.splitlines():
            if "libge_common_base.so =>" in line:
                resolved = line.split("=>", 1)[1].strip().split(" (", 1)[0]
                break
        if not resolved or not Path(resolved).samefile(ge_lib):
            raise RuntimeError(f"Expected atc.bin to resolve {ge_lib}, got {resolved}")

        direct_cmd = [str(atc_bin), *cmd[1:]]
        mapped_path = None
        with log.open("w") as lf:
            proc = subprocess.Popen(direct_cmd, cwd=work, env=run_env, stdout=lf, stderr=subprocess.STDOUT)
            maps = Path(f"/proc/{proc.pid}/maps")
            for _ in range(5000):
                if proc.poll() is not None:
                    break
                try:
                    for line in maps.read_text().splitlines():
                        parts = line.split(None, 5)
                        if len(parts) == 6 and parts[5].endswith("/libge_common_base.so"):
                            dev = os.makedev(*[int(x, 16) for x in parts[3].split(":")])
                            if (dev, int(parts[4])) != (ge_stat.st_dev, ge_stat.st_ino):
                                proc.terminate()
                                raise RuntimeError(f"atc.bin mapped unexpected libge_common_base.so: {line}")
                            mapped_path = parts[5]
                            break
                except FileNotFoundError:
                    break
                if mapped_path:
                    break
                time.sleep(0.01)
            rc = proc.wait()
        if not mapped_path:
            raise RuntimeError(f"Failed to verify live /proc/maps binding for {ge_lib} (rc={rc}), see {log}")
        return rc, {
            "mode": "source-patched",
            "library": str(ge_lib),
            "sha256": checksum(ge_lib),
            "resolved": resolved,
            "live_mapped": mapped_path,
        }
    finally:
        shutil.rmtree(ovr, ignore_errors=True)


def compile_block_omc(block_idx: int, air_file: Path, block_dir: Path, vendor: Path,
                      op_cache_dir: Path, te_parallel: int, ge_lib: Path | None = None):
    sys.path.insert(0, str(P64_ROOT / "compiler"))
    from audit_omc import audit_omc

    name = f"t64_block{block_idx}"
    atc_work = block_dir / "atc-work"
    if atc_work.exists():
        shutil.rmtree(atc_work)
    atc_work.mkdir(parents=True)
    disk_tmp = block_dir / "tmp"
    disk_tmp.mkdir(parents=True, exist_ok=True)

    # TorchAir FileConstant paths are relative to the parent of the graph directory.
    (atc_work / air_file.parent.name).symlink_to(air_file.parent.resolve(), target_is_directory=True)
    weights = block_dir / "weight"
    if weights.exists():
        shutil.rmtree(weights)
    weights.mkdir(parents=True)
    (atc_work / "weight").symlink_to(weights, target_is_directory=True)

    combined = f"{name}_weight_combined"
    for d in (atc_work, block_dir):
        link = d / combined
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(weights / combined)

    op_cache_dir.mkdir(parents=True, exist_ok=True)

    env = dict(
        os.environ,
        ASCEND_CUSTOM_OPP_PATH=str(vendor.resolve(strict=True)),
        ASCEND_CACHE_PATH=str(op_cache_dir.resolve()),
        XDG_CACHE_HOME=str(op_cache_dir.resolve()),
        TMPDIR="/tmp",
        PYTHONDONTWRITEBYTECODE="1",
        MULTI_THREAD_COMPILE="0",
        TE_PARALLEL_COMPILER=str(te_parallel),
    )
    env.pop("ASCEND_GE_PY_PASS_PATH", None)
    cmd = [
        "atc",
        "--framework=1",
        "--soc_version=KirinX90",
        "--input_format=ND",
        "--external_weight=2",
        "--op_compiler_cache_mode=enable",
        f"--op_compiler_cache_dir={op_cache_dir.resolve()}",
        f"--model={air_file.resolve()}",
        f"--output={block_dir / name}",
    ]
    log_path = block_dir / "atc.log"
    t0 = time.time()
    print(f"[block {block_idx}] Running ATC (ge_lib={ge_lib}) -> {block_dir / (name + '.omc')} ...", flush=True)
    rc, ge_info = _run_atc_with_ge_lib(cmd, atc_work, env, log_path, ge_lib)
    if rc != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(f"ATC failed for {name} (rc={rc}), tail:\n{tail}")

    comb_file = weights / combined
    if comb_file.exists():
        comb_file.unlink()
    for d in (atc_work, block_dir):
        link = d / combined
        if link.is_symlink():
            link.unlink()

    omc = block_dir / f"{name}.omc"
    sidecars = list(weights.glob("SubGraph_*.weight"))
    assert len(sidecars) == 1, f"Expected 1 weight sidecar, got {sidecars}"
    wbytes = sidecars[0].stat().st_size

    report = audit_omc(omc)
    rel = report["relocation"]
    print(
        f"[block {block_idx}] Compiled in {time.time() - t0:.1f}s: "
        f"omc={omc.stat().st_size / 1e6:.2f}MB weight={wbytes / (1<<30):.2f}GiB "
        f"tasks={report['kernel_tasks']} missing={report['missing_count']} "
        f"mismatches={len(report['kernel_mismatches'])} "
        f"fc_ok={rel['ok_fc_refs']}/{rel['total_fc_refs']} raw_var={rel['raw_var_args']} "
        f"ge_mode={ge_info['mode']}",
        flush=True,
    )
    if report["missing_count"] or report["kernel_mismatches"]:
        raise RuntimeError(f"OMC kernel audit failed: {report}")
    if rel["raw_var_args"] != 0 or rel["ok_fc_refs"] != rel["total_fc_refs"]:
        raise RuntimeError(f"OMC FileConstant relocation audit failed: {rel}")

    return {
        "omc": str(omc),
        "weight": sidecars[0].name,
        "weight_bytes": wbytes,
        "ge_common_base": ge_info,
        "audit": {
            "kernel_tasks": report["kernel_tasks"],
            "missing_count": report["missing_count"],
            "kernel_mismatches": len(report["kernel_mismatches"]),
            "relocation": rel,
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, default=0, help="Block index (0..num_blocks-1)")
    ap.add_argument("--layers-per-block", type=int, choices=(4, 8, 16, 20, 40), default=8)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--vendor", type=Path, required=True)
    ap.add_argument("--weight-cache", type=Path, required=True)
    ap.add_argument("--op-cache", type=Path, required=True)
    ap.add_argument("--hf-checkpoint", type=Path,
                    default=Path(os.environ["QWEN35_TARGET_CKPT"]) if os.environ.get("QWEN35_TARGET_CKPT") else None,
                    required=not bool(os.environ.get("QWEN35_TARGET_CKPT")),
                    help="Target HF checkpoint dir (or set QWEN35_TARGET_CKPT)")
    ap.add_argument("--packed-dir", type=Path,
                    default=Path(os.environ["DFLASH_PACKED_WEIGHTS"]) if os.environ.get("DFLASH_PACKED_WEIGHTS") else None,
                    required=not bool(os.environ.get("DFLASH_PACKED_WEIGHTS")),
                    help="Board-aligned packed weights dir (or set DFLASH_PACKED_WEIGHTS)")
    ap.add_argument("--ge-lib", type=Path, default=None, help="Patched libge_common_base.so (or set GE_COMMON_BASE_LIB)")
    ap.add_argument("--te-parallel", type=int, default=1)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    ge_lib = args.ge_lib
    if ge_lib is None and os.environ.get("GE_COMMON_BASE_LIB"):
        ge_lib = Path(os.environ["GE_COMMON_BASE_LIB"])

    num_blocks = 40 // args.layers_per_block
    assert 0 <= args.block < num_blocks, f"block {args.block} out of range 0..{num_blocks - 1}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TARGET_WEIGHT_CACHE"] = str(args.weight_cache.resolve())
    os.environ["GE_SCHEMA_PROBE"] = str(ensure_ge_schema_probe(args.out_dir))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    block_dir = args.out_dir / f"t64_block{args.block}"
    block_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_export:
        air_file = block_dir / "air" / f"t64_block{args.block}_air" / "export.air"
        assert air_file.is_file(), f"Missing {air_file}"
    else:
        air_file, _meta = export_block_air(
            args.block, args.layers_per_block, block_dir,
            args.hf_checkpoint.resolve(strict=True),
            args.packed_dir.resolve(strict=True),
        )

    if not args.skip_compile:
        res = compile_block_omc(
            args.block, air_file, block_dir,
            args.vendor, args.op_cache, args.te_parallel,
            ge_lib=ge_lib,
        )
        (block_dir / "compile_result.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
