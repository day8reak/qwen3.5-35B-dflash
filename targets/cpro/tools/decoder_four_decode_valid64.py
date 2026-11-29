"""Build one shared-input decoder comparison from the CPU prefill checkpoint."""
import os
from pathlib import Path
import sys

import torch

from decoder_cpu_decode_valid64 import greedy, select_prefill
from decoder_cpu_valid64 import checked_golden
from decoder_golden_cache import reference_inputs
from qwen35_moe_dflash.target import prefill_fixture as pf
from qwen35_moe_dflash.target.layer_probe.common import read_array, save_json, sha
from qwen35_moe_dflash.target.prefill_t64.decoder_cases import state_roles
from qwen35_moe_dflash.target.prefill_t64.segment_prefix import tensor_record
from qwen35_moe_dflash.target.prefill_t64.split_cpu_reference import decoder, load_cpu_group


@torch.inference_mode()
def capture(folder, parent, source, config):
    selection = os.getenv('CPU_VALID64_PREFILL_MANIFEST')
    reference = reference_inputs(source, config, valid64_cpu=True)
    manifest, binding = select_prefill(parent, Path(selection) if selection else None, reference,
                                       selector='CPU_VALID64_PREFILL_MANIFEST')
    checkpoint, weights = (Path(reference['checkpoints'][key]['directory'])
                           for key in ('model_file', 'quanted_pth'))
    prefill = checked_golden(manifest.parent, binding['token_ids'], checkpoint, weights)

    def saved(role):
        return torch.from_numpy(read_array(manifest.parent, prefill['outputs'][role]))

    token = greedy(saved('logits'))
    if token != prefill['top1']['id']:
        raise ValueError(f'{manifest}: top-1 disagrees with the saved logits')
    pos = prefill['valid_rows']
    position = torch.tensor([pos], dtype=torch.int32)
    mask = torch.zeros((1, 1, 1, 2048), dtype=torch.float32)
    mask[..., pos + 1:] = -torch.inf
    inputs = dict(input_ids=torch.tensor([[token]], dtype=torch.int32),
                  effective_length=torch.ones(1, dtype=torch.int16),
                  position_ids=position[None], new_kv_cache_pos=position,
                  all_length=torch.tensor([pos + 1], dtype=torch.int64), attention_mask=mask)
    layers = list(range(4))
    for i in layers:
        inputs.update({role: saved(role) for role in state_roles(i)})

    def records(directory, tensors):
        (folder/directory).mkdir()
        rows = {}
        for name, value in tensors.items():
            row = tensor_record(folder/directory, name, value)
            rows[name] = dict(row, path=f'{directory}/{row["path"]}')
        return rows

    feeds = records('inputs', inputs)
    for i in layers:
        for role in state_roles(i):
            if feeds[role]['sha256'] != prefill['outputs'][role]['sha256']:
                raise ValueError(f'{role}: serialized input differs from the prefill output')
    driver = pf.import_source(source)
    owner = sys.modules[driver.Qwen3_5MoeForCausalLMWrapper.__module__]
    cpu = load_cpu_group(owner, source, checkpoint, weights, layers)
    hidden = cpu.model.model.embed_tokens(inputs['input_ids'].long())
    controls = dict(position_ids=position[None], new_kv_cache_pos=position,
                    valid_rows=1, kv_length=pos + 1, attention_mask=mask)
    outputs = {}
    for i in layers:
        roles = state_roles(i)
        result = decoder(cpu, cpu.model.model.layers[i], i, hidden, controls, i == layers[-1],
                         before=[inputs[role] for role in roles])
        hidden = outputs[f'hidden_{i}'] = result['decoder_hidden']
        outputs.update({role: result[role] for role in roles})
    outputs['logits'] = result['logits']
    if any(not value.isfinite().all() for value in outputs.values()):
        raise ValueError('Nonfinite four-layer CPU decode reference')
    origin = dict(manifest=str(manifest), manifest_sha256=sha(manifest), valid_rows=pos,
                  token_ids=prefill['token_ids'], input_token=prefill['top1'])
    ref = dict(mode='4', phase='decode', from_valid64_prefill=True, prefill=origin,
               prompt='CPU valid64 prefill', prompt_length=pos, logits_position=pos,
               physical_rows=1, valid_rows=1, layers=layers, split_layer=4,
               model_file=str(checkpoint), quanted_pth=str(weights), config_sha256=sha(config),
               inputs=feeds, cpu=records('cpu', outputs))
    save_json(folder/'reference.json', ref)
    print(f'[L0–L3 decode] CPU prefill {manifest} | token={token} | position={pos} | KV={pos+1}', flush=True)
