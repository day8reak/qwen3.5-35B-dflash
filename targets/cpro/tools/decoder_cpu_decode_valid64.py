"""Continue a completed CPU valid64 prefill from its saved logits and per-layer caches."""
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import torch

from decoder_cpu_valid64 import checked_golden
from decoder_golden_cache import reference_inputs
from decoder_prefill40_valid64 import read
from qwen35_moe_dflash.target import prefill_fixture as pf
from qwen35_moe_dflash.target.layer_probe.common import checked, read_tensor, save_json, sha
from qwen35_moe_dflash.target.prefill_t64.decoder_cases import cache_rows, state_roles
from qwen35_moe_dflash.target.prefill_t64.decoder_four_boundary import output_shape
from qwen35_moe_dflash.target.prefill_t64.segment_prefix import tensor_record
from qwen35_moe_dflash.target.prefill_t64.split_cpu_reference import decoder, load_cpu_group

MAX_NEW_TOKENS = 16
KV_LAYERS = list(range(3, 40, 4))


def select_prefill(parent, manifest, reference, *, selector='--cpu-decode-from'):
    if manifest is None:
        matches = []
        for path in sorted(parent.glob('*/manifest.json')):
            binding = read(path.parent/'binding.json')
            if binding.get('input_origin') == 'local_tokenizer' and binding['reference'] == reference:
                matches.append(path)
        if not matches:
            raise FileNotFoundError(f'No completed local valid64 CPU prefill matches this configuration under {parent}. '
                                    f'Complete the CPU valid64 prefill or select its manifest with {selector}.')
        if len(matches) > 1:
            raise ValueError(f'Multiple compatible CPU prefills. Select the previous run with {selector}: '
                             + ', '.join(map(str, matches)))
        manifest, = matches
    manifest = manifest.resolve(strict=True)
    if manifest.name != 'manifest.json':
        raise ValueError('Select manifest.json from the completed CPU valid64 prefill')
    binding = read(manifest.parent/'binding.json')
    if binding['reference'] != reference:
        raise ValueError(f'{manifest}: CPU weights or reference configuration differ from the prefill')
    return manifest, binding


def greedy(logits):
    if tuple(logits.shape) != output_shape('logits') or not torch.isfinite(logits).all():
        raise ValueError('Expected one finite full-vocabulary CPU logit vector')
    return int(logits.argmax())


@torch.inference_mode()
def continue_prefill(out, manifest, prefill, source, checkpoint, weights):
    def tensor(role):
        spec = prefill['outputs'][role]
        return torch.from_numpy(read_tensor(manifest.parent/spec['path'], spec))

    driver = pf.import_source(source)
    owner = sys.modules[driver.Qwen3_5MoeForCausalLMWrapper.__module__]
    with pf.hf_config_prefix(checkpoint, 4, {}):
        tokenizer = driver.AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    config = checkpoint/'generation_config.json'
    eos = read(config).get('eos_token_id') if config.is_file() else None
    if eos is None:
        eos = tokenizer.eos_token_id
    stop_ids = set(eos if isinstance(eos, list) else ([] if eos is None else [eos]))

    seed = greedy(tensor('logits'))
    if seed != prefill['top1']['id']:
        raise ValueError('Prefill logits disagree with the recorded top-1')
    ids = [seed]
    states = [[tensor(role) for role in state_roles(layer)] for layer in range(40)]
    steps = []
    print(f'[CPU decode] prefill top-1 = {seed} | {tokenizer.decode(ids)!r}', flush=True)
    while len(ids) < MAX_NEW_TOKENS and ids[-1] not in stop_ids:
        pos = prefill['valid_rows'] + len(steps)
        position = torch.tensor([pos], dtype=torch.int32)
        mask = torch.zeros((1, 1, 1, 2048), dtype=torch.float32)
        mask[..., pos+1:] = -torch.inf
        controls = dict(position_ids=position[None], new_kv_cache_pos=position, valid_rows=1,
                        kv_length=pos+1, attention_mask=mask)
        hiddens, keys, values = [], [], []
        for start in range(0, 40, 4):
            group = range(start, start+4)
            cpu = load_cpu_group(owner, source, checkpoint, weights, group)
            if start == 0:
                hidden = cpu.model.model.embed_tokens(torch.tensor([[ids[-1]]], dtype=torch.long))
            for layer in group:
                result = decoder(cpu, cpu.model.model.layers[layer-start], layer, hidden, controls, layer == 39,
                                 before=states[layer])
                hidden = result['decoder_hidden']
                hiddens.append(hidden[0, 0])
                states[layer] = [result[role] for role in state_roles(layer)]
                if layer in KV_LAYERS:
                    k, v = states[layer]
                    keys.append(cache_rows(k, pos, pos+1)[0])
                    values.append(cache_rows(v, pos, pos+1)[0])
            del cpu
        logits = result['logits']
        predicted = greedy(logits)
        folder = out/f'position-{pos}'
        folder.mkdir()
        records = {}
        for name, value in [('logits', logits), ('hidden_states', torch.stack(hiddens)),
                            ('key_rows', torch.stack(keys)), ('value_rows', torch.stack(values))]:
            if not torch.isfinite(value).all():
                raise ValueError(f'Nonfinite CPU {name} at decode position {pos}')
            records[name] = tensor_record(folder, name, value)
        steps.append(dict(position=pos, kv_length=pos+1, input_id=ids[-1], predicted_id=predicted, outputs=records))
        ids.append(predicted)
        print(f'[CPU decode] {len(ids)}/{MAX_NEW_TOKENS} pos={pos} | {ids[-2]} → {predicted} | '
              f'{tokenizer.decode(ids, skip_special_tokens=True)!r}', flush=True)
    return dict(status='COMPLETE', backend='cpu', phase='decode', prefill_manifest=str(manifest),
                prompt_length=64, max_new_tokens=MAX_NEW_TOKENS, generated_token_ids=ids,
                generated_text=tokenizer.decode(ids, skip_special_tokens=True), kv_layers=KV_LAYERS,
                eos_token_ids=sorted(stop_ids), stop_reason='eos' if ids[-1] in stop_ids else 'length', steps=steps)


def generate_decode(cache, case, manifest, source, config):
    reference = reference_inputs(source, config, valid64_cpu=True)
    parent = cache.parent.parent/'40-prefill-t64/valid64-cpu'
    manifest, binding = select_prefill(parent, manifest, reference)
    resources = reference['checkpoints']
    checkpoint, weights = [Path(resources[name]['directory']) for name in ('model_file', 'quanted_pth')]
    ids = binding['token_ids']
    if len(ids) != 64:
        raise ValueError(f'{manifest}: expected 64 prompt token IDs')
    print(f'[CPU decode] 读取 prefill：{manifest}', flush=True)
    prefill = checked_golden(manifest.parent, ids, checkpoint, weights)
    recipe = dict(prefill_manifest_sha256=sha(manifest), prefill_binding_sha256=sha(manifest.parent/'binding.json'),
                  decode_driver_sha256=sha(Path(__file__)), max_new_tokens=MAX_NEW_TOKENS)
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    saved = cache/key
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            result = read(saved/'manifest.json')
            generated = result['generated_token_ids']
            if (result['status'] != 'COMPLETE' or result['binding'] != recipe
                    or generated != [prefill['top1']['id'], *(s['predicted_id'] for s in result['steps'])]
                    or not 1 <= len(generated) <= MAX_NEW_TOKENS or not isinstance(result['generated_text'], str)
                    or set(generated[:-1]).intersection(result['eos_token_ids'])
                    or (generated[-1] not in result['eos_token_ids'] and len(generated) != MAX_NEW_TOKENS)):
                raise ValueError('Decode cache does not match the prefill or generation trajectory')
            for index, step in enumerate(result['steps']):
                pos = 64 + index
                if ((step['position'], step['kv_length'], step['input_id']) != (pos, pos+1, generated[index])
                        or set(step['outputs']) != {'logits', 'hidden_states', 'key_rows', 'value_rows'}):
                    raise ValueError(f'Incomplete decode record for position {pos}')
                for row in step['outputs'].values():
                    checked(saved/f'position-{pos}', row)
            status = 'REUSED'
        except (OSError, ValueError, KeyError, TypeError):
            with tempfile.TemporaryDirectory(prefix='.build-', dir=cache) as tmp:
                stage = Path(tmp)/'golden'
                stage.mkdir()
                result = continue_prefill(stage, manifest, prefill, source, checkpoint, weights)
                if reference_inputs(source, config, valid64_cpu=True) != reference:
                    raise ValueError('CPU reference or weights changed during decode')
                result['binding'] = recipe
                save_json(stage/'manifest.json', result)
                if saved.exists():
                    saved.rename(Path(tempfile.mkdtemp(prefix='incomplete-', dir=cache))/key)
                stage.rename(saved)
            status = 'COMPLETE'
    if case != cache:
        case.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=case) as tmp:
            pointer = Path(tmp)/'cpu-decode.json'
            save_json(pointer, dict(manifest=str(saved/'manifest.json')))
            pointer.replace(case/'cpu-decode.json')
    print(f'[CPU decode] {status} {saved}/manifest.json\n'
          f'IDs: {result["generated_token_ids"]}\n文本: {result["generated_text"]}', flush=True)
