"""Reusable 40-block CPU W4 golden from a locally tokenized 64-token prompt."""
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from decoder_golden_cache import reference_inputs
from qwen35_moe_dflash.execution.tokenizer import render
from qwen35_moe_dflash.target import prefill_fixture as pf
from qwen35_moe_dflash.target.layer_probe.common import checked, save_json
from qwen35_moe_dflash.target.prefill_t64.decoder_cases import state_roles
from qwen35_moe_dflash.target.prefill_t64.decoder_four_boundary import output_shape
from qwen35_moe_dflash.target.prefill_t64.segment_prefix import tensor_record
from qwen35_moe_dflash.target.prefill_t64.split_cpu_reference import decoder, load_cpu_group


LENGTH_CONTROLS = (('effective_length', '<i2', 64), ('allQLen', '<i8', 64), ('output_pos', '<i4', 63))


def read(path):
    return json.loads(path.read_bytes())


def repeat_positions(configured_prompt, tokens):
    phrase = '世界上最高的山'
    starts = [i+3 for i in range(len(tokens)-2) if tokens[i:i+3] == ['<|im_start|>', 'user', '\n']]
    if starts:
        if len(starts) != 1:
            raise ValueError(f'Cannot locate the user message in the retained token pieces: {tokens}')
        start, = starts
        stop = tokens.index('<|im_end|>', start)
        if '<|im_start|>' in tokens[start:stop]:
            raise ValueError('Unclosed user message in the retained chat')
    else:
        spans = [(i, j) for i in range(len(tokens)) for j in range(i+1, len(tokens)+1)
                 if ''.join(tokens[i:j]) == configured_prompt]
        if len(spans) != 1:
            raise ValueError(f'Cannot locate the configured prompt in the retained token pieces: {tokens}')
        start, stop = spans[0]
    source_text = ''.join(tokens[start:stop])
    # A saved vocabulary piece can contain U+FFFD for one byte of a multibyte character.
    if phrase not in source_text and not ('\ufffd' in source_text and phrase in configured_prompt):
        raise ValueError(f'Expected the mountain question in the retained user message, got {source_text!r}')
    choices = [(phrase, list(range(i, j))) for i in range(start, stop) for j in range(i+1, stop+1)
               if ''.join(tokens[i:j]) == phrase]
    choices.append((source_text, list(range(start, stop))))
    extra = 64 - len(tokens)
    for text, span in choices:
        copies, separators = divmod(extra, len(span))
        if copies < 1 or separators > copies or (separators and '\n' not in tokens):
            continue
        rows = list(range(start))
        for i in range(copies):
            rows.extend(span)
            if i < separators:
                rows.append(tokens.index('\n'))
        rows.extend(range(start, len(tokens)))
        if len(rows) == 64:
            return rows, source_text, (text+'\n')*separators + text*(copies-separators) + source_text
    raise ValueError('Cannot fill T64 with complete copies of the captured mountain text')


def local_inputs(checkpoint, folder):
    from transformers import AutoTokenizer

    # This is the user message from the original 19-token mountain chat.
    question = '世界上最高的山是哪座山？'
    with pf.hf_config_prefix(checkpoint, 4, {}):
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    original_ids = tokenizer.encode(render(question), add_special_tokens=False)
    pieces = tokenizer.batch_decode([[i] for i in original_ids], skip_special_tokens=False)
    rows, _, prompt = repeat_positions(question, pieces)
    ids = np.asarray([original_ids[i] for i in rows], dtype='<i4')
    visible = np.arange(2048) <= np.arange(64)[:, None]
    mask = np.where(visible, 0, -np.inf).astype('<f4')
    folder.mkdir()
    ids.tofile(folder/'input_ids.bin')
    mask.tofile(folder/'attention_mask.bin')
    for role, dtype, value in LENGTH_CONTROLS:
        np.asarray([value], dtype=dtype).tofile(folder/(role+'.bin'))
    plan = dict(input_origin='local_tokenizer', source_user_text=question, prompt=prompt,
                source_valid_rows=len(original_ids), source_positions=rows, token_ids=ids.tolist(),
                physical_rows=64, valid_rows=64, output_pos=63)
    save_json(folder/'inputs.json', plan)
    print(f'[CPU golden] 本机分词：{question} | {len(original_ids)} → {len(ids)} 个有效 token | output_pos=63',
          flush=True)
    return plan


def cpu_controls(folder, plan):
    ids = np.fromfile(folder/'input_ids.bin', '<i4')
    if (ids.size != 64 or not np.array_equal(ids, plan['token_ids']) or ids.min() < 0
            or ids.max() >= output_shape('logits')[-1]):
        raise ValueError('Saved input_ids differ from the 64 real token IDs in the valid64 input plan')
    for name, dtype, value in LENGTH_CONTROLS:
        if np.fromfile(folder/(name+'.bin'), dtype).tolist() != [value]:
            raise ValueError(f'Unexpected valid64 control {name}')
    mask = np.fromfile(folder/'attention_mask.bin', '<f4').reshape(1, 1, 64, 2048)
    positions = torch.arange(64, dtype=torch.int32)
    allowed = np.arange(2048)[None, :] <= np.arange(64)[:, None]
    if not (np.all(mask[0, 0][allowed] == 0) and np.all(mask[0, 0][~allowed] < 0)):
        raise ValueError('Expected the prefill mask to expose exactly the 64 causal query positions')
    controls = dict(position_ids=positions[None], new_kv_cache_pos=positions, valid_rows=64,
                    attention_mask=torch.from_numpy(mask))
    return torch.from_numpy(ids).long()[None], controls


@torch.inference_mode()
def compute(out, plan, attempt, ids, controls, source, checkpoint, weights):
    driver = pf.import_source(source)
    owner = sys.modules[driver.Qwen3_5MoeForCausalLMWrapper.__module__]
    with pf.hf_config_prefix(checkpoint, 4, {}):
        tokenizer = driver.AutoTokenizer.from_pretrained(str(checkpoint))
    records = {}

    def record(name, value, shape):
        if value.device.type != 'cpu' or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError(f'Invalid CPU golden tensor {name}: {value.device} {value.shape}')
        records[name] = tensor_record(out, name, value)

    for start in range(0, 40, 4):
        group = range(start, start + 4)
        cpu = load_cpu_group(owner, source, checkpoint, weights, group)
        if start == 0:
            hidden = cpu.model.model.embed_tokens(ids)
            if tuple(hidden.shape) != (1, 64, 2048) or hidden.dtype != torch.float16:
                raise ValueError('Expected checkpoint lookup to return FP16[1,64,2048]')
        for i in group:
            print(f'[CPU golden] L{i:02d} / L39', flush=True)
            qkv_stages = {} if i == 0 else None
            values = decoder(cpu, cpu.model.model.layers[i-start], i, hidden, controls, i == 39,
                             gdn_stages=qkv_stages)
            hidden = values['decoder_hidden']
            record(f'hidden_{i}', hidden, (1, 64, 2048))
            for role in state_roles(i):
                record(role, values[role], output_shape(role))
            if i == 0:
                qkv = qkv_stages['in_proj_qkv']
                record('mixed_qkv_0', qkv, (1, 64, 8192))
                tail = qkv[:, 60:64].transpose(1, 2)
                matched = int((tail == values['conv_state_0']).sum())
                tail_check = dict(exact_elements=matched, total_elements=tail.numel())
                if matched != tail.numel():
                    raise ValueError(f'CPU conv_state_0 differs from the last four physical QKV rows: {tail_check}')
            if i == 39:
                logits = values['logits']
                record('logits', logits, output_shape('logits'))
        del cpu

    top1_id = int(logits.argmax())
    top1 = dict(id=top1_id, text=tokenizer.decode([top1_id], skip_special_tokens=False),
                logit=float(logits.reshape(-1)[top1_id]))
    save_json(out/'manifest.json', dict(status='COMPLETE', backend='cpu', mode='40', phase='prefill',
              basis='CPU_W4_PREFILL_T64_VALID64_CHECKPOINT_LOOKUP', source_attempt=attempt,
              input_plan='inputs/inputs.json', model_file=str(checkpoint), quanted_pth=str(weights),
              token_ids=plan['token_ids'], physical_rows=64, valid_rows=64, output_pos=63, layers=list(range(40)),
              l0_state_vs_qkv_tail=tail_check,
              outputs=records, top1=top1))


def checked_golden(folder, token_ids, checkpoint, weights):
    meta = read(folder/'manifest.json')
    if ((meta['backend'], meta['mode'], meta['phase'], meta['status']) != ('cpu', '40', 'prefill', 'COMPLETE')
            or meta['basis'] != 'CPU_W4_PREFILL_T64_VALID64_CHECKPOINT_LOOKUP'
            or (meta['physical_rows'], meta['valid_rows'], meta['output_pos']) != (64, 64, 63)
            or meta['layers'] != list(range(40)) or meta['token_ids'] != token_ids
            or (meta['model_file'], meta['quanted_pth']) != (str(checkpoint), str(weights))
            or meta['l0_state_vs_qkv_tail'] != dict(exact_elements=32768, total_elements=32768)):
        raise ValueError(f'{folder}: incomplete or unrelated CPU valid64 golden')
    shapes = dict(mixed_qkv_0=(1, 64, 8192), logits=output_shape('logits'))
    for i in range(40):
        shapes[f'hidden_{i}'] = (1, 64, 2048)
        shapes.update({role: output_shape(role) for role in state_roles(i)})
    if meta['outputs'].keys() != shapes.keys():
        raise ValueError(f'{folder}: missing or unexpected golden outputs')
    for name, shape in shapes.items():
        row = meta['outputs'][name]
        if (row['path'] != name+'.bin' or tuple(row['shape']) != shape or row['dtype'] not in ('float16', 'float32')
                or row['bytes'] != np.prod(shape) * np.dtype(row['dtype']).itemsize):
            raise ValueError(f'{folder}: invalid {name} descriptor')
        checked(folder, row)
    return meta


def generate(cache, case, source, config):
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.build-', dir=cache) as temp:
        staged = Path(temp)/'golden'
        staged.mkdir()
        reference = reference_inputs(source, config, valid64_cpu=True)
        resources = reference['checkpoints']
        checkpoint, weights = [Path(resources[name]['directory']) for name in ('model_file', 'quanted_pth')]
        inputs = staged/'inputs'
        plan = local_inputs(checkpoint, inputs)
        ids, controls = cpu_controls(inputs, plan)
        binding = dict(reference=reference, token_ids=plan['token_ids'], valid_rows=64, output_pos=63,
                       mask_sha256=hashlib.sha256(controls['attention_mask'].numpy().tobytes()).hexdigest(),
                       cpu_driver_sha256=hashlib.sha256(inspect.getsource(compute).encode()).hexdigest())
        binding['input_origin'] = plan['input_origin']
        key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
        saved = cache/key
        with (cache/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            valid = False
            if saved.is_dir():
                try:
                    saved_inputs = saved/'inputs'
                    saved_plan = read(saved_inputs/'inputs.json')
                    input_files = ('input_ids', 'attention_mask', *(name for name, _, _ in LENGTH_CONTROLS))
                    if (read(saved/'binding.json') == binding and saved_plan == plan
                            and all((saved_inputs/(name+'.bin')).read_bytes() == (inputs/(name+'.bin')).read_bytes()
                                    for name in input_files)):
                        meta = checked_golden(saved, plan['token_ids'], checkpoint, weights)
                        valid = True
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    print(f'[CPU golden] Cached version needs repair: {exc}', flush=True)
            if valid:
                status = 'REUSED'
            else:
                print(f'[CPU golden] Generating {saved}', flush=True)
                compute(staged, plan, None, ids, controls, source, checkpoint, weights)
                meta = checked_golden(staged, plan['token_ids'], checkpoint, weights)
                status = 'COMPLETE'
                if reference_inputs(source, config, valid64_cpu=True) != reference:
                    raise ValueError('Reference configuration or checkpoints changed during the run')
                save_json(staged/'binding.json', binding)
                if saved.exists():
                    saved.rename(Path(tempfile.mkdtemp(prefix='incomplete-', dir=cache))/key)
                staged.rename(saved)
    if case != cache:
        # Separate experiments only need a reference to the persistent tensors.
        case.mkdir(parents=True, exist_ok=True)
        print(f'[CPU golden] Experiment {case} uses version {key}', flush=True)
        with tempfile.TemporaryDirectory(dir=case) as tmp:
            pointer = Path(tmp)/'cpu-valid64.json'
            save_json(pointer, dict(manifest=str(saved/'manifest.json'), source_attempt=meta.get('source_attempt')))
            pointer.replace(case/'cpu-valid64.json')
    print(f'[CPU golden] {status} {saved}/manifest.json | top1={meta["top1"]}', flush=True)
