import json
from pathlib import Path

def save_json(path,value):
    path.write_text(json.dumps(value,indent=2))

def select_native_depth(cfg, work, layers):
    model = Path(cfg['model_file']).resolve(strict=True)
    original = model / 'config.json'
    settings = json.loads(original.read_bytes())
    text = settings.get('text_config', settings)
    types = text['layer_types']
    if len(types) < layers:
        raise ValueError(f'{original}: requested {layers} layers, found {len(types)} layer_types')
    text['num_hidden_layers'] = layers
    text['layer_types'] = types[:layers]
    view = work / 'hf-model'
    view.mkdir()
    for path in model.iterdir():
        if path.name != 'config.json':
            (view / path.name).symlink_to(path, target_is_directory=path.is_dir())
    save_json(view / 'config.json', settings)
    cfg.update(model_file=str(view), quant_bits=4)
    print(f"[CPro AIR] HF config: {layers} layers, W4 checkpoint: {cfg['quanted_pth']}", flush=True)
    return dict(model_config=str(original), num_hidden_layers=layers, layer_types=text['layer_types'], quant_mode='enable', quant_bits=4, quanted_pth=cfg['quanted_pth'])
