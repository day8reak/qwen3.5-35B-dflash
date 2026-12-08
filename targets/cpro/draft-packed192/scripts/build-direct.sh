#!/usr/bin/env bash
set -euo pipefail
whole=$1
section=$2
build=$3
ordered=$4
private=$5
control=$6
self_dir=$(cd "$(dirname "$0")" && pwd)
source_graph="$whole/draft-kv32-sliced"
export_dir="$source_graph/compiler-inputs"
mountpoint -q /mnt/e
mountpoint -q "$whole"
cd "$self_dir"
exec 9>owner.lock
flock -n 9 || exit 0
source /home/cann/.local/share/cann-x90/9.3.0/activate.sh >logs/environment.log 2>&1
py=/home/cann/workspaces/ai-model-workspace/shared/envs/qwen3.5-py310/venv/bin/python
up=/home/cann/.local/share/cann-x90/9.3.0/upstream
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_COMPILE_CORE_NUMBER=1 TE_PARALLEL_COMPILER=1
export PATH="/home/cann/workspaces/ai-model-workspace/shared/targets/kirin9030/next-6.0.1.0/hdc:$PATH"
export TMPDIR="$self_dir/tmp" ASCEND_WORK_PATH="$self_dir/work" ASCEND_CACHE_PATH="$source_graph/cache" ASCEND_PROCESS_LOG_PATH="$self_dir/logs"
export LD_PRELOAD="$source_graph/cache/libretry.so"
export ASCEND_CUSTOM_OPP_PATH="$section/draft-kv32-gemm/two-fractals/overlay/draftkvrow:$whole/draft-cache-splice/overlay/draftcache:$control/target-softmax/overlay/draftwindow:$section/draft-kblock-matmul/overlay/draftsplit:$section/colleague-matmul/overlay/colleaguemm:/home/cann/.local/share/cann-x90/examples/stable-arg-max-20261129T030909Z/rebuild/overlay/x90draft"
test -r "$export_dir/draft-abi.json"
ln -sfn "$export_dir" compiler-inputs
ln -sfn "$source_graph/export-payload.json" export-payload.json
# Embedding is the documented compiler default. The learned source and its exported IR are reused.
if [[ ! -e SHA256SUMS ]]; then
  exec 8>"$build/chunk-atc.lock"
  flock 8
  unset GE_EXTERNAL_WEIGHT
  direct="$build/draft-embedded-direct"
  mkdir -p "$direct"
  export SAVE_AIR_FILE="$direct/draft.air"
  if [[ ! -s "$direct/draft.omc" ]] || ! grep -Fq '[PASS] mobile model path: renamed onlinec -> draft.omc' "$self_dir/logs/compile.log"; then
    (cd "$direct" && nice -n 12 "$up/build/cann_lm_compile" "$export_dir/ep_json_with_ascend_ir.json" "$export_dir/weight_info.json" draft) >"$self_dir/logs/compile.log" 2>&1
  fi
  test -s "$direct/draft.air" && test -s "$direct/draft.omc"
  ln -sfn "$direct/draft.air" "$self_dir/draft.air"
  ln -sfn "$direct/draft.omc" "$self_dir/draft.omc"
  flock -u 8
  "$py" -Bu - "$self_dir" "$source_graph" "$private" <<'PY'
from pathlib import Path
from collections import Counter
import hashlib,sys,json
root,src,private=map(Path,sys.argv[1:])
sys.path.insert(0,str(private));from mobile_kernel_inventory import metadata
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
    return h.hexdigest()
omc=root/'draft.omc'
assert omc.stat().st_size>1_700_000_000 and not (root/'weight').exists()
tasks=metadata(omc,True)
baseline=json.loads((src/'tasks.json').read_bytes())
def counts(inv):return Counter(t['type'] for t in inv['device_tasks'] if t['stub'])
assert counts(tasks)==counts(baseline) and not tasks['missing_count'] and not tasks['kernel_mismatches']
tasks['present_types']=dict(counts(tasks))
(root/'tasks.json').write_text(json.dumps(tasks)+'\n')
identities={name:sha(root/name) for name in ('draft.omc','draft.air')}
sums=''.join(value+'  '+name+'\n' for name,value in identities.items())
tmp=root/'checksums.tmp';tmp.write_text(sums);tmp.replace(root/'SHA256SUMS')
(root/'packing.json').write_text(json.dumps(dict(parent_omc=sha(src/'draft.omc'),embedded_omc=identities['draft.omc'],
    parent_export=sha(src/'compiler-inputs/ep_json_with_ascend_ir.json'),embedded_bytes=omc.stat().st_size,
    parent_aux_bytes=(src/'weight/weight_0.weight').stat().st_size,external_weight_setting='unset',device_tasks=tasks['present_types']),indent=2)+'\n')
PY
fi
exec "$py" -Bu "$control/src/qualify_candidate.py" "$self_dir" "$control" "$ordered/draft-cache-splice-full-runtime" "$section/draft-packed192-runtime/cube192" "$private" "$build" "$ordered/draft-kv32-sliced-embedded-runtime"
