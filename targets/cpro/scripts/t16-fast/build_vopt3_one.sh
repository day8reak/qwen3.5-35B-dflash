#!/usr/bin/env bash
set -eo pipefail
BLOCK="${1:?usage: build_vopt3_one.sh BLOCK}"
NAME="t16_block${BLOCK}"

r=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$r/logs" "$r/atc-op-cache-vopt"
source /home/zjx/cpro-resources/handoffs/qwen35-dflash-20261207/env.sh > "$r/logs/vopt3-${NAME}-env.log" 2>&1

inc=/home/zjx/.local/share/cann-x90/host-tools/sysroot/usr/include
export CPLUS_INCLUDE_PATH="/home/zjx/.local/share/cann-x90/validation/full-pipeline-1k-20261207/compiler-include:$inc/c++/15:$inc/x86_64-linux-gnu/c++/15:$inc/x86_64-linux-gnu:$inc"
export C_INCLUDE_PATH="/home/zjx/.local/share/cann-x90/validation/full-pipeline-1k-20261207/compiler-include:$inc/x86_64-linux-gnu:$inc"
export LD_LIBRARY_PATH="/home/zjx/.local/share/cann-x90/9.3.0/host-compat/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TE_PARALLEL_COMPILER=1
export MAX_COMPILE_CORE_NUMBER=1

export ASCEND_CUSTOM_OPP_PATH="$r/ops-vopt/overlay/verify40vopt:$r/ops-fix/overlay/verify40fix:$r/ops-remote-math/overlay/verify40remote:$r/ops-math/overlay/verify40math:$r/ops-fp32/overlay/verify40scale:/home/zjx/.local/share/cann-x90/validation/full-pipeline-local-20261207-194648/dynamic-quant/overlay/dynamicfixed:$r/ops-extra/overlay/verify40extra:$r/ops-linear/overlay/verify40linear:$r/ops/overlay/verify40fresh"
CACHE_DIR="$r/atc-op-cache-vopt"

out="$r/vopt3-${NAME}"
mkdir -p "$out"
cd "$out"

t0=$(date +%s)
echo "=== [1/4] EXPORT vopt3-${NAME} ==="
PYTHONPATH="$r:${PYTHONPATH:-}" "$FRONTEND_PYTHON" -u "$r/export_staged40.py" t16_block --block "$BLOCK" --vopt > export.log 2>&1
tail -n 3 export.log

t1=$(date +%s)
echo "=== [2/4] COMPILE vopt3-${NAME} (export $((t1-t0))s) ==="
rm -rf kernel_meta
export GE_EXTERNAL_WEIGHT=2
ln -sfn "weight/${NAME}_weight_combined" "${NAME}_weight_combined"
flock /tmp/dflash-board-atc.lock "$ASCEND_HOME_PATH/bin/atc" \
  --external_weight=2 --framework=1 \
  --model="$PWD/weight/${NAME}.air" \
  --input_format=ND --soc_version=KirinX90 \
  --fusion_switch_file="$GE_FUSION_SWITCH_FILE" \
  --op_compiler_cache_mode=enable --op_compiler_cache_dir="$CACHE_DIR" \
  --output="$PWD/${NAME}" > compile.log 2>&1

t2=$(date +%s)
echo "=== [3/4] AUDIT vopt3-${NAME} (compile $((t2-t1))s) ==="
"$ASCEND_HOME_PATH/bin/atc" --mode=1 --om="$PWD/${NAME}.omc" --json="$PWD/model.json" > inspect.log 2>&1
python3 - <<'PY'
import json
from collections import Counter
doc = json.load(open('model.json'))
libs = Counter(); ops = Counter(); bad = []
for g in doc['graph']:
    for op in g['op']:
        ops[op['type']] += 1
        lib = ''
        for a in op.get('attr', []):
            if a['key'] == '_ge_attr_op_kernel_lib_name':
                lib = a['value'].get('s', '')
        libs[lib] += 1
        if 'aicpu' in lib.lower() or 'host_cpu' in lib.lower():
            bad.append((op['name'], op['type'], lib))
rep = {'pass': len(bad) == 0, 'bad': bad, 'libs': dict(libs), 'ops': dict(ops)}
open('placement-audit.json', 'w').write(json.dumps(rep, indent=2) + '\n')
print('PLACEMENT_AUDIT:', {'pass': rep['pass'], 'bad_count': len(bad), 'libs': rep['libs'], 'DynamicQuant': ops.get('DynamicQuant', 0)})
assert rep['pass'], bad
PY

echo "=== [4/4] DEPLOY vopt3-${NAME} ==="
PYTHONPATH="$R:$r:${PYTHONPATH:-}" python3 -u "$r/deploy_board_zero_delta.py" "$PWD" "$NAME" "vopt3-${NAME}" > deploy.log 2>&1
tail -n 6 deploy.log

rm -rf weight "${NAME}_weight_combined" kernel_meta deploy-assets "${NAME}-deploy.tgz"
t3=$(date +%s)
echo "VOPT3_ONE_DONE ${NAME} total=$((t3-t0))s (export=$((t1-t0))s compile=$((t2-t1))s deploy=$((t3-t2))s)"
