#!/usr/bin/env bash
set -euo pipefail
whole=$1
section=$2
control=$3
private=$4
build=$5
ordered=$6
stable=$7
mountpoint -q /mnt/e
source /home/cann/.local/share/cann-x90/9.3.0/activate.sh >/dev/null
export PYTHONDONTWRITEBYTECODE=1
py=/home/cann/workspaces/ai-model-workspace/shared/envs/qwen3.5-py310/venv/bin/python
torchpy=/home/cann/.local/share/cann-x90/pytorch-2.9/venv/bin/python
driver="$whole/draft-cache-splice/full/src/compile.py"
args=("$whole/draft-cache-splice" "$control" "$ordered" "$section/draft-packed192-runtime/cube192" "$private" "$build" /home/cann/.local/share/cann-x90/9.3.0/upstream "$torchpy" "$whole/legacy-draft60/prepared" "$section/draft-kblock-matmul" "$section/colleague-matmul/overlay/colleaguemm" "$stable" --audit "$section/t64-domain/acceptance-audit" --kv32-op "$section/draft-kv32-gemm/two-fractals" --export-only)
cd "$whole/draft-kv32-sliced"
exec 8>prepare-models.lock
flock -n 8 || exit 0
nice -n 15 "$py" -Bu "$driver" "${args[@]}" --full-root "$whole/draft-splice-kv32"
nice -n 15 "$py" -Bu "$driver" "${args[@]}" --full-root "$whole/draft-kv32-sliced" --sliced-evidence "$ordered/draft-channel-layout/sliced/result.json"
