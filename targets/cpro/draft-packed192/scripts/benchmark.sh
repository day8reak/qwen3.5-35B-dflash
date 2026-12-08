#!/usr/bin/env bash
set -euo pipefail
whole=$1
section=$2
build=$3
ordered=$4
private=$5
here=$(cd "$(dirname "$0")" && pwd)
runtime=draft-kv32-sliced-embedded-runtime
py=/home/cann/workspaces/ai-model-workspace/shared/envs/qwen3.5-py310/venv/bin/python
cd "$here"
mountpoint -q /mnt/e
exec 9>benchmark.lock
flock -n 9 || exit 0
export PATH="/home/cann/workspaces/ai-model-workspace/shared/targets/kirin9030/next-6.0.1.0/hdc:$PATH"
export LD_PRELOAD="$whole/draft-kv32-sliced/cache/libretry.so" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$here/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
steady="$section/draft-packed192-runtime/cube192/steady"
test -d "$steady"
mkdir -p "$ordered/$runtime/window-series"
"$py" -Bu "$steady/measure_series.py" run "$steady" "$steady/../independent" "$ordered/$runtime/window-series" "$ordered/$runtime/window-only" "$private"
"$py" -Bu "$section/t64-domain/suffix-acceptance/measure.py" "$section" "$ordered" "$private" "$runtime"
"$py" -Bu "$section/t64-domain/suffix-acceptance/compare_offers.py" "$section" "$ordered" draft-cache-splice-full-runtime "$runtime"
"$py" -Bu "$whole/draft-kv32-sliced/src/profile_gathers.py" embedded "$whole" "$section" "$build" "$ordered" "$private"
