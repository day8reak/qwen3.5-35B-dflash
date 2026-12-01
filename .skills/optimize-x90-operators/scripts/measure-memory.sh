#!/system/bin/sh
# Run on the CPro with a fresh sample file for each benchmark phase.
set -u
if [ "$#" -lt 2 ]; then
    echo "Usage: sh measure-memory.sh samples.csv command [args...]" >&2
    exit 2
fi
samples=$1
shift
if [ -e "$samples" ]; then
    echo "Sample file already exists: $samples" >&2
    exit 2
fi
printf '%s\n' 'uptime_s,stage,mem_total_kib,mem_available_kib,swap_free_kib,cma_free_kib,runner_rss_kib,runner_hwm_kib' > "$samples" || exit 1
job=
sample() {
    state=$1
    read -r uptime unused < /proc/uptime || return 1
    rss=
    hwm=
    if [ -n "$job" ] && [ -r "/proc/$job/status" ]; then
        stats=$(awk '/^VmRSS:/{r=$2} /^VmHWM:/{h=$2} END{print r, h}' "/proc/$job/status" 2>/dev/null)
        rss=${stats%% *}
        hwm=${stats#* }
    fi
    awk -v t="$uptime" -v stage="$state" -v rss="$rss" -v hwm="$hwm" '
        /^MemTotal:/ { total=$2 }
        /^MemAvailable:/ { available=$2 }
        /^SwapFree:/ { swap=$2 }
        /^CmaFree:/ { cma=$2 }
        END {
            if (!total || available == "") exit 1
            print t "," stage "," total "," available "," swap "," cma "," rss "," hwm
        }' /proc/meminfo >> "$samples"
}
sample before || exit 1
"$@" &
job=$!
while kill -0 "$job" 2>/dev/null; do
    sample running || break
    sleep 0.25
done
wait "$job"
benchmark_rc=$?
job=
sample after || exit 1
exit "$benchmark_rc"
