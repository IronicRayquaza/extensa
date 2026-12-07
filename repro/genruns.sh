#!/usr/bin/env bash
# Real-model decode runs (the three runs reported in the issue).
# Same prompt, greedy, 128 tokens, ctx 8192, --profile. Each run loads the model from scratch.
# Usage: EXTENSA=/path/to/extensa MODEL=... DFLASH=... OUT=... bash genruns.sh
set -u
EXTENSA=${EXTENSA:-/root/extensa}
M=${MODEL:-/opt/models/qwen4-35b-a3b-nvfp4}
D=${DFLASH:-/opt/models/qwen4-35b-a3b-dflash2}
OUT=${OUT:-/root/runs}; mkdir -p "$OUT"
cd "$EXTENSA"
P="Write a C++20 function that merges two sorted std::vector<int> into one sorted vector, then explain its complexity in two sentences."
run() {  # name, env..., -- extra args
    local name=$1; shift
    local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
    echo "=== $name ($(date +%T))"
    vmstat -n 2 > "$OUT/$name-vmstat.txt" & local vm=$!
    env "${envs[@]}" /usr/bin/time -f "wall=%e s maxrss=%M KB majflt=%F" \
        ./build/extensa generate "$M" --prompt "$P" --effort off --temp 0 --max-tokens 128 --ctx 8192 --profile "$@" \
        > "$OUT/$name.out" 2> "$OUT/$name.err"
    echo "exit=$?"
    kill $vm
    grep -E '^\[extensa\] (prefill|decode)|^\[(dflash2|verify|join40|cpu_moe)|wall=|error' "$OUT/$name.err" | cut -c1-260
    awk 'NR>2{ si+=$7; so+=$8; n++; if($7>pk)pk=$7 } END{printf "swap-in avg=%.0f KB/s peak=%d KB/s; swap-out avg=%.0f KB/s\n", si/n, pk, so/n}' "$OUT/$name-vmstat.txt"
}
run base-default X=1 --
run base-threads10 EXTENSA_CPU_THREADS=10 --
run dflash-default X=1 -- --dflash "$D"
echo ALL_RUNS_DONE
