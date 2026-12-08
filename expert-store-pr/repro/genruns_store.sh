#!/usr/bin/env bash
# Same-day before/after: default RAM arena vs --expert-store mmap. The 52-token prompt and flags match the issue's
# genruns.sh; the 146-token prompt exercises the >= 96-token GPU prefill path. Page cache is dropped and swap is
# cycled before every run (needs root), so each run starts cold.
# Usage: EXTENSA=... MODEL=... DFLASH=... OUT=... bash genruns_store.sh mmap-long mmap mmap-normal mmap-dflash ram ram-long
set -u
EXTENSA=${EXTENSA:-/root/extensa}
M=${MODEL:-/opt/models/qwen4-35b-a3b-nvfp4}
DF=${DFLASH:-/opt/models/qwen4-35b-a3b-dflash2}
OUT=${OUT:-/root/runs/mmap}; mkdir -p "$OUT"
cd "$EXTENSA"
P="Write a C++20 function that merges two sorted std::vector<int> into one sorted vector, then explain its complexity in two sentences."
LP="You are reviewing a pull request for a C++20 inference engine. The change adds an optional memory-mapped store for \
mixture-of-experts weights so that machines with 16 GB of RAM can run a 35B parameter model without swapping. The store \
is a derived cache file built once from the original safetensors shards, validated with a header and a fingerprint, and \
mapped read-only. The default path keeps pinned transparent huge pages in RAM. List the three most important things a \
reviewer should check in this change, one short sentence each, then say which one you would test first and why."
run() {  # name, env..., -- extra args
  local name=$1; shift
  local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  local swaps; swaps=$(swapon --show=NAME --noheadings)
  sync; echo 3 > /proc/sys/vm/drop_caches; swapoff -a; for s in $swaps; do swapon "$s"; done  # empty swap, same devices
  echo "=== $name ($(date +%T))"
  vmstat -n 2 > "$OUT/$name-vmstat.txt" & local vm=$!
  env "${envs[@]}" /usr/bin/time -f "wall=%e s maxrss=%M KB majflt=%F" \
      ./build/extensa generate "$M" --effort off --temp 0 --max-tokens 128 --profile "$@" \
      > "$OUT/$name.out" 2> "$OUT/$name.err"
  echo "exit=$?"
  kill $vm
  grep -E '^\[extensa\] (ready|prefill|decode|expert store)|^\[prefill-gpu|wall=|error|hint' "$OUT/$name.err" | cut -c1-240
  awk 'NR>2{ si+=$7; so+=$8; bi+=$9; n++; if($7>pk)pk=$7; if($3>sw)sw=$3; if($6>bc)bc=$6 } END{printf "swap-in avg=%.0f KB/s peak=%d KB/s; swap-out avg=%.0f KB/s; peak swap used=%d MB; block read avg=%.0f KB/s; peak cache=%d MB\n", si/n, pk, so/n, sw/1024, bi/n, bc/1024}' "$OUT/$name-vmstat.txt"
}
for r in "$@"; do
  case $r in
    ram)          run ram-default X=1 -- --prompt "$P" --ctx 8192 ;;
    ram-long)     run ram-long X=1 -- --prompt "$LP" --ctx 8192 ;;
    mmap)         run mmap-default X=1 -- --prompt "$P" --ctx 8192 --expert-store mmap ;;
    mmap-normal)  run mmap-normal EXTENSA_EXPERT_STORE_MADV=normal -- --prompt "$P" --ctx 8192 --expert-store mmap ;;
    mmap-long)    run mmap-long-random X=1 -- --prompt "$LP" --ctx 8192 --expert-store mmap ;;
    mmap-dflash)  run mmap-dflash-random X=1 -- --prompt "$P" --ctx 8192 --expert-store mmap --dflash "$DF" ;;
  esac
done
