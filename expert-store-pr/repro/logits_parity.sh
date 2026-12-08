#!/bin/bash
# dump-logits parity: --expert-store mmap (x2, engine run-to-run noise) vs the default RAM arena (x1). Cold page cache each run.
set -u
cd "${EXTENSA:-/root/extensa}"
M=${MODEL:-/opt/models/qwen4-35b-a3b-nvfp4}
OUT=${OUT:-/root/runs/mmap}; mkdir -p "$OUT"
P="Write a C++20 function that merges two sorted std::vector<int> into one sorted vector, then explain its complexity in two sentences."
for r in mmap-a mmap-b ram-a; do
  sync; echo 3 > /proc/sys/vm/drop_caches; swaps=$(swapon --show=NAME --noheadings); swapoff -a; for s in $swaps; do swapon "$s"; done
  args=(); case $r in mmap*) args=(--expert-store mmap);; esac
  echo "=== logits-$r $(date +%T)"
  /usr/bin/time -f "wall=%e s" ./build/extensa dump-logits $M --prompt "$P" --ctx 8192 --out $OUT/logits-$r.f32 "${args[@]}" 2>&1 | grep -E "dumped|wall=|error"
done
python3 "$(dirname "$0")/cmp_logits.py" $OUT/logits-mmap-a.f32 $OUT/logits-mmap-b.f32
python3 "$(dirname "$0")/cmp_logits.py" $OUT/logits-mmap-a.f32 $OUT/logits-ram-a.f32
python3 "$(dirname "$0")/cmp_logits.py" $OUT/logits-mmap-b.f32 $OUT/logits-ram-a.f32
echo LOGITS_DONE
