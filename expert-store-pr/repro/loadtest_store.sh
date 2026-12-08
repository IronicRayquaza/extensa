#!/usr/bin/env bash
# `extensa load-test --expert-store mmap`: run 1 builds the store (deleted first), run 2 reuses it.
# Page cache is dropped before each run (needs root). vmstat every 2 s.
# Usage: EXTENSA=/path/to/extensa MODEL=... OUT=... bash loadtest_store.sh
set -u
EXTENSA=${EXTENSA:-/root/extensa}
M=${MODEL:-/opt/models/qwen4-35b-a3b-nvfp4}
OUT=${OUT:-/root/runs/mmap}; mkdir -p "$OUT"
cd "$EXTENSA"
rm -f "$M/.extensa-expert-store.bin"
for name in loadtest-build loadtest-reuse; do
  sync; echo 3 > /proc/sys/vm/drop_caches; sleep 5
  echo "=== $name $(date +%T)"
  vmstat -n 2 > "$OUT/$name-vmstat.txt" & VM=$!
  /usr/bin/time -v ./build/extensa load-test "$M" --ctx 16384 --expert-store mmap > "$OUT/$name.txt" 2> "$OUT/$name-err.txt"
  echo "EXIT=$?" >> "$OUT/$name.txt"
  kill $VM
  grep -E 'Host NVFP4|EXIT' "$OUT/$name.txt"
  grep -E 'expert store|Elapsed|Maximum resident|Major' "$OUT/$name-err.txt"
  awk 'NR>2{ if($3>sw)sw=$3; if(min==""||$4<min)min=$4; if($6>bc)bc=$6 } END{print "peak swap used="sw+0" KB, min free="min" KB, peak cache="bc" KB"}' "$OUT/$name-vmstat.txt"
done
