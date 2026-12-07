#!/usr/bin/env bash
# `extensa load-test` with peak RSS and swap traffic (vmstat every 2 s).
# Usage: EXTENSA=/path/to/extensa MODEL=... OUT=... bash loadtest.sh
set -u
EXTENSA=${EXTENSA:-/root/extensa}
M=${MODEL:-/opt/models/qwen4-35b-a3b-nvfp4}
OUT=${OUT:-/root/runs}; mkdir -p "$OUT"
cd "$EXTENSA"
vmstat -n 2 > "$OUT/loadtest-vmstat.txt" & VM=$!
/usr/bin/time -v ./build/extensa load-test "$M" --ctx 16384 > "$OUT/loadtest.txt" 2> "$OUT/loadtest-err.txt"
echo "EXIT=$?" >> "$OUT/loadtest.txt"
kill $VM
cat "$OUT/loadtest.txt"
grep -E 'extensa|error|note|Elapsed|Maximum resident|Major|Minor|File system' "$OUT/loadtest-err.txt"
awk 'NR>2{ if($7>si)si=$7; if($8>so)so=$8; if(min==""||$4<min)min=$4; if($3>sw)sw=$3 } END{print "peak si="si" so="so" KB/s, peak swap used="sw" KB, min free="min" KB"}' "$OUT/loadtest-vmstat.txt"
