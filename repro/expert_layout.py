"""Read only the safetensors JSON headers and report how each routed expert's tensors are laid out on disk.

Shows that an expert's 12 tensors (3 weights, 3 block scales, 6 F32 scalars) are spread over three regions
of a shard ~2.7 GB apart, with a different relative layout per expert and no 4 KiB / 64 B alignment, so the
raw shards cannot be mmap'd as Extensa's uniform 1.69 MiB expert slots without repacking.

Usage: python3 expert_layout.py [/path/to/qwen4-35b-a3b-nvfp4]
"""
import collections
import glob
import json
import os
import re
import struct
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "/opt/models/qwen4-35b-a3b-nvfp4"
pat = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$")
experts = collections.defaultdict(dict)  # (layer, expert) -> {suffix: (shard, start, end, dtype)}
for f in sorted(glob.glob(root + "/model-*.safetensors")):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    base = 8 + n
    for k, v in hdr.items():
        m = pat.match(k)
        if m:
            s, e = v["data_offsets"]
            experts[(int(m[1]), int(m[2]))][m[3]] = (os.path.basename(f), base + s, base + e, v["dtype"])

print("experts found:", len(experts))
layouts, spans, aligned = collections.Counter(), collections.Counter(), collections.Counter()
multi_shard = 0
for key, t in experts.items():
    if len({x[0] for x in t.values()}) > 1:
        multi_shard += 1
        continue
    lo = min(x[1] for x in t.values())
    hi = max(x[2] for x in t.values())
    rel = tuple(sorted((x[1] - lo, x[2] - x[1], name, x[3]) for name, x in t.items()))
    layouts[rel] += 1
    spans[hi - lo] += 1
    aligned[lo % 4096 == 0, lo % 64] += 1
print("experts split across shards:", multi_shard)
print("distinct relative layouts:", len(layouts), " most common spans:", dict(spans.most_common(3)))
print("start alignment (4K-aligned?, offset mod 64):", dict(aligned.most_common(4)))
rel, cnt = layouts.most_common(1)[0]
print(f"example layout ({cnt} expert(s)):")
for off, size, name, dt in rel:
    print(f"  +{off:>10} {size:>7} B {dt:>8} {name}")
