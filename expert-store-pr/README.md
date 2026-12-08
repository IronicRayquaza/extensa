# `--expert-store mmap`: measurements for the PR

Same laptop and lab as the issue (see `../hardware.md`): i5-10500H (6C/12T), 16 GB DDR4, RTX 3050 Laptop 4 GB (`sm_86`),
SATA SSD. WSL2 Ubuntu 24.04 capped at 13 GB RAM (12.7 GiB visible) with a 16 GB swap partition. Model and store on the
same SATA SSD. Qwen4-35B-A3B-NVFP4 `7d83fac`, DFlash2 `162f0a5`. Extensa = upstream `0843f40` + this PR.

Every run starts with a cold page cache (`echo 3 > /proc/sys/vm/drop_caches`) and empty swap.

## Correctness

| Check | Result | Log |
|---|---|---|
| Unit tests | 55 pass + 1 env-gated skip | `logs/unit-tests-final.txt` |
| Real store byte parity (`EXTENSA_TEST_EXPERT_STORE`) | all 122,880 copy ops (16.88 GiB) equal the shard bytes, every pad zero; 56/56 | `logs/unit-tests-with-real-store-parity.txt` |
| `dump-logits`, 29 rows x 248,320 | mmap vs RAM arena: **bit-identical** (max abs diff 0); mmap vs mmap: bit-identical | `logs/logits-parity.txt` |
| GPU prefill on the file-backed pointer | every 146-token mmap run takes `forward_prefill_gpu` (`[prefill-gpu B=146 ... streamed=9.5-9.7GB]`) with no errors | `round*/mmap-long*.err` |

Greedy `generate` text is not a parity signal on this engine: it already differs between RAM-arena runs (thread count
changes CPU reduction order; async promotions change the GPU/CPU expert split), e.g. the issue's `base-default` and
`base-threads10` diverge at the first word. That is why the parity checks above use bytes and logits.

## `load-test --ctx 16384`

| | RAM arena (issue) | mmap, first run (builds store) | mmap, store reused |
|---|---|---|---|
| Wall time | 3 min 42 s | 1 min 52 s | **20.7 s** (21.4 s on the final binary) |
| Expert arena | 197 s packing into swap | 91.9 s store build | 0.04-0.10 s (validate + map) |
| Peak swap used | 10.3 GiB | 0 | 0 |
| Page cache during the expert phase | - | flat ~0.9-1.2 GiB, ~10 GiB free | - |

The first build of the builder let page cache grow to 11 GiB: WSL2 sets `read_ahead_kb=8192`, and expert tensors are
stored in name order (`experts.1`, `experts.10`, `experts.100`, ...), so readahead mostly fetched ranges other groups
needed later. Source fds now use `POSIX_FADV_RANDOM`; `logs/loadtest-build*` is the fixed builder.

## `generate`, 52-token prompt (issue's prompt), greedy, 128 tokens, ctx 8192

| | RAM arena, same day | mmap (default `MADV_RANDOM`) |
|---|---|---|
| Expert arena ready | 223 s (packing) | 0.04-0.28 s |
| Warm cache (780 slots) | 13.1 s | 2.5-2.7 s |
| Prefill | 96 s (0.5 tok/s) | 52-58 s (0.9-1.0 tok/s) |
| **Decode** | **1.09 tok/s** (issue: 1.02) | **1.44 / 1.45 / 1.57 / 1.66 / 1.71 tok/s** (5 runs, median 1.57) |
| Wall time | 487 s (issue: 450 s) | 165-187 s |
| Peak swap used | 10.5 GiB | 0-6 MB |
| Swap-out average | 34.6 MB/s | 0-0.2 MB/s |

With `--dflash`: mmap 1.74 tok/s (80.2% accept, 5.77 tok/round), wall 183 s, one run. The issue's RAM-arena DFlash2 run
was 1.14 tok/s and 463 s (different day, not re-run).

## `generate`, 146-token prompt (GPU prefill path), greedy, 128 tokens, ctx 8192

| | RAM arena | mmap (default `MADV_RANDOM`) |
|---|---|---|
| Prefill | 166.8 s / 204.0 s (0.9 / 0.7 tok/s) | **19.9 / 20.9 / 22.6 s** (7.3 / 7.0 / 6.5 tok/s) |
| Decode | 2.26 / 2.47 tok/s | 1.73 / 3.42 / 1.78 tok/s |
| Wall time | 520 s / 547 s | 122 s / 110 s / 136 s |
| Peak swap used | 10.0 / 8.6 GiB | 0-6 MB |

Decode after a long prompt was slower with mmap in 2 of 3 runs. I have not isolated why. Decode speed also moves with the
generated text (different routing and cache-hit rate), so single runs are noisy.

## `MADV_NORMAL` vs `MADV_RANDOM` (`EXTENSA_EXPERT_STORE_MADV`)

| | `normal` | `random` |
|---|---|---|
| Decode, 52-token prompt | 0.86 / 0.90 tok/s | 1.44-1.71 tok/s |
| Prefill, 146-token prompt | 80.8 s (`random` before prefill got `WILLNEED`: stopped after 10 min at ~12 MB/s of 4 KiB faults) | 19.9-22.6 s (with `WILLNEED`) |
| Warm cache, 780 slots | 2.6 s (with `WILLNEED`), 19.3 s (without) | 109 s without `WILLNEED`, 2.5 s with |

Each missed expert is a 1.69 MiB slot. Under `normal`, a fault reads up to `read_ahead_kb` around it, which is 8 MiB on
WSL2, so mostly neighbouring experts that are never used. Under `random`, decode reads only what it touches, but bulk
copies (warm-cache hydration, GPU prefill streaming and slot refill) fault 4 KiB at a time, so the PR queues
`MADV_WILLNEED` for exactly the slots those paths are about to copy. Native Linux usually has `read_ahead_kb=128`, so
`normal` may behave differently there. Not measured.

## Runs and files

- `logs/round1-no-swap/`: a bug in my run script (`swapoff -a; swapon -a`) left WSL's swap device off, so these mmap
  runs had **no swap device at all**. `mmap-random` (RANDOM without `WILLNEED`) and `mmap-long` (NORMAL, 146 tokens)
  are from an earlier build of the branch, kept for the comparison above. The RAM arena cannot load without swap here:
  with the device off it stops at the startup guard, which now points at `--expert-store mmap` (in `runs-console.txt`).
- `logs/round2-swap/`: everything with the 16 GB swap partition on: both RAM-arena baselines and repeat mmap runs.
- `logs/runs-console.txt`: the console summary of every benchmark batch, including runs whose per-run files were
  overwritten by a later run with the same name.
- `repro/`: `loadtest_store.sh`, `genruns_store.sh`, `parity_store.sh`, `logits_parity.sh` + `cmp_logits.py`.

## Not tested

- Native Linux. Everything ran under WSL2 (Hyper-V vCPUs, WSL memory handling, 8 MiB readahead).
- NVMe. Model, store and swap were on one SATA SSD.
- 32 GB+ hosts and the THP-pinned path. The default packing code is moved verbatim into `pack_experts_in_ram()`, and
  its RAM-arena runs here use the pageable branch only.
- `sm_120a` builds (only `sm_86` was compiled).
- `serve` / `--idle-sleep` wake, sampled decoding, the XDG fallback for read-only model dirs, a full disk, and a real
  Ctrl-C during the build (the stale-tmp cleanup is unit-tested with a dead pid).
