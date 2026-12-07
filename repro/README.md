# Reproducing the low-RAM measurements

The machine is described in `../hardware.md`. Everything runs inside a WSL2 Ubuntu 24.04 distro capped at
13 GB RAM with 16 GB swap, but any Linux host with ~12-13 GiB RAM available should behave the same.

```bash
# 1. Build (unmodified main)
git clone https://github.com/dialectmaterial/extensa.git && cd extensa
git checkout 9a9d277
python3 configure.py --models=qwen4_moe && ninja

# 2. Weights
hf download RadixArk/Qwen4-35B-A3B-NVFP4   --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 --local-dir /opt/models/qwen4-35b-a3b-nvfp4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir /opt/models/qwen4-35b-a3b-dflash2

# 3. Memory plan, load test, the three generate runs, expert layout
./build/extensa inspect /opt/models/qwen4-35b-a3b-nvfp4 --ctx 16384
EXTENSA=$PWD bash loadtest.sh
EXTENSA=$PWD bash genruns.sh        # ~8 min per run on this laptop
python3 expert_layout.py /opt/models/qwen4-35b-a3b-nvfp4
```

| Script | What it does | Output in `../logs/` |
|---|---|---|
| `loadtest.sh` | `extensa load-test --ctx 16384` under `/usr/bin/time -v`, with `vmstat 2` | `loadtest.txt`, `loadtest-err.txt`, `loadtest-vmstat.txt` |
| `genruns.sh` | 3 x `extensa generate`: default; `EXTENSA_CPU_THREADS=10`; default + `--dflash`. Same 52-token prompt, `--temp 0 --effort off --max-tokens 128 --ctx 8192 --profile` | `<run>.err` (timings/profile), `<run>.out` (generated text), `<run>-vmstat.txt` |
| `expert_layout.py` | Reads only the safetensors JSON headers; reports where each expert's tensors sit | `expert-layout.txt` |

`inspect-ctx16384.txt` is the `extensa inspect` output for this GPU.

Notes:
- Runs 2 and 3 start with the warm-cache profile written by run 1 (`warm=780` / `warm=657` in the `ready:` line). Run 1 starts cold.
- `vmstat` columns used: `swpd` (swap used), `si`/`so` (swap in/out, KB/s).
