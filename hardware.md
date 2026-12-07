# Test machine (a consumer laptop)

| Part | Details |
|---|---|
| CPU | Intel Core i5-10500H, 6 cores / 12 threads, AVX2 + FMA + F16C (no AVX-VNNI) |
| RAM | 16 GB DDR4 (2 x 8 GB, dual channel, rated 3200, running at 2933 MT/s) |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GB, sm_86, 16 SMs; 3.22 GiB free for CUDA under Windows/WDDM |
| NVIDIA driver | 610.88 (Windows), CUDA 13.3 toolkit in WSL |
| Model / swap disk | Seagate ZA480CV10002, 480 GB **SATA** SSD (not NVMe) |
| OS | Windows 11 Home build 26300, WSL 3.0.5, kernel 6.18.58.1-microsoft-standard-WSL2 |
| Linux | Ubuntu 24.04.5 LTS (dedicated WSL2 distro on the SATA SSD), g++ 13.3.0, Python 3.12 |

## WSL2 limits used for all runs

`%USERPROFILE%\.wslconfig`:

```ini
[wsl2]
memory=13GB      # Linux sees 12.67 GiB (`free`: 12970 MiB total)
swap=16GB
swapFile=<on the same SATA SSD>
```

So Extensa had about **12.7 GiB of RAM** and **16 GiB of swap**, with swap and the model on the same SATA SSD.
Windows kept roughly 3 GB for itself. The `extensa` binary ran inside WSL2. The model files were on the
distro's own ext4 disk, not on `/mnt/<drive>`. `io_uring` with `O_DIRECT` worked there (`O_DIRECT=ON` in the load test).

## Versions

| What | Revision |
|---|---|
| Extensa | `9a9d277fb2add2553b6531f56592648256d17c0a` (main, 2026-12-06), unmodified |
| Build | `python3 configure.py --models=qwen4_moe` (auto-detected `sm_86`, `-O3 -march=native -mavx2 -mfma -mf16c`), `ninja` |
| RadixArk/Qwen4-35B-A3B-NVFP4 | `7d83fac3c8f038eebf69d6373e332853fb5001a7` (initial release, 2026-12-03). The later `b5e5f103` only changes MTP weights and tokenizer-compat files, which Extensa does not read. |
| RadixArk/Qwen4-35B-A3B-Dflash2 | `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` |

`./build/extensa-test` with `EXTENSA_TEST_MODEL_DIR` set: **54/54 PASS** on this RTX 3050. The Vulkan iGPU parity test skipped cleanly (no integrated Vulkan GPU in WSL).

No other GPU workloads were running: other local model servers were stopped and the GPU showed 157 MiB in use before the runs.
