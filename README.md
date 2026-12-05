# Extensa (`extensa`)

Modular, zero-Python C++20 + Blackwell CUDA (`sm_120a`) inference engine designed from first principles for memory-constrained consumer GPUs (8 GB+ VRAM) paired with host RAM and NVMe storage.

Named after Descartes' *res extensa* — turning extended silicon, memory hierarchies, and PCIe/NVMe buses into reasoning.

![extensa Qwen4-35B-A3B RTX 5060 Laptop 8 GB Benchmarks](assets/benchmark-5060.png)

## Architecture

- **`core/`** — TigerStyle assertions, zero-dep JSON, multi-shard raw `safetensors` loader, 256B-aligned VRAM/pinned-RAM arenas, `liburing` async SSD table store (PLE/Engram), model registry.
- **`ops/`** — Compile-time shape-specialized `sm_120a` CUDA + AVX-VNNI C++20 primitives (FP8 on-load dense packing, NVFP4 MoE, fused Gated DeltaNet, QSA sparse attention, FWHT/TurboQuant KV).
- **`tokenizer/`** — Native `tiktoken.model` BPE + PCRE2-JIT pretokenizer + anti-injection chat protocol framing.
- **`models/qwen4_moe/`** — Model #1: `Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`), reading raw Hugging Face safetensors directly with zero repacking.

## Build

```bash
python3 configure.py --models=qwen4_moe
ninja
```

## CLI

```bash
./build/extensa inspect   ~/.local/share/models/qwen4-35b-a3b-nvfp4
./build/extensa tokenize  ~/.local/share/models/qwen4-35b-a3b-nvfp4 --prompt "Write a Python function to merge two sorted linked lists. <think>"
./build/extensa load-test ~/.local/share/models/qwen4-35b-a3b-nvfp4
./build/extensa generate  ~/.local/share/models/qwen4-35b-a3b-nvfp4 --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 --prompt "What is 2+2?" --effort off --temp 0.0 --max-tokens 64
./build/extensa serve     ~/.local/share/models/qwen4-35b-a3b-nvfp4 --dflash ~/.local/share/models/qwen4-35b-a3b-dflash2 --port 8087 --ctx 16384 --idle-sleep 300 --model-name extensa-qwen4
```

## Status

- **Phase 1 (Core, Tokenizer, Real-Model Loader):** Verified (36/36 golden Qwen4 tokenizer parity, 11-shard raw safetensors, FP8 dense on-load packing, NVFP4 expert arena, `io_uring` `O_DIRECT` PLE store).
- **Phase 2 (Exact Qwen4 Forward Pass + OpenAI SSE Server):** Verified on RTX 5060 Laptop GPU (8 GB VRAM) — ~35.5 tok/s baseline decode, OpenAI `/v1/chat/completions` SSE streaming with `<think>` separation.
- **Phase 3 (Blackwell Kernels, Dual-Bus CPU+GPU MoE, INT8 KV + QSA Indexer, Batched Prefill & Prefix Caching):** Verified on RTX 5060 Laptop GPU (8 GB VRAM, 16K context):
  - **53–63 tok/s** single-token decode via native `sm_120a` `cvt.rn.f16x2.e2m1x2` FP4 + `fp8x2` kernels, warp-parallel Split-KV attention, overlapped PLE `io_uring`, AVX-VNNI CPU miss execution, and race-free async `copy_stream` Second-Chance Clock VRAM promotion.
  - **110–158 tok/s** batched prefill (cuBLAS BF16 Tensor Core dense GEMMs + grouped CPU MoE + batched `io_uring` PLE) with live multi-turn continuation & system-prompt RAM checkpoint prefix caching.
  - **Lossless INT8 KV cache** (per-64-dim FP16 scales) + exact FP32 **QSA MQA block-4 sparse indexer** (constant O(2048) attention budget past 2K tokens).
- **Phase 4 (DFlash2 Block-Diffusion Speculative Decoding + Blackwell FP16 Tensor Core Verify + Register-Resident GDN Window):** Verified on RTX 5060 Laptop GPU (8 GB VRAM):
  - Native `RadixArk/Qwen4-35B-A3B-Dflash2` drafter (`270 MiB` VRAM, 0.6s load, host-RAM rank-256 selector codebooks, 5-layer sliding-window KV ring, 2-stage shared-memory top-k logprobs, ~5.5 ms/round draft).
  - Blackwell `sm_120a` FP16 Tensor Core (`mma.sync.aligned.m16n8k16`) batched FP8 GEMV (`lm_head B=8` in 1.95 ms) and grouped NVFP4 MoE (`reads each unique hit expert once per verify window`), Arrow Lake AVX-VNNI (`_mm256_dpbusd_epi32`) P/E-core pinned single-barrier CPU miss execution, register-resident `gdn_recurrent_window`, and `0.04 ms` GPU state rollback.
  - Exact lossless greedy & point-mass speculative rejection sampling (`--spec-window 6` default): **63.3 tok/s** on 256-token C++20 code (`43.95 ms/round`), **52.2 tok/s** on GSM8K (`AL = 3.67 tok/round`, +18–32% over single-token decode).
- **Phase 5 (Production Server, Idle-Sleep, Systemd Service & Pi Integration):** Verified:
  - `--idle-sleep <sec>` releases 100% of VRAM (`0 MiB` via `cudaDeviceReset()`) and host expert RAM while keeping `/health` (`"sleeping": true`) responsive and transparently reloading on the next `/v1/chat/completions` request.
  - `--api-key-file <path>` constant-time Bearer auth on `/v1/*` (`/health` open for systemd readiness probes), `--model-name`, OpenAI `reasoning_effort` normalization (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), `developer` role, and `stop` sequences.
  - Wired into `extensa.service` (port `8087`) and Pi (`extensa-qwen4/extensa-qwen4`) alongside `squid5060` with mutual-exclusion GPU leasing.
- **Phase 6 (Blackwell Kernel Fusion, DFlash2 NVFP4 4/6 CUDA Graph, Warm Expert Cache & Adaptive Speculation):** Verified on RTX 5060 Laptop GPU (8 GB VRAM, 16K context, `2,705 / 10,240` expert slots):
  - **120–126.8 tok/s** GSM8K math (`effort=low`, `AL = 3.90`), **114–118.0 tok/s** structured JSON (`effort=off`), **110.5 tok/s** Python algorithms, and **80–81.2 tok/s** C++20 code (`27.5–30.1 ms/round`, down from `45.6 ms/round` — surpassing Basalt's 121 GiB DGX Spark `105.0 tok/s` and matching its 16 GB RTX 5060 Ti `127.65 tok/s` on half the VRAM).
  - **Coalesced 1-block/head GDN window + fused RMSNorm-gate** (`gdn`: `6.5 → 4.5 ms/r`, `rollback`: `1.0 → 0.05 ms`), **8-way Split-K fused Hyper-Connection read + post-residual RMSNorm** (`hc`: `7.0 → 2.9 ms/r`), **batched QSA + barrier-free 4-way Split-K TC GEMV** (`qsa`: `3.1 → 1.8 ms/r`), and **coalesced 16B scale prefetch** in grouped NVFP4 MoE.
  - **DFlash2 Four-over-Six NVFP4 (`-96 MiB` VRAM → `173.7 MiB`) + adaptive 80K+special draft vocab + single `cudaGraphExec_t`** (`draft`: `5.7 → 2.9 ms/r`), **adaptive verify window `W ∈ [3..8]`**, and **6-gram prompt/history lookup**.
  - **12-core P+E AVX-VNNI spin-window fix** (`miss_cpu`: `18.1 → 6.3 ms/r`, `2.89×` faster), **overlapped PLE NVMe `io_uring`** inside Layer 0, and **pre-warmed `40×256` hot-expert profile (`.extensa-warm-cache.bin`) + Aging LRFU** (`226.5 tok/s` short prefill, `283.9 tok/s` 4.3K prefill; 16/16 unit tests PASS).
- **Phase 7 ("Operation Obliterate Basalt" — Sector-Aligned Q6_32, Direct-L1 TC Kernels, Learned Mixed DFlash2 Taps, ReplaySSM, Bias-12 VNNI & Layerwise PCIe GPU Prefill):** Verified on RTX 5060 Laptop GPU (8 GB VRAM, 16K context, **`2,982 / 10,240` VRAM expert slots**):
  - **195.0 tok/s** structured JSON (`AL = 4.43`, `22.9 ms/r`, **+28% faster** than Basalt's 16 GB RTX 5060 Ti `152.5 tok/s`), **194.6 tok/s** GSM8K math (`effort=low`, `AL = 5.50`, exact `$18`), **164.1–183.7 tok/s** Python algorithms, **137.1 tok/s** C++20 code (`21.7 ms/r`, **+28% faster** than Basalt 5060 Ti `106.9 tok/s`), and **124.6–134.1 tok/s** technical prose (`21.4 ms/r`, beating Basalt 5060 Ti `123.6 tok/s`) — **163.1 tok/s 5-workload mean** on half the VRAM!
  - **Sector-aligned `Q6Block1024` (`Q6_32`, 6.25 bpw, 1.5× lower error than FP8)** + **zero-smem direct-L1 `float4 → half2 → TC MMA`** across GDN, QSA, PLE, `hc.down`, and `lm_head` (`lm_head B=6`: `1.79 → 1.11 ms` @ `358 GB/s`; `draft`: `2.9 → 2.0 ms/r`; `hc`: `2.9 → 2.6 ms/r`; **`+297` free expert slots**).
  - **Learned HC mixed-input DFlash2 taps (`+1.4–1.8 AL`)** + EOS/EOT pruned-merge fix, **ReplaySSM immutable FP32 GDN verify + single-launch 4-CTA/head commit (`0.00e+00` FP32 parity, deleted 60 MiB snapshot)**, **zero-barrier FP16 grouped GPU MoE (`275 GB/s`) + fused TC shared expert**, and **Bias-12 unsigned-LUT AVX-VNNI + 4-row ILP + 14-thread dynamic work-stealing CPU MoE**.
  - **Layerwise PCIe streaming GPU prefill + batched sparse QSA indexer/GQA:** borrows ~125–252 tail expert slots during prompts `>= 96` tokens (restored in `10–27 ms`), pushing prefill from `284 tok/s` → **`1,293 tok/s` (3K) / `1,287 tok/s` (6K) / `1,316 tok/s` (12K)** (**4.6× faster**) and long-context 3K decode to **`129.5 tok/s`** (`21/21` unit tests PASS).
